"""Late fusion of one trained LSTM run and one trained GNN run.

Both base models stay frozen. Their outputs are regenerated from the saved
checkpoints for validation and test, a small combiner is fitted on validation,
and every combiner is scored once on test. Labels, split, threshold and
metrics are the LSTM baseline's.
"""

import argparse
import json
from pathlib import Path
import platform
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from gnn import train_gnn
from lstm_baseline import train_lstm
from lstm_baseline.prepare_etymology import FINE_LABELS, file_sha256, write_json
from lstm_baseline.train_lstm import Metrics, load_words, majority_baseline, task_samples


RUN_FILES = ["config.json", "metrics.json", "best_model.pt", "test_predictions.jsonl"]
REPRODUCTION_TOLERANCE = 1e-4  # Largest allowed difference from a run's saved test probabilities.
EVALUATION_SPLITS = ["validation", "test"]


def run_config(run, kind):
    for name in RUN_FILES:
        if not (run / name).is_file():
            raise ValueError(f"{run} has no {name}. Give a finished {kind} run.")
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    is_gnn = config.get("model") == "RGCN"
    if is_gnn != (kind == "GNN"):
        raise ValueError(f"{run} is not {'a GNN' if kind == 'GNN' else 'an LSTM'} run.")
    return config


def lstm_logits(run, samples, names):
    checkpoint = torch.load(run / "best_model.pt", map_location="cpu", weights_only=True)
    vocabulary = checkpoint["vocabulary"]
    model = train_lstm.CharacterLSTM(len(vocabulary), len(names))
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    logits = {}
    with torch.no_grad():
        for split in EVALUATION_SPLITS:
            dataset = train_lstm.WordDataset(samples[split], vocabulary, checkpoint["config"]["multilingual"])
            loader = DataLoader(dataset, batch_size=512, shuffle=False, collate_fn=train_lstm.collate)
            logits[split] = torch.cat([model(ids, lengths) for ids, lengths, _, _ in loader])
    return logits


def gnn_logits(run, config, graph, graph_names, samples, names):
    model = train_gnn.RelationalGNN(len(graph_names["languages"]), graph.num_relations, len(names),
                                    config["hidden_dim"], config["num_bases"], config["task"] == "parent")
    checkpoint = torch.load(run / "best_model.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    fanout, size = tuple(config["fanout"]), config["batch_size"]
    logits = {}
    with torch.no_grad():
        for split in EVALUATION_SPLITS:
            rows = samples[split]
            # epoch=None is the trainer's fixed evaluation sample, so its outputs reproduce exactly.
            logits[split] = torch.cat([
                model(train_gnn.collate(rows[start:start + size], graph, fanout, config["seed"], None))
                for start in range(0, len(rows), size)])
    return logits


def reproduction_difference(run, rows, logits, names):
    """Largest gap between regenerated test probabilities and the ones the run saved."""
    with (run / "test_predictions.jsonl").open(encoding="utf-8") as stream:
        records = [json.loads(line) for line in stream]
    if len(records) != len(rows):
        raise ValueError(f"{run} saved {len(records)} test predictions; the data has {len(rows)} examples.")
    worst = 0.0
    for record, row, probabilities in zip(records, rows, logits.sigmoid().tolist()):
        if record["id"] != row["id"] or record["mechanism"] != row["mechanism"]:
            raise ValueError(f"{run} saved its test predictions in a different order from the data.")
        worst = max(worst, max(abs(record["probabilities"][name] - value)
                               for name, value in zip(names, probabilities)))
    if worst > REPRODUCTION_TOLERANCE:
        raise ValueError(f"{run}: regenerated test probabilities differ from the saved ones by {worst:.2g}. "
                         "The checkpoint, data or graph does not match the run.")
    return worst


def combine(weight, bias, inputs, has_relatives):
    """Linear map of the base models' logits, with separate weights for words with relatives."""
    both = torch.einsum("gkj,nj->gnk", weight, inputs) + bias[:, None, :]
    return torch.where(has_relatives[:, None], both[1], both[0])


def averaging_weights(size, sources):
    """The weights at which `combine` is the plain average of `sources` logit vectors."""
    weight = torch.cat([torch.eye(size)] * sources, dim=1).div(sources).expand(2, -1, -1).clone().double()
    return weight, torch.zeros(2, size, dtype=torch.double)


def fit_stack(inputs, has_relatives, target, l2, max_iterations):
    """Fit the combiner on validation. Convex, full batch, started from (and shrunk toward) the average."""
    start, bias = averaging_weights(target.shape[1], inputs.shape[1] // target.shape[1])
    weight = start.clone().requires_grad_(True)
    bias.requires_grad_(True)
    optimizer = torch.optim.LBFGS([weight, bias], max_iter=max_iterations, history_size=20,
                                  line_search_fn="strong_wolfe")

    def objective():
        fit = nn.functional.binary_cross_entropy_with_logits(combine(weight, bias, inputs, has_relatives), target)
        return fit + l2 * ((weight - start) ** 2).sum()

    def closure():
        optimizer.zero_grad()
        loss = objective()
        loss.backward()
        return loss

    with torch.no_grad():
        before = float(objective())
    optimizer.step(closure)
    with torch.no_grad():
        after = float(objective())
    iterations = optimizer.state_dict()["state"][0]["n_iter"]
    if not after <= before:
        raise ValueError("The combiner fit did not improve on plain averaging.")
    if iterations >= max_iterations:
        print(f"The combiner fit stopped at the limit of {max_iterations} iterations; raise --max-iterations.",
              flush=True)
    return weight.detach(), bias.detach(), {"objective_at_start": before, "objective_fitted": after,
                                            "iterations": iterations, "converged": iterations < max_iterations}


def index_groups(rows, names_of):
    groups = {}
    for index, row in enumerate(rows):
        for name in names_of(row):
            groups.setdefault(name, []).append(index)
    return {name: torch.tensor(indices) for name, indices in sorted(groups.items())}


def score(logits, target, names, threshold, slices, languages=None):
    """The baseline's metrics for one set of logits, overall and for each slice."""
    logits = logits.float()
    predictions, truth = logits.sigmoid() >= threshold, target.bool()

    def result(indices=None):
        metrics = Metrics(names)
        if indices is None:
            metrics.update(truth, predictions)
        else:
            metrics.update(truth[indices], predictions[indices])
        return metrics.result()

    output = result()
    output["bce_loss"] = float(nn.functional.binary_cross_entropy_with_logits(logits, target.float()))
    output["slices"] = {name: result(indices) for name, indices in slices.items()}
    if languages is not None:
        output["per_language"] = {name: result(indices) for name, indices in languages.items()}
    return output, predictions


def oracle(first, second, target, slices):
    """Either base model exactly right. A ceiling for any combiner that picks between them; not a model."""
    truth = target.bool()
    right = (first == truth).all(dim=1) | (second == truth).all(dim=1)
    output = {"examples": len(right), "exact_match_accuracy": float(right.float().mean())}
    output["slices"] = {name: {"examples": len(indices), "exact_match_accuracy": float(right[indices].float().mean())}
                        for name, indices in slices.items()}
    return output


def fuse(args):
    lstm_config, gnn_config = run_config(args.lstm, "LSTM"), run_config(args.gnn, "GNN")
    manifest_sha = file_sha256(args.data / "preprocess_summary.json")
    for key in ["task", "target_names", "threshold", "source_sha256", "prepared_manifest_sha256"]:
        if lstm_config[key] != gnn_config[key]:
            raise ValueError(f"The two runs disagree on {key}; they cannot be fused.")
    if lstm_config["prepared_manifest_sha256"] != manifest_sha:
        raise ValueError(f"The runs were not trained on {args.data}.")
    task, names, threshold = lstm_config["task"], lstm_config["target_names"], lstm_config["threshold"]
    if args.out.exists():
        raise ValueError(f"Output already exists: {args.out}. Choose a new --out directory.")
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)  # Nothing below is random; this only pins library defaults.

    parts, manifest = load_words(args.data)
    heldout = None
    if gnn_config["hide_heldout_entries"]:
        heldout = [(row["language"], row["word"]) for split in EVALUATION_SPLITS for row in parts[split]]
    samples = {split: task_samples(rows, task, names) for split, rows in parts.items()}
    del parts
    for kind, config in [("LSTM", lstm_config), ("GNN", gnn_config)]:
        if config["sample_counts"] != {split: len(rows) for split, rows in samples.items()}:
            raise ValueError(f"The {kind} run saw different example counts from {args.data}.")
    graph, lookup, graph_names, graph_summary = train_gnn.load_graph(
        args.graph, set(manifest["eligible_words_by_language"]), heldout)
    if file_sha256(args.graph / "graph_summary.json") != gnn_config["graph_summary_sha256"]:
        raise ValueError(f"The GNN run was not trained on the graph in {args.graph}.")
    for split in EVALUATION_SPLITS:  # The trainer's own per-sample fields (gnn/train_gnn.py, train()).
        for sample in samples[split]:
            sample["node"] = lookup[(sample["language"], sample["word"])]
            sample["relatives"] = int(graph.in_degree[sample["node"]])
            sample["mechanism_id"] = FINE_LABELS.index(sample["mechanism"]) if sample["mechanism"] else 0
    del lookup

    started = time.perf_counter()
    print(f"Task: {task}; regenerating LSTM outputs from {args.lstm.name}...", flush=True)
    from_lstm = lstm_logits(args.lstm, samples, names)
    print(f"Regenerating GNN outputs from {args.gnn.name}...", flush=True)
    from_gnn = gnn_logits(args.gnn, gnn_config, graph, graph_names, samples, names)
    difference = {"lstm": reproduction_difference(args.lstm, samples["test"], from_lstm["test"], names),
                  "gnn": reproduction_difference(args.gnn, samples["test"], from_gnn["test"], names)}
    print(f"Saved test predictions reproduced (largest probability difference: "
          f"LSTM {difference['lstm']:.1e}, GNN {difference['gnn']:.1e}).", flush=True)

    target = {split: torch.tensor([s["target"] for s in samples[split]], dtype=torch.double)
              for split in EVALUATION_SPLITS}
    related = {split: torch.tensor([bool(s["relatives"]) for s in samples[split]]) for split in EVALUATION_SPLITS}
    inputs = {split: torch.cat([from_lstm[split], from_gnn[split]], dim=1).double() for split in EVALUATION_SPLITS}
    slices = {split: index_groups(samples[split], train_gnn.slices_of) for split in EVALUATION_SPLITS}
    weight, bias, stack_fit = fit_stack(inputs["validation"], related["validation"], target["validation"],
                                        args.l2, args.max_iterations)
    # Control: the same map on the LSTM logits alone, with no gate and no GNN input. Whatever it gains
    # over the LSTM is recalibration on validation, not graph information.
    alone = {split: from_lstm[split].double() for split in EVALUATION_SPLITS}
    ungated = {split: torch.zeros_like(related[split]) for split in EVALUATION_SPLITS}
    control = fit_stack(alone["validation"], ungated["validation"], target["validation"], args.l2, args.max_iterations)
    fit = {"stack": stack_fit, "lstm_calibrated": control[2], "seconds": time.perf_counter() - started}

    average = averaging_weights(len(names), 2)
    logits = {split: {"lstm": from_lstm[split], "gnn": from_gnn[split],
                      "lstm_calibrated": combine(control[0], control[1], alone[split], ungated[split]),
                      "mean": combine(*average, inputs[split], related[split]),
                      "stack": combine(weight, bias, inputs[split], related[split])}
              for split in EVALUATION_SPLITS}
    validation = {name: score(values, target["validation"], names, threshold, slices["validation"])[0]
                  for name, values in logits["validation"].items()}
    comparison, predictions = {}, {}
    for name, values in logits["test"].items():
        languages = index_groups(samples["test"], lambda s: [s["language"]]) if name == "stack" else None
        comparison[name], predictions[name] = score(values, target["test"], names, threshold,
                                                    slices["test"], languages)
    fusion_test = comparison["stack"]
    comparison["stack"] = {key: value for key, value in fusion_test.items() if key != "per_language"}
    comparison["oracle"] = oracle(predictions["lstm"], predictions["gnn"], target["test"], slices["test"])

    args.out.mkdir(parents=True)
    config = {
        "model": "late fusion: gated linear stack of LSTM and GNN logits", "task": task, "target_names": names,
        "lstm_run": args.lstm.name, "gnn_run": args.gnn.name,
        "lstm_seed": lstm_config["seed"], "gnn_seed": gnn_config["seed"],
        "lstm_checkpoint_sha256": file_sha256(args.lstm / "best_model.pt"),
        "gnn_checkpoint_sha256": file_sha256(args.gnn / "best_model.pt"),
        "combiner": {
            "inputs": [f"lstm:{name}" for name in names] + [f"gnn:{name}" for name in names],
            "gate": "One weight set for words with relatives (citations from other entries), one for words without.",
            "fitted_on": "validation", "loss": "BCEWithLogitsLoss", "optimizer": "L-BFGS, full batch",
            "start": "Plain average of the two logit vectors.",
            "control": "lstm_calibrated: the same linear map fitted on the LSTM logits alone, without the gate.",
            "l2_toward_average": args.l2, "max_iterations": args.max_iterations,
        },
        "base_models_retrained": False, "threshold": threshold, "threads": args.threads,
        "hide_heldout_entries": gnn_config["hide_heldout_entries"],
        "sample_counts": {split: len(rows) for split, rows in samples.items()},
        "samples_with_relatives": {split: int(related[split].sum()) for split in EVALUATION_SPLITS},
        "reproduction_largest_probability_difference": difference,
        "source_sha256": manifest["source_sha256"], "prepared_manifest_sha256": manifest_sha,
        "graph_summary_sha256": gnn_config["graph_summary_sha256"],
        "split_seed": manifest["split_seed"], "torch_version": str(torch.__version__),
        "python_version": platform.python_version(), "platform": platform.platform(),
        "accuracy_definition": "Exact equality of predicted and gold label sets at the recorded threshold.",
        "comparability": manifest["comparability"],
    }
    write_json(args.out / "config.json", config)
    groups = ["without_relatives", "with_relatives"]
    write_json(args.out / "combiner.json", {
        "target_names": names, "inputs": config["combiner"]["inputs"],
        "note": "logits = weight @ inputs + bias; weight rows follow target_names, columns follow inputs.",
        **{group: {"weight": weight[i].tolist(), "bias": bias[i].tolist()} for i, group in enumerate(groups)},
    })
    arrays = {"target_names": np.array(names)}
    for split in EVALUATION_SPLITS:
        arrays.update({
            f"{split}_id": np.array([s["id"] for s in samples[split]]),
            f"{split}_mechanism": np.array([s["mechanism"] or "" for s in samples[split]]),
            f"{split}_relatives": np.array([s["relatives"] for s in samples[split]], dtype=np.int32),
            f"{split}_target": target[split].numpy().astype(np.int8),
            **{f"{split}_{name}": values.float().numpy() for name, values in logits[split].items()},
        })
    np.savez_compressed(args.out / "base_logits.npz", **arrays)
    with (args.out / "test_predictions.jsonl").open("w", encoding="utf-8") as stream:
        probabilities = logits["test"]["stack"].float().sigmoid().tolist()
        for sample, probs, pred in zip(samples["test"], probabilities, predictions["stack"].tolist()):
            record = {k: sample[k] for k in ["id", "language", "word", "mechanism", "relatives"]}
            record.update({
                "gold_labels": [name for name, bit in zip(names, sample["target"]) if bit],
                "predicted_labels": [name for name, bit in zip(names, pred) if bit],
                "probabilities": dict(zip(names, probs)),
            })
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    report = {
        "status": "complete", "config": config, "fit": fit, "parameter_count": weight.numel() + bias.numel(),
        "validation_bce": {name: values["bce_loss"] for name, values in validation.items()},
        "fusion_validation": validation["stack"], "fusion_test": fusion_test,
        "comparison_test": comparison,
        "majority_test": majority_baseline(samples["train"], samples["test"], names),
        "notes": ["The combiner is fitted on validation; test examples are scored once, after fitting.",
                  "Base checkpoints were chosen by validation loss, so validation scores are slightly optimistic.",
                  "lstm_calibrated uses no graph information; stack minus lstm_calibrated is what the graph adds.",
                  "oracle counts an example right when either base model is; it is a ceiling, not a model.",
                  "No test-set threshold tuning or empty-prediction argmax fallback is applied."],
    }
    write_json(args.out / "metrics.json", report)
    columns = ["all", "with_relatives", "without_relatives"]
    print(f"{'Test exact-match':18s}" + "".join(f"{name:>20s}" for name in columns))
    for name, values in comparison.items():
        cells = [values["exact_match_accuracy"]] + [values["slices"].get(c, {}).get("exact_match_accuracy")
                                                    for c in columns[1:]]
        print(f"{name:18s}" + "".join(f"{'-' if cell is None else format(cell, '.4f'):>20s}" for cell in cells))
    print(f"Results: {args.out.resolve()}", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lstm", required=True, type=Path, help="Finished lstm-train run directory.")
    parser.add_argument("--gnn", required=True, type=Path, help="Finished gnn-train run directory, same task.")
    parser.add_argument("--data", required=True, type=Path, help="Directory written by lstm-prepare.")
    parser.add_argument("--graph", required=True, type=Path, help="Directory written by gnn-build.")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--l2", type=float, default=1e-4,
                        help="Penalty on the combiner's distance from plain averaging.")
    parser.add_argument("--max-iterations", type=int, default=5000,
                        help="L-BFGS limit; the fit normally converges in a few hundred.")
    parser.add_argument("--threads", type=int, default=1,
                        help="CPU threads; the GNN's many small operations run fastest on one.")
    args = parser.parse_args()
    if args.l2 < 0 or args.max_iterations < 1 or args.threads < 1:
        parser.error("--l2 must not be negative; --max-iterations and --threads must be positive.")
    try:
        fuse(args)
    except (ValueError, OSError, KeyError) as error:
        parser.exit(1, f"Fusion failed: {error}\n")


if __name__ == "__main__":
    main()
