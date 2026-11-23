"""Train the early-fusion model: an R-GCN whose nodes also carry a character LSTM's reading of their spelling.

One model, trained jointly. The LSTM baseline's encoder reads the spelling of
every word in the target's neighbourhood, that reading is added to the GNN's
node features before message passing, and the target's own reading is joined
to its graph representation at the output layer. Target masking is the GNN's:
every edge from the target's own entry is hidden. Labels, split, targets and
metrics are the LSTM baseline's.
"""

import argparse
from collections import Counter
import csv
import math
from pathlib import Path
import platform
import random
import time

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_sequence
from torch_geometric.nn import RGCNConv

from gnn.train_gnn import ego_subgraph, evaluate, load_graph, to_device
from lstm_baseline.prepare_etymology import COARSE_LABELS, FINE_LABELS, file_sha256, write_json
from lstm_baseline.train_lstm import input_tokens, load_words, majority_baseline, task_samples


class Spellings:
    """Token ids for target words and their neighbours, in the LSTM baseline's input format."""

    def __init__(self, vocabulary, multilingual, terms, languages, node_language, neighbours):
        self.vocabulary, self.multilingual = vocabulary, multilingual
        self.terms, self.languages, self.node_language = terms, languages, node_language
        self.neighbours = neighbours  # False: only the target word is spelled out.

    def target(self, sample):
        """Exactly the LSTM baseline's sequence, so the mechanism token is included for the parent task."""
        ids = tuple(self.vocabulary.get(token, 1) for token in input_tokens(sample, self.multilingual))
        return ids or (1,)

    def neighbour(self, node):
        language = self.languages[self.node_language[node]]
        return self.target({"language": language, "word": self.terms[node], "mechanism": None})


def collate(samples, graph, fanout, seed, epoch, spellings):
    """The GNN's batch (disjoint ego-subgraphs) plus each node's spelling. epoch=None gives fixed evaluation samples."""
    nodes, degrees, sources, targets, kinds, centers, node_spelling = [], [], [], [], [], [], []
    # Sequences are shared by content, not by node: one word can be the target of
    # two parent examples whose sequences end in different mechanism tokens.
    rows = {}
    for sample in samples:
        key = [seed, sample["node"]] if epoch is None else [seed, epoch, sample["node"]]
        order, s, t, k, d = ego_subgraph(graph, sample["node"], np.random.default_rng(key), fanout)
        offset = len(nodes)
        centers.append(offset)
        nodes.extend(order)
        degrees.extend(d)
        sources.extend(i + offset for i in s)
        targets.extend(i + offset for i in t)
        kinds.extend(k)
        own = rows.setdefault(spellings.target(sample), len(rows))
        node_spelling.append(own)
        for node in order[1:]:
            # Without neighbour spellings the model ignores this row, so any valid one will do.
            node_spelling.append(rows.setdefault(spellings.neighbour(node), len(rows)) if spellings.neighbours else own)
    is_center = torch.zeros(len(nodes), dtype=torch.long)
    is_center[centers] = 1
    return {
        "language": torch.from_numpy(graph.node_language[nodes]).long(),
        "is_center": is_center,
        "degree": torch.tensor(degrees, dtype=torch.float32).log1p().unsqueeze(1),
        "edge_index": torch.tensor([sources, targets], dtype=torch.long).reshape(2, -1),
        "edge_type": torch.tensor(kinds, dtype=torch.long),
        "center": torch.tensor(centers, dtype=torch.long),
        "tokens": pad_sequence([torch.tensor(ids, dtype=torch.long) for ids in rows], batch_first=True),
        "token_lengths": torch.tensor([len(ids) for ids in rows], dtype=torch.long),
        "node_spelling": torch.tensor(node_spelling, dtype=torch.long),
        "target": torch.tensor([sample["target"] for sample in samples], dtype=torch.float32),
    }


class SpellingEncoder(nn.Module):
    """The LSTM baseline without its output layer. Parameter names match, so its checkpoints load."""

    def __init__(self, vocabulary_size):
        super().__init__()
        self.embedding = nn.Embedding(vocabulary_size, 128, padding_idx=0)
        self.lstm = nn.LSTM(128, 128, num_layers=1, batch_first=True, bidirectional=False)

    def forward(self, token_ids, lengths):
        embedded = self.embedding(token_ids)
        packed = pack_padded_sequence(embedded, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (hidden, _) = self.lstm(packed)
        return hidden[-1]


class EarlyFusion(nn.Module):
    def __init__(self, vocabulary_size, num_languages, num_relations, output_size, hidden, bases, neighbour_spelling):
        super().__init__()
        self.neighbour_spelling = neighbour_spelling
        self.encoder = SpellingEncoder(vocabulary_size)
        self.spelling = nn.Linear(128, hidden)
        self.language = nn.Embedding(num_languages, hidden)
        self.is_center = nn.Embedding(2, hidden)
        self.degree = nn.Linear(1, hidden)
        # Each relation has a forward and an inverse message type.
        self.conv1 = RGCNConv(hidden, hidden, 2 * num_relations, num_bases=bases)
        self.conv2 = RGCNConv(hidden, hidden, 2 * num_relations, num_bases=bases)
        self.output = nn.Linear(hidden + 128, output_size)

    def forward(self, batch):
        read = self.encoder(batch["tokens"], batch["token_lengths"])[batch["node_spelling"]]
        spelled = self.spelling(read)
        if not self.neighbour_spelling:
            spelled = spelled * batch["is_center"].unsqueeze(1)
        x = (self.language(batch["language"]) + self.is_center(batch["is_center"])
             + self.degree(batch["degree"]) + spelled)
        x = self.conv1(x, batch["edge_index"], batch["edge_type"]).relu()
        x = self.conv2(x, batch["edge_index"], batch["edge_type"]).relu()
        center = batch["center"]
        # The target's own reading skips the graph layers: most words have no
        # relatives, and for them the graph half is only a transform of the same reading.
        return self.output(torch.cat([x[center], read[center]], dim=1))  # Raw logits.


def without_messages(batches):
    """The same batches with every edge removed: what the model predicts from the target alone."""
    return [(samples, {**batch, "edge_index": batch["edge_index"][:, :0], "edge_type": batch["edge_type"][:0]})
            for samples, batch in batches]


def without_graph(batch):
    """Control input: no edges and no citation counts, so the target's spelling is all that is left."""
    return {**batch, "edge_index": batch["edge_index"][:, :0], "edge_type": batch["edge_type"][:0],
            "degree": torch.zeros_like(batch["degree"])}


def train(args):
    parts, manifest = load_words(args.data)
    languages = set(manifest["eligible_words_by_language"])
    multilingual = len(languages) > 1
    if args.task == "parent":
        frequencies = Counter()
        for row in parts["train"]:
            for parents in row["parent_languages_by_mechanism"].values():
                frequencies.update(parents)
        parent_names = sorted(frequencies, key=lambda name: (-frequencies[name], name))[:5]
        if not parent_names:
            raise ValueError("No parent-language training annotations are available.")
        names = parent_names + ["<OTHER>"]
    else:
        names = FINE_LABELS if args.task == "fine" else COARSE_LABELS
    samples = {split: task_samples(rows, args.task, names) for split, rows in parts.items()}
    for split, values in samples.items():
        if not values:
            raise ValueError(f"No {args.task} examples in {split}. Use more data.")
    hidden_owners = None
    if args.hide_heldout_entries:
        hidden_owners = [(row["language"], row["word"]) for split in ["validation", "test"] for row in parts[split]]
    del parts
    graph, lookup, graph_names, graph_summary = load_graph(args.graph, languages, hidden_owners)
    if graph_summary["source_sha256"] != manifest["source_sha256"]:
        raise ValueError("The graph and the prepared data come from different source files.")
    for values in samples.values():
        for sample in values:
            node = lookup.get((sample["language"], sample["word"]))
            if node is None:
                raise ValueError(f"Word missing from the graph: {sample['word']!r}")
            sample["node"] = node
            sample["relatives"] = int(graph.in_degree[node])
    del lookup
    if args.out.exists():
        raise ValueError(f"Output already exists: {args.out}. Choose a new --out directory.")
    args.out.mkdir(parents=True)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable. Use --device cpu.")
    device = torch.device(args.device)
    fanout = (args.fanout_citing, args.fanout_second)
    # The LSTM baseline's vocabulary rule: training examples only. Neighbour
    # spellings are read with it too, so characters seen only there are unknown.
    tokens = sorted({token for sample in samples["train"] for token in input_tokens(sample, multilingual)})
    vocabulary = {"<PAD>": 0, "<UNK>": 1}
    vocabulary.update({token: i + 2 for i, token in enumerate(tokens)})
    spellings = Spellings(vocabulary, multilingual, graph_names["terms"], graph_names["languages"],
                          graph.node_language, args.spelling == "all")
    config = {
        "model": "early fusion: RGCN over character-LSTM node features", "task": args.task,
        "hidden_dim": args.hidden, "num_layers": 2, "num_bases": args.bases,
        "relation_types": 2 * graph.num_relations,
        "node_features": ["language", "is_target", "log1p(citations from other entries)", "spelling"],
        "uses_spelling": True, "spelling_nodes": args.spelling,
        "spelling_encoder": {"embedding_dim": 128, "hidden_dim": 128, "num_layers": 1, "bidirectional": False},
        "mechanism_input": "token", "multilingual": multilingual, "vocabulary_size": len(vocabulary),
        "sequence_truncation": None, "output_inputs": ["target after graph layers", "target spelling"],
        "fanout": list(fanout),
        "target_masking": "Every edge owned by the target's own entry is hidden, in training and evaluation.",
        "hide_heldout_entries": args.hide_heldout_entries,
        "optimizer": "Adam", "learning_rate": 0.001, "loss": "BCEWithLogitsLoss",
        "batch_size": args.batch_size, "max_epochs": args.epochs, "patience": args.patience,
        "seed": args.seed, "threshold": args.threshold, "threads": args.threads, "device": args.device,
        "target_names": names, "graph_nodes": graph.num_nodes, "graph_edges": len(graph.in_source),
        "sample_counts": {split: len(rows) for split, rows in samples.items()},
        "samples_with_relatives": {split: sum(bool(s["relatives"]) for s in rows) for split, rows in samples.items()},
        "source_sha256": manifest["source_sha256"],
        "prepared_manifest_sha256": file_sha256(args.data / "preprocess_summary.json"),
        "graph_summary_sha256": file_sha256(args.graph / "graph_summary.json"),
        "split_seed": manifest["split_seed"], "torch_version": str(torch.__version__),
        "python_version": platform.python_version(), "platform": platform.platform(),
        "accuracy_definition": "Exact equality of predicted and gold label sets at the recorded threshold.",
        "comparability": manifest["comparability"],
    }
    if args.no_graph:
        config.update({
            "model": "early fusion control: same network, no graph inputs",
            "node_features": ["language", "is_target", "spelling"], "graph_inputs": False,
            "target_masking": "Not applicable: every edge and citation count is removed, in training and evaluation.",
        })
    write_json(args.out / "config.json", config)
    write_json(args.out / "vocabulary.json", vocabulary)

    def batches(rows, epoch):
        for start in range(0, len(rows), args.batch_size):
            chunk = rows[start:start + args.batch_size]
            batch = collate(chunk, graph, fanout, args.seed, epoch, spellings)
            yield chunk, without_graph(batch) if args.no_graph else batch

    fixed = {split: list(batches(samples[split], None)) for split in ["validation", "test"]}
    model = EarlyFusion(len(vocabulary), len(graph_names["languages"]), graph.num_relations, len(names),
                        args.hidden, args.bases, args.spelling == "all").to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.BCEWithLogitsLoss()
    generator = torch.Generator().manual_seed(args.seed)
    best_loss, best_epoch, stale = math.inf, 0, 0
    history = []
    print(f"Task: {args.task}; device: {device}; samples: {config['sample_counts']}; "
          f"with relatives: {config['samples_with_relatives']}", flush=True)
    started = time.perf_counter()
    with (args.out / "history.csv").open("w", encoding="utf-8", newline="") as stream:
        fields = ["epoch", "train_bce", "validation_bce", "validation_exact_match", "validation_micro_f1",
                  "validation_exact_match_with_relatives", "validation_exact_match_without_relatives", "seconds"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for epoch in range(1, args.epochs + 1):
            epoch_start = time.perf_counter()
            model.train()
            order = torch.randperm(len(samples["train"]), generator=generator).tolist()
            shuffled = [samples["train"][i] for i in order]
            loss_sum = count = 0
            total = math.ceil(len(shuffled) / args.batch_size)
            for batch_index, (chunk, batch) in enumerate(batches(shuffled, epoch), 1):
                batch = to_device(batch, device)
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(batch), batch["target"])
                if not torch.isfinite(loss):
                    raise ValueError("Training loss became non-finite.")
                loss.backward()
                optimizer.step()
                loss_sum += float(loss.detach()) * len(chunk)
                count += len(chunk)
                if batch_index % 500 == 0:
                    print(f"Epoch {epoch}, batch {batch_index}/{total}, BCE {loss_sum/count:.5f}", flush=True)
            validation = evaluate(model, fixed["validation"], names, device, args.threshold)
            row = {"epoch": epoch, "train_bce": loss_sum / count,
                   "validation_bce": validation["bce_loss"],
                   "validation_exact_match": validation["exact_match_accuracy"],
                   "validation_micro_f1": validation["micro_f1"],
                   "seconds": time.perf_counter() - epoch_start}
            for name in ["with_relatives", "without_relatives"]:
                # A small dataset can have no words on one side.
                row[f"validation_exact_match_{name}"] = validation["slices"].get(name, {}).get("exact_match_accuracy", "")
            history.append(row)
            writer.writerow(row)
            stream.flush()
            print(f"Epoch {epoch}: train BCE={row['train_bce']:.5f}; validation BCE={row['validation_bce']:.5f}; "
                  f"validation exact-match={row['validation_exact_match']:.4f}", flush=True)
            if validation["bce_loss"] < best_loss:
                best_loss, best_epoch, stale = validation["bce_loss"], epoch, 0
                torch.save({"model_state": model.state_dict(), "config": config, "vocabulary": vocabulary},
                           args.out / "best_model.pt")
            else:
                stale += 1
                if stale >= args.patience:
                    print("Early stopping: validation loss has stopped improving.", flush=True)
                    break
    training_seconds = time.perf_counter() - started
    checkpoint = torch.load(args.out / "best_model.pt", map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state"])
    validation = evaluate(model, fixed["validation"], names, device, args.threshold)
    test = evaluate(model, fixed["test"], names, device, args.threshold, args.out / "test_predictions.jsonl")
    alone = evaluate(model, without_messages(fixed["test"]), names, device, args.threshold)
    baseline = majority_baseline(samples["train"], samples["test"], names)
    report = {
        "status": "complete", "config": config, "best_epoch": best_epoch,
        "epochs_run": len(history), "best_validation_bce": best_loss,
        "training_and_validation_seconds": training_seconds,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "early_fusion_validation": validation, "early_fusion_test": test,
        "early_fusion_test_without_messages": alone, "majority_test": baseline,
        "notes": ["Test examples are scored only after selecting the best checkpoint.",
                  "early_fusion_test_without_messages is the same model and test examples with every edge "
                  "removed; its gap to early_fusion_test is what the model takes from the graph.",
                  "Slices: relatives are citations from other entries; parent task also splits by mechanism.",
                  "Neighbours' spellings are visible, so a target's hidden parent can be read when another "
                  "entry cites it too.",
                  "No test-set threshold tuning or empty-prediction argmax fallback is applied."],
    }
    write_json(args.out / "metrics.json", report)
    print(f"Best epoch: {best_epoch}")
    print(f"Test exact-match: early fusion={test['exact_match_accuracy']:.4f}; "
          f"without messages={alone['exact_match_accuracy']:.4f}; majority={baseline['exact_match_accuracy']:.4f}")
    for name, values in test["slices"].items():
        print(f"  {name}: n={values['examples']}; exact-match={values['exact_match_accuracy']:.4f}; "
              f"without messages={alone['slices'][name]['exact_match_accuracy']:.4f}")
    print(f"Results: {args.out.resolve()}", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph", required=True, type=Path, help="Directory written by gnn-build.")
    parser.add_argument("--data", required=True, type=Path, help="Directory written by lstm-prepare.")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--task", choices=["fine", "coarse", "parent"], default="fine")
    parser.add_argument("--spelling", choices=["all", "center"], default="all",
                        help="Which nodes are spelled out: every word in the neighbourhood, or only the target.")
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--bases", type=int, default=8, help="R-GCN basis matrices shared across relations.")
    parser.add_argument("--fanout-citing", type=int, default=25, help="Max sampled entries citing the target.")
    parser.add_argument("--fanout-second", type=int, default=10, help="Max sampled edges per direction at hop two.")
    parser.add_argument("--hide-heldout-entries", action="store_true",
                        help="Remove every validation/test entry from the graph, not only the target's own.")
    parser.add_argument("--no-graph", action="store_true",
                        help="Control: train and evaluate the same network with no edges and no citation counts. "
                             "Its gap to the LSTM is the network's; its gap to the default run is the graph's.")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    args = parser.parse_args()
    counts = [args.hidden, args.bases, args.fanout_citing, args.fanout_second,
              args.batch_size, args.epochs, args.patience, args.threads]
    if min(counts) < 1 or not 0 < args.threshold < 1:
        parser.error("Counts must be positive and threshold must be between 0 and 1.")
    try:
        train(args)
    except (ValueError, OSError, KeyError) as error:
        parser.exit(1, f"Training failed: {error}\n")


if __name__ == "__main__":
    main()
