"""Collect the full-data results into one small file the reproduction notebook can read.

The full prepared data and runs are too large to share. This script reads them
and writes results/full_data/reference.json with the split sizes, label counts,
every test score (all words, with relatives, without relatives) for each
finished run, the parent-task prior, and exact match by number of relatives.

Usage:
    uv run python scripts/export_full_results.py --prepared prepared --runs runs \
        --out results/full_data/reference.json
"""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from lstm_baseline.prepare_etymology import write_json
from lstm_baseline.train_lstm import load_words, task_samples

DATASETS = ["english", "multilingual"]
TASKS = ["fine", "coarse", "parent"]
SEEDS = [42, 43, 44]
RELATIVES_BINS = [("0", 0, 0), ("1", 1, 1), ("2", 2, 2), ("3", 3, 3), ("4", 4, 4), ("5", 5, 5),
                  ("6-10", 6, 10), ("11+", 11, None)]


def load(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def scores(block):
    """Exact match on all test examples and on the two relatives slices, plus F1 and the empty rate."""
    result = {"all": block["exact_match_accuracy"], "examples": block["examples"]}
    for name in ["micro_f1", "macro_f1", "empty_prediction_rate"]:
        if name in block:
            result[name] = block[name]
    for name in ["with_relatives", "without_relatives"]:
        if name in block.get("slices", {}):
            result[name] = block["slices"][name]["exact_match_accuracy"]
            result[f"{name}_examples"] = block["slices"][name]["examples"]
    return result


def rows_of_run(runs, dataset, task, seed):
    """Every model row available for one (dataset, task, seed)."""
    rows = {}
    late = load(runs / f"fusion_{dataset}_{task}_seed{seed}" / "metrics.json")
    if late:
        rows["majority"] = scores(late["majority_test"])
        for name in ["lstm", "gnn", "lstm_calibrated", "stack", "oracle"]:  # oracle: either base model is right
            rows[name] = scores(late["comparison_test"][name])
    early = load(runs / f"early_fusion_{dataset}_{task}_seed{seed}" / "metrics.json")
    if early:
        rows["early"] = scores(early["early_fusion_test"])
    control = load(runs / f"early_fusion_{dataset}_{task}_seed{seed}_nograph" / "metrics.json")
    if control:
        rows["early_no_graph"] = scores(control["early_fusion_test"])
    return rows


def parent_prior(prepared, target_names):
    """Test exact match of the best constant answer for each (language, mechanism), fitted on training data."""
    words, _ = load_words(prepared)
    by_group, by_mechanism = defaultdict(Counter), defaultdict(Counter)
    for sample in task_samples(words["train"], "parent", target_names):
        by_group[sample["language"], sample["mechanism"]][tuple(sample["target"])] += 1
        by_mechanism[sample["mechanism"]][tuple(sample["target"])] += 1
    test = task_samples(words["test"], "parent", target_names)
    hits = 0
    for sample in test:
        counts = by_group.get((sample["language"], sample["mechanism"])) or by_mechanism[sample["mechanism"]]
        hits += counts.most_common(1)[0][0] == tuple(sample["target"])
    return hits / len(test)


def exact_match_by_relatives(logits_path, models=("lstm", "gnn")):
    """Test exact match of each base model, binned by the number of relatives. Reads a late-fusion run's saved logits."""
    saved = np.load(logits_path, allow_pickle=True)
    relatives, target = saved["test_relatives"], saved["test_target"] > 0.5
    hit = {name: ((saved[f"test_{name}"] >= 0) == target).all(axis=1) for name in models}  # logit 0 is probability 0.5
    rows = []
    for label, low, high in RELATIVES_BINS:
        mask = (relatives >= low) & (relatives <= (high if high is not None else relatives.max()))
        rows.append({"bin": label, "examples": int(mask.sum()),
                     **{name: float(hit[name][mask].mean()) if mask.any() else None for name in models}})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prepared", required=True, type=Path)
    parser.add_argument("--runs", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    data = {}
    for dataset in DATASETS:
        summary = load(args.prepared / dataset / "preprocess_summary.json")
        data[dataset] = {
            "source_sha256": summary["source_sha256"],
            "eligible_words": sum(summary["eligible_words_by_language"].values()),
            "languages": len(summary["eligible_words_by_language"]),
            "splits": {name: {key: split[key] for key in
                              ["words", "parent_task_examples", "fine_label_counts", "coarse_label_counts"]}
                       for name, split in summary["splits"].items()},
        }
    results = {dataset: {task: {str(seed): rows_of_run(args.runs, dataset, task, seed) for seed in SEEDS}
                         for task in TASKS} for dataset in DATASETS}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    prior = {dataset: parent_prior(args.prepared / dataset,
                                   load(args.runs / f"{dataset}_parent_seed42" / "config.json")["target_names"])
             for dataset in DATASETS}
    by_relatives = exact_match_by_relatives(args.runs / "fusion_multilingual_fine_seed42" / "base_logits.npz")
    write_json(args.out, {
        "description": "Full-data reference for notebooks/reproduce.ipynb. Scores are on the test split, per training seed.",
        "data": data, "results": results, "parent_prior": prior,
        "multilingual_fine_seed42_by_relatives": by_relatives,
    })
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
