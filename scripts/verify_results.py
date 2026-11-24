"""Audit prepared data, the word-relation graph and finished runs.

Read-only. It answers two questions about the results in `runs/`:

  1. Could a model have seen its answer? (split hygiene, target masking, leakage)
  2. Do the numbers mean what they appear to mean? (baselines, decision rule, noise)

Every check has an id, a measured value and a status:

  PASS  the property holds            FAIL  a property that must hold does not
  WARN  holds, but changes how a result should be read
  INFO  a measurement with no pass/fail threshold

Label rules, the split rule and every metric are restated here on purpose, so
this file checks the pipeline instead of repeating it. The one exception is the
GNN neighbourhood sampler, which is imported because it is the thing under test.

    .venv/bin/python scripts/verify_results.py --data prepared/english \
        --graph prepared/graph --runs runs --csv data/etymology.csv \
        --out results/verification/english
"""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import unicodedata

import numpy as np


FINE = ["affix", "borrowing", "compound", "inherited", "prefix", "suffix"]
COARSE = ["borrowing_inheritance", "compositional"]
COMPOSITIONAL = {"affix", "compound", "prefix", "suffix"}
LABEL_OF_RELATION = {
    "has_affix": "affix", "borrowed_from": "borrowing", "compound_of": "compound",
    "inherited_from": "inherited", "has_prefix": "prefix", "has_suffix": "suffix",
}
OTHER = "<OTHER>"
SPLITS = ["train", "validation", "test"]
UNLIMITED = 10 ** 9


class Report:
    def __init__(self):
        self.rows = []

    def add(self, check, name, status, value, detail=""):
        self.rows.append({"id": check, "name": name, "status": status, "value": value, "detail": detail})
        print(f"[{status:4s}] {check:4s} {name}: {value}" + (f"\n            {detail}" if detail else ""), flush=True)

    def expect(self, check, name, ok, value, detail="", otherwise="FAIL"):
        self.add(check, name, "PASS" if ok else otherwise, value, detail)


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(path):
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def fold(word):
    """Spelling with case and diacritics removed."""
    plain = "".join(c for c in unicodedata.normalize("NFKD", word) if not unicodedata.combining(c))
    return plain.casefold()


def expected_split_sizes(n):
    if n < 3:
        return n, 0, 0
    train, validation = max(1, n * 8 // 10), max(1, n // 10)
    if train + validation >= n:
        train = n - validation - 1
    return train, validation, n - train - validation


def pct(x):
    return f"{100 * x:.2f}%"


def top(counter):
    return max(counter.items(), key=lambda item: (item[1], sorted(item[0])))[0]


# --------------------------------------------------------------------------- data


def scan_data(data, report, train_sample):
    """One pass over each split. Runs the split checks and returns what later checks need."""
    manifest = json.loads((data / "preprocess_summary.json").read_text(encoding="utf-8"))
    seed = manifest["split_seed"]
    seen, repeated, bad_id = set(), 0, 0
    # Per language and split: count, lowest and highest hash rank.
    ranks = defaultdict(lambda: {s: [0, "g", ""] for s in SPLITS})
    fine_sets = {s: Counter() for s in SPLITS}
    ctx = {
        "manifest": manifest, "test": [], "heldout": set(), "train_sample": [],
        "fine": defaultdict(Counter), "coarse": defaultdict(Counter), "parent": defaultdict(Counter),
        "parent_frequency": Counter(), "train_folded": set(), "train_spelling": set(), "tokens": set(),
    }
    chooser = random.Random(0)
    for split in SPLITS:
        for index, row in enumerate(read_jsonl(data / f"{split}.jsonl")):
            language, word = row["language"], row["word"]
            key = json.dumps([language, word], ensure_ascii=False, separators=(",", ":"))
            identity = hashlib.sha256(key.encode("utf-8")).hexdigest()
            bad_id += identity != row["id"]
            short = bytes.fromhex(identity)[:12]
            repeated += short in seen
            seen.add(short)
            rank = hashlib.sha256(f"{seed}:{identity}".encode()).hexdigest()
            entry = ranks[language][split]
            entry[0] += 1
            entry[1], entry[2] = min(entry[1], rank), max(entry[2], rank)
            fine = frozenset(row["fine_labels"])
            fine_sets[split][fine] += 1
            if split == "train":
                ctx["fine"][language][fine] += 1
                ctx["coarse"][language][frozenset(row["coarse_labels"])] += 1
                for mechanism, parents in row["parent_languages_by_mechanism"].items():
                    ctx["parent"][(language, mechanism)][frozenset(parents)] += 1
                    ctx["parent_frequency"].update(parents)
                    ctx["tokens"].add(f"mechanism:{mechanism}")
                ctx["train_folded"].add(hash((language, fold(word))))
                ctx["train_spelling"].add(hash(word))
                ctx["tokens"].add(f"lang:{language}")
                ctx["tokens"].update(f"char:{c}" for c in word)
                if len(ctx["train_sample"]) < train_sample:
                    ctx["train_sample"].append((language, word))
                elif (slot := chooser.randrange(index + 1)) < train_sample:
                    ctx["train_sample"][slot] = (language, word)
            else:
                ctx["heldout"].add((language, word))
                if split == "test":
                    ctx["test"].append(row)
    counts = {s: sum(v[s][0] for v in ranks.values()) for s in SPLITS}
    ctx["counts"] = counts
    declared = {s: manifest["splits"][s]["words"] for s in SPLITS}
    report.expect("B1", "No word appears twice, within or across splits", repeated == 0 and bad_id == 0,
                  f"{repeated} repeated, {bad_id} ids that are not sha256(language, word)",
                  f"{sum(counts.values()):,} words in {len(ranks):,} languages; manifest counts "
                  f"{'match' if declared == counts else 'DO NOT match'}")
    wrong_size = wrong_order = 0
    for language, by_split in ranks.items():
        sizes = tuple(by_split[s][0] for s in SPLITS)
        wrong_size += sizes != expected_split_sizes(sum(sizes))
        present = [by_split[s] for s in SPLITS if by_split[s][0]]
        wrong_order += any(a[2] >= b[1] for a, b in zip(present, present[1:]))
    report.expect("B2", "Split is the seeded hash order, 80/10/10 within each language",
                  wrong_size == 0 and wrong_order == 0,
                  f"{wrong_size} languages with wrong sizes, {wrong_order} with out-of-order ranks",
                  f"split seed {seed}; overall {counts['train']:,} / {counts['validation']:,} / {counts['test']:,}")

    def distance(a, b):
        na, nb = sum(a.values()), sum(b.values())
        return 0.5 * sum(abs(a[k] / na - b[k] / nb) for k in set(a) | set(b))

    drift = {s: distance(fine_sets["train"], fine_sets[s]) for s in ["validation", "test"]}
    report.expect("B3", "Label-set distribution is the same in every split", max(drift.values()) < 0.02,
                  f"total variation vs train: validation {drift['validation']:.4f}, test {drift['test']:.4f}",
                  "Threshold 0.02. A random split should be near zero.", otherwise="WARN")
    near = sum(hash((r["language"], fold(r["word"]))) in ctx["train_folded"] for r in ctx["test"])
    homograph = sum(hash(r["word"]) in ctx["train_spelling"] for r in ctx["test"])
    n = len(ctx["test"])
    report.add("B4", "Test words whose spelling matches a training word", "INFO",
               f"{pct(near / n)} differ only by case or diacritics (same language); "
               f"{pct(homograph / n)} are spelled identically in another language",
               "Not leakage by the split's definition, but a spelling model can copy from them. "
               "See B5 for whether it does.")
    return ctx


def build_samples(ctx):
    """Test examples per task, in the trainer's order, with gold label sets."""
    frequency = ctx["parent_frequency"]
    names = sorted(frequency, key=lambda name: (-frequency[name], name))[:5]
    ctx["parent_names"] = names + [OTHER]

    def parent_set(parents):
        return frozenset(p if p in names else OTHER for p in parents)

    ctx["parent_set"] = parent_set
    samples = {"fine": [], "coarse": [], "parent": []}
    for index, row in enumerate(ctx["test"]):
        samples["fine"].append((index, None, frozenset(row["fine_labels"])))
        samples["coarse"].append((index, None, frozenset(row["coarse_labels"])))
        for mechanism, parents in row["parent_languages_by_mechanism"].items():
            if parents:
                samples["parent"].append((index, mechanism, parent_set(parents)))
    ctx["samples"] = samples
    # Best constant answer for each group, learned from training data only.
    fine_all, coarse_all = Counter(), Counter()
    for counter in ctx["fine"].values():
        fine_all.update(counter)
    for counter in ctx["coarse"].values():
        coarse_all.update(counter)
    by_group, by_mechanism = defaultdict(Counter), defaultdict(Counter)
    for (language, mechanism), counter in ctx["parent"].items():
        for parents, count in counter.items():
            by_group[(language, mechanism)][parent_set(parents)] += count
            by_mechanism[mechanism][parent_set(parents)] += count
    prior = {"fine": [], "coarse": [], "parent": []}
    for index, _, _ in samples["fine"]:
        language = ctx["test"][index]["language"]
        prior["fine"].append(top(ctx["fine"][language]) if language in ctx["fine"] else top(fine_all))
        prior["coarse"].append(top(ctx["coarse"][language]) if language in ctx["coarse"] else top(coarse_all))
    for index, mechanism, _ in samples["parent"]:
        group = (ctx["test"][index]["language"], mechanism)
        prior["parent"].append(top(by_group[group]) if group in by_group else top(by_mechanism[mechanism]))
    ctx["prior"] = prior
    # The trainer's majority baseline: the single most frequent label in the word's language.
    ctx["label_counts"] = {
        "fine": {lang: Counter(l for s, c in sets.items() for l in s for _ in range(c)) for lang, sets in ctx["fine"].items()},
        "coarse": {lang: Counter(l for s, c in sets.items() for l in s for _ in range(c)) for lang, sets in ctx["coarse"].items()},
        "parent": defaultdict(Counter),
    }
    for (language, mechanism), counter in by_group.items():
        for labels, count in counter.items():
            for label in labels:
                ctx["label_counts"]["parent"][language][label] += count


def majority_accuracy(ctx, task, names):
    counts = ctx["label_counts"][task]
    overall = Counter()
    for counter in counts.values():
        overall.update(counter)

    def choice(counter):
        return max(names, key=lambda name: (counter[name], -names.index(name)))

    correct = 0
    for index, _, gold in ctx["samples"][task]:
        language = ctx["test"][index]["language"]
        correct += gold == {choice(counts[language] if language in counts else overall)}
    return correct / len(ctx["samples"][task])


# --------------------------------------------------------------------------- runs


def discover_runs(runs, data, report):
    manifest_hash = sha256_file(data / "preprocess_summary.json")
    found, unfinished = [], []
    for directory in sorted(p for p in runs.iterdir() if (p / "config.json").is_file()):
        config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        if config.get("prepared_manifest_sha256") != manifest_hash:
            continue
        if not (directory / "metrics.json").is_file():
            unfinished.append(directory.name)
            continue
        metrics = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
        # The kind is also the prefix of the run's result keys (`<kind>_test`, `<kind>_validation`).
        model = config.get("model", "")
        kind = "gnn" if model == "RGCN" else "early_fusion" if model.startswith("early fusion") else "lstm"
        found.append({"name": directory.name, "path": directory, "config": config, "metrics": metrics,
                      "kind": kind, "task": config["task"], "seed": config["seed"]})
    # A second run with the same model, task and seed is a design variant: checked, but kept out of averages.
    first = {}
    for run in found:
        run["variant"] = first.setdefault((run["kind"], run["task"], run["seed"]), run["name"]) != run["name"]
    notes = []
    if unfinished:
        notes.append("Unfinished (skipped): " + ", ".join(unfinished))
    if any(run["variant"] for run in found):
        notes.append("Variants (same model, task and seed as another run; excluded from averages): "
                     + ", ".join(run["name"] for run in found if run["variant"]))
    report.add("A0", "Runs found for this prepared dataset", "INFO",
               f"{len(found)} finished, {len(unfinished)} unfinished", ". ".join(notes))
    return found


def score_run(run, ctx, report, problems):
    """Recompute a run's test metrics from its prediction file and collect per-example results."""
    config, task = run["config"], run["task"]
    names = config["target_names"]
    samples = ctx["samples"][task]
    threshold = config["threshold"]
    n = len(samples)
    hit, fallback, empty = np.zeros(n, bool), np.zeros(n, bool), np.zeros(n, bool)
    relatives = np.full(n, -1)
    probabilities = np.zeros((n, len(names)), np.float32)
    tp, fp, fn = Counter(), Counter(), Counter()
    misaligned = wrong_gold = wrong_rule = rows = 0
    for i, record in enumerate(read_jsonl(run["path"] / "test_predictions.jsonl")):
        rows += 1
        if i >= n:
            continue
        index, mechanism, gold = samples[i]
        misaligned += record["id"] != ctx["test"][index]["id"] or record["mechanism"] != mechanism
        wrong_gold += set(record["gold_labels"]) != gold
        predicted = set(record["predicted_labels"])
        probabilities[i] = [record["probabilities"][name] for name in names]
        wrong_rule += predicted != {name for name in names if record["probabilities"][name] >= threshold}
        hit[i], empty[i] = predicted == gold, not predicted
        fallback[i] = (predicted or {max(names, key=lambda name: record["probabilities"][name])}) == gold
        relatives[i] = record.get("relatives", -1)
        for name in predicted & gold:
            tp[name] += 1
        for name in predicted - gold:
            fp[name] += 1
        for name in gold - predicted:
            fn[name] += 1
    f1 = [2 * tp[x] / max(1, 2 * tp[x] + fp[x] + fn[x]) for x in names]
    mine = {
        "exact_match_accuracy": float(hit.mean()), "empty_prediction_rate": float(empty.mean()),
        "micro_f1": 2 * sum(tp.values()) / max(1, 2 * sum(tp.values()) + sum(fp.values()) + sum(fn.values())),
        "macro_f1": sum(f1) / len(f1),
    }
    stored = run["metrics"][f"{run['kind']}_test"]
    worst = max(abs(mine[k] - stored[k]) for k in mine)
    if rows != n or misaligned or wrong_gold:
        problems["A4"].append(f"{run['name']}: {rows} rows for {n} examples, {misaligned} misaligned, {wrong_gold} wrong gold")
    if worst > 1e-9 or wrong_rule:
        problems["A3"].append(f"{run['name']}: metric difference {worst:.2e}, {wrong_rule} predictions not from the threshold")
    if names != (ctx["parent_names"] if task == "parent" else FINE if task == "fine" else COARSE):
        problems["B6"].append(f"{run['name']}: target names differ from the training-set recomputation")
    majority = majority_accuracy(ctx, task, names)
    if abs(majority - run["metrics"]["majority_test"]["exact_match_accuracy"]) > 1e-9:
        problems["A3"].append(f"{run['name']}: majority baseline recomputes to {majority:.4f}")
    # Checkpoint selection, from the epoch history.
    with open(run["path"] / "history.csv", encoding="utf-8", newline="") as stream:
        history = [float(row["validation_bce"]) for row in csv.DictReader(stream)]
    best = int(np.argmin(history)) + 1
    should_run = min(config["max_epochs"], best + config["patience"])
    if best != run["metrics"]["best_epoch"] or len(history) != should_run:
        problems["A5"].append(f"{run['name']}: best epoch {run['metrics']['best_epoch']} vs {best}, ran {len(history)} vs {should_run}")
    run.update(hit=hit, fallback=fallback, empty=empty, relatives=relatives, probabilities=probabilities,
               accuracy=float(hit.mean()), majority=majority)


def audit_runs(every_run, ctx, report, results_dir):
    problems = defaultdict(list)
    for run in every_run:
        score_run(run, ctx, report, problems)
    runs = [run for run in every_run if not run["variant"]]
    names = {"A3": "Stored test metrics equal a recomputation from the prediction files",
             "A4": "Prediction files cover exactly the test set, in order, with the right gold labels",
             "A5": "Saved checkpoint is the lowest-validation-loss epoch and patience was applied",
             "B6": "Parent-language targets are the top five of the training split only"}
    for check, name in names.items():
        bad = len({p.split(":")[0] for p in problems[check]})
        report.expect(check, name, not bad, f"{len(every_run) - bad}/{len(every_run)} runs", "; ".join(problems[check]))
    # Committed copies of results.
    committed = [p for p in results_dir.glob("*/runs/*/metrics.json")] if results_dir.is_dir() else []
    by_name = {run["name"]: run for run in every_run}
    stale, gap, environments = [], 0.0, set()
    compared = [p for p in committed if p.parent.name in by_name]
    for path in compared:
        theirs, ours = json.loads(path.read_text(encoding="utf-8")), by_name[path.parent.name]["metrics"]
        if theirs != ours:
            key = f"{by_name[path.parent.name]['kind']}_test"
            stale.append(path.parent.name)
            gap = max(gap, abs(theirs[key]["exact_match_accuracy"] - ours[key]["exact_match_accuracy"]))
            environments.add(f"Python {theirs['config']['python_version']} vs {ours['config']['python_version']}")
    if compared:
        report.expect("A2", "Committed result files are the local run outputs", not stale,
                      f"{len(compared) - len(stale)}/{len(compared)} identical; test exact match differs by up to {gap:.4f}",
                      f"The committed files come from a different execution of the same runs ({', '.join(sorted(environments))}). "
                      "Same data, seed and code, different numbers: this is the run-to-run noise floor, and tables that mix "
                      "committed and local numbers are not comparing like with like." if stale else "", otherwise="WARN")
    # Vocabulary: only tokens that occur in training inputs.
    foreign = []
    for run in runs:
        path = run["path"] / "vocabulary.json"
        if path.is_file():
            tokens = set(json.loads(path.read_text(encoding="utf-8"))) - {"<PAD>", "<UNK>"}
            allowed = {t for t in ctx["tokens"] if run["config"]["multilingual"] or not t.startswith("lang:")}
            if run["task"] != "parent":
                allowed = {t for t in allowed if not t.startswith("mechanism:")}
            if tokens != allowed:
                foreign.append(f"{run['name']} ({len(tokens ^ allowed)} tokens differ)")
    if any(run["kind"] == "lstm" for run in runs):
        characters = {f"char:{c}" for row in ctx["test"] for c in row["word"]}
        unknown = sum(any(f"char:{c}" not in ctx["tokens"] for c in row["word"]) for row in ctx["test"])
        report.expect("B7", "LSTM vocabulary is exactly the training split's characters and context tokens", not foreign,
                      f"{sum(run['kind'] == 'lstm' for run in runs) - len(foreign)} LSTM runs match",
                      "; ".join(foreign) or f"{len(characters - ctx['tokens'])} test characters are unseen; "
                      f"{pct(unknown / len(ctx['test']))} of test words contain one")

    def table(rows):
        return "; ".join(rows)

    # B5: does a spelling model score higher on test words that resemble training words?
    test = ctx["test"]
    near = np.array([hash((r["language"], fold(r["word"]))) in ctx["train_folded"] for r in test])
    homograph = np.array([hash(r["word"]) in ctx["train_spelling"] for r in test])
    resembles, rows, inflated = near | homograph, [], False
    for run in runs:
        if run["kind"] != "lstm" or run["seed"] != min(r["seed"] for r in runs):
            continue
        mask = resembles[[index for index, _, _ in ctx["samples"][run["task"]]]]
        if mask.any():
            clean = run["hit"][~mask].mean()
            inflated |= run["accuracy"] - clean > 0.005
            rows.append(f"{run['task']}: all {run['accuracy']:.4f}, look-alikes {run['hit'][mask].mean():.4f} "
                        f"(n={int(mask.sum()):,}), others {clean:.4f}")
    if rows:
        report.expect("B5", "LSTM accuracy is not carried by test words that resemble training words", not inflated,
                      table(rows), "Fails if removing look-alikes lowers accuracy by more than 0.5 points.", otherwise="WARN")

    # D1/D2: baselines.
    for task in ["fine", "coarse", "parent"]:
        group = [run for run in runs if run["task"] == task]
        if not group:
            continue
        samples = ctx["samples"][task]
        gold = [g for _, _, g in samples]
        prior_hit = np.array([p == g for p, g in zip(ctx["prior"][task], gold)])
        hard = np.array([m not in COMPOSITIONAL for _, m, _ in samples]) if task == "parent" else np.ones(len(samples), bool)
        label = "(language, mechanism)" if task == "parent" else "language"
        below_majority = [f"{r['name']} {r['accuracy']:.4f}" for r in group if r["accuracy"] <= r["majority"]]
        report.expect(f"D1{task[0]}", f"{task}: every model beats the reported majority baseline ({group[0]['majority']:.4f})",
                      not below_majority, f"{len(group) - len(below_majority)}/{len(group)} runs",
                      "At or below: " + ", ".join(below_majority) if below_majority else "", otherwise="WARN")
        rows, weak = [], []
        for kind in ["lstm", "gnn", "early_fusion"]:
            scores = [r for r in group if r["kind"] == kind]
            if not scores:
                continue
            mean = np.mean([r["accuracy"] for r in scores])
            row = f"{kind.upper()} {mean:.4f}"
            if task == "parent":
                row += f" (borrowed/inherited only: {np.mean([r['hit'][hard].mean() for r in scores]):.4f})"
            rows.append(row)
            margin = np.mean([r["hit"][hard].mean() for r in scores]) - prior_hit[hard].mean()
            if margin < 0.005:
                weak.append(f"{kind.upper()} {margin:+.4f}")
        value = f"prior {prior_hit.mean():.4f}"
        if task == "parent":
            value += f" (borrowed/inherited only: {prior_hit[hard].mean():.4f})"
        report.expect(f"D2{task[0]}", f"{task}: models beat the best constant answer per {label}", not weak,
                      value + " vs " + ", ".join(rows),
                      ("Within 0.5 points of the prior or below it: " + ", ".join(weak) + ". " if weak else "")
                      + "The prior is a lookup table fitted on training data; it uses no spelling and no graph.",
                      otherwise="WARN")
        if task == "parent":
            share = 1 - hard.mean()
            report.expect("D3", "parent: share of test examples decided by the mechanism input alone", share < 0.5,
                          f"{pct(share)} are compositional; the prior alone scores {prior_hit[~hard].mean():.4f} on them",
                          "Headline parent accuracy is mostly this slice. Report borrowed/inherited separately.",
                          otherwise="WARN")
        gnn = [r for r in group if r["kind"] == "gnn"]
        if gnn:
            linked = gnn[0]["relatives"] > 0
            lstm = [r for r in group if r["kind"] == "lstm"]
            rows = []
            for name, mask in [("with relatives", linked & hard), ("without", ~linked & hard)]:
                if mask.any():
                    row = (f"{name} (n={int(mask.sum()):,}): GNN {np.mean([r['hit'][mask].mean() for r in gnn]):.4f}, "
                           f"prior {prior_hit[mask].mean():.4f}")
                    rows.append(row + (f", LSTM {np.mean([r['hit'][mask].mean() for r in lstm]):.4f}" if lstm else ""))
            scope = " (borrowed/inherited only)" if task == "parent" else ""
            report.add(f"D4{task[0]}", f"{task}: what relatives contribute{scope}", "INFO", table(rows),
                       f"{pct(1 - linked.mean())} of test examples have no relatives, so the GNN can only return a prior for them.")
            alone = ~linked & hard
            if alone.any():
                shortfall = prior_hit[alone].mean() - np.mean([r["hit"][alone].mean() for r in gnn])
                report.expect(f"D9{task[0]}", f"{task}: GNN recovers the prior on targets with no relatives{scope}", shortfall < 0.01,
                              f"GNN is {shortfall:+.4f} below the prior on {int(alone.sum()):,} examples",
                              "The model receives the language (and mechanism), so it can represent the prior. A shortfall is "
                              "under-fitting or the 0.5 threshold returning no label, not missing information.", otherwise="WARN")

    # D5: decision rule.
    rows, heavy = [], False
    for run in runs:
        if run["seed"] != min(r["seed"] for r in runs):
            continue
        heavy |= run["empty"].mean() > 0.05
        rows.append(f"{run['name']}: {pct(run['empty'].mean())} empty, exact match {run['accuracy']:.4f} -> "
                    f"{run['fallback'].mean():.4f} if the top label is used instead")
    report.expect("D5", "Exact-match accuracy is not driven by empty predictions", not heavy, f"{len(rows)} runs (lowest seed shown)",
                  table(rows) + ". An empty prediction can never be correct, and the majority baseline never makes one.",
                  otherwise="WARN")

    # D6: validation and test should agree.
    rows = []
    for run in runs:
        metrics = run["metrics"]
        validation = metrics[f"{run['kind']}_validation"]
        a, b, na, nb = validation["exact_match_accuracy"], run["accuracy"], validation["examples"], len(run["hit"])
        pooled = (a * na + b * nb) / (na + nb)
        z = (a - b) / math.sqrt(pooled * (1 - pooled) * (1 / na + 1 / nb))
        if abs(z) > 3:
            rows.append(f"{run['name']} z={z:+.1f}")
    report.expect("D6", "Validation and test accuracy agree within sampling noise (|z| <= 3)", not rows,
                  f"{len(runs) - len(rows)}/{len(runs)} runs", ", ".join(rows), otherwise="WARN")

    # D7: seed spread and paired model comparison on the shared test set.
    rows = []
    for task in ["fine", "coarse", "parent"]:
        for kind in ["lstm", "gnn", "early_fusion"]:
            scores = [r["accuracy"] for r in runs if r["task"] == task and r["kind"] == kind]
            if scores:
                spread = f" +/- {np.std(scores, ddof=1):.4f} over {len(scores)} seeds" if len(scores) > 1 else " (one seed)"
                rows.append(f"{task} {kind.upper()} {np.mean(scores):.4f}{spread}")
    single = any("one seed" in row for row in rows)
    report.expect("D7", "Every result has more than one training seed", not single, table(rows),
                  "The split is the same in every run, so the spread measures training noise only, not sensitivity to the split.",
                  otherwise="WARN")
    rows = []
    for a in runs:
        for b in runs:
            if a["kind"] == "lstm" and b["kind"] == "gnn" and (a["task"], a["seed"]) == (b["task"], b["seed"]):
                difference = a["hit"].astype(int) - b["hit"].astype(int)
                half = 1.96 * difference.std(ddof=1) / math.sqrt(len(difference))
                rows.append(f"{a['task']} seed {a['seed']}: {difference.mean():+.4f} +/- {half:.4f}")
    if rows:
        report.add("D8", "LSTM minus GNN exact match, paired on the same test examples (95% interval)", "INFO", table(rows))

    # C5: a target with no visible edges must get one answer per (language, mechanism).
    varying, above, rows = [], [], []
    for run in runs:
        if run["kind"] != "gnn":
            continue
        samples = ctx["samples"][run["task"]]
        groups, gold = defaultdict(set), defaultdict(Counter)
        isolated = np.flatnonzero(run["relatives"] == 0)
        for i in isolated:
            index, mechanism, labels = samples[i]
            key = (ctx["test"][index]["language"], mechanism)
            groups[key].add(tuple(np.round(run["probabilities"][i], 5)))
            gold[key][labels] += 1
        ceiling = sum(max(c.values()) for c in gold.values()) / max(1, len(isolated))
        accuracy = run["hit"][isolated].mean()
        if any(len(v) > 1 for v in groups.values()):
            varying.append(run["name"])
        if accuracy > ceiling + 1e-12:
            above.append(run["name"])
        rows.append(f"{run['name']}: {accuracy:.4f} <= {ceiling:.4f}")
    if rows:
        report.expect("C5", "GNN gives one answer per (language, mechanism) to targets with no relatives, and "
                      "scores no higher than the best such answer could", not varying and not above,
                      f"{len(rows) - len(set(varying) | set(above))}/{len(rows)} runs",
                      table(rows) + ". Anything above the ceiling would mean information reached the model by another route.")


# --------------------------------------------------------------------------- graph


def load_graph(directory, wanted):
    from gnn.train_gnn import Graph

    arrays = np.load(directory / "graph.npz")
    names = json.loads((directory / "nodes.json").read_text(encoding="utf-8"))
    languages, node_language = names["languages"], arrays["node_language"]
    lookup = {}
    for node, (language, term) in enumerate(zip(node_language.tolist(), names["terms"])):
        key = (languages[language], term)
        if key in wanted:
            lookup[key] = node
    del names["terms"]
    edges = arrays["source"], arrays["relation"], arrays["target"]
    return Graph(*edges, node_language, len(names["relations"])), edges, lookup, names


def reference_neighbourhood(graph, center):
    """What a target may see, computed directly: the graph with every edge owned by `center` deleted."""
    shift = graph.num_relations
    edges, nodes, first_hop = Counter(), {center}, []
    low, high = graph.in_ptr[center], graph.in_ptr[center + 1]
    for citing, relation in zip(graph.in_source[low:high].tolist(), graph.in_relation[low:high].tolist()):
        edges[(citing, center, relation + shift)] += 1
        if citing not in nodes:
            nodes.add(citing)
            first_hop.append(citing)
    for owner in first_hop:
        low, high = graph.out_ptr[owner], graph.out_ptr[owner + 1]
        for cited, relation in zip(graph.out_target[low:high].tolist(), graph.out_relation[low:high].tolist()):
            edges[(cited, owner, relation)] += 1
            nodes.add(cited)
        low, high = graph.in_ptr[owner], graph.in_ptr[owner + 1]
        for citing, relation in zip(graph.in_source[low:high].tolist(), graph.in_relation[low:high].tolist()):
            if citing != center:
                edges[(citing, owner, relation + shift)] += 1
                nodes.add(citing)
    low, high = graph.out_ptr[center], graph.out_ptr[center + 1]
    own = Counter(graph.out_target[low:high].tolist())
    return edges, {node: int(graph.in_degree[node]) - own.get(node, 0) for node in nodes}


def audit_graph(graph_dir, ctx, runs, report, ablate):
    from gnn.train_gnn import ego_subgraph

    wanted = ctx["heldout"] | set(ctx["train_sample"])
    graph, edges, lookup, names = load_graph(graph_dir, wanted)
    shift = graph.num_relations
    languages = names["languages"]
    label_of = {i: LABEL_OF_RELATION[name] for i, name in enumerate(names["relations"]) if name in LABEL_OF_RELATION}
    missing = [key for key in wanted if key not in lookup]
    report.expect("C0", "Every prepared word is a node of the graph", not missing, f"{len(missing)} missing of {len(wanted):,} checked")
    if missing:
        return
    heldout = {lookup[key] for key in ctx["heldout"]}
    test_nodes = [lookup[(row["language"], row["word"])] for row in ctx["test"]]
    gnn_runs = [run for run in runs if run["kind"] == "gnn"]
    settings = sorted({(run["seed"], tuple(run["config"]["fanout"])) for run in gnn_runs}) or [(42, (25, 10))]
    second_fanout = settings[0][1][1]

    stats = Counter()
    read_off = {"fine": 0, "parent": 0, "parent_total": 0}
    parent_visible, uses_heldout, has_edges = {}, np.zeros(len(test_nodes), bool), np.zeros(len(test_nodes), bool)
    for position, (row, center) in enumerate(zip(ctx["test"], test_nodes)):
        low, high = graph.out_ptr[center], graph.out_ptr[center + 1]
        own_targets, own_relations = graph.out_target[low:high].tolist(), graph.out_relation[low:high].tolist()
        # C1: the labels are a function of the target's own edges.
        own_labels = {label_of[r] for r in own_relations if r in label_of}
        stats["labels"] += len(row["fine_labels"])
        stats["labels_in_own_edges"] += len(own_labels & set(row["fine_labels"]))
        read_off["fine"] += own_labels == set(row["fine_labels"])
        for mechanism, parents in row["parent_languages_by_mechanism"].items():
            own_parents = {languages[graph.node_language[t]] for t, r in zip(own_targets, own_relations) if label_of.get(r) == mechanism}
            stats["parents"] += len(parents)
            stats["parents_in_own_edges"] += len(own_parents & set(parents))
            read_off["parent_total"] += 1
            read_off["parent"] += own_parents == set(parents)
        citing = set(graph.in_source[graph.in_ptr[center]:graph.in_ptr[center + 1]].tolist())
        for cited, relation in zip(own_targets, own_relations):
            if relation in label_of:
                stats["label_edges"] += 1
                stats["label_edges_cited_back"] += cited in citing
        if not citing:
            continue
        has_edges[position] = True
        # C4: a first-hop neighbour that the target also cites, with more citations than the sampler keeps.
        mutual = citing.intersection(own_targets)
        stats["mutual"] += bool(mutual)
        stats["mutual_sampled"] += any(graph.in_degree[node] > second_fanout for node in mutual)
        # C3: the trainer's sampler with sampling switched off, against the direct computation.
        size = sum(int(graph.out_ptr[n + 1] - graph.out_ptr[n] + graph.in_degree[n]) for n in citing)
        if size > 2_000_000:
            stats["too_large"] += 1
            continue
        allowed, allowed_degree = reference_neighbourhood(graph, center)
        order, sources, targets, kinds, degrees = ego_subgraph(graph, center, None, (UNLIMITED, UNLIMITED))
        stats["compared"] += 1
        stats["edges_differ"] += Counter((order[s], order[t], k) for s, t, k in zip(sources, targets, kinds)) != allowed
        stats["degrees_differ"] += dict(zip(order, degrees)) != allowed_degree
        visible = set(order)
        uses_heldout[position] = any((order[t] if k < shift else order[s]) in heldout and
                                     (order[t] if k < shift else order[s]) != center
                                     for s, t, k in zip(sources, targets, kinds))
        for cited, relation in zip(own_targets, own_relations):
            if label_of.get(relation) in ("borrowing", "inherited") and cited in visible:
                parent_visible[(position, label_of[relation])] = True
        # C2: the sampled neighbourhoods exactly as evaluation drew them.
        for seed, fanout in settings:
            order, sources, targets, kinds, degrees = ego_subgraph(graph, center, np.random.default_rng([seed, center]), fanout)
            stats["sampled"] += 1
            stats["sampled_own_edge"] += any((order[t] if k < shift else order[s]) == center for s, t, k in zip(sources, targets, kinds))
            stats["sampled_unknown_edge"] += any((order[s], order[t], k) not in allowed for s, t, k in zip(sources, targets, kinds))
            stats["sampled_degree"] += any(d != allowed_degree[n] for n, d in zip(order, degrees))

    report.expect("C1", "Labels are a function of the target's own entry, so hiding that entry hides their source",
                  stats["labels_in_own_edges"] >= 0.999 * stats["labels"] and stats["parents_in_own_edges"] >= 0.999 * stats["parents"],
                  f"{stats['labels_in_own_edges']:,}/{stats['labels']:,} mechanism labels and "
                  f"{stats['parents_in_own_edges']:,}/{stats['parents']:,} parent languages are on the target's own edges",
                  f"Passes at 99.9% (a label whose only row is a self-loop is not in the graph at all). "
                  f"Size of the leak if masking failed: reading the answer off those edges scores "
                  f"{read_off['fine'] / len(test_nodes):.4f} (fine) and {read_off['parent'] / max(1, read_off['parent_total']):.4f} (parent).",
                  otherwise="WARN")
    report.expect("C2", "No sampled evaluation neighbourhood contains an edge owned by its target",
                  stats["sampled_own_edge"] + stats["sampled_unknown_edge"] + stats["sampled_degree"] == 0,
                  f"{stats['sampled_own_edge']} with an own edge, {stats['sampled_unknown_edge']} with an edge outside the allowed set, "
                  f"{stats['sampled_degree']} with a citation count that includes own edges",
                  f"{stats['sampled']:,} neighbourhoods: every test target with relatives, for each evaluation seed {[s for s, _ in settings]}")
    report.expect("C3", "With sampling off, the sampler's output equals the graph with the target's entry deleted",
                  stats["edges_differ"] + stats["degrees_differ"] == 0,
                  f"{stats['edges_differ']} edge sets and {stats['degrees_differ']} citation counts differ, of {stats['compared']:,}",
                  f"{stats['too_large']} targets skipped for size." if stats["too_large"] else
                  "So the model's input cannot depend on the target's own rows, except through C4.")
    linked = int(has_edges.sum())
    report.expect("C4", "Sampling cannot reveal a hidden edge", stats["mutual_sampled"] == 0,
                  f"{stats['mutual_sampled']:,} of {len(test_nodes):,} test targets ({pct(stats['mutual_sampled'] / len(test_nodes))}) are exposed",
                  f"The sampler draws up to {second_fanout} citations of each neighbour and then drops the target's own, so a neighbour "
                  f"can arrive with one edge fewer when the target cites it. {stats['mutual']:,} targets cite a neighbour that cites them back. "
                  "Fix: drop the target's edges before sampling.", otherwise="WARN")
    report.expect("C6", "Label-defining edges are not restated in reverse by the cited entry",
                  stats["label_edges_cited_back"] <= 0.01 * stats["label_edges"],
                  f"{stats['label_edges_cited_back']:,} of {stats['label_edges']:,} ({pct(stats['label_edges_cited_back'] / max(1, stats['label_edges']))})",
                  "The classic knowledge-graph leak (inverse relations) would show up here. Threshold 1%.", otherwise="WARN")

    # C7: the hidden parent can still be present because another entry cites it too.
    parent_runs = [run for run in gnn_runs if run["task"] == "parent"]
    samples = ctx["samples"]["parent"]
    hard = [i for i, (index, mechanism, _) in enumerate(samples) if mechanism not in COMPOSITIONAL and has_edges[index]]
    if hard:
        seen = np.array([parent_visible.get((samples[i][0], samples[i][1]), False) for i in hard])
        prior_hit = np.array([ctx["prior"]["parent"][i] == samples[i][2] for i in hard])
        detail = ""
        if parent_runs and seen.any() and not seen.all():
            hit = np.mean([run["hit"][hard] for run in parent_runs], axis=0)
            detail = (f"GNN exact match where it is visible {hit[seen].mean():.4f} (prior {prior_hit[seen].mean():.4f}); "
                      f"where it is not {hit[~seen].mean():.4f} (prior {prior_hit[~seen].mean():.4f}). ")
        report.add("C7", "Hidden parent word is still in view through another entry (borrowed/inherited targets with relatives)",
                   "INFO", f"{int(seen.sum()):,} of {len(hard):,} ({pct(seen.mean())})",
                   detail + "Allowed by the stated protocol; a large GNN gain confined to this slice would be lookup, not inference.")

    # C8: edges owned by other held-out entries are those entries' labels.
    sampled_train = [lookup[key] for key in ctx["train_sample"]]
    train_linked = train_exposed = 0
    for center in sampled_train:
        if graph.in_degree[center] == 0:
            continue
        train_linked += 1
        order, sources, targets, kinds, _ = ego_subgraph(graph, center, np.random.default_rng([0, center]), settings[0][1])
        train_exposed += any((order[t] if k < shift else order[s]) in heldout for s, t, k in zip(sources, targets, kinds))
    exposed = int(uses_heldout.sum())
    report.expect("C8", "Neighbourhoods do not contain edges owned by held-out entries", exposed == 0 and train_exposed == 0,
                  f"test: {exposed:,} of {linked:,} targets with relatives ({pct(exposed / max(1, linked))}) see another "
                  f"validation/test entry; training: {pct(train_exposed / max(1, train_linked))} of a {len(sampled_train):,}-target sample do",
                  "An entry's edges are its labels, so these runs let the model read other held-out words' labels as input. "
                  "This is the documented default; --hide-heldout-entries is the strict protocol and has not been run. See C9.",
                  otherwise="WARN")
    if ablate and gnn_runs:
        ablation(graph, edges, lookup, heldout, ctx, gnn_runs, names, report)


def ablation(graph, edges, lookup, heldout, ctx, gnn_runs, names, report):
    """Re-score saved GNN checkpoints with held-out entries removed at test time only."""
    import torch
    from gnn.train_gnn import Graph, RelationalGNN, collate

    source, relation, target = edges
    keep = ~np.isin(source, np.fromiter(heldout, dtype=np.int64))
    strict = Graph(source[keep], relation[keep], target[keep], graph.node_language, graph.num_relations)
    rows, unreproduced, other_code, worst_drop = [], [], [], 0.0
    torch.set_num_threads(1)
    for run in gnn_runs:
        if not (run["path"] / "best_model.pt").is_file():
            continue
        config, task = run["config"], run["task"]
        target_names = config["target_names"]
        rows_in = []
        for index, mechanism, gold in ctx["samples"][task]:
            row = ctx["test"][index]
            rows_in.append({"node": lookup[(row["language"], row["word"])],
                            "mechanism_id": FINE.index(mechanism) if mechanism else 0,
                            "target": [int(name in gold) for name in target_names]})
        model = RelationalGNN(len(names["languages"]), graph.num_relations, len(target_names),
                              config["hidden_dim"], config["num_bases"], task == "parent")
        state = torch.load(run["path"] / "best_model.pt", map_location="cpu", weights_only=True)
        try:
            model.load_state_dict(state["model_state"])
        except RuntimeError:
            other_code.append(run["name"])
            continue
        model.eval()
        scores = {}
        for label, which in [("as run", graph), ("strict", strict)]:
            probabilities = []
            with torch.no_grad():
                for start in range(0, len(rows_in), 512):
                    batch = collate(rows_in[start:start + 512], which, tuple(config["fanout"]), config["seed"], None)
                    probabilities.append(model(batch).sigmoid().numpy())
            probabilities = np.concatenate(probabilities)
            truth = np.array([row["target"] for row in rows_in], bool)
            scores[label] = ((probabilities >= config["threshold"]) == truth).all(axis=1)
            if label == "as run":
                gap = float(np.abs(probabilities - run["probabilities"]).max())
                if gap > 1e-4:
                    unreproduced.append(f"{run['name']} (largest probability difference {gap:.1e})")
        linked = run["relatives"] > 0
        drop = scores["as run"][linked].mean() - scores["strict"][linked].mean()
        worst_drop = max(worst_drop, drop)
        rows.append(f"{run['name']}: {scores['as run'][linked].mean():.4f} -> {scores['strict'][linked].mean():.4f} "
                    f"with relatives (all: {scores['as run'].mean():.4f} -> {scores['strict'].mean():.4f})")
    if not rows:
        return
    report.expect("A6", "Saved GNN checkpoints reproduce their stored test predictions", not unreproduced and not other_code,
                  f"{len(rows) - len(unreproduced)}/{len(rows) + len(other_code)} checkpoints",
                  "; ".join(unreproduced + [f"{name} was trained by different model code and does not load" for name in other_code]),
                  otherwise="FAIL" if unreproduced else "WARN")
    report.expect("C9", "GNN accuracy does not depend on edges owned by other held-out entries", worst_drop < 0.01,
                  f"largest drop {worst_drop:+.4f} on targets with relatives when those edges are removed at test time",
                  "; ".join(rows) + ". Models were trained with the edges present, so a drop mixes leakage with a change of input "
                  "distribution; retrain with --hide-heldout-entries to separate them.", otherwise="WARN")


# --------------------------------------------------------------------------- main


def provenance(args, ctx, runs, report):
    manifest = ctx["manifest"]
    facts = []
    if args.csv:
        facts.append(("source CSV", sha256_file(args.csv)))
    if args.graph:
        facts.append(("graph", json.loads((args.graph / "graph_summary.json").read_text(encoding="utf-8"))["source_sha256"]))
    facts += [(run["name"], run["config"]["source_sha256"]) for run in runs]
    wrong = [name for name, value in facts if value != manifest["source_sha256"]]
    report.expect("A1", "CSV, prepared data, graph and every run trace to the same source file", not wrong,
                  f"{len(facts) - len(wrong)}/{len(facts)} hashes equal {manifest['source_sha256'][:12]}", ", ".join(wrong))


def write_outputs(out, report, args):
    out.mkdir(parents=True, exist_ok=True)
    counts = Counter(row["status"] for row in report.rows)
    summary = {"data": str(args.data), "graph": str(args.graph), "runs": str(args.runs),
               "counts": dict(counts), "checks": report.rows}
    (out / "verification.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = [f"# Verification: {args.data}", "",
             ", ".join(f"{counts[s]} {s}" for s in ["FAIL", "WARN", "PASS", "INFO"] if counts[s]), "",
             "| Check | Status | What is checked | Measured |", "| --- | --- | --- | --- |"]
    rows = sorted(report.rows, key=lambda row: row["id"])
    for row in rows:
        name, cell = (str(row[key]).replace("|", "\\|") for key in ["name", "value"])
        lines.append(f"| {row['id']} | {row['status']} | {name} | {cell} |")
    lines += ["", "## Details", ""]
    lines += [f"- **{row['id']}** {row['detail']}" for row in rows if row["detail"]]
    (out / "verification.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True, type=Path, help="Directory written by lstm-prepare.")
    parser.add_argument("--runs", required=True, type=Path, help="Directory holding run output directories.")
    parser.add_argument("--graph", type=Path, help="Directory written by gnn-build; enables the graph checks.")
    parser.add_argument("--csv", type=Path, help="Source CSV; enables the source hash check.")
    parser.add_argument("--results", type=Path, default=Path("results"), help="Committed results to compare with runs.")
    parser.add_argument("--out", type=Path, help="Write verification.json and verification.md here.")
    parser.add_argument("--train-sample", type=int, default=30000, help="Training targets sampled for check C8.")
    parser.add_argument("--no-ablation", action="store_true", help="Skip re-scoring GNN checkpoints (A6, C9).")
    args = parser.parse_args()
    report = Report()
    ctx = scan_data(args.data, report, args.train_sample)
    build_samples(ctx)
    runs = discover_runs(args.runs, args.data, report)
    provenance(args, ctx, runs, report)
    if runs:
        audit_runs(runs, ctx, report, args.results)
    if args.graph:
        audit_graph(args.graph, ctx, runs, report, not args.no_ablation)
    counts = Counter(row["status"] for row in report.rows)
    print("\n" + ", ".join(f"{counts[s]} {s}" for s in ["FAIL", "WARN", "PASS", "INFO"]))
    if args.out:
        write_outputs(args.out, report, args)
        print(f"Report: {args.out.resolve()}")
    sys.exit(1 if counts["FAIL"] else 0)


if __name__ == "__main__":
    main()
