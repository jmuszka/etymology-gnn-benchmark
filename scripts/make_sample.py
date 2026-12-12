"""Draw a small CSV from the full etymology CSV that keeps its make-up.

The unit sampled is a dictionary entry: every CSV row of one (language, term).
Entries are kept or dropped whole, so a kept word has exactly the labels it has
in the full data.

A uniform random sample of entries would not do. A word "has relatives" when
another entry cites it, and at a 5% sample almost every citing entry would be
gone, so almost no word would have relatives. Instead:

1. Every entry is put in a stratum: (language, fine label set, relatives
   bucket). The buckets are 0, 1, 2, 3, 4, 5, 6-10, 11-25 and 26+ relatives. Entries with no
   eligible label form their own label set.
2. Each stratum gets a quota of `fraction` times its size. Rounding is
   cumulative over the sorted strata, so totals stay exact at every level.
3. Words with relatives are taken in a seeded hash order, the largest buckets
   first. A word is taken together with enough of its citing entries to keep it
   in its bucket, and those entries count against their own strata. If the
   quota left cannot supply them, the word is skipped. A second pass fills the
   gaps this leaves under relaxed rules: a word is taken with at least one
   citing entry, and a citing entry may exceed its stratum's quota if the
   stratum is too small for a quota to mean much (under 40 entries at 5%).
4. Each chosen word is then given more of its citing entries, one per round,
   until it has as many relatives as in the full data or the quota of the
   entries that cite it runs out. A word cited more than 25 times aims for its
   proportional share instead.
5. Remaining quota is filled with words that have no relatives, in hash order.

The result is a set of whole word families with the same share of each
language, each label set and each relatives bucket as the full data.

Usage:
    uv run python scripts/make_sample.py --csv Data/etymology.csv \
        --out sample_data --fraction 0.05
"""

import argparse
from array import array
from collections import Counter
import csv
import gzip
import hashlib
from pathlib import Path
import shutil
import sys
import time

from lstm_baseline.prepare_etymology import FINE_LABELS, example_from_rows, file_sha256, write_json

UNKNOWN_LANGUAGE = "<unknown>"  # Same placeholder as gnn.build_graph.
LABEL_FIELDS = ["reltype", "group_tag", "parent_tag", "parent_position", "related_lang"]


def read_entries(csv_path):
    """One pass over the CSV. Returns per-entry rows, labels, citing entries and the row -> entry map."""
    nodes = {}              # (language, term) -> node id, entries and cited-only terms alike
    keys = []               # node id -> (language, term)
    rows_of = {}            # entry node id -> list of label-field tuples
    citers = {}            # node id -> {citing entry: number of distinct relations}
    edges = set()           # (owner, relation, cited), as the graph builder dedupes them
    row_entry = array("i")  # CSV row -> entry node id, or -1 for rows both pipelines skip
    relations = {}

    def node(language, term):
        key = (language, term)
        index = nodes.get(key)
        if index is None:
            index = nodes[key] = len(keys)
            keys.append(key)
        return index

    csv.field_size_limit(sys.maxsize)
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader)
        col = {name: i for i, name in enumerate(header)}
        label_cols = [col[name] for name in LABEL_FIELDS]
        c_lang, c_term, c_rel = col["lang"], col["term"], col["reltype"]
        c_rlang, c_rterm = col["related_lang"], col["related_term"]
        for row in reader:
            if not row[c_lang] or not row[c_term]:
                row_entry.append(-1)
                continue
            owner = node(row[c_lang], row[c_term])
            row_entry.append(owner)
            rows_of.setdefault(owner, []).append(tuple(sys.intern(row[i]) for i in label_cols))
            if row[c_rterm]:
                cited = node(row[c_rlang] or UNKNOWN_LANGUAGE, row[c_rterm])
                if cited != owner:
                    edge = (owner, relations.setdefault(row[c_rel], len(relations)), cited)
                    if edge not in edges:
                        edges.add(edge)
                        counts = citers.setdefault(cited, {})
                        counts[owner] = counts.get(owner, 0) + 1
            if len(row_entry) % 1_000_000 == 0:
                print(f"Read {len(row_entry):,} rows...", flush=True)

    labels = {}
    for entry, rows in rows_of.items():
        language, term = keys[entry]
        dicts = [dict(zip(LABEL_FIELDS, values), term_id="") for values in rows]
        example = example_from_rows(language, term, dicts, Counter())
        labels[entry] = tuple(example["fine_labels"]) if example else None
    return header, keys, labels, citers, edges, row_entry, list(relations)


def quotas(strata_sizes, fraction):
    """Cumulative rounding: the running total of quotas never drifts from fraction * running size."""
    result, running, given = {}, 0, 0
    for stratum in sorted(strata_sizes, key=lambda s: (s[0], s[1] or (), s[2])):
        running += strata_sizes[stratum]
        target = round(running * fraction)
        result[stratum] = target - given
        given = target
    return result


BUCKETS = ["0", "1", "2", "3", "4", "5", "6-10", "11-25", "26+"]   # Relatives: citations from other entries.
REPORT_BINS = [("0", 0, 0), ("1", 1, 1), ("2", 2, 2), ("3", 3, 3), ("4", 4, 4), ("5", 5, 5),
               ("6-10", 6, 10), ("11+", 11, float("inf"))]   # The finer bins of the report's figure.
BUCKET_FLOOR = [0, 1, 2, 3, 4, 5, 6, 11, 26]


def bucket(count):
    return count if count <= 5 else 6 if count <= 10 else 7 if count <= 25 else 8


def select(keys, labels, citers, fraction, seed, max_depth=4):
    """Choose entries to fill every stratum's quota while each chosen word stays in its relatives bucket.

    A chosen word can never gain relatives it does not have in the full data, so it
    stays in its bucket as long as enough of its citing entries are chosen with it.
    """
    full_count = {e: sum(citers[e].values()) if e in citers else 0 for e in labels}
    stratum = {e: (keys[e][0], labels[e], bucket(full_count[e])) for e in labels}
    sizes = Counter(stratum.values())
    left = quotas(sizes, fraction)
    small = 2 / fraction   # A stratum under this size has a quota of 0, 1 or 2.

    def spare(c):
        """An entry with no relatives of its own, from a stratum too small for its quota to mean much."""
        return stratum[c][2] == 0 and sizes[stratum[c]] < small
    rank = {e: hashlib.sha256(f"{seed}:{keys[e][0]}\x1f{keys[e][1]}".encode()).digest() for e in labels}
    chosen, journal, notes = set(), [], Counter()

    def take(entry):
        chosen.add(entry)
        left[stratum[entry]] -= 1
        journal.append(entry)

    def roll_back(mark):
        while len(journal) > mark:
            entry = journal.pop()
            chosen.discard(entry)
            left[stratum[entry]] += 1

    def give_relatives(word, depth, relaxed=False):
        """Choose citing entries until `word` reaches its bucket's floor. False if it cannot.

        When relaxed, one citing entry is enough, and a citing entry from a small stratum may be
        taken even if that stratum is full.
        """
        beyond_quota = relaxed
        need = 1 if relaxed else BUCKET_FLOOR[stratum[word][2]]
        have = sum(n for c, n in citers[word].items() if c in chosen)
        if have >= need:
            return True
        # Entries with quota left first; then those with no relatives of their own, which need nothing further.
        options = sorted((c for c in citers[word] if c not in chosen and (left[stratum[c]] > 0 or beyond_quota and spare(c))),
                         key=lambda c: (left[stratum[c]] <= 0, stratum[c][2] > 0, rank[c]))
        for c in options:
            if c in chosen or not (left[stratum[c]] > 0 or beyond_quota and spare(c)):
                continue
            mark = len(journal)
            take(c)
            if stratum[c][2] and (depth >= max_depth or not give_relatives(c, depth + 1, relaxed)):
                roll_back(mark)
                continue
            have = sum(n for c2, n in citers[word].items() if c2 in chosen)
            if have >= need:
                return True
        return False

    # Words that need the most citing entries go first, while quota is plentiful. The second pass
    # fills what is left under relaxed rules: a word is taken with at least one citing entry, so it
    # keeps having relatives but may drop to a lower bucket until the top-up below.
    by_level = {level: sorted((e for e in labels if stratum[e][2] == level), key=rank.__getitem__)
                for level in range(1, len(BUCKETS))}
    for relaxed in (False, True):
        for level in range(len(BUCKETS) - 1, 0, -1):
            for word in by_level[level]:
                if word in chosen or left[stratum[word]] <= 0:
                    continue
                mark = len(journal)
                take(word)
                if not give_relatives(word, 0, relaxed):
                    roll_back(mark)
    notes["entries_taken_beyond_quota"] = -sum(n for n in left.values() if n < 0)
    # Top up: give each chosen word more of its citing entries, one per round, until it has as many
    # relatives as in the full data (or its proportional share, for words cited more than 25 times).
    want = {e: full_count[e] if full_count[e] <= 25 else max(26, round(full_count[e] * fraction))
            for e in chosen if stratum[e][2]}
    queue = {e: iter(sorted((c for c in citers[e] if stratum[c][2] == 0), key=rank.__getitem__)) for e in want}
    active = sorted(want, key=rank.__getitem__)
    while active:
        still_short = []
        for word in active:
            if sum(n for c, n in citers[word].items() if c in chosen) >= want[word]:
                continue
            for c in queue[word]:
                if c not in chosen and left[stratum[c]] > 0:
                    take(c)
                    still_short.append(word)
                    break
        active = still_short
    for word in sorted((e for e in labels if stratum[e][2] == 0), key=rank.__getitem__):
        if word not in chosen and left[stratum[word]] > 0:
            take(word)
    for s, n in left.items():
        if n > 0:
            notes[f"quota_unfilled_bucket_{BUCKETS[s[2]]}"] += n
    return chosen, dict(notes)


def describe(entries, keys, labels, edges, relation_names):
    """Statistics of a set of entries, computed the same way for the full data and the sample."""
    entries = set(entries)
    kept_edges = [(o, r, c) for o, r, c in edges if o in entries]
    cited = Counter(c for _, _, c in kept_edges)
    eligible = [e for e in entries if labels[e] is not None]
    languages = Counter(keys[e][0] for e in eligible)
    fine = Counter(label for e in eligible for label in labels[e])
    relations = Counter(relation_names[r] for _, r, _ in kept_edges)
    english = [e for e in eligible if keys[e][0] == "English"]

    def share_with_relatives(words):
        return sum(1 for e in words if cited[e]) / len(words) if words else None

    def relatives_histogram(words):
        return {name: sum(1 for e in words if low <= cited[e] <= high) / len(words) for name, low, high in REPORT_BINS}

    def label_shares(words):
        counts = Counter(label for e in words for label in labels[e])
        return {name: counts[name] / len(words) for name in FINE_LABELS}

    return {
        "entries": len(entries),
        "eligible_words": len(eligible),
        "share_of_entries_eligible": len(eligible) / len(entries),
        "languages_with_eligible_words": len(languages),
        "eligible_words_by_language": dict(languages.most_common()),
        "fine_label_counts": {name: fine[name] for name in FINE_LABELS},
        "fine_label_share_of_words": {"multilingual": label_shares(eligible), "english": label_shares(english)},
        "mean_fine_labels_per_word": sum(fine.values()) / len(eligible),
        "share_with_relatives": {"multilingual": share_with_relatives(eligible),
                                 "english": share_with_relatives(english)},
        "relatives_per_word": {"multilingual": relatives_histogram(eligible),
                               "english": relatives_histogram(english)},
        "graph": {
            "nodes": len(entries | set(cited)),
            "edges": len(kept_edges),
            "edges_per_entry": len(kept_edges) / len(entries),
            "share_of_edges_citing_an_entry_in_the_data": sum(1 for _, _, c in kept_edges if c in entries) / len(kept_edges),
            "relation_share_of_edges": {name: n / len(kept_edges) for name, n in relations.most_common()},
        },
    }


def write_sample(csv_path, out_path, row_entry, chosen):
    csv.field_size_limit(sys.maxsize)
    rows = 0
    with csv_path.open(encoding="utf-8-sig", newline="") as source, \
            out_path.open("w", encoding="utf-8", newline="") as target:
        reader, writer = csv.reader(source), csv.writer(target)  # csv.writer ends lines with \r\n, as the source does.
        writer.writerow(next(reader))
        for entry, row in zip(row_entry, reader):
            if entry in chosen:
                writer.writerow(row)
                rows += 1
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", required=True, type=Path, help="The full etymology CSV.")
    parser.add_argument("--out", required=True, type=Path, help="Directory for the sample and its summary.")
    parser.add_argument("--fraction", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    started = time.perf_counter()
    args.out.mkdir(parents=True, exist_ok=True)

    header, keys, labels, citers, edges, row_entry, relation_names = read_entries(args.csv)
    print(f"Entries: {len(labels):,}; distinct edges: {len(edges):,}", flush=True)
    chosen, notes = select(keys, labels, citers, args.fraction, args.seed)
    print(f"Chosen entries: {len(chosen):,}; {notes}", flush=True)

    sample_csv = args.out / "etymology_sample.csv"
    rows = write_sample(args.csv, sample_csv, row_entry, chosen)
    with sample_csv.open("rb") as raw, gzip.GzipFile(args.out / "etymology_sample.csv.gz", "wb", mtime=0) as packed:
        shutil.copyfileobj(raw, packed)

    summary = {
        "source_file": args.csv.name, "source_sha256": file_sha256(args.csv),
        "source_size_bytes": args.csv.stat().st_size, "source_rows": len(row_entry),
        "fraction": args.fraction, "seed": args.seed,
        "sample_file": sample_csv.name, "sample_sha256": file_sha256(sample_csv),
        "sample_size_bytes": sample_csv.stat().st_size, "sample_rows": rows,
        "method": "Whole entries, stratified by (language, fine label set, relatives bucket); "
                  "every sampled word keeps enough citing entries to stay in its bucket.",
        "selection_notes": notes,
        "full": describe(labels, keys, labels, edges, relation_names),
        "sample": describe(chosen, keys, labels, edges, relation_names),
        "elapsed_seconds": round(time.perf_counter() - started, 1),
    }
    write_json(args.out / "sample_summary.json", summary)
    sample_csv.unlink()  # Only the .gz is kept; the notebook unpacks it.
    for name in ["entries", "eligible_words", "share_with_relatives", "relatives_per_word"]:
        print(name, "| full:", summary["full"][name], "| sample:", summary["sample"][name])
    print(f"Sample: {rows:,} rows, {summary['sample_size_bytes'] / 1e6:.1f} MB unpacked -> {args.out.resolve()}")


if __name__ == "__main__":
    main()
