# Sample data

`etymology_sample.csv.gz` is a 5% sample of the project's dataset, small enough
to ship and to train on in minutes. `notebooks/project_demo.ipynb` unpacks it and
runs the whole pipeline on it.

| | Full data | Sample |
| --- | ---: | ---: |
| CSV size | 811 MB | 47 MB (14 MB gzipped) |
| Rows | 7,154,812 | 411,841 |
| Dictionary entries | 2,568,867 | 128,480 |
| Words that get a label | 1,977,464 | 98,945 |
| English share of those words | 18.4% | 18.4% |
| Words with relatives, all languages | 27.5% | 27.2% |
| Words with relatives, English | 17.9% | 18.0% |

The full dataset was produced from a Wiktionary dump by
[`jmuszka/etymology-db-augmented`](https://github.com/jmuszka/etymology-db-augmented),
a fork of [`droher/etymology-db`](https://github.com/droher/etymology-db). The
sample has the same columns.

## How it was drawn

`scripts/make_sample.py` keeps or drops whole dictionary entries, so a sampled
word has exactly the labels it has in the full data.

A word's *relatives* are the other entries that cite it, and they are what the
graph models read. A plain random 5% of entries would drop almost every citing
entry and leave almost no word with relatives. The sampler instead:

1. groups entries by language, fine label set and number of relatives
   (0, 1, 2, 3, 4, 5, 6 to 10, 11 to 25, 26 or more);
2. takes 5% of every group;
3. takes each word that has relatives together with enough of its citing
   entries to keep it in its group, then adds more of them, up to the number
   it has in the full data, while the citing entries' own groups have room.

The choice within a group follows a seeded hash, so the same CSV always gives a
byte-identical sample.

## What matches and what does not

`sample_summary.json` holds the same statistics for the full data and the
sample. The shares of each language and each label match to within a fraction
of a point. So does the number of relatives per word:

| Relatives | 0 | 1 | 2 | 3 | 4 | 5 | 6 to 10 | 11 or more |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All languages, full data | 72.5% | 12.4% | 5.3% | 2.7% | 1.6% | 1.1% | 2.4% | 2.1% |
| All languages, sample | 72.8% | 13.5% | 5.1% | 2.3% | 1.3% | 0.8% | 2.1% | 2.1% |
| English, full data | 82.1% | 8.3% | 3.1% | 1.5% | 0.9% | 0.6% | 1.5% | 2.0% |
| English, sample | 82.0% | 8.3% | 3.1% | 1.5% | 0.9% | 0.6% | 1.5% | 2.0% |

Three things differ:

- **Languages.** 1,395 of the 2,597 languages appear. Half of the languages have
  under 10 labelled words, so most get none at 5%; their combined share is kept.
- **Relatives of the most-cited words.** A word cited by 1,000 entries keeps at
  least 26 of them, not all 1,000.
- **Edges.** Entries chosen because they cite a sampled word are a little larger
  than average: 2.73 edges per entry against 2.39.

Some words outside English could not be given all their citing entries, because
those entries' groups were already full. They were kept with fewer relatives,
which is why the sample has slightly more words with one relative and slightly
fewer with three to five. 449 of the 128,443 quota places stayed empty, and 486
entries from very small groups were taken beyond their quota.

## Rebuilding it

With the full CSV at `Data/etymology.csv`:

```bash
uv run python scripts/make_sample.py --csv Data/etymology.csv --out sample_data --fraction 0.05
```
