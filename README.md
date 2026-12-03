# etymology-gnn-benchmark

Benchmarking models for computational etymology (Wu and Yarowsky 2020):
a character-level LSTM baseline, a relational GNN, and late and early fusion of the two.

## Reproduce the results (start here)

`notebooks/reproduce.ipynb` runs the whole project on a 5% sample of the data
that ships with the repository: it prepares the data, builds the graph, trains
all four models and compares the scores with the full-data results. It needs no
GPU and takes about 30 minutes on a laptop (about 10 with early fusion switched
off in its first code cell).

Set up the environment with uv or pip (see [Setup](#setup)), start
`jupyter lab`, open `notebooks/reproduce.ipynb` and choose Run > Run All Cells.

To run it without opening Jupyter:

```bash
# with pip, drop "uv run"
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/reproduce.ipynb --ExecutePreprocessor.timeout=-1
```

The notebook ships with its outputs, so the expected results can be read
without running it. Everything it writes goes to `sample_work/` (git-ignored).

The sample is `sample_data/etymology_sample.csv.gz` (14 MB; the full CSV is
811 MB). It keeps the full data's share of each language, each label and each
number of relatives; `sample_data/README.md` says how it was drawn.

## Layout

```
src/                  one package per method
  lstm_baseline/      character LSTM baseline (see its README.md)
  gnn/                relational GNN on the word-relation graph (see its README.md)
  fusion/             LSTM + GNN fusion: late (README.md) and early (EARLY_FUSION.md)
notebooks/            reproduce.ipynb (end-to-end run on the sample) and analysis notebooks
sample_data/          5% sample of the dataset and its statistics
scripts/              make_sample.py, export_full_results.py, verify_results.py
external/             etymology-db-augmented: the Wiktionary parser that produced the dataset (git submodule)
results/<method>/     small committed result files (metrics, histories)
results/full_data/    full-data scores the reproduction notebook compares against
pyproject.toml        dependencies (managed by uv); uv.lock pins versions
requirements.txt      exported from uv.lock; covers ALL methods + notebooks
```

Local data (`Data/`), prepared datasets (`prepared/`), and run outputs
(`runs/`, `*.pt`) are git-ignored.

## The Wiktionary parser (submodule)

The dataset was produced by
[`jmuszka/etymology-db-augmented`](https://github.com/jmuszka/etymology-db-augmented),
our fork of [`droher/etymology-db`](https://github.com/droher/etymology-db). It is
included as a git submodule at `external/etymology-db-augmented`, pinned to
commit `dc41972`, so the exact parser code travels with this repository.

```bash
git clone --recurse-submodules https://github.com/jmuszka/etymology-gnn-benchmark.git
# or, in an existing clone:
git submodule update --init
```

The reproduction notebook does not need the submodule: it starts from the
sample CSV in `sample_data/`. The parser is only needed to rebuild the full
811 MB CSV from a Wiktionary dump; its own README says how.

## Setup

The project needs Python 3.13 or newer. Every dependency is pinned, and the two
options below install the same versions (`requirements.txt` is exported from
`uv.lock`). Both were tested from a clean copy of the repository. Run them from
the repository root.

**Option A: uv (recommended).** Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then:

```bash
uv sync                 # creates .venv from uv.lock; downloads Python 3.13 if it is missing
uv run jupyter lab
```

**Option B: pip.**

```bash
python3.13 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt -e .
jupyter lab
```

`-e .` installs the code under `src/` so the notebook and the command-line tools
can import it. The install is about 1 GB on macOS and Windows and larger on
Linux, where PyTorch brings its CUDA libraries; no GPU is used.

To check the environment:

```bash
python -c "import torch, torch_geometric, lstm_baseline, gnn, fusion; print(torch.__version__, torch_geometric.__version__)"
# expected: 2.15.0 2.8.1     (with uv, prefix the command with: uv run)
```

## Notebooks

```bash
uv run jupyter lab
```

In VS Code, select the `.venv` interpreter as the notebook kernel.
Notebooks import methods directly, e.g. `from lstm_baseline.train_lstm import CharacterLSTM`.

## Verifying results

`scripts/verify_results.py` audits a prepared dataset, the graph and every
finished run made from them. It is read-only and checks split hygiene, target
masking in the GNN, metric and provenance integrity, and whether each result
beats the baselines it should.

```bash
uv run python scripts/verify_results.py --data prepared/english --graph prepared/graph \
    --runs runs --csv Data/etymology.csv --out results/verification/english
```

Each check prints PASS, WARN, FAIL or INFO with the measured value. The exit
code is 1 if any check fails. Re-run it after adding runs or changing a
trainer.

## Managing dependencies

```bash
uv add <package>           # runtime dependency for any method
uv add --dev <package>     # notebook/dev-only tooling
uv export --format requirements-txt --no-hashes --no-emit-project -o requirements.txt
```

Re-run the export after any dependency change so `requirements.txt` stays in sync.

## Adding a new method

1. Create `src/<method>/__init__.py` and its modules.
2. Add `"<method>"` to `module-name` under `[tool.uv.build-backend]` in `pyproject.toml`.
3. Run `uv sync`.
