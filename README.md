# etymology-gnn-benchmark

Benchmarking models for computational etymology (Wu and Yarowsky 2020):
a character-level LSTM baseline, a relational GNN, and late and early fusion of the two.

## For the TA: run the project demo

Everything runs from one notebook, `notebooks/project_demo.ipynb`, on a 5% sample
of the data that ships in this repository. No GPU, no data download and no
submodule are needed. It takes about 30 minutes on a laptop.

1. **Install** [uv](https://docs.astral.sh/uv/getting-started/installation/), then, from the repository root:
   ```bash
   uv sync
   ```
   This needs Python 3.13 or newer (uv downloads it if missing) and about 1 GB of
   disk. Without uv, use pip instead: see [Setup](#setup).
2. **Run the notebook**, in either of two ways:
   - interactively: `uv run jupyter lab`, open `notebooks/project_demo.ipynb`, then Run > Run All Cells; or
   - without a browser:
     ```bash
     uv run jupyter nbconvert --to notebook --execute --inplace notebooks/project_demo.ipynb --ExecutePreprocessor.timeout=-1
     ```
3. **Read the results** in the notebook. It prepares the data, builds the graph,
   trains the LSTM, GNN, late-fusion and early-fusion models, and compares their
   scores with the project's full-data results (`results/full_data/`), the same
   results the report presents.

Notes:

- **Short on time?** The notebook already contains its outputs, so you can read the
  expected results without running anything. To run faster (about 10 minutes), set
  `RUN_EARLY_FUSION = False` in the notebook's first code cell.
- **Scores will not match the full-data results exactly.** The notebook trains on 5% of the
  data with one seed (the full-data results average three seeds), so
  compare the pattern between models, not the exact numbers.
- Everything the notebook writes goes to `sample_work/`, which is git-ignored.
  Delete that folder to start over.
- The sample is `sample_data/etymology_sample.csv.gz` (14 MB; the full CSV is
  811 MB). It keeps the full data's share of each language, label and number of
  relatives; `sample_data/README.md` says how it was drawn.

## The full dataset (optional)

The demo above does not need it. The full dataset (`etymology.csv`, 811 MB,
7.15 million rows) is only needed to run the methods on all of the data, to run
`scripts/verify_results.py`, or to regenerate the sample. It is too large for git, and
is shared as a public Google Drive folder:

<https://drive.google.com/drive/folders/1auh5TYRfAdAS7lmm80fYJcId-DUL94Iw?usp=sharing>

To add it to the repository:

1. Download `etymology.csv` (the only file in the folder; Drive lists it as 773.5 MB,
   which is the same 811 MB in different units).
2. Put it at **`Data/etymology.csv`** in the repository root (create the `Data/` folder).
   Use this exact capitalisation: the method READMEs and commands use it, and on Linux
   `Data/` and `data/` are different folders. The folder is git-ignored, so the file
   will not be committed.
3. Check the download is intact. It should be 811,099,731 bytes with this SHA-256:
   ```
   42102aba2c83158ebd1243a9b1bf734d85378eadd47fd8239c3d229c95007b6a
   ```
   ```bash
   shasum -a 256 Data/etymology.csv      # Linux: sha256sum Data/etymology.csv
   ```
4. Run a method on it. For example, to build the graph (about 20 seconds):
   ```bash
   uv run gnn-build --csv Data/etymology.csv --out prepared/graph
   ```
   The full commands for each method are in its README under `src/`.

## Layout

```
src/                  one package per method
  lstm_baseline/      character LSTM baseline (see its README.md)
  gnn/                relational GNN on the word-relation graph (see its README.md)
  fusion/             LSTM + GNN fusion: late (README.md) and early (EARLY_FUSION.md)
notebooks/            project_demo.ipynb (end-to-end run on the sample) and analysis notebooks
sample_data/          5% sample of the dataset and its statistics
scripts/              make_sample.py, export_full_results.py, verify_results.py
external/             etymology-db-augmented: the Wiktionary parser that produced the dataset (git submodule)
results/<method>/     small committed result files (metrics, histories)
results/full_data/    full-data scores the demo notebook compares against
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

The demo notebook does not need the submodule: it starts from the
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

Optional, and not needed for the demo above: this check works on the full
dataset and full-data runs, which are not included in the repository (the dataset is on the [Drive share](#the-full-dataset-optional)).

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
