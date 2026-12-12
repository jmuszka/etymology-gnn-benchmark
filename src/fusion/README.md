# Late fusion: run guide

Combines one trained LSTM run (spelling only) with one trained GNN run
(relations only) by learning a small combiner over their two output vectors.
Neither base model is retrained.

Labels, split, threshold and metrics are the LSTM baseline's. Train both base
models first (see `src/lstm_baseline/README.md` and `src/gnn/README.md`); the
two runs must share the task and the prepared data.

## 1. Code layout

- `src/fusion/train_fusion.py` (CLI: `uv run fusion-train`)
- Committed results: `results/fusion/runs/*/metrics.json`

## 2. Fuse one pair of runs (under a minute for English)

```bash
uv run fusion-train --lstm runs/english_fine_seed42 --gnn runs/gnn_english_fine_seed42 --data prepared/english --graph prepared/graph --out runs/fusion_english_fine_seed42
```

The task and label names are read from the two runs' `config.json`. The output
directory must not already exist. Pair runs with the same seed, and repeat for
each task and seed.

The script:

1. Regenerates both models' outputs for validation and test from their
   `best_model.pt` checkpoints. The runs only saved test predictions, and the
   combiner needs validation outputs to fit on.
2. Checks that the regenerated test probabilities equal the ones each run
   saved (difference below 0.0001), and stops if they do not. The fusion is
   therefore built on exactly the models already reported.
3. Fits the combiner on validation.
4. Scores every combiner once on test.

Outputs under the `--out` directory:

| File | Contents |
| --- | --- |
| `metrics.json` | `fusion_test` and `fusion_validation` for the fitted combiner; `comparison_test` for every row below, each with slices |
| `config.json` | The two base runs, checkpoint hashes, combiner settings, data signatures |
| `combiner.json` | The fitted weights, with row and column names |
| `test_predictions.jsonl` | The fitted combiner's test predictions, in the GNN's format |
| `base_logits.npz` | Every row's validation and test logits, with ids, targets and relative counts |

## What is compared

| Row | What it is | Fitted on |
| --- | --- | --- |
| `lstm`, `gnn` | Each base model alone | nothing |
| `lstm_calibrated` | Control: the linear map below on the LSTM outputs alone, without the gate | validation |
| `mean` | Average of the two logit vectors | nothing |
| `stack` | The fusion model | validation |
| `oracle` | Counted right when either base model is right | nothing |

`stack` is a linear map from the two logit vectors (LSTM then GNN) to the
label logits. Weights between different labels are allowed, because exact
match depends on label combinations. There are two sets of weights: one for
words with relatives (citations from other entries) and one for words without.
A word with no relatives gets only a prior from the GNN, so the combiner needs
to treat the two cases differently.

How to read the rows:

- `stack` minus `lstm_calibrated` is what the graph adds. `lstm_calibrated`
  uses no graph information, so any gain it shows over `lstm` comes from
  refitting on validation.
- `oracle` is a ceiling for a combiner that picks between the two models. It
  is not a model.
- Read `with_relatives` and `without_relatives` separately, as for the GNN.

## Combiner configuration

Binary cross-entropy on the validation split, full-batch L-BFGS, started from
plain averaging, with a small penalty (`--l2`, default 0.0001) on the distance
from plain averaging. The problem is convex and the fit is deterministic. For
six labels the combiner has 156 parameters.

Unchanged from the base models: threshold 0.5 with no fallback, exact-match
accuracy, and no tuning of any kind on test.

## Limitations

- The base checkpoints were chosen by validation loss, so their validation
  outputs are slightly better than their test outputs. The combiner is fitted
  on those validation outputs. `metrics.json` reports the combiner on both
  splits so the gap can be checked.
- The gate uses whether a word has relatives. That is graph information, so
  `stack` can differ from the LSTM even on words without relatives.
- Late fusion cannot use the spelling of a word's relatives; only a model
  that puts spelling inside the graph can.
