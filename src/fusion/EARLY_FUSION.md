# Early fusion: run guide

One jointly trained model that reads spelling and relations together. The LSTM
baseline's character encoder reads the spelling of every word in the target's
neighbourhood, and that reading becomes part of each node's features before
the GNN's message passing. Late fusion (`README.md` in this directory)
combines the two finished models' outputs instead.

Labels, split, parent-language targets, threshold and metrics are the LSTM
baseline's. The graph, the neighbourhood sampler and the target masking are
the GNN's. Prepare the data and build the graph first (see
`src/lstm_baseline/README.md` and `src/gnn/README.md`); no trained baseline
run is needed.

## 1. Code layout

- `src/fusion/train_early_fusion.py` (CLI: `uv run early-fusion-train`)
- Committed results: `results/early_fusion/runs/*/{metrics.json,history.csv}`

## 2. Train

```bash
uv run early-fusion-train --graph prepared/graph --data prepared/english --task fine --out runs/early_fusion_english_fine_seed42 --seed 42
```

Use `--task coarse` or `--task parent` for the other targets. An English epoch
takes about four minutes on a laptop CPU. The output directory must not
already exist.

Outputs match the GNN's (`metrics.json`, `history.csv`, `config.json`,
`best_model.pt`, `test_predictions.jsonl`) plus the LSTM's `vocabulary.json`,
with these differences:

- The model's results are under `early_fusion_validation` and
  `early_fusion_test`.
- `early_fusion_test_without_messages` scores the same model on the same test
  examples with every edge removed.
- `history.csv` also records validation exact match for words with and
  without relatives.

## The model

```
every word v in the batch's neighbourhoods
  tokens(v) -> character embedding -> LSTM -> reading(v)
  node(v) = language + is_target + citation count + Linear(reading(v))

  two R-GCN layers over the neighbourhood -> graph(target)

  logits = Linear(concat[graph(target), reading(target)])
```

- **Spelling encoder.** The LSTM baseline without its output layer: embedding
  128, one unidirectional LSTM layer of 128, final hidden state. The target
  word gets exactly the baseline's input sequence, including the mechanism
  token on the parent task. A neighbour gets its characters, preceded by its
  language token in multilingual runs.
- **Vocabulary.** Built from training examples only, by the baseline's rule.
  Neighbours are read with the same vocabulary, so a character that occurs
  only in neighbours is unknown. In English runs about 5% of neighbour
  characters are.
- **Graph layers.** The GNN's, unchanged: two R-GCN layers, 54 message types,
  8 bases. The GNN's separate mechanism embedding is dropped, because the
  mechanism already arrives in the target's reading.
- **Output layer.** The target's reading is joined to its graph
  representation. Most words have no relatives, and this gives them a direct
  path from spelling to prediction. With the graph half of this layer set to
  zero the model is exactly the LSTM baseline.

Training follows both baselines: Adam at 0.001, binary cross-entropy, batch 64
(the LSTM's), early stopping on validation loss with patience 5, no dropout or
normalisation.

## What the model may see

Target masking is the GNN's and is unchanged: every edge from the target's own
entry is hidden in training and evaluation, and citation counts exclude it.
Giving nodes a spelling adds no node or edge to what the model sees.

It does make one existing effect stronger. A target's hidden parent word is
sometimes still in view because another entry cites it too. The GNN sees that
word as a language and a set of relations; this model can also read it. That
is within the masking rule, but it is closer to looking the answer up than to
inferring it. `--hide-heldout-entries` (the GNN's flag, same meaning) gives
the strict comparison.

## Reading the results

- Compare against the `--no-graph` control, not only against the LSTM. This
  network has two more nonlinear layers between the spelling encoder and the
  output than the LSTM baseline, and that alone changes its score. The control
  trains and evaluates the same network with every edge and citation count
  removed, so spelling is its only input:

  ```bash
  uv run early-fusion-train --graph prepared/graph --data prepared/english --task fine --out runs/early_fusion_english_fine_seed42_nograph --seed 42 --no-graph --spelling center
  ```

  Control minus LSTM is what the network adds. Default run minus control is
  what the graph adds.
- Read `with_relatives` and `without_relatives` separately. A word without
  relatives has no edges, so the model sees only its spelling there and the
  default run should match the control on that slice.
- `early_fusion_test` minus `early_fusion_test_without_messages` on the
  `with_relatives` slice shows how much the trained model relies on its edges.
  It is not the graph's contribution: the model was trained to expect them.
- `--spelling center` spells out only the target word. Comparing it with the
  default (`all`) shows whether the relatives' spellings matter, or only their
  languages and relation types.

## Limitations

- Sampled neighbourhoods are joined as separate graphs, so a word shared by
  two targets in a batch is read once but passes messages separately.
- Words without relatives are most of the data, so the graph layers train on a
  minority of each batch.
- The whole model is trained from scratch. Starting the encoder from a trained
  LSTM run is not implemented.
