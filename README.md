# LLPS peptide classification

Classifiers that separate peptides that undergo liquid-liquid phase separation (LLPS) from peptides that do not, and the code that evaluates them. Conventional ML models read features computed from the sequence. Graph models read one graph per peptide, with one node per residue. Every model is scored on the same folds by the same code, and every run is saved with its predictions.

## Installation

```bash
conda env create -f env/environment.yml
conda activate llps-graph
python env/verify_env.py      # --esm also checks ESM-2 (downloads the model)
```

`env/README.md` covers GPU builds and known installation issues.

## Quick start

```bash
python scripts/audit_data.py        # check the dataset
python scripts/make_holdout.py      # regenerate the held-out split from its manifest
python -m pytest tests              # methodology tests
python scripts/run_experiment.py --models rf rgcn --features dpc
```

## Data

`data/LLPS_peptides (positive, negative).xlsx` holds 259 peptides of 5-100 residues: 59 positives and 200 negatives. Of the negatives, 75 are scrambles of positives, with the same residues in a different order. The other 125 were generated independently.

The peptides come from 13 source studies. The peptides of one study form a cluster, called a family in the code and its output. A scramble belongs to the cluster of its positive. No cluster is ever in both the training and the test part of a fold.

`scripts/audit_data.py` checks the counts above and the grouping. With `--check-dois` it also looks the DOIs up at Crossref, which needs network access.

Every result is reported on three subsets:

| subset | positives scored against |
|---|---|
| `full` | all negatives |
| `scramble` | the scrambles |
| `independent` | the independent negatives |

## Held-out split

The peptides are split once, by cluster, into a development split and a held-out test split:

| split | peptides | positives | scrambles | independent | clusters |
|---|---|---|---|---|---|
| development | 196 | 46 | 53 | 97 | 10 |
| test | 63 | 13 | 22 | 28 | 3 |

The list of held-out peptides, `data/holdout_split.json`, is not part of the repository. `scripts/make_holdout.py` regenerates it from the seed and rule in `data/holdout_manifest.json` and checks it against the manifest's checksum. `--show` prints the existing split and checks it again. `load_dataset()` returns the development split unless `split='test'` or `split='all'` is given.

```bash
python scripts/evaluate_holdout.py --model rf --features dpc             # says what it would do
python scripts/evaluate_holdout.py --model rf --features dpc --confirm   # fits and scores
python scripts/evaluate_holdout.py --log                                 # earlier evaluations
```

`evaluate_holdout.py` fits a model on the whole development split and scores it on the test split. Each evaluation is added to `results/holdout_log.jsonl`. That log holds the test labels, so it is kept out of the repository too.

## Running experiments

```bash
# several models and inputs on the development split
python scripts/run_experiment.py --models rf extratrees cnn rgcn \
    --features aac dpc patterning all --node-features expasy7 onehot esm2

# per-fold scores, and a paired bootstrap of every run against rf/dpc
python scripts/run_experiment.py --models rf rgcn --features dpc \
    --per-fold --compare-to rf/dpc

# label-permutation control: the whole pipeline on shuffled labels
python scripts/run_experiment.py --models rf --features dpc \
    --permutation-test --n-permutations 200

# combine saved runs across seeds and compare them
python scripts/compare_runs.py --model rgcn --subset scramble

# graph options, one at a time
python scripts/run_experiment.py --models rgcn --node-features expasy7 --polar-class
python scripts/run_experiment.py --models rgcn --node-features expasy7 \
    --edge-mode random --rewire-seed 1
```

`--compare-to` names one of the runs of the same command, by model or by model and feature set. `python scripts/run_experiment.py --help` lists every option.

### Models

| type | models |
|---|---|
| conventional | `rf`, `extratrees`, `svm`, `linsvm`, `logreg`, `gbm`, `knn`, `gnb` |
| baselines | `prior` (the training fraction of positives for every peptide), `grk` (the fraction of G, R and K, untrained) |
| graph | `gine`, `gatv2`, `rgcn`, `gat` |
| convolutional | `cnn`, over the residues in chain order |
| features through a network | `mlp` (a small network on the feature set), and `hybrid` and `hybrid-small`, which add a graph model to it |

### Feature sets (`--features`)

Read by the conventional models, `mlp` and the hybrids.

| name | what it is |
|---|---|
| `aac` | residue frequencies |
| `dpc` | dipeptide frequencies. The list of dipeptides is taken from the training fold. |
| `patterning` | localCIDER patterning measures (kappa, Omega) and basic physicochemical properties |
| `all` | `aac`, `dpc` and `patterning` together |
| `patpairs` | counts of the residue pairs that a patterning edge joins in the peptide graph |
| `dpc-patpairs` | `dpc` and `patpairs` together |
| `wl` | Weisfeiler-Lehman subtree features of the peptide graph |

### Node features (`--node-features`)

Read by the graph models, `cnn` and the hybrids.

| name | what it is |
|---|---|
| `descriptors` | a hand-written table of 7 properties (default) |
| `expasy7` | published scales standing in for those 7 properties |
| `expasy` | a wider set of ExPASy scales |
| `meiler` | the 7 Meiler dimensions |
| `onehot` | residue identity, 20 columns |
| `learned` | a residue index, with the embedding learned by the model |
| `esm2` | frozen ESM-2 embeddings, reduced to 32 dimensions by a fixed random projection. The model is downloaded on first use. |

### Graph options

Off by default, for the graph models only. Use one at a time.

| option | effect |
|---|---|
| `--polar-class` | N, Q, S and T also form patterning edges with each other |
| `--global-node` | adds a node joined to every residue |
| `--positional` | adds each residue's position in the chain and its closeness to the termini to the node features |
| `--edge-mode` | replaces the edges, as below |
| `--rewire-seed N` | which random graph `random` and `random-by-length` draw |

| `--edge-mode` | edges |
|---|---|
| `real` | backbone and patterning edges (default) |
| `backbone-only` | backbone edges only |
| `random` | the same number and types of edges, with the ends rewired at random. The draw is seeded from the sequence, so a peptide and its scramble get different graphs. |
| `random-by-length` | as `random`, but every peptide of a given length gets the same graph |
| `none` | no edges |

### Output

Each run is saved as `results/<time>_<model>_<inputs>_<options>_<protocol>_seed<N>.json`, with its out-of-fold predictions, per-fold scores, configuration, seed, package versions and git commit. `--no-save` skips this. The terminal shows one table: per-fold `auprc_norm` on each subset, as mean (sd) over folds, and how many folds could be scored on the scramble subset.

`compare_runs.py` reads the saved runs, averages each setup over seeds, and runs a paired bootstrap of every setup against a reference at each seed. The reference is the setup with the highest mean, or the one given with `--reference`. `--fold-level` resamples clusters instead of peptides within folds. `compare_runs_parallel.py` does the same on several worker processes.

### Progress

Long runs report progress on stderr, so stdout holds only the results. On a terminal it is one line, redrawn in place:

```
sweep 3/8 gine/dpc/meiler | gine dpc/meiler 4/10 n=25 | epochs 87/200 [####------] 44% best 0.712 patience 12/30  2m14s | eta 3m01s
```

When stderr goes to a file, it prints plain lines instead:

```
[progress] sweep 1/2 gine/meiler | gine meiler 9/10 | epochs 8/200 best 0.573  49s elapsed, eta 7s
[progress] gine meiler done in 26s
```

`--no-progress` or `LLPS_PROGRESS=0` turns it off.

## How runs are scored

- Folds. `loso` (default) holds out one cluster per fold. `group_kfold` is a stratified k-fold that keeps each cluster in one fold. `make_folds` checks that no cluster is in both training and test, and that every peptide is tested once.
- Scores. AUPRC, AUROC and `auprc_norm = (AUPRC - floor) / (1 - floor)`, where the floor is the fraction of positives in the fold. `auprc_norm` is 0 at the floor and 1 when every positive is ranked first. Each score is computed within a fold and then averaged over folds. Predictions from different folds are not pooled, because each fold has its own model. A fold with only one class in a subset cannot be scored and is left out.
- Chance. Random predictions score above zero on small folds. `metrics.chance_level()` measures what they score on any set of folds.
- Comparisons. The paired bootstrap resamples peptides within each fold, 2000 times, and averages the per-fold differences.
- Training data only. Feature extractors are fitted on the training fold. Early stopping uses a validation set taken from the training fold, grouped by cluster.
- Permutation control. `--permutation-test` reruns everything with the labels shuffled within each fold of one subset (`--shuffle-within`, default `scramble`), so each fold keeps its fraction of positives. Only that subset's row is a valid control. The other rows are marked `(not preserved)`. `permutation_chunked.py` runs the draws in chunks that can be resumed.
- Hyperparameters are fixed. A model that tuned them would set `tunes_hyperparameters`, and would need nested cross-validation.

`tests/test_methodology.py` checks each of these.

## Graph construction

Each peptide becomes one graph, with one node per residue.

- Backbone edges join neighbouring residues.
- Patterning edges join two residues at most three positions apart that are in the same class: K and R, D and E, or F, W, Y and H. Other residues have no patterning edges, unless `--polar-class` gives N, Q, S and T a class of their own.
- With `--global-node`, global edges join the extra node to every residue.

Each edge carries `edge_attr = [is_backbone, is_patterning, is_global]`, so one pair can be both a backbone and a patterning edge. `gine`, `gatv2` and `rgcn` read the edge types. `gat` does not. `cnn` reads the same graphs but ignores the edges.

Continuous property tables are standardized across the 20 amino acids, so nothing is fitted to the data. The tables were taken from [Graphein](https://github.com/a-r-j/graphein) by `scripts/export_aa_features.py` and are stored in `llps/data/aa_tables/`. The code reads these CSV files and does not import Graphein, which needs `numpy<2` (see `env/README.md`).

## Explainability

`scripts/explain.py` runs three analyses on the development split:

1. how differently each model scores a peptide and its scramble, from the saved predictions;
2. TreeSHAP on `rf/dpc`, which measures how much each dipeptide affects the prediction;
3. occlusion on the graph models, which replaces one residue at a time by the average residue and records how much the prediction changes.

`--skip-occlusion` runs the first two only. `--out DIR` also writes each analysis as CSV.

## Adding a model

Register a class. The runner, metrics and reporting need no changes:

```python
from llps.models.base import BaseModel, register

@register('my-model')
class MyModel(BaseModel):
    representation = 'features'           # or 'graphs' / 'hybrid'
    compatible_features = ('dpc', 'all')  # optional restriction

    def fit(self, X_train, y_train):
        ...      # everything learned from the data is learned here
        return self

    def predict_proba(self, X):
        return ...   # P(positive) per row
```

Import it in `llps/models/__init__.py`, then run `--models my-model rf --features dpc --compare-to rf`. Feature sets and node features are added the same way, with `@register` in `llps/data/features.py` and `llps/data/node_features.py`.

## Repository layout

```
llps/
  config.py              paths, constants, environment record
  data/
    loading.py           dataset, labels, clusters, subsets
    provenance.py        maps source links to one source per study
    holdout.py           held-out split: generation and checks
    splits.py            loso, grouped k-fold, inner validation split
    features.py          feature sets (registry)
    node_features.py     node features (registry)
    graphs.py            peptide to graph
    embeddings.py        ESM-2 node features (optional)
    aa_tables/           amino-acid property tables from Graphein
  models/
    base.py              BaseModel and registry
    classical.py         conventional models and baselines
    gnn.py               graph, convolutional and hybrid models
  nets/                  the torch networks and shared blocks
  evaluation/
    metrics.py           scores, bootstrap intervals, paired tests, chance level
    protocol.py          cross-validation runner and permutation test
    reporting.py         tables and saved results
  explain/               TreeSHAP, peptide-scramble comparison, occlusion
  progress.py            progress reporting
tests/                   methodology tests
env/                     environment files and verify_env.py
results/                 saved runs (not in the repository)
```

| script | what it does |
|---|---|
| `audit_data.py` | checks the dataset |
| `make_holdout.py` | regenerates and checks the held-out split |
| `run_experiment.py` | runs models on the development split |
| `compare_runs.py`, `compare_runs_parallel.py` | combine saved runs across seeds, paired bootstraps |
| `permutation_chunked.py` | the permutation control in resumable chunks |
| `early_stopping_scramble.py` | early stopping scored on the scramble subset, on the development split |
| `explain.py` | the explainability analyses |
| `evaluate_holdout.py` | fits on development and scores the held-out split |
| `holdout_seed_sensitivity.py` | refits `rf/dpc`, `rgcn/onehot` and `gine/onehot` for the held-out split at seeds 1-4 |
| `holdout_fairness.py` | held-out runs of further setups: `mlp`, the hybrids, and forests on `dpc`, `wl`, `patpairs` and `dpc-patpairs` |
| `holdout_graph_inputs.py` | held-out runs of `rgcn` and `gine` with `esm2` and `meiler` node features |
| `holdout_paired_bootstrap.py` | paired bootstrap on saved held-out predictions |
| `fairness_dev_bootstrap.py` | paired bootstraps of the `holdout_fairness.py` setups on the development split |
| `export_figure_data.py` | writes the figure data as CSV after checking it (`--out` sets the folder) |
| `export_aa_features.py` | derives the amino-acid tables from Graphein (run once) |
