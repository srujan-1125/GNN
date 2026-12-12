# Medical GNN Class-Imbalance Benchmark — Laptop B (protocol v3)

We investigate **20 class-imbalance methods for graph neural networks (M01–M20)** on **medical
datasets (D06–D10)** assigned to **Laptop B**, varying **(A)** natural imbalance, **(B)** the imbalance ratio,
**(C)** the amount of labeled data, and **(D)** the number of k-NN neighbours. Three non-graph reference baselines (B01–B03)
and a DINOv2 backbone ablation are included to separate the effect of the graph from the effect of the features.

* Protocol: [docs/experiment_protocol.md](docs/experiment_protocol.md)
* Methods and implementation notes: [docs/methods.md](docs/methods.md)
* What changed from v1 and why: [docs/CHANGES_v3.md](docs/CHANGES_v3.md)

**Hardware:** NVIDIA GeForce RTX 3050 Laptop GPU (4.0 GB VRAM), CUDA 12.6, PyTorch 2.9+, PyG 2.8.

---

## Easiest way: one notebook

Open **`notebooks/00_Train_Everything.ipynb`** and run the cells in order. It runs every step below
(features → checks → tuning → full sweep → DINOv2 ablation → statistics) and then shows the results.
It is resumable: stop it at any time and rerun the same cell to continue. The settings cell at the top lets you
run a subset (datasets, splits, seeds, blocks, methods). Regenerate it with `python scripts/make_train_notebook.py`.

---

## Pipeline (command line)

```powershell
# Stage 1 - frozen features (already extracted and verified for D10, D08, D07, D06)
python scripts/prepare_features.py --dataset all                          # MobileNetV3-Small / tabular
python scripts/prepare_features.py --dataset all --backbone dinov2_vits14  # ablation (downloads DINOv2 once, image only)
python scripts/validate_datasets.py                                       # must print ALL DATASETS PASSED

# Checks
python -m pytest tests -q                 # protocol invariants + Laptop B parsing (62 passed, 1 skipped)
python scripts/run_experiments.py --smoke # 23 methods, 3 epochs, writes only to artifacts/laptop_B/_smoke/

# Stage 2
python scripts/tune.py --dataset all                                       # split-0 validation only
python scripts/run_experiments.py --dataset all --blocks A,B,C,D            # resumable full sweep
python scripts/run_experiments.py --dataset all --blocks A --backbone dinov2_vits14

# Analysis
python scripts/aggregate_results.py       # artifacts/laptop_B/all_runs_summary.csv, analysis_output/summary_*.csv
python scripts/statistics.py              # Friedman/Nemenyi, Wilcoxon-Holm, Block B-D summaries, figures
```

Useful runner options: `--dataset d10_stroke,d08_kneeoa`, `--splits 0,1`, `--seeds 42`, `--blocks A`,
`--methods M01,M09,B03` (or `core` for M01–M20 only), `--epochs`, `--no-tuned`. Interrupt at any time;
rerunning skips every finished run (runs are fingerprinted by config and resolved hyperparameters).

Monitoring: `progress/laptop_B/dashboard.html`, `status.json`, `progress.csv`, `failures.csv`, `run.log`.

---

## Datasets on Laptop B

| ID | Dataset | Modality | Nodes | Dim | Classes | Natural ratio | Groups | Status |
|---|---|---|---|---|---|---|---|---|
| D10 | Stroke Prediction | Tabular clinical | 5,110 | 24 | 2 | 19.52:1 | None (duplicate rows) | Ready |
| D08 | Knee Osteoarthritis | Knee radiograph | 8,260 | 576 | 5 | 12.96:1 | 4,130 participants | Ready |
| D07 | HyperKvasir | GI endoscopy | 10,636 | 576 | 20 | 41.00:1 | Near-duplicate clusters | Ready |
| D06 | ISIC 2019 | Dermoscopy | 25,331 | 576 | 8 | 53.87:1 | 11,847 lesion groups | Ready |
| D09 | Alzheimer MRI | Brain MRI slices | ~6,400 | 576 | 4 | ~50:1 | Near-duplicate clusters | Blocked (raw folder missing) |

*Note on D09:* `prepare_d09` is fully implemented in `scripts/prepare_features.py`. Once the raw folder `alzheimer/` is placed on disk, running `python scripts/prepare_features.py --dataset D09` will immediately extract `prepared/D09_features.npz`.

---

## Layout

```
common/
  data.py                 splits (5 x StratifiedGroupKFold, patient + near-duplicate groups), k-NN graph, Blocks B/C/D
  methods.py              M01-M20, B01-B03, shared early-stopping trainer, hyperparameter registry
  models.py               GCN, GAT, GraphSAGE, GIN, APPNP, GCNII, MLP
  metrics.py              macro-F1, balanced accuracy, G-mean, per-class metrics, ROC-AUC, PR-AUC
  laptop_b_labels.py      pure parsing functions for ISIC, HyperKvasir, Knee OA, and Stroke
  config.py               loads configs/laptop.json
  dashboard.py            live progress page
configs/                  laptop.json (laptop ID + datasets: the only per-laptop config), tuned_hparams.json (frozen), tuning_log.jsonl
scripts/                  prepare_features, validate_datasets, tune, run_experiments, aggregate_results, statistics, ...
tests/                    test_protocol.py, test_methods.py, test_laptop_B_parsing.py
artifacts/laptop_B/<backbone>/<D##>/<Block_X>/*.json    one JSON per run (config, hparams, metrics, diagnostics)
artifacts/laptop_B_v1_archive/                          v1 results, kept for reference, never aggregated
analysis_output/                                        tables (csv) and figures (png 300 dpi + pdf)
notebooks/
  00_Train_Everything.ipynb                             resumable master notebook driving the full pipeline
  06_Cross_Dataset_Summary.ipynb                        cross-dataset figures and leaderboards
  D06_ISIC_2019.ipynb                                   per-dataset exploration and diagnostics
  D07_HyperKvasir.ipynb                                 per-dataset exploration and diagnostics
  D08_Knee_Osteoarthritis.ipynb                         per-dataset exploration and diagnostics
  D10_Stroke_Prediction.ipynb                           per-dataset exploration and diagnostics
```

---

## Laptops A and C

The same protocol and code run on all three laptops (see `docs/experiment_protocol.md` §9). Results pool seamlessly into a unified cross-machine benchmark.
