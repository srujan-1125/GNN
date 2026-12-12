# Class-Imbalance Methods for Medical Graph Neural Networks

A rigorous, reproducible benchmark evaluating **20 class-imbalance methods for Graph Neural Networks (`M01–M20`)** alongside **3 non-graph reference baselines (`B01–B03`)** across medical imaging and clinical datasets under **Protocol v4** (`v4_5split_fixedbudget_labelfrac_tuned_minep100`).

Every image and clinical record is modeled as a node in a transductive symmetric cosine $k$-NN similarity graph built over frozen pretrained visual embeddings (**MobileNetV3-Small**, 576-d, L2-normalized) or standardized tabular features (**24-d**).

---

## Table of Contents

1. [Research Questions & Experimental Blocks](#research-questions--experimental-blocks)
2. [Datasets & Benchmark Coverage](#datasets--benchmark-coverage)
3. [Protocol v4 Design](#protocol-v4-design)
4. [Implemented Methods (M01–M20 & B01–B03)](#implemented-methods-m01m20--b01b03)
5. [Validation & Observed Results Summary](#validation--observed-results-summary)
6. [Repository Structure](#repository-structure)
7. [Quickstart & Reproducibility](#quickstart--reproducibility)
8. [Testing & Verification](#testing--verification)
9. [Documentation References](#documentation-references)
10. [Contributors](#contributors)

---

## Research Questions & Experimental Blocks

This benchmark investigates how graph-based class-imbalance techniques perform on medical node classification graphs and how their behavior varies across four controlled experimental blocks (`common/data.py`):

| Block | Controlled Variable | Experimental Grid | Fixed Factors |
|---|---|---|---|
| **Block A** | Natural class imbalance | Stratified $3/7$ of train pool ($\approx 25.7\%$ of nodes) | $k = 8$, validation fold, test fold |
| **Block B** | Imbalance ratio ($\rho$) | $\rho \in \{\text{Natural}, 5{:}1, 10{:}1, 20{:}1, 50{:}1, 100{:}1\}$ at a **fixed labeled budget $B$** per dataset $\times$ split | $k = 8$, validation fold, test fold, total labeled node count $B$ |
| **Block C** | Label fraction | Nested stratified subsets at $\{5, 10, 20, 40, 60, 80\}\%$ of the train pool | $k = 8$, validation fold, test fold |
| **Block D** | Graph neighborhood size ($k$) | $k \in \{3, 5, 8, 12, 20\}$ in symmetric cosine $k$-NN | Block A labeled set, validation fold, test fold |

*In Block B, any target ratio $\rho$ whose smallest class would receive fewer than 3 labeled nodes at budget $B$ is automatically flagged as infeasible (for example, `100:1` on `D07 HyperKvasir`).*

---

## Datasets & Benchmark Coverage

All datasets are configured in [`configs/laptop.json`](configs/laptop.json) and ordered from smallest to largest node count. Every run is stored individually as a structured JSON artifact under [`artifacts/laptop_B/main/`](artifacts/laptop_B/main/).

| ID | Dataset | Modality | Nodes | Feature Dim | Classes | Natural Ratio | Grouping / Leakage Guard | Completed Runs |
|---|---|---|---|---|---|---|---|---|
| **D10** | [Stroke Prediction](notebooks/D10_Stroke_Prediction.ipynb) | Tabular clinical | 5,110 | 24 | 2 | 19.52:1 | Exact duplicate feature rows | **6,210 / 6,210** (100%) |
| **D08** | [Knee Osteoarthritis](notebooks/D08_Knee_Osteoarthritis.ipynb) | Knee radiograph | 8,260 | 576 | 5 | 12.96:1 | 4,130 participant groups $\cup$ near-duplicates | **6,210 / 6,210** (100%) |
| **D07** | [HyperKvasir](notebooks/D07_HyperKvasir.ipynb) | GI endoscopy | 10,636 | 576 | 20 | 41.00:1 | Cosine $\ge 0.99$ near-duplicate clusters | **5,865 / 5,865** (100% feasible) |
| **D06** | [ISIC 2019](notebooks/D06_ISIC_2019.ipynb) | Dermoscopy | 25,331 | 576 | 8 | 53.87:1 | 11,847 lesion groups $\cup$ near-duplicates | **678 / 6,210** (Split 0 partial) |
| **D09** | Alzheimer MRI | Brain MRI slices | — | 576 | 4 | — | Raw image directory not provided locally (`prepare_d09` ready) | Pending raw data |

* **Total validated runs in repository:** **18,963** across 23 methods (`0` duplicate cells, `0` invalid Macro-F1 scores, `0` trainable runs with `selected_epoch == 0`).
* **Class-size filter:** Classes with fewer than `min_class_size = 20` samples are excluded in Stage 1 (`D07` keeps 20 classes after dropping 3 rare classes).

---

## Protocol v4 Design

Defined across [`common/config.py`](common/config.py), [`common/data.py`](common/data.py), [`common/methods.py`](common/methods.py), and [`scripts/run_experiments.py`](scripts/run_experiments.py):

1. **Features & Graph Construction:**
   * **Images (`D06`, `D07`, `D08`):** Frozen ImageNet **MobileNetV3-Small** ($224 \times 224$, 576-d pooled features, L2-normalized).
   * **Tabular (`D10`):** Numeric median imputation with missingness indicators, categorical one-hot encoding, z-score normalization, and row-wise L2 normalization (24-d).
   * **Graph:** Transductive symmetric cosine $k$-NN graph ($k=8$ default) built in memory-safe row chunks without materializing a dense $N \times N$ matrix. Test nodes participate in graph message passing, while test labels are strictly isolated.
2. **Leakage-Free 5-Fold Splits:**
   * Groups are connected components of shared patient/participant/lesion IDs **and** cosine $\ge 0.99$ near-duplicates (or identical tabular rows).
   * `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=2026)` assigns `test = fold s`, `val = fold (s + 1) mod 5`, and `train_pool = remaining 3 folds` ($\approx 60\%$).
3. **Training & Protocol v4 Early Stopping (`min_epochs: 100`):**
   * Shared full-batch Adam trainer (`fit` in `common/methods.py`), hidden dimension `128`, dropout `0.5`.
   * Up to **`max_epochs = 300`** with **`min_epochs = 100`** and **`patience = 50`** monitoring validation **Macro-F1** (prevents premature termination in early unstable epochs before restoring the best validation checkpoint).
   * Evaluated across **5 splits $\times$ 3 seeds (`42, 43, 44`) = 15 runs per cell**.
4. **Equal-Budget Hyperparameter Tuning:**
   * Tuned on **Split 0 validation Macro-F1 only** (`scripts/tune.py`) over `lr` $\in \{0.01, 0.005\}$, `weight_decay` $\in \{5\times 10^{-4}, 5\times 10^{-5}\}$, and one method-specific hyperparameter.
   * Frozen in [`configs/tuned_hparams.json`](configs/tuned_hparams.json) (21 trainable entries per dataset across `D06`, `D07`, `D08`, `D10`) and reused identically across all blocks, splits, and seeds.
5. **Evaluation Metrics (`common/metrics.py`):**
   * Primary: **Macro-F1** (computed over classes occurring in the evaluation fold).
   * Secondary: Macro-Recall (Balanced Accuracy), Accuracy, Weighted-F1, G-Mean, Min-Class Recall, OvR ROC-AUC, and PR-AUC.

---

## Implemented Methods (M01–M20 & B01–B03)

All 23 methods are implemented in [`common/methods.py`](common/methods.py) with architectures in [`common/models.py`](common/models.py) and detailed notes in [`docs/methods.md`](docs/methods.md):

### Reference Baselines (No Graph)
| ID | Method | Family | Tuned / Selection Space |
|---|---|---|---|
| **B01** | LogReg (balanced) | Linear baseline | `C` $\in \{0.1, 1, 10\}$ on validation |
| **B02** | MLP | Neural baseline | 2-layer MLP (`lr`, `wd`) |
| **B03** | MLP + Class-Weighted CE | Cost-sensitive non-graph | 2-layer MLP + inverse-frequency CE (`lr`, `wd`) |

### Graph Imbalance & Architecture Methods
| ID | Method | Family | Key Mechanism / Tuned Parameter |
|---|---|---|---|
| **M01** | Standard GCN | Baseline GNN | 2-layer GCN with unweighted CE (`lr`, `wd`) |
| **M02** | Class-Weighted CE | Cost-sensitive | Inverse-frequency class weights normalized to mean 1 |
| **M03** | Focal Loss | Cost-sensitive | Multiclass focal loss, $\gamma \in \{1, 2\}$ |
| **M04** | Class-Balanced Loss | Cost-sensitive | Effective-number weighting (Cui et al. 2019), $\beta \in \{0.99, 0.999, 0.9999\}$ |
| **M05** | Logit Adjustment | Cost-sensitive | Train on $f(x) + \tau \log \pi$ (Menon et al. 2021), $\tau \in \{0.5, 1.0, 1.5\}$ |
| **M06** | Random Oversampling | Sampling | Resample classes with replacement, `ratio` $\in \{0.5, 1.0\}$ |
| **M07** | Random Undersampling | Sampling | Cap majority classes at `factor` $\times n_{\min}$, `factor` $\in \{1, 2\}$ |
| **M08** | SMOTE-GCN | Input-space SMOTE | $k$-NN same-class SMOTE inheriting source edges, $k \in \{3, 5\}$ |
| **M09** | GraphSMOTE | Graph oversampling | Embedding SMOTE + pretrained bilinear edge generator (Zhao et al. 2021), $\lambda_{\text{edge}} \in \{0.1, 1.0\}$ |
| **M10** | GraphENS | Graph oversampling | Beta(2,2) saliency mixing + KL ego-network sampling (Park et al. 2022), `mask_frac` $\in \{0.01, 0.05\}$ |
| **M11** | ReNode | Topology re-weighting | Personalized PageRank Totoro conflict rank weights $\times$ class weights (Chen et al. 2021) |
| **M12** | GAT | Architecture | 2-layer Graph Attention Network (`4 heads x 32`) |
| **M13** | GraphSAGE | Architecture | Mean-aggregation GraphSAGE |
| **M14** | GIN | Architecture | Graph Isomorphism Network with BatchNorm and learnable $\varepsilon$ |
| **M15** | APPNP | Architecture | 2-layer MLP + $K=10$ PPR propagation (no edge dropout), $\alpha \in \{0.1, 0.2\}$ |
| **M16** | GCNII | Architecture | Initial residual + identity mapping, $\alpha \in \{0.1, 0.2\}$ |
| **M17** | GraphUAT | Semi-supervised | MC-dropout (5 passes) uncertainty-aware pseudo-labeling, $\tau \in \{0.8, 0.9\}$ |
| **M18** | GraphUAT + Cluster | Semi-supervised | Class-balanced quota + dual input/hidden prototype agreement, $\tau \in \{0.6, 0.8\}$ |
| **M19** | CBST | Semi-supervised | Class-balanced curriculum self-training (Zou et al. 2018), $p_{\text{end}} \in \{0.3, 0.5\}$ |
| **M20** | Label Propagation | Non-parametric graph | Clamped normalized label propagation + class mass normalization, $\alpha \in \{0.5, 0.7, 0.85, 0.95\}$ |

---

## Validation & Observed Results Summary

From [`artifacts/laptop_B/results_validation_report.json`](artifacts/laptop_B/results_validation_report.json) and [`analysis_output/stats_report.txt`](analysis_output/stats_report.txt):

* **Validation Integrity (`18,963` runs):**
  * Protocol: `v4_5split_fixedbudget_labelfrac_tuned_minep100`
  * Duplicate cells: `0` | Invalid Macro-F1: `0` | `selected_epoch == 0` on trainable methods: `0`
  * Runs per cell: `15` (`1,219` complete cells across `D10`, `D08`, `D07`), plus Split 0 coverage on `D06` (`678` runs).
* **Cross-Dataset Statistical Snapshot (`analysis_output/stats_report.txt`):**
  * **Block A (Friedman $\chi^2 = 138.1$, $p = 8.20\times 10^{-19}$, $k=23$, $N=17$, $\text{CD}=8.41$):**
    Best average ranks: **B03 MLP + Class-Weighted CE** (`3.5`), **M09 GraphSMOTE** (`6.0`), **B01 LogReg (balanced)** (`6.9`), **M05 Logit Adjustment** (`8.1`), **B02 MLP** (`8.6`).
  * **Block A Mean Macro-F1 ($\pm$ std) from [`analysis_output/stats_blockA_leaderboard_macro_f1.csv`](analysis_output/stats_blockA_leaderboard_macro_f1.csv):**
    * **D06** *(Split 0 only so far)*: `B03` (`42.23 ± 1.07`), `M09` (`40.32 ± 0.73`), `B01` (`39.64 ± 1.71`)
    * **D07** *(5 splits)*: `B03` (`62.56 ± 0.94`), `B02` (`62.41 ± 0.92`), `B01` (`61.89 ± 0.79`), `M15` (`61.77 ± 0.81`), `M09` (`61.47 ± 0.86`)
    * **D08** *(5 splits)*: `B03` (`47.28 ± 1.34`), `M16` (`45.96 ± 1.40`), `M13` (`45.87 ± 1.40`), `B02` (`45.40 ± 1.26`), `M09` (`41.68 ± 2.50`)
    * **D10** *(5 splits)*: `M10` (`58.09 ± 1.94`), `M05` (`57.59 ± 1.59`), `M12` (`57.47 ± 2.13`), `M07` (`57.36 ± 2.20`), `M06` (`57.35 ± 2.10`)
  * **Block B (Least sensitivity to imbalance ratio $\rho$, mean Macro-F1 slope per decade):** `M11` (`1.9`), `M02` (`0.8`), `B01` (`-0.0`), `M04` (`-0.5`), `M09` (`-0.5`).
  * **Block C (Label efficiency, mean normalized AUC):** `M10` (`57.8`), `M06` (`57.5`), `M12` (`57.1`), `M04` (`57.0`), `M07` (`56.9`).

Generated figures (300 DPI PNG + vector PDF) are stored in [`analysis_output/figures/`](analysis_output/figures/):
* `blockA_critical_difference.{png,pdf}`
* `blockB_ratio_curves.{png,pdf}`
* `blockC_label_fraction_curves.{png,pdf}`
* `blockD_k_curves.{png,pdf}`

---

## Repository Structure

```text
.
├── common/                         # Core benchmark library
│   ├── config.py                   # Protocol constants mirror & configs/laptop.json loader
│   ├── data.py                     # StratifiedGroupKFold splits, k-NN graph builder, Blocks B/C/D
│   ├── methods.py                  # M01-M20 & B01-B03 implementations + shared fit() engine
│   ├── models.py                   # GCN, GAT, GraphSAGE, GIN, APPNP, GCNII, MLP
│   ├── metrics.py                  # Macro-F1, BalAcc, G-Mean, OvR ROC-AUC, PR-AUC
│   ├── laptop_b_labels.py          # Metadata & label parsers for D06, D07, D08, D10
│   ├── odir_labels.py              # Label parser helper
│   ├── dashboard.py                # Live HTML progress dashboard generator
│   └── plots.py                    # Publication-quality matplotlib plotting helpers
├── configs/
│   ├── laptop.json                 # Active dataset list & grouping metadata
│   ├── tuned_hparams.json          # Frozen Protocol v4 tuned hyperparameters (D06, D07, D08, D10)
│   ├── tuning_log.jsonl            # Trial-by-trial v4 tuning records (576 trials)
│   └── tuning_log_v3_archive.jsonl # Archived v3 tuning log
├── scripts/
│   ├── prepare_features.py         # Feature extraction (MobileNetV3-Small / tabular / DINOv2)
│   ├── validate_datasets.py        # Stage 1 dataset integrity & leakage validation
│   ├── tune.py                     # Split-0 validation hyperparameter search
│   ├── run_experiments.py          # Resumable fingerprinted sweep runner (Blocks A-D)
│   ├── run_priority_suite.py       # Priority block/method runner
│   ├── run_v4_master.py            # End-to-end master pipeline (sweep -> aggregate -> package -> report)
│   ├── aggregate_results.py        # Aggregates per-run JSONs into CSV + validation report
│   ├── statistics.py               # Friedman/Nemenyi, Wilcoxon-Holm, Block B-D stats & figures
│   ├── make_train_notebook.py      # Generates notebooks/00_Train_Everything.ipynb
│   └── generate_notebooks.py       # Generates per-dataset notebooks
├── tests/                          # Automated unit & protocol tests
│   ├── conftest.py
│   ├── test_protocol.py
│   ├── test_methods.py
│   └── test_laptop_B_parsing.py
├── notebooks/                      # Interactive training & analysis notebooks
│   ├── 00_Train_Everything.ipynb
│   ├── 06_Cross_Dataset_Summary.ipynb
│   ├── D06_ISIC_2019.ipynb
│   ├── D07_HyperKvasir.ipynb
│   ├── D08_Knee_Osteoarthritis.ipynb
│   └── D10_Stroke_Prediction.ipynb
├── docs/                           # Protocol specification & method audit
│   ├── experiment_protocol.md
│   ├── methods.md
│   └── CHANGES_v3.md
├── artifacts/laptop_B/
│   ├── main/                       # 18,963 per-run JSON artifacts (D06, D07, D08, D10)
│   ├── all_runs_summary.csv        # Master flat table (one row per run)
│   └── results_validation_report.json
├── analysis_output/                # Statistical summaries, coverage CSV, and figures
├── progress/laptop_B/              # Live dashboard HTML, run log, progress CSV
├── ML-DS_Results_Analysis_laptop_B.ipynb
├── run_v4_master.bat               # Windows one-click master sweep launcher
└── run_dashboard.bat               # Local dashboard launcher
```

*(Large binary feature caches in `prepared/*.npz`, raw datasets in `data/`, `.zip` bundles, smoke runs, and old archives are excluded via `.gitignore`.)*

---

## Quickstart & Reproducibility

### 1. Environment
Tested on **Python 3.13.1**, **PyTorch 2.6+ (CUDA 12.6/12.7)**, **PyTorch Geometric**, **scikit-learn**, **pandas**, **scipy**, and **matplotlib**.

### 2. Stage 1 — Feature Extraction & Validation
```powershell
# Extract MobileNetV3-Small (images) and standardized clinical features (tabular)
python scripts/prepare_features.py --dataset all

# Verify splits, feature dimensions, duplicate detection, and label distributions
python scripts/validate_datasets.py
```

### 3. Hyperparameter Tuning & Full Sweep (Resumable)
Every run is fingerprinted by configuration and resolved hyperparameters; interrupting and rerunning automatically skips completed runs.
```powershell
# Tune all 21 trainable methods on Split 0 validation Macro-F1
python scripts/tune.py --dataset all

# Run the full benchmark sweep (or target a specific dataset / block)
python scripts/run_experiments.py --dataset d06_isic2019 --blocks A,B,C,D

# Or run the end-to-end automated pipeline (sweep -> aggregate -> report)
python -u scripts/run_v4_master.py
```

Alternatively, open [`notebooks/00_Train_Everything.ipynb`](notebooks/00_Train_Everything.ipynb) to drive the entire pipeline interactively.

### 4. Aggregation, Statistics & Dashboard
```powershell
# Aggregate all JSON artifacts into all_runs_summary.csv and validate invariants
python scripts/aggregate_results.py

# Compute Friedman/Nemenyi tests, Wilcoxon-Holm p-values, and generate plots
python scripts/statistics.py

# Monitor live progress (Windows)
.\run_dashboard.bat
```

---

## Testing & Verification

Run the automated test suite and 3-epoch smoke test before executing sweeps:

```powershell
# Protocol invariants, min_epochs early stopping, method fidelity, and label parsing
python -m pytest tests -q

# Fast 23-method end-to-end smoke test (writes only to artifacts/laptop_B/_smoke/)
python scripts/run_experiments.py --smoke
```

*Verified local test suite result: **63 passed, 1 skipped** (APTOS test skipped when running on the `D06–D10` dataset subset).*

---

## Documentation References

* [Protocol Specification](docs/experiment_protocol.md)
* [Method Implementations & Known Deviations](docs/methods.md)
* [Protocol v1 to v3 Changelog](docs/CHANGES_v3.md)

---

## Contributors

* **Srujan** ([@srujan-1125](https://github.com/srujan-1125))
* **Ashwith Kasha** ([@ashwith0111](https://github.com/ashwith0111))
* **Sai Yadav** ([@saiyadav0001](https://github.com/saiyadav0001))
