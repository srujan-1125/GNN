# Medical GNN Imbalance Benchmark — Project File Structure (Laptop C)

**Laptop ID:** `laptop_C`  
**Root Directory:** `C:/Users/dell/OneDrive/Documents/ML-DS`  
**Target Hardware:** NVIDIA GeForce RTX 3050 6GB Laptop GPU (CUDA 12.6, PyTorch 2.14.1+cu126)  
**Assigned Datasets:** D11 (COVID-19 Radiography), D12 (BreakHis), D13 (Brain Tumor MRI), D14 (TCGA PanCancer RNA-seq), D15 (Thyroid Disease)

---

## 1. Directory Tree Overview

```text
ML-DS/
├── common/                              # Core shared benchmark library
│   ├── __init__.py                      # Package initialization
│   ├── config.py                        # Central benchmark configuration & hyperparameters
│   ├── data.py                          # Data loaders, k-NN graph construction, split generators
│   ├── methods.py                       # 20 GNN class-imbalance methods (M01–M20) & registry
│   ├── metrics.py                       # Evaluation metrics (Macro-F1, BalAcc, MCC, AUC, etc.)
│   ├── models.py                        # GNN architectures (2-layer GCN with sparse/dense support)
│   ├── plots.py                         # Plotting & visualization utilities
│   └── progress.py                      # Thread-safe experiment tracker, dashboard, crash-logger
├── scripts/                             # Pipeline, runner, and validation scripts
│   ├── run_experiments.py               # Main benchmark orchestrator (Blocks A, B, C, D)
│   ├── prepare_features.py              # Feature extraction pipeline (MobileNetV3 / PCA(128))
│   ├── aggregate_results.py             # Results aggregator, stub detector & Block B ratio auditor
│   ├── validate_datasets.py             # Pre-flight dataset integrity & leakage verification
│   ├── validate_results.py              # Results coverage & completeness validator
│   ├── audit_local_data.py              # Local directory & archive presence auditor
│   └── download_torch_cuda.py           # CUDA PyTorch installation helper
├── tests/                               # Automated test suites
│   ├── test_methods_fidelity.py         # 56 unit fidelity tests proving real method behavior
│   └── test_benchmark_suite.py          # End-to-end integration tests
├── docs/                                # Benchmark documentation & audits
│   ├── method_audit_LAPTOP_C.md         # Method fidelity audit, adaptations & mandatory disclosures
│   ├── experiment_protocol_LAPTOP_C.md  # Detailed sweep protocol (Blocks A–D)
│   └── audit_LAPTOP_C.md                # System audit and dataset integrity report
├── prepared/                            # Extracted & cached feature matrices (.npz)
│   ├── D11_features.npz                 # MobileNetV3-Small features for COVID-19 Radiography
│   ├── D12_features.npz                 # MobileNetV3-Small features & patient IDs for BreakHis
│   └── D13_features.npz                 # MobileNetV3-Small features for Brain Tumor MRI
├── progress/                            # Live tracking & runtime state
│   └── laptop_C/
│       ├── dashboard.html               # Live HTTP progress monitoring dashboard
│       ├── progress.csv                 # Completed runs progress record
│       ├── failures.csv                 # Failure log (run key, error, traceback)
│       ├── status.json                  # Real-time state heartbeat
│       └── run.log                      # Standard runtime execution log
├── artifacts/                           # Output results & experiment metrics
│   └── laptop_C/
│       ├── all_runs_summary.csv         # Aggregated master CSV of all completed runs
│       ├── leaderboard_block_a.csv      # Overall method rankings by mean Macro-F1
│       ├── pivot_D15_Block_A.csv        # Pivot table for D15 Block A
│       ├── pivot_D15_Block_B.csv        # Pivot table for D15 Block B
│       ├── results_validation_report.json # Validation status summary
│       ├── D11/                         # Per-run JSONs for COVID-19 Radiography
│       │   └── Block_A/
│       ├── D13/                         # Per-run JSONs for Brain Tumor MRI
│       │   ├── Block_A/
│       │   ├── Block_B/
│       │   ├── Block_C/
│       │   └── Block_D/
│       └── D15/                         # Per-run JSONs for Thyroid Disease
│           ├── Block_A/
│           ├── Block_B/
│           ├── Block_C/
│           └── Block_D/
├── analysis_output/                     # Downstream exploratory analysis & figures
│   ├── coverage.csv                     # Sweep coverage report
│   ├── leaderboard_D15_Block_A.csv      # Analysis export for D15 Block A
│   ├── leaderboard_D15_Block_B.csv      # Analysis export for D15 Block B
│   ├── plot_block_C_D15.png             # Visualizations for training set size sweep
│   ├── plot_block_D_D15.png             # Visualizations for graph density sweep
│   └── plot_metrics_D15.png             # Metric comparison plots
├── archive/                             # Raw dataset: COVID-19 Radiography (D11)
│   ├── COVID/ (images/ & masks/)
│   ├── Lung_Opacity/ (images/ & masks/)
│   ├── Normal/ (images/ & masks/)
│   ├── Viral Pneumonia/ (images/ & masks/)
│   └── *.metadata.xlsx
├── archive (1)/                         # Raw dataset: BreakHis Histopathology (D12)
│   ├── BreaKHis_v1/histology_slides/    # 7,909 slide crops across 82 patients
│   └── Folds.csv
├── archive (2)/                         # Raw dataset: Brain Tumor MRI (D13)
│   ├── Training/ (glioma, meningioma, notumor, pituitary)
│   └── Testing/ (glioma, meningioma, notumor, pituitary)
├── thyroid+disease/                     # Raw dataset: Thyroid Disease (D15)
│   ├── ann-train.data                   # Official training subset
│   ├── ann-test.data                    # Official test subset
│   └── costs/
├── ANTIGRAVITY_FIX_BRIEF.md             # Complete repair brief specification
├── HANDOFF.md                           # Benchmark handoff instructions
├── ML-DS_Results_Analysis.ipynb         # Interactive Jupyter analysis notebook
├── PROJECT_MASTER_REPORT_LAPTOP_C.md    # Master benchmark summary report
├── README_FIXES.md                      # Changelog of applied audit fixes
├── README_LAPTOP_C.md                   # Environment setup & execution guide
├── antigravity_prompt_C_laptop_C.md     # Initial task prompt specification
├── benchmark_manifest.json              # Laptop C manifest definition
├── data_audit_summary.json              # Data integrity audit summary
├── data_manifest_laptop_C.json          # Dataset paths, counts, classes & types
├── results_inventory_laptop_C.csv       # Inventory of completed benchmark runs
├── archive.zip                          # Compressed archive for D11
├── archive (1).zip                      # Compressed archive for D12
├── archive (2).zip                      # Compressed archive for D13
├── archive (3).zip                      # Compressed archive backup
└── thyroid+disease.zip                  # Compressed archive for D15
```

---

## 2. Component Descriptions

### 2.1 Core Benchmark Library (`common/`)

| File | Description | Key Symbols & Responsibilities |
| :--- | :--- | :--- |
| [`common/config.py`](file:///C:/Users/dell/OneDrive/Documents/ML-DS/common/config.py) | Benchmark Configuration | `LAPTOP_ID`, `DATASETS`, `HYPERPARAMS`, `BLOCK_SETTINGS`, base directory paths. |
| [`common/models.py`](file:///C:/Users/dell/OneDrive/Documents/ML-DS/common/models.py) | GNN Architectures | `GCNClassifier` (2-layer GCN supporting dense and PyTorch Sparse-COO adjacency, forward representation extraction `forward_rep()`, and hook support). |
| [`common/data.py`](file:///C:/Users/dell/OneDrive/Documents/ML-DS/common/data.py) | Data Loaders & Graph Construction | `load_d15_thyroid`, `load_d12_breakhis_metadata`, `load_d13_braintumor_metadata`, `load_d11_covid_metadata`, `load_d14_tcga`, `construct_knn_graph`, `normalize_adjacency` ($\mathcal{O}(N^2)$ elementwise), `create_base_splits` (stratified & group splits), `apply_controlled_imbalance` (two-regime ratio realization). |
| [`common/methods.py`](file:///C:/Users/dell/OneDrive/Documents/ML-DS/common/methods.py) | Method Registry (M01–M20) | Implementation of all 20 class-imbalance methods: Plain GCN, Reweight-CE, Focal, Class-Balanced, RUS, ROS, SMOTE, Embed-SMOTE, GraphSMOTE, GraphENS, ReNode, GraphMixup, ImGAGN, TAM, DR-GCN, G-Miner, GraphUAT, GraphUAT+Cluster, PA-GNN, Balanced Ensemble. Unified dispatch via `get_method(method_id)`. |
| [`common/metrics.py`](file:///C:/Users/dell/OneDrive/Documents/ML-DS/common/metrics.py) | Metric Calculations | `compute_all_metrics`: Macro-F1, Balanced Accuracy, Matthews Correlation Coefficient (MCC), Geometric Mean (G-Mean), Multiclass OvR ROC-AUC, PR-AUC, Confusion Matrix. |
| [`common/progress.py`](file:///C:/Users/dell/OneDrive/Documents/ML-DS/common/progress.py) | Progress Tracking & Dashboard | `ProgressTracker`: Thread-safe progress recording, dashboard HTML generation, failure isolation (`log_failure`), run deduplication (`is_run_completed`). |
| [`common/plots.py`](file:///C:/Users/dell/OneDrive/Documents/ML-DS/common/plots.py) | Benchmark Plotting | Plotting routines for performance comparison, ratio sweeps, and ablation trends. |

---

### 2.2 Operational Scripts (`scripts/`)

| File | Description | Command Example |
| :--- | :--- | :--- |
| [`scripts/run_experiments.py`](file:///C:/Users/dell/OneDrive/Documents/ML-DS/scripts/run_experiments.py) | Main Benchmark Runner | `python scripts/run_experiments.py --dataset D15 --device cuda` |
| [`scripts/prepare_features.py`](file:///C:/Users/dell/OneDrive/Documents/ML-DS/scripts/prepare_features.py) | Feature Extraction Pipeline | `python scripts/prepare_features.py --dataset D12` |
| [`scripts/aggregate_results.py`](file:///C:/Users/dell/OneDrive/Documents/ML-DS/scripts/aggregate_results.py) | Aggregation & Stub Detector | `python scripts/aggregate_results.py` |
| [`scripts/validate_datasets.py`](file:///C:/Users/dell/OneDrive/Documents/ML-DS/scripts/validate_datasets.py) | Pre-flight Sanity Checks | `python scripts/validate_datasets.py` |
| [`scripts/validate_results.py`](file:///C:/Users/dell/OneDrive/Documents/ML-DS/scripts/validate_results.py) | Results Completeness Audit | `python scripts/validate_results.py` |
| [`scripts/audit_local_data.py`](file:///C:/Users/dell/OneDrive/Documents/ML-DS/scripts/audit_local_data.py) | Dataset Archive Scanner | `python scripts/audit_local_data.py` |

---

### 2.3 Verification & Tests (`tests/`)

| File | Description | Status |
| :--- | :--- | :--- |
| [`tests/test_methods_fidelity.py`](file:///C:/Users/dell/OneDrive/Documents/ML-DS/tests/test_methods_fidelity.py) | 56 automated unit fidelity tests verifying distinct losses, non-zero gradients, trained edge predictors (M09), cluster filtering (M18), ratio control, graph augmentation (M07, M10, M16), ReNode weights (M11), and leakage guards. | **56/56 Passed** |
| [`tests/test_benchmark_suite.py`](file:///C:/Users/dell/OneDrive/Documents/ML-DS/tests/test_benchmark_suite.py) | Integration suite checking data loading, graph construction, and full train-eval cycles. | Passing |

---

### 2.4 Documentation & Protocol (`docs/`)

- [`docs/method_audit_LAPTOP_C.md`](file:///C:/Users/dell/OneDrive/Documents/ML-DS/docs/method_audit_LAPTOP_C.md): Method status table for all 20 methods, proof references (`test_methods_fidelity.py`, `aggregate_results.py`), and mandatory disclosures (M02 ≡ M06, Block B ratio capping, transductive pooling on D13/D15, adapted implementations).
- [`docs/experiment_protocol_LAPTOP_C.md`](file:///C:/Users/dell/OneDrive/Documents/ML-DS/docs/experiment_protocol_LAPTOP_C.md): Full experiment protocol defining Blocks A, B, C, D sweeps across seeds 42, 43, 44.
- [`docs/audit_LAPTOP_C.md`](file:///C:/Users/dell/OneDrive/Documents/ML-DS/docs/audit_LAPTOP_C.md): Initial data integrity audit and hardware assignment documentation.

---

### 2.5 Prepared Feature Caches (`prepared/`)

Extracted using [`scripts/prepare_features.py`](file:///C:/Users/dell/OneDrive/Documents/ML-DS/scripts/prepare_features.py):
- `prepared/D11_features.npz`: 21,165 images $\times$ 576-d MobileNetV3-Small embeddings.
- `prepared/D12_features.npz`: 7,909 images $\times$ 576-d MobileNetV3-Small embeddings + patient barcode metadata.
- `prepared/D13_features.npz`: 7,200 images $\times$ 576-d MobileNetV3-Small embeddings.
- `prepared/D14_features.npz`: Preprocessing pipeline ready (train-fitted PCA(128)).
- D15 does not require pre-extraction (21 continuous tabular features scaled with train-only `StandardScaler` on the fly).

---

### 2.6 Progress Monitoring & Dashboard (`progress/laptop_C/`)

- [`progress/laptop_C/dashboard.html`](file:///C:/Users/dell/OneDrive/Documents/ML-DS/progress/laptop_C/dashboard.html): Interactive web monitoring dashboard.
  - *Usage:* Run `cd progress/laptop_C; python -m http.server 8000` and open `http://localhost:8000/dashboard.html` in your browser.
- [`progress/laptop_C/progress.csv`](file:///C:/Users/dell/OneDrive/Documents/ML-DS/progress/laptop_C/progress.csv): Incremental record of every finished run.
- [`progress/laptop_C/failures.csv`](file:///C:/Users/dell/OneDrive/Documents/ML-DS/progress/laptop_C/failures.csv): Crash and traceback log (currently 0 errors).

---

### 2.7 Results & Artifacts (`artifacts/laptop_C/`)

Organized hierarchically: `artifacts/laptop_C/<DATASET>/<BLOCK>/<RUN_KEY>.json`
- Each JSON contains: `run_key`, `dataset_id`, `block`, `method_id`, `method_name`, `seed`, `requested_setting`, `realized_ratio`, `realized_counts`, `selected_epoch`, `val_macro_f1`, `test_metrics`, `fingerprint`, `duration_seconds`.
- Aggregates:
  - [`artifacts/laptop_C/all_runs_summary.csv`](file:///C:/Users/dell/OneDrive/Documents/ML-DS/artifacts/laptop_C/all_runs_summary.csv)
  - [`artifacts/laptop_C/leaderboard_block_a.csv`](file:///C:/Users/dell/OneDrive/Documents/ML-DS/artifacts/laptop_C/leaderboard_block_a.csv)
  - [`artifacts/laptop_C/pivot_D15_Block_A.csv`](file:///C:/Users/dell/OneDrive/Documents/ML-DS/artifacts/laptop_C/pivot_D15_Block_A.csv)
  - [`artifacts/laptop_C/pivot_D15_Block_B.csv`](file:///C:/Users/dell/OneDrive/Documents/ML-DS/artifacts/laptop_C/pivot_D15_Block_B.csv)

---

## 3. Experimental Blocks Summary

- **Block A (Natural Baseline):** Evaluates all 20 methods on the raw natural class imbalance across 3 random seeds (42, 43, 44).
- **Block B (Controlled Imbalance Ratio Sweep):** Evaluates methods under controlled target imbalance ratios ($\rho \in \{5:1, 10:1, 20:1, 50:1, 100:1\}$). Caps the majority class to guarantee realized ratio matching.
- **Block C (Training Set Size Sweep):** Evaluates robustness with varying labeled training subsample fractions ($\text{fraction} \in \{0.10, 0.25, 0.50, 0.75, 1.00\}$).
- **Block D (Graph Density Sweep):** Evaluates sensitivity to graph structure by varying $k$-NN neighbor count ($k \in \{3, 5, 8, 12, 20\}$).

