# Experiment protocol (v3)

**Research question.** How do 20 class-imbalance methods for graph neural networks (M01–M20) behave on
medical image classification when images are nodes of a k-NN similarity graph, and how does that
behaviour change with (A) natural imbalance, (B) the imbalance ratio, (C) the amount of labeled data
and (D) the number of graph neighbours k?

Code: `common/data.py` (splits, graphs, Blocks B–D), `common/methods.py` (methods, training engine),
`scripts/run_experiments.py` (grid), `scripts/tune.py`, `scripts/aggregate_results.py`, `scripts/statistics.py`.

## 1. Datasets and labels

| ID | Dataset | Images used | Classes | Label definition | Split groups |
|---|---|---|---|---|---|
| D01 | NIH ChestX-ray14 | 79,280 | 6 | images whose `Finding Labels` is exactly one of: No Finding, Infiltration, Atelectasis, Effusion, Cardiomegaly, Hernia | patient ID ∪ near-duplicates |
| D02 | ODIR-5K | 5,973 eyes | 8 | **per-eye** diagnostic keywords mapped to N/D/G/C/A/H/M/O (`common/odir_labels.py`); eyes with >1 category dropped | patient ID ∪ near-duplicates |
| D03 | APTOS 2019 | 3,662 | 5 | DR grade 0–4 (`train.csv`) | near-duplicates (no patient IDs released) |
| D04 | PAD-UFES-20 | 2,298 | 6 | `diagnostic` (BCC, ACK, NEV, SEK, SCC, MEL) | patient ID ∪ near-duplicates |
| D05 | BUSI | 780 | 3 | folder label (benign / malignant / normal); masks excluded | near-duplicates (no patient IDs released) |

ODIR note: the N…O columns of `full_df.csv` are patient-level (identical for both eyes). Version 1 used
them, which labelled 712 healthy-keyword eyes as diseased. v3 labels each eye from its own keywords.

### Datasets on Laptop B

| ID | Dataset | Modality | Samples used | Classes | Label definition | Split groups |
|---|---|---|---|---|---|---|
| D06 | ISIC 2019 | Image | 25,331 | 8 | Ground truth diagnosis (MEL, NV, BCC, AK, BKL, DF, VASC, SCC); UNK/multi-label excluded | lesion ID ∪ near-duplicates (11,847 groups) |
| D07 | HyperKvasir | Image | 10,636 | 20 | Findings/anatomy classes with ≥ 20 samples; 3 rare classes dropped | near-duplicates (singleton images) |
| D08 | Knee Osteoarthritis | Image | 8,260 | 5 | Kellgren-Lawrence grade 0–4 (train, val, test merged; auto_test excluded) | participant ID ∪ near-duplicates (4,130 groups) |
| D09 | Alzheimer MRI | Image | Pending | 4 | CDR/dementia stage (NonDemented, VeryMildDemented, MildDemented, ModerateDemented) | subject ID ∪ near-duplicates (raw data missing) |
| D10 | Stroke Prediction | Tabular | 5,110 | 2 | Stroke occurrence (stroke 0/1, ratio 19.52:1); 3 imputed numeric + 7 one-hot features (24-d) | feature duplicate detection (no patient IDs) |

## 2. Features and graph

* **Main setting, image datasets:** frozen ImageNet MobileNetV3-Small, 224×224, 576-d pooled features, L2-normalised.
* **Tabular datasets** (`tabular_to_features` in `scripts/prepare_features.py`): numeric columns → median imputation
  (+ a missing-indicator column where values are missing) → z-score; categorical columns → one-hot (missing = own level);
  every column z-scored; rows L2-normalised. ID columns are never features.
* **Omics datasets** (`omics_to_features`): log-expression, genes with NaN dropped, 5,000 most variable genes,
  per-gene z-score, PCA to 256 components, rows L2-normalised.
* Tabular/omics preprocessing is unsupervised and fitted on all nodes, consistent with the transductive graph setting.
* Classes with < 20 samples (`min_class_size` in `configs/laptop.json`) are dropped in Stage 1 and reported.
* **Backbone ablation (Block A only):** frozen DINOv2 ViT-S/14, 384-d CLS token, L2-normalised (`--backbone dinov2_vits14`).
* **Graph:** symmetric cosine k-NN over all nodes (k = 8 unless Block D), computed in row chunks, with no N×N matrix.
  The setting is transductive: test nodes are in the graph, but their labels are never used.

## 3. Splits (5 outer splits)

* Split groups = connected components of "same patient/subject/lesion" **or** "duplicate". Duplicates are
  cosine ≥ 0.99 near-duplicates on the main image features (e.g. 149 pairs in APTOS, 18 in BUSI), or identical
  feature rows for tabular/omics data (`metadata.duplicate_detection`). Every backbone uses the same splits.
* `StratifiedGroupKFold(5, shuffle, seed 2026)`. Split *s*: **test** = fold *s*, **validation** = fold (*s*+1) mod 5,
  **train pool** = the other 3 folds (≈60%).
* Every test node is a test node in exactly one split. No group ever crosses train-pool / val / test.
* **Unlabeled nodes** = train-pool nodes that are not labeled in the current setting (used only by M17–M19).

## 4. Blocks

| Block | Varies | Labeled set (from the train pool) | Fixed |
|---|---|---|---|
| A | – (natural imbalance) | stratified 3/7 of the pool (≈25.7% of all nodes), fixed per split | graph k=8, val, test |
| B | imbalance ratio ρ ∈ {Natural, 5, 10, 20, 50, 100} | **fixed budget B** per dataset × split; exponential long-tail profile n_c ∝ ρ^(−rank_c/(C−1)) in natural frequency order; largest-remainder rounding so Σn_c = B exactly | graph, val, test, **total labeled count** |
| C | labeled fraction ∈ {5, 10, 20, 40, 60, 80}% of the pool | nested stratified subsets (natural proportions, ≥1 per class) | graph, val, test |
| D | k ∈ {3, 5, 8, 12, 20} | Block A labels | val, test |

Block B details. B is the largest budget that is ≤ the Block A labeled count and feasible for every kept ρ from
the pool. A ratio is dropped (reported as *infeasible*) if its smallest class would have < 3 nodes, so no two
settings are identical. "Natural" = the natural class proportions at the same budget B. Realized ratios
are logged per run (e.g. D05 50:1 is realized as 43:1 because the smallest class has only 4 nodes).

## 5. Training and model selection (all trainable methods)

* Full-batch Adam; hidden 128; dropout 0.5; up to **300 epochs** with **early stopping (patience 50)** on
  validation macro-F1; the best checkpoint is restored. The test split is evaluated once, after selection.
* Seeds 42, 43, 44 (Python, NumPy, PyTorch, CUDA). Grid = 5 splits × 3 seeds = **15 runs per cell**.
* **Tuning** (`scripts/tune.py`): split 0, seed 42, Block A, validation macro-F1 only.
  lr ∈ {1e-2, 5e-3} × weight decay ∈ {5e-4, 5e-5} × one method parameter (see `docs/methods.md`).
  The selected values are frozen in `configs/tuned_hparams.json` and used for every block, split and seed.
  Reporting note: split 0 tuning uses split 0's validation fold, never a test fold.

## 6. Metrics and statistics

* Primary: test **macro-F1**, averaged over the classes that occur in the evaluation fold (true or predicted).
  With few patient groups a rare class can be absent from a test fold. It is then not scored as F1 = 0, while
  predicting an absent class still counts as an error. Macro-recall averages over classes present in the fold. Also macro-recall (balanced accuracy), accuracy, weighted-F1, G-mean,
  per-class recall/F1 (incl. minimum-class recall), OvR ROC-AUC and PR-AUC.
* Per cell: mean ± std and 95% bootstrap CI over the 15 runs (`analysis_output/summary_Block_*.csv`).
* Block A: Friedman test over dataset × split units; average ranks with a Nemenyi critical-difference diagram;
  Wilcoxon signed-rank tests with Holm correction against M01 (does the imbalance method help?) and against
  B03 MLP + class-weighted CE (does the graph help?).
* Block B: slope of macro-F1 per decade of ρ; Block C: normalised area under the macro-F1-vs-fraction curve;
  Block D: macro-F1 range over k and edge homophily per k.

## 7. Reference baselines (not among the 20 methods)

B01 logistic regression (balanced weights, C chosen on validation), B02 MLP, B03 MLP + class-weighted CE.
They use the same features, labeled sets, splits and selection rule. They exist to measure the value of the graph.

## 8. Run order

```
python scripts/prepare_features.py --dataset all                      # Stage 1 (MobileNetV3)
python scripts/prepare_features.py --dataset all --backbone dinov2_vits14
python -m pytest tests -q
python scripts/run_experiments.py --smoke
python scripts/tune.py --dataset all
python scripts/run_experiments.py --dataset all --blocks A,B,C,D       # resumable
python scripts/run_experiments.py --dataset all --blocks A --backbone dinov2_vits14
python scripts/aggregate_results.py && python scripts/statistics.py
```

## 9. Three laptops, one protocol

The 15 datasets are split across Laptops A (D01–D05), B (D06–D10) and C (D11–D15). The code is identical on
all three. Only `configs/laptop.json` (laptop ID, dataset list) and the dataset preparers registered in
`scripts/prepare_features.py` (`PREPARERS`) differ. Every artifact must pass `scripts/validate_datasets.py`.

Combining results: copy each laptop's `artifacts/<laptop_id>/` folder into one project and run

```
python scripts/aggregate_results.py --artifacts-dir artifacts --analysis-dir analysis_output_all
python scripts/statistics.py --runs artifacts/all_runs_summary.csv --out analysis_output_all
```

Smoke runs and `*archive*` folders are skipped automatically. Dataset IDs are unique across laptops.
