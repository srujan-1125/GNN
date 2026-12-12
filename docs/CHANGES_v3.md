# v1 → v3: issues found in the review and how they were fixed

Every item was confirmed against the v1 code or results (`artifacts/laptop_A_v1_archive/`) before it was fixed.
**v1 numbers must not be reported.**

## Data and evaluation

| # | v1 problem (evidence) | v3 fix | Where |
|---|---|---|---|
| 1 | 20 smoke-test runs (2 epochs) were aggregated into D05 Block A (80 rows instead of 60), inflating its std from ~1–2 to ~23 | aggregator skips `_smoke/` and `*archive*`; smoke runs use a separate progress file | `scripts/aggregate_results.py` |
| 2 | `best_epoch` / `best_val_score` were 0 in all 5,120 rows (aggregator read non-existent keys) | reads `selected_epoch`, `epochs_run`, `best_val_f1`; validation report flags anomalies | same |
| 3 | ODIR used patient-level N…O columns: 712 of 5,391 images (13%) labelled diseased although that eye's keywords say "normal fundus" | per-eye keyword labels; 5,973 single-category eyes | `common/odir_labels.py`, `prepare_features.py` |
| 4 | Near-duplicate images crossed the split (APTOS 45/733 test images, BUSI 7/156 had a cos > 0.99 twin outside test) and were linked directly in the k-NN graph | split groups = patient ∪ near-duplicate components | `common/data.py: build_split_groups` |
| 5 | One fixed split; the 3 seeds varied only the initialisation | 5 outer splits × 3 seeds = 15 runs per cell | `common/data.py: make_split_indices` |
| 6 | Block B confounded ratio with labeled-set size (D02: Natural 1,386 labeled vs 5:1 only 204) and produced identical settings (D05 20/50/100:1 all realized 21.4) | fixed labeled budget for every ratio, exponential long-tail profile, infeasible ratios skipped, realized ratio logged | `plan_block_b`, `apply_block_b_setting` |
| 7 | Block C shrank the whole graph incl. the test set, so it did not vary labeled data and its test sets changed per fraction | nested labeled fractions of the train pool; graph, val and test fixed | `apply_label_fraction` |
| 8 | 80 epochs: most D02–D04 runs selected epoch 72–79 (still improving); D01 runs selected epoch 1 (majority collapse) | ≤300 epochs + patience-50 early stopping | `common/methods.py: fit` |
| 9 | No tuning; one lr/wd for all methods | equal-budget tuning on split-0 validation, frozen config | `scripts/tune.py` |
| 10 | No non-graph baseline; balanced logistic regression matched most GNNs (e.g. APTOS 52.1 vs best GNN 52.5) | references B01–B03 in every block; Wilcoxon vs B03 | `methods.py`, `statistics.py` |
| 11 | No significance testing | Friedman + Nemenyi CD, Wilcoxon + Holm, bootstrap CIs | `scripts/statistics.py` |
| 12 | D01 test AUC 54–68 with MobileNetV3 features | DINOv2 ViT-S/14 backbone ablation (Block A) | `prepare_features.py --backbone` |

## Methods

See the table at the end of [methods.md](methods.md). Summary: M08–M11 now follow their published algorithms,
APPNP's training-blocking edge dropout is removed, M18 is no longer identical to M17, M19 uses CBST's per-class
thresholds, and M20 returns proper probabilities.

## Documentation and tests

* v1 docs described methods that were not in the code (e.g. "M04 Balanced Softmax", "M05 LDAM", "M13 GraphMixup",
  "M20 ImGAGN") and the v1 suite actually had 4 failing tests (95 passed), not "37/37 passing". The docs were
  replaced by `experiment_protocol.md` and `methods.md`, which match the code.
* The new suite (`tests/`) checks the protocol invariants that the review found broken: split disjointness and
  group isolation, duplicate grouping, Block B fixed budget, Block C nesting, aggregator exclusions, ODIR labels,
  test-label isolation (permuting test labels must not change any prediction), early stopping, M06 multiplicity,
  M08–M10 balancing, ReNode weight direction, GraphSMOTE edge-loss gradients, APPNP edge dropout, M17 ≠ M18.
* The project is now under git. The v1 code is commit `0c8ad7c`.
