# Handoff — Laptop B (Protocol v3)

**State (2026-11-01):**
- Migrated codebase strictly to **Benchmark Protocol v3** matching Laptop A.
- Feature extraction completed and verified for all available assigned datasets:
  - D10 Stroke Prediction (5,110 samples, 24-d, 2 classes)
  - D08 Knee Osteoarthritis (8,260 samples, 576-d, 5 classes, 4,130 participant groups)
  - D07 HyperKvasir (10,636 samples, 576-d, 20 classes, 3 rare classes <20 dropped)
  - D06 ISIC 2019 (25,331 samples, 576-d, 8 classes, 11,847 lesion groups)
  - D09 Alzheimer MRI: Preparer implemented; blocked pending raw folder `alzheimer/`
- Verification Gates:
  - `python scripts/validate_datasets.py` -> **ALL DATASETS PASSED**
  - `python -m pytest tests -q` -> **62 passed, 1 skipped (APTOS), 0 failures**
  - `python scripts/run_experiments.py --smoke` -> **23/23 runs, 0 failures**
  - End-to-end check on D08 (`--epochs 20` Blocks A, B, C, D) -> **414/414 runs, 0 failures**
  - `scripts/statistics.py` on e2e results -> **0 errors, all statistics & figures generated**
- All notebooks generated: `00_Train_Everything.ipynb`, per-dataset exploration notebooks, and `06_Cross_Dataset_Summary.ipynb`.

## Next steps, in order

The simplest route is to run **`notebooks/00_Train_Everything.ipynb`** top to bottom. It executes steps 1–5 below:

1. `python scripts/tune.py --dataset all` writes `configs/tuned_hparams.json`. Commit that file. It defines the hyperparameters of every later run; changing it changes run fingerprints, so those runs are redone.
2. `python scripts/run_experiments.py --dataset d10_stroke,d08_kneeoa,d07_hyperkvasir --blocks A,B,C,D`
3. `python scripts/run_experiments.py --dataset d06_isic2019 --blocks A,B,C,D` (longest sweep; fully resumable).
4. `python scripts/prepare_features.py --dataset all --backbone dinov2_vits14`, then  
   `python scripts/run_experiments.py --dataset all --blocks A --backbone dinov2_vits14` (image datasets only).
5. `python scripts/aggregate_results.py && python scripts/statistics.py`, then open  
   `notebooks/06_Cross_Dataset_Summary.ipynb`.

Check after the sweep: `artifacts/laptop_B/results_validation_report.json` should show `duplicate_cells: 0`,
`invalid_macro_f1: 0`, `trainable_runs_with_selected_epoch_0: 0`, and 15 runs per cell. `progress/laptop_B/failures.csv`
should contain only its header.

See `README_LAPTOP_B.md` for commands and `docs/` for protocol and method details.
