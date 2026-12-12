# Task for the Laptop B agent: migrate this laptop to benchmark protocol v3

You are working on **Laptop B** of a three-laptop research project: *a benchmark of 20 class-imbalance methods
for graph neural networks (M01–M20) on 15 medical datasets*. Each dataset becomes a k-NN graph whose nodes are
samples (images or table rows). Laptop A holds D01–D05, **this laptop holds D06–D10**, and Laptop C holds D11–D15.
The experiments vary (A) natural imbalance, (B) the imbalance ratio, (C) the amount of labeled data and (D) the
number of graph neighbours k.

A review of Laptop A's version-1 code found serious problems (listed in §8). Laptop A has been fixed and
re-validated as **protocol v3**. Your job is to bring this laptop to exactly the same protocol, so that results from all
three laptops can be pooled in one paper. **The protocol must be identical across laptops.** Only the dataset
preparation (Stage 1) differs, because your datasets and folder structures differ.

You receive the fixed code as **`benchmark_v3_code.zip`** (the user will copy it to this laptop). It contains the full v3
code from Laptop A, with tests and documentation. Read `docs/experiment_protocol.md`, `docs/methods.md` and
`docs/CHANGES_v3.md` in that zip before you start.

---

## 1. Ground rules

1. **Do not modify the protocol.** Do not edit, re-implement or "improve" any of these:
   `common/data.py`, `common/methods.py`, `common/models.py`, `common/metrics.py`, `scripts/run_experiments.py`,
   `scripts/tune.py`, `scripts/aggregate_results.py`, `scripts/statistics.py`, `tests/`. If you believe something in
   them is wrong for your data, **stop and report it to the user**; do not patch it locally. A local change makes
   this laptop's results incomparable with the others.
2. You may change only: `configs/laptop.json`, the dataset preparers in `scripts/prepare_features.py` (plus their
   entries in `PREPARERS` and `LABEL_GROUP_SOURCES`), new tests for your label/group parsing, and the docs/README.
3. **Never delete data or old results.** Archive them (see §2).
4. **Do not guess file layouts.** Inspect the raw folders on this laptop and write the preparers for what is actually there.
   Where this prompt says "verify", check it against the files and report what you found.
5. **Do not start the long runs** (tuning, full sweep). Finish at "ready to run" (§6) and report to the user. The user
   starts training from `notebooks/00_Train_Everything.ipynb`.
6. Stop and ask the user if a label definition is ambiguous, a file is missing, or class counts differ from those
   expected below by more than ~5%.

## 2. Set up the v3 code without losing anything

1. If this project folder is not a git repository, run `git init` and commit the current state as
   "Laptop B v1 snapshot before v3 migration" (code only; add raw data, `prepared/`, `artifacts/` and `progress/` to
   `.gitignore` first).
2. Move old results: `artifacts/laptop_B` → `artifacts/laptop_B_v1_archive`, `progress/laptop_B` →
   `progress/laptop_B_v1_archive`. Folders containing "archive" are never aggregated. Rename any existing
   `prepared/*.npz` to `*_v1.npz` (they will be rebuilt).
3. Unzip `benchmark_v3_code.zip` into the project root, overwriting the old `common/`, `scripts/`, `tests/`, `docs/`,
   `notebooks/` and `configs/`. Delete the Laptop A-specific leftovers that came with it:
   `data_manifest_laptop_A.json`, `data_audit_summary.json`, `ML-DS_Results_Analysis_laptop_A.ipynb`,
   `notebooks/D0[1-5]_*.ipynb`, and `scripts/audit_local_data.py` (Laptop A's raw-data audit; write your own if useful).
4. Check the environment: Python ≥ 3.10, torch + CUDA, torch_geometric, scikit-learn, scipy, pandas, matplotlib,
   pytest, nbformat/nbclient, openpyxl. Then run `python -m pytest tests -q`. **All tests must pass before you change
   anything.** They use synthetic data plus Laptop A's APTOS file; the APTOS test is skipped automatically when that
   file is missing.

## 3. Configure this laptop

Edit `configs/laptop.json`:

```json
{
  "laptop_id": "laptop_B",
  "min_class_size": 20,
  "datasets": [
    {"id": "D10", "slug": "d10_stroke",    "name": "Stroke Prediction",  "modality": "Tabular clinical",       "feature_type": "tabular", "group_source": "none (exact duplicate rows grouped)"},
    {"id": "D09", "slug": "d09_alzheimer", "name": "Alzheimer MRI",      "modality": "Brain MRI slices",       "feature_type": "image",   "group_source": "none released (near-duplicate grouping)"},
    {"id": "D08", "slug": "d08_kneeoa",    "name": "Knee Osteoarthritis", "modality": "Knee radiograph",       "feature_type": "image",   "group_source": "participant ID from file name (verify)"},
    {"id": "D07", "slug": "d07_hyperkvasir","name": "HyperKvasir",       "modality": "GI endoscopy",           "feature_type": "image",   "group_source": "source video (verify)"},
    {"id": "D06", "slug": "d06_isic2019",  "name": "ISIC 2019",          "modality": "Dermoscopy",             "feature_type": "image",   "group_source": "lesion_id"}
  ]
}
```

List the datasets from smallest to largest node count; reorder after you know the real counts. Keep the IDs and slugs
exactly as above, because the slugs are used in file names and in the cross-laptop analysis. In `scripts/prepare_features.py`,
replace the `PREPARERS` entries for D01–D05 with D06–D10, and replace `LABEL_GROUP_SOURCES` with yours. You can delete
Laptop A's `prepare_d01`…`prepare_d05` functions or leave them unregistered.

## 4. Stage 1: write one preparer per dataset

**Artifact contract** (checked by `scripts/validate_datasets.py`). Each preparer writes `prepared/D##_features.npz`
through **`save_artifact(...)`**. Never call `np.savez` yourself. The artifact contains:
* `features` float32 [N, D], L2-normalised rows;
* `labels` int64, contiguous 0..C−1;
* `groups` (strings; `""` when the dataset has no patient/subject ID);
* `class_names`;
* `metadata`, which must include `dataset_id` and `dataset_name`. `save_artifact` adds `feature_type`, `feature_extractor`,
  `duplicate_detection`, `label_source` and `group_source`. Also record everything you excluded and why (counts per reason).

Rules shared by all datasets:
* **Images:** reuse `get_feature_extractor` + `extract_batches` exactly as Laptop A's preparers do (frozen MobileNetV3-Small,
  `--backbone dinov2_vits14` for the ablation). Grayscale is converted to RGB. Call `save_artifact(..., feature_type="image",
  duplicate_detection="cosine")`. **The node order must be deterministic** (sort records by file path), so that the DINOv2
  artifact has identical node order. The validator checks this.
* **Tabular:** use `tabular_to_features(df, numeric_cols, categorical_cols)` and
  `save_artifact(..., feature_type="tabular", duplicate_detection="exact")`. Never use an ID column as a feature.
* Merge any official train/val/test folders. This benchmark makes its own 5 grouped splits.
* Drop classes with fewer than 20 samples using `drop_small_classes(...)`, and record the dropped classes in the metadata.
* Exclude masks, non-image files and corrupt files, and count them.

### D06 ISIC 2019 (dermoscopy), image
* Files (verify): `ISIC_2019_Training_Input/*.jpg`, `ISIC_2019_Training_GroundTruth.csv` (one-hot columns
  MEL, NV, BCC, AK, BKL, DF, VASC, SCC, UNK), `ISIC_2019_Training_Metadata.csv` (columns incl. `image`, `lesion_id`).
  If the metadata file is missing, download it from the ISIC 2019 challenge page or ask the user.
* Label = argmax over the 8 diagnosis columns. Drop rows with UNK = 1 or not exactly one positive (report the count).
* Expected counts (verify): MEL 4,522, NV 12,875, BCC 3,323, AK 867, BKL 2,624, DF 239, VASC 253, SCC 628;
  N = 25,331, imbalance ratio ≈ 54.
* Groups = `lesion_id` (several images can show the same lesion). A missing lesion_id gives `""`.
* Largest graph on this laptop (> 8,000 nodes). The code handles it in chunks automatically.

### D07 HyperKvasir (GI endoscopy), labelled images, image
* Files (verify): `labeled-images/{lower-gi-tract,upper-gi-tract}/<category>/<finding>/*.jpg` and `image-labels.csv`.
* Label = the finding folder name (≈ 23 classes, 10,662 images). Several findings have fewer than 20 images: drop them with
  `drop_small_classes` and report which ones and how many images were dropped.
* Groups: the images were extracted from videos. If `image-labels.csv` (or another file) links each image to its source
  video, use the video ID as the group. **Verify.** If no such link exists, use `""` and report it as a leakage limitation.
  Near-duplicate grouping still applies.

### D08 Knee osteoarthritis (KL grade 0–4), image
* Files (verify): class folders `0`–`4` inside `train/`, `val/`, `test/`. Some copies also contain `auto_test/`.
  Merge train + val + test. Before including `auto_test/`, check by file hash whether it duplicates `test/`. Include
  only images that are not exact duplicates, and report what you found.
* Expected ≈ 8,260 images (count what you have). Labels = folder name 0–4 (class names "KL0".."KL4").
* Groups: file names may encode a participant ID plus side (e.g. `9001695R.png` → participant `9001695`). **Verify on the
  real file names.** If the pattern holds, group = participant ID, so both knees and all visits of a person stay
  together. If it doesn't, use `""` and report it.

### D09 Alzheimer MRI (4 classes), image
* Files (verify): `.../train/` and `.../test/`, each with `NonDemented`, `VeryMildDemented`, `MildDemented`,
  `ModerateDemented`. Merge them. Expected ≈ 6,400 images, with ModerateDemented ≈ 64 (ratio ≈ 50).
* No subject IDs exist. Consecutive slices of one person can end up in different folds. Use groups `""` (the cosine
  near-duplicate grouping catches only very similar slices). Write this limitation in the metadata and in the report.

### D10 Stroke Prediction, tabular
* File (verify): `healthcare-dataset-stroke-data.csv`, 5,110 rows. Label = `stroke` (class names "No stroke", "Stroke";
  ≈ 249 positives, ratio ≈ 19.5).
* Drop `id` (row identifier). Numeric: `age`, `avg_glucose_level`, `bmi` (the text "N/A" means missing). Binary/categorical:
  `gender`, `hypertension`, `heart_disease`, `ever_married`, `work_type`, `Residence_type`, `smoking_status` (keep
  "Unknown" as its own level).
* `tabular_to_features(df, ["age", "avg_glucose_level", "bmi"], ["gender", "hypertension", "heart_disease",
  "ever_married", "work_type", "Residence_type", "smoking_status"])`, groups `""`, `duplicate_detection="exact"`.
* The DINOv2 ablation does not apply. The notebook skips non-image datasets automatically.

### Tests for your preparers
Add `tests/test_laptop_B_parsing.py` with unit tests for the pure parsing functions you write: label parsing from the
ISIC one-hot, finding-folder → class, the knee file name → participant ID, and the stroke column handling. Use small
in-memory examples, as `tests/test_protocol.py` does for ODIR (`common/odir_labels.py`). Put reusable parsing
functions in a module such as `common/laptop_b_labels.py` so they can be tested.

## 5. Validate

1. `python scripts/prepare_features.py --dataset all` (MobileNetV3 main features).
2. `python scripts/validate_datasets.py` must print **ALL DATASETS PASSED**. It rejects any class that spans fewer than
   5 patient/subject/video groups, because such a class can be missing from a training pool. This is likely for some
   HyperKvasir findings if you group by video: drop those classes in Stage 1 (record them) rather than ungrouping. Include
   every WARNING in your report.
3. `python -m pytest tests -q`: all pass.
4. `python scripts/run_experiments.py --smoke`: 23/23 runs, 0 failures (writes only to `artifacts/laptop_B/_smoke/`).
5. End-to-end check on your smallest image dataset, written outside the real results folder:
   `python scripts/run_experiments.py --dataset <slug> --splits 0 --seeds 42 --blocks A,B,C,D --epochs 60 --out-dir <temp folder>`,
   then `python scripts/statistics.py --runs <temp folder>/all_runs_summary.csv --out <temp folder>/analysis`.
   0 failures expected. Delete the temp folder afterwards.
6. Timing check on the largest dataset (ISIC): time one run of every method on split 0
   (`common.methods.run_experiment(mid, load_dataset("d06_isic2019", 0), seed=42)`). Any method taking > 10 min per
   run must be reported to the user; do not change the method.
7. Regenerate: `python scripts/generate_notebooks.py`, `python scripts/make_train_notebook.py`,
   `python scripts/generate_data_manifest.py`.

## 6. Documentation, commit, report

* Update `README_LAPTOP_A.md` → rename it to `README_LAPTOP_B.md` and change the dataset table to D06–D10. Rewrite
  `HANDOFF.md` for this laptop. Add a "Datasets on Laptop B" table (label definition, groups, exclusions, counts) to
  `docs/experiment_protocol.md` §1 **without changing any protocol text**.
* Commit: "Laptop B: migrate to protocol v3".
* **Report to the user**:
  (a) a table per dataset with N, classes and counts, imbalance ratio, number of groups, near-duplicate pairs, and
  dropped/excluded records with reasons;
  (b) every "verify" item from §4 and what you found;
  (c) validator warnings, the test count, smoke and end-to-end results;
  (d) per-method run times on ISIC and an estimate of the total sweep time;
  (e) anything you could not resolve.
  End with: "Ready to run `notebooks/00_Train_Everything.ipynb`."

## 7. After training (for the user's reference, not for you now)

The user copies `artifacts/laptop_B/` to the analysis machine. There, `scripts/aggregate_results.py --artifacts-dir artifacts`
pools all laptops (see `docs/experiment_protocol.md` §9).

## 8. What was wrong in v1 (check that none of it survives here)

Smoke runs were mixed into the results. The best-epoch columns were always 0. Labels were patient-level where
image-level labels were needed (ODIR). Near-duplicate images crossed train/test. There was only one data split.
Block B (imbalance ratio) changed the number of labeled nodes together with the ratio and produced duplicate
settings. Block C shrank the whole graph instead of the labeled set. Training was too short (80 epochs, no early
stopping) and nothing was tuned. There was no non-graph baseline and no significance testing. Several methods did not
match their papers: GraphSMOTE's edge generator was unused, GraphENS was a plain mixup, ReNode's weighting was
reversed, APPNP could not train, and M18 was identical to M17. The documentation described methods that did not exist.
v3 fixes all of this centrally. Your v1 code on this laptop is replaced by the v3 code, so do not port any v1 logic back.
