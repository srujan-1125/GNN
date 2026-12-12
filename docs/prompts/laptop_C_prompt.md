# Task for the Laptop C agent: migrate this laptop to benchmark protocol v3

You are working on **Laptop C** of a three-laptop research project: *a benchmark of 20 class-imbalance methods
for graph neural networks (M01–M20) on 15 medical datasets*. Each dataset becomes a k-NN graph whose nodes are
samples (images, table rows or tumour expression profiles). Laptop A holds D01–D05, Laptop B holds D06–D10, and
**this laptop holds D11–D15**. The experiments vary (A) natural imbalance, (B) the imbalance ratio, (C) the amount of
labeled data and (D) the number of graph neighbours k.

A review of Laptop A's version-1 code found serious problems (listed in §8). Laptop A has been fixed and
re-validated as **protocol v3**. Your job is to bring this laptop to exactly the same protocol, so that results from all
three laptops can be pooled in one paper. **The protocol must be identical across laptops.** Only the dataset
preparation (Stage 1) differs, because your datasets and folder structures differ. This laptop previously hit an
`IndexError` in the synthetic-node methods; v3 handles that centrally, so do not carry over any local workaround.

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
   expected below by more than ~5%. If the project's original task file (`antigravity_prompt_3laptops_15datasets.md`)
   defines a dataset's labels differently from §4, tell the user before choosing.

## 2. Set up the v3 code without losing anything

1. If this project folder is not a git repository, run `git init` and commit the current state as
   "Laptop C v1 snapshot before v3 migration" (code only; add raw data, `prepared/`, `artifacts/` and `progress/` to
   `.gitignore` first).
2. Move old results: `artifacts/laptop_C` → `artifacts/laptop_C_v1_archive`, `progress/laptop_C` →
   `progress/laptop_C_v1_archive`. Folders containing "archive" are never aggregated. Rename any existing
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
  "laptop_id": "laptop_C",
  "min_class_size": 20,
  "datasets": [
    {"id": "D15", "slug": "d15_thyroid",    "name": "Thyroid Disease (ANN)", "modality": "Tabular laboratory",   "feature_type": "tabular", "group_source": "none (exact duplicate rows grouped)"},
    {"id": "D13", "slug": "d13_braintumor", "name": "Brain Tumor MRI",       "modality": "Brain MRI",            "feature_type": "image",   "group_source": "none released (near-duplicate grouping)"},
    {"id": "D12", "slug": "d12_breakhis",   "name": "BreakHis",              "modality": "Breast histopathology", "feature_type": "image",  "group_source": "patient ID from file name"},
    {"id": "D14", "slug": "d14_tcga",       "name": "TCGA Pan-Cancer RNA-seq", "modality": "Gene expression",    "feature_type": "omics",   "group_source": "patient barcode (first 12 characters)"},
    {"id": "D11", "slug": "d11_covidcxr",   "name": "COVID-19 Radiography",  "modality": "Chest radiography",    "feature_type": "image",   "group_source": "none released (near-duplicate grouping)"}
  ]
}
```

List the datasets from smallest to largest node count; reorder after you know the real counts. Keep the IDs and slugs
exactly as above, because the slugs are used in file names and in the cross-laptop analysis. In `scripts/prepare_features.py`,
replace the `PREPARERS` entries for D01–D05 with D11–D15, and replace `LABEL_GROUP_SOURCES` with yours. You can delete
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
* **Tabular:** use `tabular_to_features(df, numeric_cols, categorical_cols)` and `save_artifact(..., feature_type="tabular",
  duplicate_detection="exact")`.
* **Omics:** use `omics_to_features(expr)` (5,000 most variable genes → z-score → PCA 256 → L2) and
  `save_artifact(..., feature_type="omics", duplicate_detection="exact")`. Put the returned info dict into the metadata.
* Merge any official train/val/test folders. This benchmark makes its own 5 grouped splits.
* Drop classes with fewer than 20 samples using `drop_small_classes(...)`, and record the dropped classes in the metadata.
* Every class must span **at least 5 patient groups**. The validator rejects classes that don't, because such a class can be
  missing from a training pool. Exclude masks, non-image files and corrupt files, and count them.

### D11 COVID-19 Radiography Database, image
* Files (verify): `COVID-19_Radiography_Dataset/{COVID,Normal,Lung_Opacity,Viral Pneumonia}/images/*.png`. Each class
  also has a `masks/` folder: **exclude every mask**, and use only the `images/` folders. There are also per-class
  metadata `.xlsx` files with the source URL of each image.
* Labels: COVID, Normal, Lung_Opacity, Viral Pneumonia. Expected counts (verify): 3,616 / 10,192 / 6,012 / 1,345
  (N = 21,165, ratio ≈ 7.6).
* No patient IDs, so groups = `""` (cosine near-duplicate grouping applies). Read the metadata files and store each
  image's **source** (e.g. RSNA, BIMCV, Kaggle pneumonia set) in the metadata as a per-class source count table. The classes
  come from different sources, so a model can learn the source instead of the disease. This is a documented
  limitation. Do not try to correct for it.
* Largest graph on this laptop (> 8,000 nodes). The code handles it in chunks automatically.

### D12 BreakHis (breast histopathology), image
* Files (verify): `BreaKHis_v1/histology_slides/breast/{benign,malignant}/SOB/<subtype>/<patient folder>/<40X|100X|200X|400X>/*.png`.
  File names look like `SOB_B_A-14-22549AB-40-001.png`: B/M = benign/malignant, the subtype code (A, F, PT, TA, DC, LC,
  MC, PC), patient ID `14-22549AB`, magnification, image number. Expected 7,909 images from 82 patients
  (benign 2,480, malignant 5,429).
* Groups = patient ID parsed from the file name (all magnifications of a patient stay in one group).
* **Labels:** the 8 subtypes would be more interesting for an imbalance study, but several subtypes come from only 3–4
  patients (e.g. adenosis, phyllodes tumour), and the validator requires ≥ 5 patients per class. Count patients per
  subtype first. If every subtype has ≥ 5 patients, use the 8 subtypes. Otherwise use the **binary benign/malignant
  label** (24 benign / 58 malignant patients). Report the patient counts and your choice to the user. All
  magnifications are pooled; magnification is not a feature.

### D13 Brain Tumor MRI, image
* Files (verify): `Training/` and `Testing/`, each with `glioma`, `meningioma`, `notumor`, `pituitary`. Merge them;
  N ≈ 7,023.
* No patient IDs, so groups = `""`. This dataset is known to contain exact and near-duplicate images, including some that
  appear in both `Training/` and `Testing/`. The cosine near-duplicate grouping handles this. Report the number of duplicate
  pairs found (it is printed in the split-group info by `common.data.build_split_groups`).
* It merges three sources, and the `notumor` class comes from a different source (Br35H) than the tumour classes.
  Record this as a known confound in the metadata.

### D14 TCGA Pan-Cancer RNA-seq, omics
* Expression matrix (verify): `EB++AdjustPANCAN_IlluminaHiSeq_RNASeqV2.geneExp.xena(.gz)` from the Xena PANCAN hub:
  genes × samples, tab-separated, first column = gene, values log2(norm + 1). It is large (~11k samples × 20k genes).
  Read it as float32 and transpose to samples × genes.
* Labels (**verify the file name**): the cancer type per sample is in the phenotype file on the same Xena cohort page,
  very likely `TCGA_phenotype_denseDataOnlyDownload.tsv(.gz)` with a `_primary_disease` column. If you cannot find it,
  stop and ask the user. Label = `_primary_disease` (about 33 cancer types).
* Keep **primary tumours only**: TCGA barcode characters 14–15 = `01` (and `03` = primary blood-derived cancer, for LAML).
  Drop all other sample types and report the counts. Group = patient barcode = first 12 characters. If a patient still has
  more than one primary sample, keep them all (same group).
* Features: `omics_to_features(expr)`. Drop classes with < 20 samples. Expected N ≈ 9–10k.
* The DINOv2 ablation does not apply. The notebook skips non-image datasets automatically.

### D15 Thyroid Disease (ANN version), tabular
* Files (verify): `ann-train.data` (3,772 rows) and `ann-test.data` (3,428 rows), whitespace-separated: 21 feature columns
  + 1 class column. Merge them (N = 7,200). If the files on this laptop have a different column count (UCI's web table
  lists 5 variables, while the KEEL copy lists 21), stop and report.
* Class codes 1, 2, 3. Check the meaning in the dataset's documentation (`ann-thyroid.names` or the UCI page). The usual
  meaning is 1 = hyperthyroid, 2 = hypothyroid (subnormal function), 3 = normal. Class names must follow the
  documentation. Expected strong imbalance (normal ≈ 92%).
* Features: per the documentation, the continuous columns (age and the hormone measurements) are numeric and the remaining
  columns are binary. Pass the continuous columns as `numeric_cols` and the binary ones as `categorical_cols` to
  `tabular_to_features`. Groups `""`, `duplicate_detection="exact"`. This dataset has many identical rows, which become
  one group each, so identical records never cross train/test. Report the number of duplicate pairs.

### Tests for your preparers
Add `tests/test_laptop_C_parsing.py` with unit tests for the pure parsing functions you write: the BreakHis file name →
(benign/malignant, subtype, patient ID), the TCGA barcode → sample type and patient ID, the COVID mask exclusion, and
the thyroid class-code mapping. Use small in-memory examples, as `tests/test_protocol.py` does for ODIR
(`common/odir_labels.py`). Put reusable parsing functions in a module such as `common/laptop_c_labels.py` so they can be tested.

## 5. Validate

1. `python scripts/prepare_features.py --dataset all` (MobileNetV3 main features for images; prepared features otherwise).
2. `python scripts/validate_datasets.py` must print **ALL DATASETS PASSED**. Include every WARNING in your report.
3. `python -m pytest tests -q`: all pass.
4. `python scripts/run_experiments.py --smoke`: 23/23 runs, 0 failures (writes only to `artifacts/laptop_C/_smoke/`).
   The smoke test uses the first dataset in `configs/laptop.json`.
5. End-to-end check on one image dataset and one non-image dataset, written outside the real results folder:
   `python scripts/run_experiments.py --dataset <slug> --splits 0 --seeds 42 --blocks A,B,C,D --epochs 60 --out-dir <temp folder>`,
   then `python scripts/statistics.py --runs <temp folder>/all_runs_summary.csv --out <temp folder>/analysis`.
   0 failures expected. Delete the temp folder afterwards.
6. Timing check on the largest dataset (COVID-19 Radiography): time one run of every method on split 0
   (`common.methods.run_experiment(mid, load_dataset("d11_covidcxr", 0), seed=42)`). Any method taking > 10 min per
   run must be reported to the user; do not change the method.
7. Regenerate: `python scripts/generate_notebooks.py`, `python scripts/make_train_notebook.py`,
   `python scripts/generate_data_manifest.py`.

## 6. Documentation, commit, report

* Update `README_LAPTOP_A.md` → rename it to `README_LAPTOP_C.md` and change the dataset table to D11–D15. Rewrite
  `HANDOFF.md` for this laptop. Add a "Datasets on Laptop C" table (label definition, groups, exclusions, counts, known
  confounds) to `docs/experiment_protocol.md` §1 **without changing any protocol text**.
* Commit: "Laptop C: migrate to protocol v3".
* **Report to the user**:
  (a) a table per dataset with N, classes and counts, imbalance ratio, number of groups, duplicate pairs, and
  dropped/excluded records with reasons;
  (b) every "verify" item from §4 and what you found, including the BreakHis label choice with patient counts per
  subtype, the TCGA phenotype file name and the thyroid column/class mapping;
  (c) validator warnings, the test count, smoke and end-to-end results;
  (d) per-method run times on COVID-19 Radiography and an estimate of the total sweep time;
  (e) anything you could not resolve.
  End with: "Ready to run `notebooks/00_Train_Everything.ipynb`."

## 7. After training (for the user's reference, not for you now)

The user copies `artifacts/laptop_C/` to the analysis machine. There, `scripts/aggregate_results.py --artifacts-dir artifacts`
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
