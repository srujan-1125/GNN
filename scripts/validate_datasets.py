"""
scripts/validate_datasets.py
Stage 1 validation gate. Checks every dataset listed in configs/laptop.json against the shared
artifact contract (identical on all laptops):

  prepared/D##_features.npz with
    features     float32 [N, D], finite, L2-normalised rows (mean norm 1 +- 0.05)
    labels       int64   [N], contiguous 0..C-1, every class >= min_class_size (configs/laptop.json)
    groups       str     [N]  patient / subject / lesion IDs ("" when the dataset releases none)
    class_names  str     [C]
    metadata     JSON with dataset_id, dataset_name, feature_type, feature_extractor, duplicate_detection,
                 label_source, group_source, and the counts of dropped/excluded records

Also checks the DINOv2 ablation file (prepared/D##_features_dinov2.npz) when present: same N and labels.
Exit code 0 = all passed.
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))
from common.config import DATASET_LIST, MIN_CLASS_SIZE, PREPARED_DIR, LAPTOP_ID  # noqa: E402

REQUIRED_META = ["dataset_id", "dataset_name", "feature_type", "feature_extractor", "duplicate_detection",
                 "label_source", "group_source"]


def validate(spec: dict) -> tuple[list[str], list[str], dict]:
    did = spec["id"]
    path = PREPARED_DIR / f"{did}_features.npz"
    errors, warnings, info = [], [], {}
    if not path.exists():
        return [f"missing {path} - run: python scripts/prepare_features.py --dataset {did}"], [], info
    z = np.load(path, allow_pickle=True)
    for key in ["features", "labels", "groups", "class_names", "metadata"]:
        if key not in z.files:
            errors.append(f"missing key '{key}'")
    if errors:
        return errors, warnings, info
    X, y, g = z["features"], z["labels"], z["groups"]
    names = [str(c) for c in z["class_names"]]
    meta = json.loads(str(z["metadata"]))
    N, D = X.shape if X.ndim == 2 else (len(X), -1)
    info.update(N=N, D=D, classes=names)
    if X.ndim != 2:
        errors.append(f"features must be 2-D, got {X.shape}")
    if X.dtype != np.float32:
        errors.append(f"features dtype must be float32, got {X.dtype}")
    if not np.isfinite(X).all():
        errors.append("features contain NaN/Inf")
    norm = float(np.linalg.norm(X, axis=1).mean())
    if abs(norm - 1.0) > 0.05:
        errors.append(f"features not L2-normalised (mean norm {norm:.3f})")
    if len(y) != N or len(g) != N:
        errors.append(f"length mismatch: features {N}, labels {len(y)}, groups {len(g)}")
    if not np.issubdtype(y.dtype, np.integer):
        errors.append(f"labels must be integers, got {y.dtype}")
    counts = np.bincount(y, minlength=len(names))
    info["class_counts"] = dict(zip(names, counts.tolist()))
    if set(np.unique(y).tolist()) != set(range(len(names))):
        errors.append(f"labels must be contiguous 0..{len(names) - 1} and match class_names")
    small = [n for n, c in zip(names, counts) if c < MIN_CLASS_SIZE]
    if small:
        errors.append(f"classes below min_class_size={MIN_CLASS_SIZE}: {small} (drop them in Stage 1)")
    info["imbalance_ratio"] = round(float(counts.max() / max(counts.min(), 1)), 2)
    real_groups = [x for x in g if str(x) not in ("", "-1", "None", "nan")]
    info["groups"] = len(set(map(str, real_groups))) if real_groups else "none (near-duplicate grouping only)"
    if real_groups and len(real_groups) != N:
        warnings.append(f"{N - len(real_groups)} nodes have no group ID (they become singleton groups)")
    if real_groups:
        g_str = np.array([str(x) for x in g])
        for c, name in enumerate(names):
            n_groups = len(set(g_str[y == c]))
            if n_groups < 5:
                errors.append(f"class '{name}' spans only {n_groups} patient/subject groups (< 5): with 5 grouped folds "
                              f"it can be missing from a training pool. Drop this class or use a coarser label.")
    missing_meta = [k for k in REQUIRED_META if k not in meta]
    if missing_meta:
        errors.append(f"metadata missing keys {missing_meta}")
    if meta.get("duplicate_detection") not in ("cosine", "exact", "none"):
        errors.append("metadata.duplicate_detection must be cosine|exact|none")
    if meta.get("feature_type") != spec.get("feature_type", "image"):
        errors.append(f"metadata.feature_type={meta.get('feature_type')} but configs/laptop.json says "
                      f"{spec.get('feature_type')}")
    if len(np.unique(y)) * 5 > N:
        errors.append("too few samples for 5-fold splits")

    abl = PREPARED_DIR / f"{did}_features_dinov2.npz"
    if abl.exists():
        za = np.load(abl, allow_pickle=True)
        if len(za["labels"]) != N or not np.array_equal(za["labels"], y):
            errors.append("DINOv2 artifact has different nodes/labels than the main artifact (node order must match)")
    return errors, warnings, info


def main():
    print("=" * 80 + f"\nSTAGE 1 VALIDATION - {LAPTOP_ID}\n" + "=" * 80)
    ok = True
    for spec in DATASET_LIST:
        errors, warnings, info = validate(spec)
        status = "PASSED" if not errors else "FAILED"
        print(f"\n[{status}] {spec['id']} {spec['name']}")
        for k, v in info.items():
            print(f"  {k}: {v}")
        for w in warnings:
            print(f"  WARNING: {w}")
        for e in errors:
            print(f"  ERROR: {e}")
        ok &= not errors
    print("\n" + ("ALL DATASETS PASSED" if ok else "VALIDATION FAILED - fix the errors above"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
