"""
scripts/generate_data_manifest.py
Scans prepared/D##_features.npz for the datasets in configs/laptop.json and writes data_manifest_<laptop_id>.json
"""

import json
from pathlib import Path
import numpy as np

import sys
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))
from common.config import LAPTOP_ID, DATASET_LIST, PREPARED_DIR  # noqa: E402

OUT_FILE = ROOT_DIR / f"data_manifest_{LAPTOP_ID}.json"
DATASETS_INFO = DATASET_LIST


def main():
    manifest = {
        "laptop_id": LAPTOP_ID,
        "datasets": {}
    }

    for info in DATASETS_INFO:
        did = info["id"]
        npz_path = PREPARED_DIR / f"{did}_features.npz"
        if not npz_path.exists():
            manifest["datasets"][did] = {
                "name": info["name"],
                "modality": info["modality"],
                "status": "pending_extraction"
            }
            continue

        data = np.load(npz_path, allow_pickle=True)
        features = data["features"]
        labels = data["labels"]
        groups = data["groups"] if "groups" in data else None
        class_names = [str(c) for c in data["class_names"]] if "class_names" in data else []

        classes, counts = np.unique(labels, return_counts=True)
        imbalance_ratio = float(max(counts) / max(min(counts), 1))

        non_empty = [str(g) for g in groups if str(g) not in ('', '-1', 'None', 'nan')] if groups is not None else []
        has_groups = len(non_empty) > 0
        unique_groups = len(set(non_empty)) if has_groups else None

        manifest["datasets"][did] = {
            "name": info["name"],
            "modality": info["modality"],
            "status": "ready",
            "num_samples": int(len(features)),
            "feature_dim": int(features.shape[1]),
            "num_classes": int(len(classes)),
            "class_names": class_names,
            "class_counts": {str(c): int(cnt) for c, cnt in zip(classes, counts)},
            "natural_imbalance_ratio": round(imbalance_ratio, 2),
            "has_patient_groups": bool(has_groups),
            "unique_patient_groups": unique_groups
        }

    with open(OUT_FILE, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"Wrote data manifest to {OUT_FILE}")

if __name__ == "__main__":
    main()

