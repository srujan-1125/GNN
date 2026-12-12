"""
scripts/prepare_features.py
Stage 1: Feature Extraction Pipeline for Laptop B (Medical Datasets D06-D10).
Generates standard uniform artifacts: prepared/D##_features.npz
with keys: 'features' (N, D) float32, 'labels' (N,) int64, 'groups' (N,) str,
plus 'class_names' and JSON 'metadata'.

Contract:
- Images: Frozen MobileNetV3-Small -> 576-d L2-normalized embeddings (224x224 RGB ImageNet normalized).
  Ablation: DINOv2 ViT-S/14 -> 384-d L2-normalized embeddings.
- Tabular: Imputation + z-score + one-hot + L2-normalized rows.
- Deterministic node order (sorted by file path).
"""

import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from torchvision.models import MobileNet_V3_Small_Weights

# Ensure root is in python path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from common.laptop_b_labels import (
    parse_isic_labels,
    filter_hyperkvasir_classes,
    parse_knee_participant_id,
    parse_stroke_table,
    ISIC_CLASSES,
    KNEE_CLASSES,
    STROKE_CLASSES
)

PREPARED_DIR = Path("prepared")
PREPARED_DIR.mkdir(parents=True, exist_ok=True)

BACKBONE = "mobilenetv3"
BACKBONE_SUFFIX = {"mobilenetv3": "", "dinov2_vits14": "_dinov2"}


def out_path(dataset_id: str) -> Path:
    return PREPARED_DIR / f"{dataset_id}_features{BACKBONE_SUFFIX[BACKBONE]}.npz"


# ---------------------------------------------------------------------------
# Label & Group Sources per dataset (Contract for validate_datasets.py)
# ---------------------------------------------------------------------------
LABEL_GROUP_SOURCES = {
    "D06": ("ISIC 2019 GroundTruth 8 diagnosis classes (MEL, NV, BCC, AK, BKL, DF, VASC, SCC)", "lesion_id"),
    "D07": ("finding folder (20 classes >= 20 samples)", "near-duplicates only (no video ID released)"),
    "D08": ("folder 0-4 (KL grades 0-4)", "participant ID from filename"),
    "D09": ("folder name (NonDemented, VeryMildDemented, MildDemented, ModerateDemented)", "none released - near-duplicate grouping only"),
    "D10": ("healthcare-dataset-stroke-data.csv 'stroke' column", "none (exact duplicate rows grouped)"),
}

FEATURE_EXTRACTORS = {
    "mobilenetv3": "torchvision MobileNetV3-Small ImageNet (frozen), 224px, 576-d pooled, L2-normalised",
    "dinov2_vits14": "DINOv2 ViT-S/14 (frozen), 224px, 384-d CLS token, L2-normalised",
}


def save_artifact(out_file, features, labels, groups, class_names, meta, feature_type="image",
                  duplicate_detection="cosine"):
    did = meta["dataset_id"]
    label_source, group_source = LABEL_GROUP_SOURCES.get(did, ("", ""))
    meta = {
        "feature_type": feature_type,
        "feature_extractor": FEATURE_EXTRACTORS.get(BACKBONE, BACKBONE) if feature_type == "image" else "tabular_standard_scaling",
        "duplicate_detection": duplicate_detection,
        "label_source": label_source,
        "group_source": group_source,
        **meta
    }
    np.savez_compressed(
        out_file,
        features=np.asarray(features, dtype=np.float32),
        labels=np.asarray(labels, dtype=np.int64),
        groups=np.asarray(groups, dtype=object),
        class_names=np.array(class_names),
        metadata=json.dumps(meta)
    )
    print(f"[{did}] Saved artifact to {out_file} (N={len(features)}, D={features.shape[1]}, classes={len(class_names)})")


def get_feature_extractor(device: torch.device):
    """Returns frozen feature extractor model and transforms."""
    if BACKBONE == "mobilenetv3":
        weights = MobileNet_V3_Small_Weights.DEFAULT
        model = models.mobilenet_v3_small(weights=weights)
        model.classifier = nn.Identity()  # 576-dim output
        transform = weights.transforms()
    elif BACKBONE == "dinov2_vits14":
        from torchvision import transforms as T
        model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")
        transform = T.Compose([
            T.Resize(256, interpolation=T.InterpolationMode.BICUBIC),
            T.CenterCrop(224),
            T.ToTensor(),
            T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ])
    else:
        raise ValueError(f"Unknown backbone {BACKBONE}")
    model = model.to(device)
    model.eval()
    for param in model.parameters():
        param.requires_grad = False
    return model, transform


def extract_batches(image_generator, model, transform, device, batch_size=64, total_count=None):
    """Extracts L2-normalized embeddings in batches from image generator."""
    embeddings_list, labels_list, groups_list = [], [], []
    skipped_count = 0
    t0 = time.time()

    batch_imgs, batch_labels, batch_groups = [], [], []
    count = 0

    for item in image_generator:
        img_path, label, group_id = item
        try:
            with Image.open(img_path) as img:
                if img.mode != "RGB":
                    img = img.convert("RGB")
                tensor_img = transform(img)
            batch_imgs.append(tensor_img)
            batch_labels.append(label)
            batch_groups.append(str(group_id) if group_id is not None else "")
            count += 1
        except Exception as e:
            skipped_count += 1
            continue

        if len(batch_imgs) >= batch_size:
            batch_tensor = torch.stack(batch_imgs).to(device)
            with torch.no_grad():
                feats = model(batch_tensor)
                feats = F.normalize(feats, p=2, dim=-1)
                embeddings_list.append(feats.cpu().numpy())
            labels_list.extend(batch_labels)
            groups_list.extend(batch_groups)
            batch_imgs, batch_labels, batch_groups = [], [], []

            if total_count and count % (batch_size * 20) == 0:
                elapsed = time.time() - t0
                rate = count / max(elapsed, 1e-4)
                print(f"  Processed {count}/{total_count} ({count/total_count*100:.1f}%) @ {rate:.1f} img/s")

    # Flush remainder
    if len(batch_imgs) > 0:
        batch_tensor = torch.stack(batch_imgs).to(device)
        with torch.no_grad():
            feats = model(batch_tensor)
            feats = F.normalize(feats, p=2, dim=-1)
            embeddings_list.append(feats.cpu().numpy())
        labels_list.extend(batch_labels)
        groups_list.extend(batch_groups)

    if not embeddings_list:
        raise ValueError("No valid features extracted!")

    features_all = np.concatenate(embeddings_list, axis=0).astype(np.float32)
    labels_all = np.array(labels_list, dtype=np.int64)
    groups_all = np.array(groups_list, dtype=object)

    elapsed_total = time.time() - t0
    stats = {
        "num_extracted": len(features_all),
        "num_skipped": skipped_count,
        "elapsed_seconds": round(elapsed_total, 2),
        "extraction_rate": round(len(features_all) / max(elapsed_total, 1e-4), 1)
    }
    return features_all, labels_all, groups_all, stats


# ---------------------------------------------------------------------------
# Tabular & Class utilities
# ---------------------------------------------------------------------------
def tabular_to_features(df: pd.DataFrame, numeric_cols: list[str], categorical_cols: list[str]) -> tuple[np.ndarray, list[str]]:
    """
    Standard tabular encoder: median imputation + missing indicator + z-score for numeric;
    one-hot encoding for categorical. Result is L2-normalized row-wise.
    """
    parts, names = [], []
    for c in numeric_cols:
        v = pd.to_numeric(df[c], errors="coerce").astype(float)
        if v.isna().any():
            parts.append(v.isna().astype(float).to_numpy()[:, None])
            names.append(f"{c}__missing")
            v = v.fillna(v.median())
        sd = v.std(ddof=0)
        parts.append(((v - v.mean()) / (sd if sd > 0 else 1.0)).to_numpy()[:, None])
        names.append(c)
    for c in categorical_cols:
        oh = pd.get_dummies(df[c].astype(str).fillna("missing"), prefix=c, dtype=float)
        parts.append(oh.to_numpy())
        names.extend(oh.columns.tolist())
    X = np.concatenate(parts, axis=1).astype(np.float32)
    mu, sd = X.mean(0), X.std(0)
    X = (X - mu) / np.where(sd > 0, sd, 1.0)
    X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    return X.astype(np.float32), names


def drop_small_classes(labels: np.ndarray, class_names: list[str], min_size: int) -> tuple[np.ndarray, np.ndarray, list[str], dict]:
    """Removes classes with < min_size samples and re-indexes labels to contiguous 0..C'-1."""
    counts = np.bincount(labels, minlength=len(class_names))
    kept = [c for c in range(len(class_names)) if counts[c] >= min_size]
    dropped = {class_names[c]: int(counts[c]) for c in range(len(class_names)) if counts[c] < min_size}
    remap = {old: new for new, old in enumerate(kept)}
    keep_mask = np.isin(labels, kept)
    new_labels = np.array([remap[int(l)] for l in labels[keep_mask]], dtype=np.int64)
    return keep_mask, new_labels, [class_names[c] for c in kept], dropped


# ---------------------------------------------------------------------------
# Preparers for Laptop B: D10, D08, D07, D06, D09
# ---------------------------------------------------------------------------

def prepare_d10(root_dir: Path, device: torch.device, batch_size: int = 32, force: bool = False):
    """D10 Stroke Prediction (Tabular)."""
    out_file = out_path("D10")
    if out_file.exists() and not force:
        print(f"[D10 Stroke] Already exists at {out_file}. Skipping.")
        return out_file

    print("\n" + "=" * 70)
    print("[D10 Stroke] Starting Stage 1 Feature Preparation")
    print("=" * 70)

    # Locate CSV
    csv_paths = list(root_dir.glob("**/healthcare-dataset-stroke-data.csv"))
    if not csv_paths:
        raise FileNotFoundError(f"healthcare-dataset-stroke-data.csv not found in {root_dir}")
    csv_path = csv_paths[0]

    df = pd.read_csv(csv_path)
    clean_df, labels, num_cols, cat_cols = parse_stroke_table(df)
    features, feature_names = tabular_to_features(clean_df, num_cols, cat_cols)
    groups = np.array([""] * len(features), dtype=object)

    class_counts = {
        "No stroke": int((labels == 0).sum()),
        "Stroke": int((labels == 1).sum())
    }
    meta = {
        "dataset_id": "D10",
        "dataset_name": "Stroke Prediction",
        "num_samples": len(features),
        "num_features": features.shape[1],
        "feature_columns": feature_names,
        "class_counts": class_counts,
        "dropped_records": {"id_column_excluded": 1}
    }
    save_artifact(out_file, features, labels, groups, STROKE_CLASSES, meta, feature_type="tabular", duplicate_detection="exact")
    return out_file


def prepare_d08(root_dir: Path, device: torch.device, batch_size: int = 64, force: bool = False):
    """D08 Knee Osteoarthritis (KL grade 0-4, Image)."""
    out_file = out_path("D08")
    if out_file.exists() and not force:
        print(f"[D08 Knee OA] Already exists at {out_file}. Skipping.")
        return out_file

    print("\n" + "=" * 70)
    print(f"[D08 Knee OA] Starting Stage 1 Feature Extraction ({BACKBONE})")
    print("=" * 70)

    # Locate knee directories
    candidate_roots = [
        root_dir / "archive (2)",
        root_dir / "knee_oa",
        root_dir
    ]
    knee_dir = None
    for cand in candidate_roots:
        if (cand / "train").exists() and (cand / "test").exists():
            knee_dir = cand
            break
    if knee_dir is None:
        raise FileNotFoundError(f"Knee Osteoarthritis train/test directories not found under {root_dir}")

    # Collect images across train, val, test (deterministic sort)
    splits = ["train", "val", "test"]
    records = []
    for s in splits:
        s_dir = knee_dir / s
        if not s_dir.exists():
            continue
        for class_idx in range(5):
            c_dir = s_dir / str(class_idx)
            if not c_dir.exists():
                continue
            for img_p in sorted(c_dir.glob("*.png")):
                part_id = parse_knee_participant_id(img_p.name)
                records.append((img_p, class_idx, part_id))

    records.sort(key=lambda x: str(x[0]))
    print(f"[D08 Knee OA] Found {len(records)} images across {splits}.")

    model, transform = get_feature_extractor(device)
    features, labels, groups, stats = extract_batches(
        records, model, transform, device, batch_size=batch_size, total_count=len(records)
    )

    class_counts = {KNEE_CLASSES[c]: int((labels == c).sum()) for c in range(len(KNEE_CLASSES))}
    unique_groups = len(set(groups))
    meta = {
        "dataset_id": "D08",
        "dataset_name": "Knee Osteoarthritis",
        "num_samples": len(features),
        "class_counts": class_counts,
        "unique_participant_groups": unique_groups,
        "splits_merged": splits,
        "extraction_stats": stats,
        "dropped_records": {"auto_test_excluded": 1526}
    }
    save_artifact(out_file, features, labels, groups, KNEE_CLASSES, meta, feature_type="image", duplicate_detection="cosine")
    return out_file


def prepare_d07(root_dir: Path, device: torch.device, batch_size: int = 64, force: bool = False):
    """D07 HyperKvasir (GI endoscopy, Image)."""
    out_file = out_path("D07")
    if out_file.exists() and not force:
        print(f"[D07 HyperKvasir] Already exists at {out_file}. Skipping.")
        return out_file

    print("\n" + "=" * 70)
    print(f"[D07 HyperKvasir] Starting Stage 1 Feature Extraction ({BACKBONE})")
    print("=" * 70)

    # Locate image-labels.csv and images
    csv_paths = list(root_dir.glob("**/image-labels.csv"))
    if not csv_paths:
        raise FileNotFoundError(f"image-labels.csv not found under {root_dir}")
    csv_path = csv_paths[0]
    base_dir = csv_path.parent

    df_labels = pd.read_csv(csv_path)
    df_filtered, kept_classes, drop_stats = filter_hyperkvasir_classes(df_labels, min_class_size=20)
    print(f"[D07 HyperKvasir] Kept {len(kept_classes)} classes >= 20 samples; dropped {drop_stats['dropped_classes']}.")

    # Map image paths by filename stem
    all_jpgs = {p.stem: p for p in base_dir.glob("*/*/*/*.jpg")}
    records = []
    missing_files = 0
    for _, row in df_filtered.iterrows():
        stem = row["Video file"]
        if stem in all_jpgs:
            records.append((all_jpgs[stem], int(row["label"]), ""))
        else:
            missing_files += 1

    records.sort(key=lambda x: str(x[0]))
    print(f"[D07 HyperKvasir] Successfully mapped {len(records)} images (missing={missing_files}).")

    model, transform = get_feature_extractor(device)
    features, labels, groups, stats = extract_batches(
        records, model, transform, device, batch_size=batch_size, total_count=len(records)
    )

    class_counts = {kept_classes[c]: int((labels == c).sum()) for c in range(len(kept_classes))}
    meta = {
        "dataset_id": "D07",
        "dataset_name": "HyperKvasir",
        "num_samples": len(features),
        "class_counts": class_counts,
        "dropped_classes_under_20": drop_stats["dropped_classes"],
        "extraction_stats": stats,
        "dropped_records": {"missing_images": missing_files, **drop_stats["dropped_classes"]}
    }
    save_artifact(out_file, features, labels, groups, kept_classes, meta, feature_type="image", duplicate_detection="cosine")
    return out_file


def prepare_d06(root_dir: Path, device: torch.device, batch_size: int = 64, force: bool = False):
    """D06 ISIC 2019 (Dermoscopy, Image)."""
    out_file = out_path("D06")
    if out_file.exists() and not force:
        print(f"[D06 ISIC 2019] Already exists at {out_file}. Skipping.")
        return out_file

    print("\n" + "=" * 70)
    print(f"[D06 ISIC 2019] Starting Stage 1 Feature Extraction ({BACKBONE})")
    print("=" * 70)

    gt_paths = list(root_dir.glob("**/ISIC_2019_Training_GroundTruth.csv"))
    if not gt_paths:
        raise FileNotFoundError(f"ISIC_2019_Training_GroundTruth.csv not found in {root_dir}")
    gt_path = gt_paths[0]

    meta_paths = list(root_dir.glob("**/ISIC_2019_Training_Metadata.csv"))
    df_meta = pd.read_csv(meta_paths[0]) if meta_paths else None

    df_gt = pd.read_csv(gt_path)
    df_parsed, parse_stats = parse_isic_labels(df_gt, df_meta)

    # Search for images directory
    img_candidates = [
        root_dir / "ISIC_2019_Training_Input" / "ISIC_2019_Training_Input",
        root_dir / "ISIC_2019_Training_Input",
        root_dir / "ISIC_2019"
    ]
    img_dir = None
    for cand in img_candidates:
        if cand.exists() and len(list(cand.glob("*.jpg"))) > 1000:
            img_dir = cand
            break
    if img_dir is None:
        raise FileNotFoundError(f"ISIC 2019 image directory not found in {img_candidates}")

    records = []
    missing_count = 0
    for _, row in df_parsed.iterrows():
        img_name = row["image"]
        img_p = img_dir / f"{img_name}.jpg"
        if img_p.exists():
            records.append((img_p, int(row["label"]), str(row.get("lesion_id", ""))))
        else:
            missing_count += 1

    records.sort(key=lambda x: str(x[0]))
    print(f"[D06 ISIC 2019] Found {len(records)} valid images (missing={missing_count}).")

    model, transform = get_feature_extractor(device)
    features, labels, groups, stats = extract_batches(
        records, model, transform, device, batch_size=batch_size, total_count=len(records)
    )

    class_counts = {ISIC_CLASSES[c]: int((labels == c).sum()) for c in range(len(ISIC_CLASSES))}
    meta = {
        "dataset_id": "D06",
        "dataset_name": "ISIC 2019",
        "num_samples": len(features),
        "class_counts": class_counts,
        "unique_lesion_groups": len(set(groups[groups != ""])),
        "extraction_stats": stats,
        "dropped_records": {"missing_images": missing_count, "dropped_unk": parse_stats["dropped_unk"]}
    }
    save_artifact(out_file, features, labels, groups, ISIC_CLASSES, meta, feature_type="image", duplicate_detection="cosine")
    return out_file


def prepare_d09(root_dir: Path, device: torch.device, batch_size: int = 64, force: bool = False):
    """D09 Alzheimer MRI (Brain MRI, Image)."""
    out_file = out_path("D09")
    if out_file.exists() and not force:
        print(f"[D09 Alzheimer MRI] Already exists at {out_file}. Skipping.")
        return out_file

    print("\n" + "=" * 70)
    print(f"[D09 Alzheimer MRI] Checking Stage 1 Feature Extraction ({BACKBONE})")
    print("=" * 70)

    # Search for Alzheimer MRI folder
    candidates = [
        root_dir / "alzheimer",
        root_dir / "Alzheimer_MRI",
        root_dir / "archive (4)",
        root_dir / "dataset" / "alzheimer"
    ]
    alz_dir = None
    for cand in candidates:
        if cand.exists() and ((cand / "train").exists() or (cand / "NonDemented").exists()):
            alz_dir = cand
            break

    if alz_dir is None:
        raise FileNotFoundError(
            "D09 Alzheimer MRI dataset folder not found!\n"
            "To include D09, extract the raw Alzheimer MRI dataset into 'alzheimer/' with train/ and test/ folders "
            "containing class subfolders: NonDemented, VeryMildDemented, MildDemented, ModerateDemented."
        )

    class_names = ["NonDemented", "VeryMildDemented", "MildDemented", "ModerateDemented"]
    class_to_idx = {name: i for i, name in enumerate(class_names)}

    records = []
    # Search for train/test splits or direct class folders
    subfolders = ["train", "test"] if (alz_dir / "train").exists() else ["."]
    for sub in subfolders:
        sub_p = alz_dir / sub if sub != "." else alz_dir
        for c_name in class_names:
            c_p = sub_p / c_name
            if c_p.exists():
                for img_p in c_p.glob("*.jpg"):
                    records.append((img_p, class_to_idx[c_name], ""))

    records.sort(key=lambda x: str(x[0]))
    print(f"[D09 Alzheimer MRI] Found {len(records)} images across classes: {class_names}.")

    model, transform = get_feature_extractor(device)
    features, labels, groups, stats = extract_batches(
        records, model, transform, device, batch_size=batch_size, total_count=len(records)
    )

    class_counts = {class_names[c]: int((labels == c).sum()) for c in range(len(class_names))}
    meta = {
        "dataset_id": "D09",
        "dataset_name": "Alzheimer MRI",
        "num_samples": len(features),
        "class_counts": class_counts,
        "extraction_stats": stats,
        "dropped_records": {}
    }
    save_artifact(out_file, features, labels, groups, class_names, meta, feature_type="image", duplicate_detection="cosine")
    return out_file


# ---------------------------------------------------------------------------
# Registry for Laptop B
# ---------------------------------------------------------------------------
PREPARERS = {
    "D06": prepare_d06,
    "D07": prepare_d07,
    "D08": prepare_d08,
    "D09": prepare_d09,
    "D10": prepare_d10,
}


def main():
    from common.config import DATASET_LIST, LAPTOP_ID
    parser = argparse.ArgumentParser(description="Stage 1: feature extraction / preparation (Laptop B)")
    parser.add_argument("--dataset", type=str, default="all",
                        help="dataset ID (e.g. D10) or 'all' = every dataset in configs/laptop.json")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--data-dir", type=str, default=".", help="root directory containing the raw datasets")
    parser.add_argument("--backbone", type=str, default="mobilenetv3", choices=list(BACKBONE_SUFFIX),
                        help="image feature extractor (mobilenetv3 = main setting; dinov2_vits14 = ablation)")
    parser.add_argument("--force", action="store_true", help="re-extract even if the artifact exists")
    args = parser.parse_args()

    global BACKBONE
    BACKBONE = args.backbone
    device = torch.device(args.device)
    root_dir = Path(args.data_dir).resolve()
    print(f"Stage 1 ({LAPTOP_ID}): device={device}, root={root_dir}, backbone={BACKBONE}")

    order = [d["id"] for d in DATASET_LIST] if args.dataset.lower() == "all" else [args.dataset.upper()]
    for did in order:
        if did not in PREPARERS:
            raise SystemExit(f"No preparer registered for {did}. Add prepare_{did.lower()} to PREPARERS.")
        PREPARERS[did](root_dir, device, batch_size=args.batch_size, force=args.force)
    print("Stage 1 completed successfully.")


if __name__ == "__main__":
    main()
