"""
common/laptop_b_labels.py
Reusable parsing logic for Laptop B datasets (D06, D07, D08, D10).
Extracts pure functions so they can be verified with unit tests without loading full datasets into memory.
"""

import re
from pathlib import Path
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# D06: ISIC 2019
# ---------------------------------------------------------------------------
ISIC_CLASSES = ["MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC"]
ISIC_CLASS_TO_IDX = {name: i for i, name in enumerate(ISIC_CLASSES)}

def parse_isic_labels(df_gt: pd.DataFrame, df_meta: pd.DataFrame = None) -> tuple[pd.DataFrame, dict]:
    """
    Parses ISIC 2019 ground truth one-hot labels.
    Expected columns: image, MEL, NV, BCC, AK, BKL, DF, VASC, SCC, UNK (optional).
    Enforces exactly one positive diagnosis per image. Drops UNK=1 if present.
    Merges lesion_id from df_meta if provided.
    """
    df = df_gt.copy()
    initial_count = len(df)
    
    # Drop UNK if present
    dropped_unk = 0
    if "UNK" in df.columns:
        unk_mask = df["UNK"] == 1
        dropped_unk = int(unk_mask.sum())
        df = df[~unk_mask].copy()

    # Verify exactly one diagnosis is active
    diag_sums = df[ISIC_CLASSES].sum(axis=1)
    valid_one_hot = (diag_sums == 1)
    dropped_invalid = int((~valid_one_hot).sum())
    df = df[valid_one_hot].copy()

    # Compute label integer
    labels = np.argmax(df[ISIC_CLASSES].to_numpy(), axis=1)
    df["label"] = labels
    df["class_name"] = [ISIC_CLASSES[l] for l in labels]

    # Merge metadata (lesion_id)
    if df_meta is not None:
        df = df.merge(df_meta[["image", "lesion_id"]], on="image", how="left")
        df["lesion_id"] = df["lesion_id"].fillna("").astype(str)
    else:
        df["lesion_id"] = ""

    stats = {
        "initial_count": initial_count,
        "dropped_unk": dropped_unk,
        "dropped_invalid_sum": dropped_invalid,
        "final_count": len(df)
    }
    return df, stats


# ---------------------------------------------------------------------------
# D07: HyperKvasir
# ---------------------------------------------------------------------------
def filter_hyperkvasir_classes(df_labels: pd.DataFrame, min_class_size: int = 20) -> tuple[pd.DataFrame, list[str], dict]:
    """
    Identifies and drops finding classes with fewer than min_class_size samples.
    Returns (filtered_df, kept_class_names, stats).
    """
    counts = df_labels["Finding"].value_counts()
    dropped_classes = counts[counts < min_class_size].to_dict()
    kept_classes = sorted([c for c, count in counts.items() if count >= min_class_size])
    
    df_filtered = df_labels[df_labels["Finding"].isin(kept_classes)].copy()
    class_to_idx = {name: i for i, name in enumerate(kept_classes)}
    df_filtered["label"] = df_filtered["Finding"].map(class_to_idx)
    
    stats = {
        "total_records": len(df_labels),
        "kept_records": len(df_filtered),
        "num_classes_initial": len(counts),
        "num_classes_kept": len(kept_classes),
        "dropped_classes": dropped_classes,
        "dropped_count": int(sum(dropped_classes.values()))
    }
    return df_filtered, kept_classes, stats


# ---------------------------------------------------------------------------
# D08: Knee Osteoarthritis
# ---------------------------------------------------------------------------
KNEE_CLASSES = ["KL0", "KL1", "KL2", "KL3", "KL4"]

def parse_knee_participant_id(filename: str) -> str:
    """
    Extracts participant ID from Knee Osteoarthritis radiograph filenames.
    Pattern: '<participant_id><L|R>.png' (e.g. '9001695R.png' -> '9001695').
    If filename does not match the standard bilateral pattern, returns filename stem.
    """
    stem = Path(filename).stem
    # Match participant ID ending in L or R (case-insensitive)
    match = re.match(r"^(\d+)[LRlr]$", stem)
    if match:
        return match.group(1)
    # Match any alphanumeric ID ending in L or R
    match = re.match(r"^(.+)[LRlr]$", stem)
    if match:
        return match.group(1)
    return stem


# ---------------------------------------------------------------------------
# D10: Stroke Prediction
# ---------------------------------------------------------------------------
STROKE_NUMERIC_COLS = ["age", "avg_glucose_level", "bmi"]
STROKE_CATEGORICAL_COLS = ["gender", "hypertension", "heart_disease", "ever_married",
                           "work_type", "Residence_type", "smoking_status"]
STROKE_CLASSES = ["No stroke", "Stroke"]

def parse_stroke_table(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, list[str], list[str]]:
    """
    Validates and splits stroke tabular data into clean features and target label.
    Drops the 'id' column.
    Returns (cleaned_df, labels, numeric_cols, categorical_cols).
    """
    df_clean = df.copy()
    if "id" in df_clean.columns:
        df_clean = df_clean.drop(columns=["id"])
    
    # Convert 'N/A' or invalid text in numeric columns to NaN
    for c in STROKE_NUMERIC_COLS:
        df_clean[c] = pd.to_numeric(df_clean[c], errors="coerce")

    labels = df_clean["stroke"].to_numpy(dtype=np.int64)
    return df_clean, labels, STROKE_NUMERIC_COLS, STROKE_CATEGORICAL_COLS

