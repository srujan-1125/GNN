"""
tests/test_laptop_B_parsing.py
Unit tests for Laptop B parsing logic (D06, D07, D08, D10).
"""

import numpy as np
import pandas as pd
import pytest

from common.laptop_b_labels import (
    parse_isic_labels,
    filter_hyperkvasir_classes,
    parse_knee_participant_id,
    parse_stroke_table,
    ISIC_CLASSES,
    STROKE_NUMERIC_COLS,
    STROKE_CATEGORICAL_COLS
)

# 1. Test ISIC 2019 parsing
def test_isic_parsing():
    # Synthetic ground truth
    df_gt = pd.DataFrame({
        "image": ["ISIC_001", "ISIC_002", "ISIC_003", "ISIC_004", "ISIC_005"],
        "MEL":  [1, 0, 0, 0, 0],
        "NV":   [0, 1, 0, 0, 0],
        "BCC":  [0, 0, 1, 0, 0],
        "AK":   [0, 0, 0, 0, 0],
        "BKL":  [0, 0, 0, 0, 0],
        "DF":   [0, 0, 0, 0, 0],
        "VASC": [0, 0, 0, 0, 0],
        "SCC":  [0, 0, 0, 1, 0],
        "UNK":  [0, 0, 0, 0, 1], # Should be dropped
    })
    df_meta = pd.DataFrame({
        "image": ["ISIC_001", "ISIC_002", "ISIC_003", "ISIC_004", "ISIC_005"],
        "lesion_id": ["L_01", "L_02", "L_01", "L_03", "L_04"]
    })

    df_out, stats = parse_isic_labels(df_gt, df_meta)
    assert len(df_out) == 4, "UNK row must be dropped"
    assert stats["dropped_unk"] == 1
    assert list(df_out["label"]) == [0, 1, 2, 7] # MEL=0, NV=1, BCC=2, SCC=7
    assert list(df_out["lesion_id"]) == ["L_01", "L_02", "L_01", "L_03"]


# 2. Test HyperKvasir class filtering (< min_class_size)
def test_hyperkvasir_filtering():
    data = []
    # Class A: 30 samples (kept)
    data.extend([{"Finding": "class_a"}] * 30)
    # Class B: 25 samples (kept)
    data.extend([{"Finding": "class_b"}] * 25)
    # Class C: 5 samples (dropped because < 20)
    data.extend([{"Finding": "class_c"}] * 5)
    
    df_labels = pd.DataFrame(data)
    df_filtered, kept_classes, stats = filter_hyperkvasir_classes(df_labels, min_class_size=20)
    
    assert set(kept_classes) == {"class_a", "class_b"}
    assert len(df_filtered) == 55
    assert stats["dropped_count"] == 5
    assert "class_c" in stats["dropped_classes"]
    assert set(df_filtered["label"].unique()) == {0, 1}


# 3. Test Knee Osteoarthritis participant ID extraction
def test_knee_participant_id_parsing():
    cases = [
        ("9003175L.png", "9003175"),
        ("9003175R.png", "9003175"),
        ("9001695r.png", "9001695"),
        ("9001695l.png", "9001695"),
        ("patient_123R.png", "patient_123"),
        ("singleton_knee.png", "singleton_knee")
    ]
    for filename, expected_id in cases:
        extracted = parse_knee_participant_id(filename)
        assert extracted == expected_id, f"Failed for {filename}: expected {expected_id}, got {extracted}"


# 4. Test Stroke table cleaning & column split
def test_stroke_table_parsing():
    df_raw = pd.DataFrame({
        "id": [101, 102, 103],
        "gender": ["Male", "Female", "Female"],
        "age": [67.0, 61.0, 80.0],
        "hypertension": [0, 0, 0],
        "heart_disease": [1, 0, 1],
        "ever_married": ["Yes", "Yes", "Yes"],
        "work_type": ["Private", "Self-employed", "Private"],
        "Residence_type": ["Urban", "Rural", "Rural"],
        "avg_glucose_level": [228.69, 202.21, 105.92],
        "bmi": ["36.6", "N/A", "32.5"],
        "smoking_status": ["formerly smoked", "never smoked", "never smoked"],
        "stroke": [1, 1, 0]
    })
    
    df_clean, labels, num_cols, cat_cols = parse_stroke_table(df_raw)
    assert "id" not in df_clean.columns, "id must be excluded"
    assert num_cols == STROKE_NUMERIC_COLS
    assert cat_cols == STROKE_CATEGORICAL_COLS
    assert np.isnan(df_clean["bmi"].iloc[1]), "N/A string in bmi must be converted to NaN"
    assert np.array_equal(labels, np.array([1, 1, 0]))

