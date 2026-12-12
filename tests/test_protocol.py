"""Protocol invariants: splits, leakage, Block B/C sampling, ODIR labels, aggregation."""

import json

import numpy as np
import pandas as pd
import pytest
import torch

from common import data as cdata
from common.data import (load_dataset, plan_block_b, apply_block_b_setting, apply_label_fraction,
                         rebuild_knn_graph, N_SPLITS, BLOCK_B_MIN_CLASS_COUNT)
from common.odir_labels import eye_label, CLASS_NAMES


# ----------------------------------------------------------------- splits
def test_splits_disjoint_and_cover(synth):
    test_union = np.zeros(0, dtype=int)
    for s in range(N_SPLITS):
        d = load_dataset(synth["id"], split_id=s)
        pool, val, test = d.pool_mask, d.val_mask, d.test_mask
        assert not (pool & val).any() and not (pool & test).any() and not (val & test).any()
        assert int((pool | val | test).sum()) == d.num_nodes
        test_union = np.union1d(test_union, torch.where(test)[0].numpy())
    assert len(test_union) == d.num_nodes  # every node is a test node exactly once over the 5 splits


def test_groups_never_cross_partitions(synth):
    for s in range(N_SPLITS):
        d = load_dataset(synth["id"], split_id=s)
        g = d.groups
        parts = [set(g[m.numpy()]) for m in (d.pool_mask, d.val_mask, d.test_mask)]
        assert not (parts[0] & parts[1]) and not (parts[0] & parts[2]) and not (parts[1] & parts[2])


def test_near_duplicates_share_a_group(synth):
    d = load_dataset(synth["id"], split_id=0)
    n_orig = d.num_nodes - len(synth["dup_src"])
    for i, src in enumerate(synth["dup_src"]):
        assert d.groups[src] == d.groups[n_orig + i]
    assert d.split_group_info["num_duplicate_pairs"] >= len(synth["dup_src"])


def test_block_a_labeled_subset_of_pool(synth):
    d = load_dataset(synth["id"], split_id=1)
    assert not (d.train_mask & ~d.pool_mask).any()
    assert torch.equal(d.unlabeled_mask, d.pool_mask & ~d.train_mask)
    assert set(d.y[d.train_mask].tolist()) == set(range(d.num_classes))


# ----------------------------------------------------------------- Block B
def test_block_b_fixed_budget_and_no_duplicate_settings(synth):
    d = load_dataset(synth["id"], split_id=0)
    plan = plan_block_b(d)
    sums = {s: sum(c) for s, c in plan["settings"].items()}
    assert len(set(sums.values())) == 1, sums                       # identical labeled budget
    assert plan["budget"] <= int(d.train_mask.sum())                 # never more labels than Block A
    vectors = [tuple(c) for c in plan["settings"].values()]
    assert len(vectors) == len(set(vectors))                         # no duplicated settings
    for s, c in plan["settings"].items():
        if s != "Natural":
            assert min(c) >= BLOCK_B_MIN_CLASS_COUNT


def test_block_b_ratio_monotone_and_eval_untouched(synth):
    d = load_dataset(synth["id"], split_id=0)
    plan = plan_block_b(d)
    realized = []
    for s in [s for s in plan["settings"] if s != "Natural"]:
        db, info = apply_block_b_setting(d, s, plan, seed=42)
        assert torch.equal(db.val_mask, d.val_mask) and torch.equal(db.test_mask, d.test_mask)
        assert not (db.train_mask & ~d.pool_mask).any()
        assert int(db.train_mask.sum()) == plan["budget"]
        realized.append(info["realized_ratio"])
    assert realized == sorted(realized)


# ----------------------------------------------------------------- Block C
def test_block_c_nested_and_eval_untouched(synth):
    d = load_dataset(synth["id"], split_id=2)
    prev = None
    for f in [0.05, 0.1, 0.2, 0.4, 0.6, 0.8]:
        dc, info = apply_label_fraction(d, f, seed=43)
        assert torch.equal(dc.val_mask, d.val_mask) and torch.equal(dc.test_mask, d.test_mask)
        assert torch.equal(dc.edge_index, d.edge_index)
        cur = set(torch.where(dc.train_mask)[0].tolist())
        assert len(set(dc.y[dc.train_mask].tolist())) == d.num_classes
        if prev is not None:
            assert prev <= cur
        prev = cur


def test_block_d_changes_only_graph(synth):
    d = load_dataset(synth["id"], split_id=0)
    d3 = rebuild_knn_graph(d, 3)
    assert d3.edge_index.size(1) < d.edge_index.size(1)
    assert torch.equal(d3.train_mask, d.train_mask) and torch.equal(d3.test_mask, d.test_mask)


# ----------------------------------------------------------------- ODIR labels
@pytest.mark.parametrize("kw,expected", [
    ("normal fundus", "Normal"),
    ("normal fundus，lens dust", "Normal"),
    ("moderate non proliferative retinopathy", "Diabetes"),
    ("hypertensive retinopathy", "Hypertension"),
    ("dry age-related macular degeneration", "AMD"),
    ("pathological myopia", "Myopia"),
    ("suspected glaucoma", "Glaucoma"),
    ("epiretinal membrane", "Other"),
    ("cataract", "Cataract"),
])
def test_odir_eye_label(kw, expected):
    idx, reason = eye_label(kw)
    assert reason == "ok" and CLASS_NAMES[idx] == expected


def test_odir_rejects_multi_and_non_fundus():
    assert eye_label("cataract，moderate non proliferative retinopathy")[1] == "multi_category"
    assert eye_label("no fundus image")[1] == "rejected"
    assert eye_label("lens dust")[1] == "no_category"


# ----------------------------------------------------------------- aggregation
def _fake_run(path, split, smoke=False):
    rec = {"fingerprint": f"fp{split}{smoke}",
           "config": {"dataset": "d05_busi", "block": "Block_A", "setting": "Natural", "split": split, "seed": 42,
                      "method_id": "M01", "backbone": "main", "protocol": "v3"},
           "metrics": {"macro_f1": 10.0 if smoke else 70.0, "macro_recall": 1, "accuracy": 1,
                       "per_class_recall": {"a": 50.0, "b": 90.0}, "selected_epoch": 5, "epochs_run": 55},
           "setting_info": {}}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rec))


def test_aggregator_excludes_smoke_and_archive(tmp_path):
    from scripts.aggregate_results import aggregate_all_runs
    _fake_run(tmp_path / "main" / "D05" / "Block_A" / "a.json", 0)
    _fake_run(tmp_path / "_smoke" / "D05" / "Block_A" / "b.json", 0, smoke=True)
    _fake_run(tmp_path / "old_archive" / "D05" / "Block_A" / "c.json", 1, smoke=True)
    df = aggregate_all_runs(tmp_path)
    assert len(df) == 1 and df.macro_f1.iloc[0] == 70.0
    assert df.selected_epoch.iloc[0] == 5 and df.min_class_recall.iloc[0] == 50.0


def test_exact_duplicate_mode_for_tabular(tmp_path, monkeypatch):
    """Tabular/omics artifacts group only identical rows (cosine-near rows of different patients stay apart)."""
    rng = np.random.RandomState(1)
    X = rng.normal(size=(200, 6)).astype(np.float32)
    X[150] = X[3]                       # exact duplicate row
    X[151] = X[4] + 0.01                # nearly identical (cosine > 0.99) but not equal -> must NOT be grouped
    X = X / np.linalg.norm(X, axis=1, keepdims=True)
    y = np.repeat(np.arange(4), 50)
    np.savez_compressed(tmp_path / "D98_features.npz", features=X, labels=y.astype(np.int64),
                        groups=np.array([""] * 200, dtype=object), class_names=np.array(list("abcd")),
                        metadata=json.dumps({"duplicate_detection": "exact"}))
    monkeypatch.setattr(cdata, "PREPARED_DIR", tmp_path)
    for cache in (cdata._RAW_CACHE, cdata._GRAPH_CACHE, cdata._GROUP_CACHE):
        for key in [k for k in cache if (k[0] if isinstance(k, tuple) else k) == "D98"]:
            del cache[key]
    groups, info = cdata.build_split_groups("d98_tab")
    assert groups[150] == groups[3]
    assert groups[151] != groups[4]
    assert info["duplicate_detection"] == "exact" and info["num_duplicate_pairs"] == 1


def test_macro_f1_ignores_classes_absent_from_test_fold():
    from common.metrics import compute_metrics
    y_true = np.array([0, 0, 1, 1])
    perfect = compute_metrics(y_true, y_true.copy(), num_classes=3)        # class 2 absent and never predicted
    assert perfect["macro_f1"] == 100.0 and perfect["macro_recall"] == 100.0
    wrong = compute_metrics(y_true, np.array([0, 0, 1, 2]), num_classes=3)  # predicting the absent class counts
    assert wrong["macro_f1"] < 100.0
