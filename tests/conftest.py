"""Shared fixtures: a small synthetic imbalanced dataset written as a Stage 1 artifact."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import common.data as cdata  # noqa: E402

CLASS_SIZES = [300, 120, 60, 30]          # imbalance ratio 10
N_DUP = 10                                 # exact duplicate images injected


def _make_npz(path: Path, seed: int = 0):
    rng = np.random.RandomState(seed)
    centers = rng.normal(0, 1, size=(len(CLASS_SIZES), 32))
    X, y, groups = [], [], []
    pid = 0
    for c, n in enumerate(CLASS_SIZES):
        for i in range(n):
            X.append(centers[c] + rng.normal(0, 1.2, 32))
            y.append(c)
            groups.append(f"P{pid}")
            if i % 2 == 1:         # two images per patient
                pid += 1
        pid += 1
    X = np.array(X, dtype=np.float32)
    # inject exact duplicates under DIFFERENT patient ids (the leakage the grouping must catch)
    dup_src = rng.choice(len(X), N_DUP, replace=False)
    X = np.concatenate([X, X[dup_src]])
    y = np.concatenate([np.array(y), np.array(y)[dup_src]])
    groups = groups + [f"DUP{i}" for i in range(N_DUP)]
    X = X / np.linalg.norm(X, axis=1, keepdims=True)
    np.savez_compressed(path, features=X, labels=y.astype(np.int64), groups=np.array(groups, dtype=object),
                        class_names=np.array(["A", "B", "C", "D"]),
                        metadata=json.dumps({"dataset_name": "Synthetic"}))
    return dup_src


@pytest.fixture(scope="session")
def synth_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("prepared")
    dup_src = _make_npz(d / "D99_features.npz")
    return d, dup_src


@pytest.fixture()
def synth(synth_dir, monkeypatch):
    d, dup_src = synth_dir
    monkeypatch.setattr(cdata, "PREPARED_DIR", d)
    for cache in (cdata._RAW_CACHE, cdata._GRAPH_CACHE, cdata._GROUP_CACHE):
        for key in [k for k in cache if (k[0] if isinstance(k, tuple) else k) == "D99"]:
            del cache[key]
    return {"id": "d99_synth", "dup_src": dup_src}


def real_available(did: str) -> bool:
    return (ROOT / "prepared" / f"{did}_features.npz").exists()
