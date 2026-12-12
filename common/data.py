"""
common/data.py
Data loading, graph construction, split generation and the controlled sampling
protocols for the Medical GNN Class-Imbalance Benchmark (protocol v3).

Protocol summary
----------------
* Features come from Stage 1 (`prepared/D##_features[_<backbone>].npz`).
* A symmetric cosine k-NN graph is built over ALL nodes (transductive setting;
  no labels are used to build it). Large graphs are built in chunks so an
  N x N matrix is never materialised.
* Split groups = union of patient IDs (where available) and near-duplicate
  image clusters (cosine >= 0.99 in feature space), so neither the same patient
  nor the same / near-identical image can appear on both sides of a split.
* 5 outer splits: StratifiedGroupKFold(5); split s uses fold s as TEST and fold
  (s+1) % 5 as VALIDATION; the remaining 3 folds form the TRAIN POOL.
* Labeled nodes are drawn from the train pool; every pool node that is not
  labeled is part of `unlabeled_mask` (used by semi-supervised methods only).
    - Block A: stratified 3/7 of the pool (fixed per split).
    - Block B: fixed labeled budget, long-tailed class profile with ratio rho.
    - Block C: nested stratified labeled fractions of the pool.
    - Block D: Block A labels, graph rebuilt with a different k.
* Validation and test masks are never modified by any sampling procedure.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.utils import to_undirected, coalesce
from sklearn.model_selection import StratifiedGroupKFold

ROOT_DIR = Path(__file__).resolve().parent.parent
PREPARED_DIR = ROOT_DIR / "prepared"
SPARSE_NODE_THRESHOLD = 8000
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SPLIT_SEED = 2026
N_SPLITS = 5
BLOCK_A_LABEL_FRACTION = 3.0 / 7.0
DUPLICATE_COS_THRESHOLD = 0.99
BLOCK_B_MIN_CLASS_COUNT = 3

BACKBONES = {
    "main": "",                 # main features: prepared/D##_features.npz (MobileNetV3 for images; tabular/omics features otherwise)
    "dinov2_vits14": "_dinov2",  # ablation:     prepared/D##_features_dinov2.npz
}

# In-process caches (graphs and groups are split-independent)
_RAW_CACHE: dict = {}
_GRAPH_CACHE: dict = {}
_GROUP_CACHE: dict = {}


# ---------------------------------------------------------------------------
# 1. Identifiers and raw artifact loading
# ---------------------------------------------------------------------------
def canonical_dataset_id(dataset_id: str) -> str:
    """'d05_busi' / 'D5' / 'd05' -> 'D05'."""
    s = str(dataset_id).strip().split("_")[0].upper()
    if not s.startswith("D"):
        raise ValueError(f"Unrecognised dataset id: {dataset_id}")
    return f"D{int(s[1:]):02d}"


def resolve_npz_path(dataset_id: str, backbone: str = "main") -> Path:
    did = canonical_dataset_id(dataset_id)
    if backbone not in BACKBONES:
        raise ValueError(f"Unknown backbone {backbone}; valid: {list(BACKBONES)}")
    path = PREPARED_DIR / f"{did}_features{BACKBONES[backbone]}.npz"
    if not path.exists():
        flag = "" if backbone == "main" else f" --backbone {backbone}"
        raise FileNotFoundError(
            f"Missing prepared artifact {path}.\n"
            f"Run Stage 1 first:  python scripts/prepare_features.py --dataset {did}{flag}"
        )
    return path


def load_raw(dataset_id: str, backbone: str = "main") -> dict:
    key = (canonical_dataset_id(dataset_id), backbone)
    if key in _RAW_CACHE:
        return _RAW_CACHE[key]
    npz = np.load(resolve_npz_path(dataset_id, backbone), allow_pickle=True)
    features = npz["features"].astype(np.float32)
    labels = npz["labels"].astype(np.int64)
    groups = npz["groups"] if "groups" in npz.files else None
    class_names = [str(c) for c in npz["class_names"]] if "class_names" in npz.files else None
    meta = json.loads(str(npz["metadata"])) if "metadata" in npz.files else {}
    num_classes = int(len(class_names)) if class_names else int(labels.max() + 1)
    if class_names is None:
        class_names = [f"Class_{i}" for i in range(num_classes)]
    raw = {
        "dataset_id": key[0],
        "backbone": backbone,
        "x": torch.from_numpy(features),
        "y": torch.from_numpy(labels),
        "groups": groups,
        "class_names": class_names,
        "num_classes": num_classes,
        "meta": meta,
    }
    _RAW_CACHE[key] = raw
    return raw


# ---------------------------------------------------------------------------
# 2. Scale-guarded k-NN graph and near-duplicate detection
# ---------------------------------------------------------------------------
def build_knn_graph_chunked(features: torch.Tensor, k: int = 8, chunk_size: int = 4000,
                            device: torch.device = DEV) -> torch.Tensor:
    """Symmetric cosine k-NN graph, computed in row chunks (never N x N). Returns CPU edge_index."""
    N = features.size(0)
    feats = F.normalize(features.to(device), p=2, dim=-1)
    k_actual = min(k, N - 1)
    edge_list = []
    with torch.no_grad():
        for start in range(0, N, chunk_size):
            end = min(start + chunk_size, N)
            sim = feats[start:end] @ feats.T
            sim[torch.arange(end - start, device=device), torch.arange(start, end, device=device)] = -1e9
            _, topk = sim.topk(k_actual, dim=-1)
            src = torch.arange(start, end, device=device).unsqueeze(1).expand_as(topk).reshape(-1)
            edge_list.append(torch.stack([src, topk.reshape(-1)], dim=0).cpu())
    edges = torch.cat(edge_list, dim=1)
    edges = to_undirected(edges, num_nodes=N)
    return coalesce(edges, num_nodes=N)


def get_knn_graph(dataset_id: str, k: int = 8, backbone: str = "main") -> torch.Tensor:
    key = (canonical_dataset_id(dataset_id), backbone, int(k))
    if key not in _GRAPH_CACHE:
        _GRAPH_CACHE[key] = build_knn_graph_chunked(load_raw(dataset_id, backbone)["x"], k=k)
    return _GRAPH_CACHE[key]


class _UnionFind:
    def __init__(self, n: int):
        self.parent = np.arange(n)

    def find(self, a: int) -> int:
        root = a
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[a] != root:
            self.parent[a], a = root, self.parent[a]
        return root

    def union(self, a: int, b: int):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def find_near_duplicate_pairs(features: torch.Tensor, threshold: float = DUPLICATE_COS_THRESHOLD,
                              chunk_size: int = 4000, max_per_row: int = 16,
                              device: torch.device = DEV) -> np.ndarray:
    """Returns [P, 2] array of node pairs (i < j) with cosine similarity >= threshold."""
    N = features.size(0)
    feats = F.normalize(features.to(device), p=2, dim=-1)
    m = min(max_per_row, N - 1)
    pairs = []
    with torch.no_grad():
        for start in range(0, N, chunk_size):
            end = min(start + chunk_size, N)
            sim = feats[start:end] @ feats.T
            sim[torch.arange(end - start, device=device), torch.arange(start, end, device=device)] = -1.0
            vals, idx = sim.topk(m, dim=-1)
            rows, cols = torch.where(vals >= threshold)
            if rows.numel():
                src = (rows + start).cpu().numpy()
                dst = idx[rows, cols].cpu().numpy()
                pairs.append(np.stack([np.minimum(src, dst), np.maximum(src, dst)], axis=1))
    if not pairs:
        return np.zeros((0, 2), dtype=np.int64)
    return np.unique(np.concatenate(pairs, axis=0), axis=0)


def build_split_groups(dataset_id: str, backbone: str = "main") -> tuple[np.ndarray, dict]:
    """
    Split groups = connected components of (same patient) OR (near-duplicate image).
    Duplicates are always detected on the main MobileNetV3 features so that every
    backbone uses identical splits.
    """
    did = canonical_dataset_id(dataset_id)
    if did in _GROUP_CACHE:
        return _GROUP_CACHE[did]
    raw_main = load_raw(did, "main")
    N = raw_main["x"].size(0)
    uf = _UnionFind(N)

    patient_groups = raw_main["groups"]
    has_patients = (
        patient_groups is not None and len(patient_groups) == N
        and not all(str(g) in ("", "-1", "None", "nan") for g in patient_groups)
    )
    if has_patients:
        first_seen: dict = {}
        for i, g in enumerate(patient_groups):
            g = str(g)
            if g in first_seen:
                uf.union(first_seen[g], i)
            else:
                first_seen[g] = i

    # Image features: cosine >= 0.99 near-duplicates. Tabular / omics features: exact duplicate rows only
    # (in low-dimensional standardised tabular space, distinct patients can exceed cosine 0.99).
    dup_mode = raw_main["meta"].get("duplicate_detection", "cosine")
    if dup_mode == "cosine":
        dup_pairs = find_near_duplicate_pairs(raw_main["x"])
    elif dup_mode == "exact":
        _, inverse = np.unique(np.round(raw_main["x"].numpy(), 6), axis=0, return_inverse=True)
        inverse = inverse.reshape(-1)
        first = {}
        pairs = []
        for i, key in enumerate(inverse):
            if key in first:
                pairs.append((first[key], i))
            else:
                first[key] = i
        dup_pairs = np.array(pairs, dtype=np.int64).reshape(-1, 2)
    elif dup_mode == "none":
        dup_pairs = np.zeros((0, 2), dtype=np.int64)
    else:
        raise ValueError(f"metadata.duplicate_detection must be cosine|exact|none, got {dup_mode}")
    for a, b in dup_pairs:
        uf.union(int(a), int(b))

    roots = np.array([uf.find(i) for i in range(N)])
    _, group_ids = np.unique(roots, return_inverse=True)
    dup_nodes = np.unique(dup_pairs.reshape(-1)) if len(dup_pairs) else np.array([], dtype=int)
    info = {
        "has_patient_groups": bool(has_patients),
        "num_patients": int(len(set(map(str, patient_groups)))) if has_patients else None,
        "num_duplicate_pairs": int(len(dup_pairs)),
        "num_nodes_in_duplicate_pairs": int(len(dup_nodes)),
        "num_split_groups": int(group_ids.max() + 1),
        "duplicate_detection": dup_mode,
        "duplicate_threshold": DUPLICATE_COS_THRESHOLD if dup_mode == "cosine" else None,
    }
    _GROUP_CACHE[did] = (group_ids, info)
    return group_ids, info


# ---------------------------------------------------------------------------
# 3. Outer splits and the Block A labeled set
# ---------------------------------------------------------------------------
def make_split_indices(y: np.ndarray, groups: np.ndarray, split_id: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not 0 <= split_id < N_SPLITS:
        raise ValueError(f"split_id must be in [0, {N_SPLITS - 1}]")
    sgkf = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SPLIT_SEED)
    folds = [test for _, test in sgkf.split(np.zeros(len(y)), y, groups=groups)]
    test_idx = np.sort(folds[split_id])
    val_idx = np.sort(folds[(split_id + 1) % N_SPLITS])
    pool_idx = np.sort(np.concatenate([folds[j] for j in range(N_SPLITS)
                                       if j not in (split_id, (split_id + 1) % N_SPLITS)]))
    return pool_idx, val_idx, test_idx


def stratified_take(pool_idx: np.ndarray, y: np.ndarray, fraction: float, rng: np.random.RandomState,
                    min_per_class: int = 1) -> np.ndarray:
    """Stratified random subset of pool_idx with the given fraction per class (>= min_per_class)."""
    chosen = []
    for c in np.unique(y[pool_idx]):
        c_nodes = pool_idx[y[pool_idx] == c]
        n = int(round(len(c_nodes) * fraction))
        n = min(len(c_nodes), max(min_per_class, n))
        chosen.append(rng.choice(c_nodes, size=n, replace=False))
    return np.sort(np.concatenate(chosen))


def _masks_from_indices(N: int, **idx) -> dict:
    out = {}
    for name, ids in idx.items():
        m = torch.zeros(N, dtype=torch.bool)
        m[torch.as_tensor(ids, dtype=torch.long)] = True
        out[name] = m
    return out


def load_dataset(dataset_id: str, split_id: int = 0, k: int = 8, backbone: str = "main",
                 split_seed: int | None = None) -> Data:
    """
    Builds the transductive graph for one outer split with the Block A labeled set.
    (`split_seed` is accepted for backward compatibility and ignored; splits are fixed by SPLIT_SEED.)
    """
    raw = load_raw(dataset_id, backbone)
    x, y = raw["x"], raw["y"]
    N = x.size(0)
    y_np = y.numpy()

    groups, group_info = build_split_groups(dataset_id, backbone)
    pool_idx, val_idx, test_idx = make_split_indices(y_np, groups, split_id)

    missing = sorted(set(range(raw["num_classes"])) - set(np.unique(y_np[pool_idx]).tolist()))
    if missing:
        raise ValueError(f"{raw['dataset_id']} split {split_id}: classes {[raw['class_names'][c] for c in missing]} have no "
                         f"node in the train pool (too few patient groups). Drop or merge them in Stage 1.")
    rng = np.random.RandomState(SPLIT_SEED + 1000 * split_id)
    train_idx = stratified_take(pool_idx, y_np, BLOCK_A_LABEL_FRACTION, rng)
    unlabeled_idx = np.setdiff1d(pool_idx, train_idx)

    masks = _masks_from_indices(N, train_mask=train_idx, val_mask=val_idx, test_mask=test_idx,
                                unlabeled_mask=unlabeled_idx, pool_mask=pool_idx)
    data = Data(
        x=x, y=y, edge_index=get_knn_graph(dataset_id, k, backbone),
        num_nodes=N,
        num_classes=raw["num_classes"],
        class_names=raw["class_names"],
        dataset_name=raw["meta"].get("dataset_name", raw["dataset_id"]),
        dataset_id=raw["dataset_id"],
        backbone=backbone,
        split_id=int(split_id),
        k=int(k),
        has_patient_groups=group_info["has_patient_groups"],
        split_group_info=group_info,
        groups=groups,
        **masks,
    )
    return data


def with_labeled_set(data: Data, labeled_idx: np.ndarray) -> Data:
    """Returns a copy whose train_mask = labeled_idx and unlabeled_mask = pool minus labeled."""
    d = data.clone()
    pool_idx = torch.where(data.pool_mask)[0].numpy()
    labeled_idx = np.asarray(labeled_idx, dtype=np.int64)
    if not np.isin(labeled_idx, pool_idx).all():
        raise AssertionError("Labeled nodes must come from the train pool")
    masks = _masks_from_indices(data.num_nodes, train_mask=labeled_idx,
                                unlabeled_mask=np.setdiff1d(pool_idx, labeled_idx))
    d.train_mask, d.unlabeled_mask = masks["train_mask"], masks["unlabeled_mask"]
    return d


# ---------------------------------------------------------------------------
# 4. Block B: controlled imbalance ratio at a FIXED labeled budget
# ---------------------------------------------------------------------------
BLOCK_B_RATIOS = ["Natural", 5, 10, 20, 50, 100]


def _class_rank(pool_counts: np.ndarray) -> np.ndarray:
    """rank 0 = most frequent class in the pool (natural frequency order is preserved)."""
    order = np.argsort(-pool_counts, kind="stable")
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    return rank


def _profile(rho: float, rank: np.ndarray) -> np.ndarray:
    C = len(rank)
    return np.power(float(rho), -rank / max(C - 1, 1))


def _largest_remainder(target: np.ndarray, total: int) -> np.ndarray:
    base = np.floor(target).astype(int)
    rem = total - int(base.sum())
    if rem > 0:
        base[np.argsort(-(target - base), kind="stable")[:rem]] += 1
    return base


def _counts_for(rho: float, budget: int, rank: np.ndarray) -> np.ndarray:
    """Exponential long-tail counts that sum EXACTLY to `budget` (realized ratio reported separately)."""
    p = _profile(rho, rank)
    return _largest_remainder(budget * p / p.sum(), int(budget))


def plan_block_b(data: Data, ratios=None, min_class_count: int = BLOCK_B_MIN_CLASS_COUNT) -> dict:
    """
    Chooses ONE labeled budget B per (dataset, split), shared by every ratio, such that
      * B <= the Block A labeled size (Block B never uses more labels than Block A),
      * every kept ratio is feasible from the train pool, and its smallest class has >= min_class_count nodes.
    Ratios that cannot meet the floor are reported as infeasible and skipped (no duplicated settings).
    """
    ratios = list(ratios or BLOCK_B_RATIOS)
    y = data.y.numpy()
    pool_idx = torch.where(data.pool_mask)[0].numpy()
    C = data.num_classes
    avail = np.bincount(y[pool_idx], minlength=C)
    rank = _class_rank(avail)
    natural_budget_cap = int(data.train_mask.sum())

    numeric = sorted(r for r in ratios if r != "Natural")
    kept = list(numeric)
    infeasible = {}
    while kept:
        caps = []
        for rho in kept:
            p = _profile(rho, rank)
            share = p / p.sum()
            caps.append(int(np.floor(np.min(avail / share))))
        budget = min([natural_budget_cap] + caps)
        bad = [rho for rho in kept if _counts_for(rho, budget, rank).min() < min_class_count
               or (_counts_for(rho, budget, rank) > avail).any()]
        if not bad:
            break
        worst = max(bad)
        infeasible[str(worst)] = "smallest class below floor or exceeds pool"
        kept.remove(worst)
    else:
        budget = natural_budget_cap

    plan = {"budget": int(budget), "class_rank": rank.tolist(), "pool_counts": avail.tolist(),
            "settings": {}, "infeasible": infeasible}
    if "Natural" in ratios:
        nat = _largest_remainder(budget * avail / avail.sum(), int(budget))
        short = np.where(nat < 1)[0]          # keep every class represented
        for c in short:
            nat[c] = 1
            nat[np.argmax(nat)] -= 1
        plan["settings"]["Natural"] = np.minimum(nat, avail).tolist()
    seen = set()
    for rho in kept:
        counts = _counts_for(rho, budget, rank)
        key = tuple(counts.tolist())
        if key in seen:
            infeasible[str(rho)] = "identical class counts to a smaller ratio"
            continue
        seen.add(key)
        plan["settings"][f"{rho}:1"] = counts.tolist()
    return plan


def apply_block_b_setting(data: Data, setting: str, plan: dict, seed: int) -> tuple[Data, dict]:
    """Samples the labeled set for one Block B setting (counts from plan) out of the train pool."""
    counts = np.asarray(plan["settings"][setting])
    y = data.y.numpy()
    pool_idx = torch.where(data.pool_mask)[0].numpy()
    rng = np.random.RandomState(seed + 7919 * (int(data.split_id) + 1))
    chosen = []
    for c in range(data.num_classes):
        c_nodes = pool_idx[y[pool_idx] == c]
        chosen.append(rng.choice(c_nodes, size=int(counts[c]), replace=False))
    labeled = np.sort(np.concatenate(chosen))
    nz = counts[counts > 0]
    info = {
        "setting": setting,
        "requested_ratio": None if setting == "Natural" else float(setting.split(":")[0]),
        "realized_ratio": round(float(nz.max() / nz.min()), 2),
        "labeled_budget_target": plan["budget"],
        "labeled_total": int(counts.sum()),
        "class_counts": {int(c): int(n) for c, n in enumerate(counts)},
        "infeasible_ratios": plan["infeasible"],
        "seed": seed,
        "policy": "fixed_budget_exponential_longtail_v3",
    }
    return with_labeled_set(data, labeled), info


# ---------------------------------------------------------------------------
# 5. Block C: labeled-data fraction sweep (graph, val and test fixed)
# ---------------------------------------------------------------------------
BLOCK_C_FRACTIONS = [0.05, 0.10, 0.20, 0.40, 0.60, 0.80]


def apply_label_fraction(data: Data, fraction: float, seed: int) -> tuple[Data, dict]:
    """
    Nested stratified labeled subsets of the train pool: for a fixed (split, seed) the labeled set at a
    smaller fraction is a subset of the labeled set at any larger fraction. At least 1 node per class.
    """
    y = data.y.numpy()
    pool_idx = torch.where(data.pool_mask)[0].numpy()
    rng = np.random.RandomState(seed + 104729 * (int(data.split_id) + 1))
    chosen = []
    for c in range(data.num_classes):
        c_nodes = pool_idx[y[pool_idx] == c]
        perm = rng.permutation(c_nodes)  # same permutation for every fraction -> nested
        n = min(len(perm), max(1, int(round(len(perm) * fraction))))
        chosen.append(perm[:n])
    labeled = np.sort(np.concatenate(chosen))
    counts = np.bincount(y[labeled], minlength=data.num_classes)
    info = {
        "label_fraction_of_pool": float(fraction),
        "labeled_total": int(len(labeled)),
        "class_counts": {int(c): int(n) for c, n in enumerate(counts)},
        "seed": seed,
    }
    return with_labeled_set(data, labeled), info


# ---------------------------------------------------------------------------
# 6. Block D: k-sensitivity (same labels, different graph)
# ---------------------------------------------------------------------------
def rebuild_knn_graph(data: Data, k: int) -> Data:
    d = data.clone()
    d.edge_index = get_knn_graph(data.dataset_id, k, getattr(data, "backbone", "main"))
    d.k = int(k)
    return d


# ---------------------------------------------------------------------------
# 7. Diagnostics
# ---------------------------------------------------------------------------
def edge_homophily(edge_index: torch.Tensor, y: torch.Tensor) -> float:
    return float((y[edge_index[0]] == y[edge_index[1]]).float().mean())
