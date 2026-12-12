"""
common/methods.py
The 20 benchmarked class-imbalance methods (M01-M20) plus 3 non-graph reference
baselines (B01-B03) for the Medical GNN Class-Imbalance Benchmark (protocol v3).

Shared protocol (all trainable methods)
---------------------------------------
* Full-batch transductive training, Adam, up to `epochs` (300) epochs.
* Model selection on VALIDATION macro-F1 every epoch; best checkpoint restored;
  early stopping after `patience` (50) epochs without improvement, never before `min_epochs` (100). Test labels are
  never read during training or selection.
* Hyperparameters = DEFAULT_TRAIN + method defaults, optionally overridden by the
  frozen tuned values in configs/tuned_hparams.json (tuned on split 0 validation only).
* Every run returns the hyperparameters actually used and method diagnostics
  (synthetic-node counts, pseudo-label counts per class, ...), stored in the run JSON.

Method list (IDs and names are the benchmark's fixed problem statement)
-----------------------------------------------------------------------
M01 Standard GCN            M11 ReNode (Chen et al., NeurIPS 2021)
M02 Class-Weighted CE        M12 GAT
M03 Focal Loss               M13 GraphSAGE
M04 Class-Balanced Loss      M14 GIN
M05 Logit Adjustment         M15 APPNP
M06 Random Oversampling      M16 GCNII
M07 Random Undersampling     M17 GraphUAT (MC-dropout uncertainty-aware self-training)
M08 SMOTE-GCN                M18 GraphUAT + Cluster (class-balanced, prototype-verified)
M09 GraphSMOTE (WSDM 2021)   M19 CBST (Zou et al., ECCV 2018)
M10 GraphENS (ICLR 2022)     M20 Label Propagation (Zhu & Ghahramani 2002)
References: B01 Logistic Regression (balanced), B02 MLP, B03 MLP + class-weighted CE.
"""

from __future__ import annotations

import copy
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GraphConv
from torch_geometric.utils import to_undirected

from common.models import GCN, GAT, GraphSAGE, GIN, APPNPNet, GCNIINet, MLP
from common.metrics import compute_metrics, compute_validation_macro_f1

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ROOT_DIR = Path(__file__).resolve().parent.parent
TUNED_HP_PATH = ROOT_DIR / "configs" / "tuned_hparams.json"

DEFAULT_TRAIN = {
    "lr": 0.01,
    "wd": 5e-4,
    "hidden": 128,
    "dropout": 0.5,
    "epochs": 300,
    "patience": 50,
    # protocol v4: early stopping may only trigger after this many epochs, so a model that starts in the
    # majority-class solution is not stopped at epoch patience+1 before it has had a chance to leave it
    "min_epochs": 100,
    # memory guard for synthetic-node methods: total synthetic nodes <= cap * |labeled train|
    "syn_cap_mult": 2.0,
}


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def class_counts(y: torch.Tensor, mask: torch.Tensor, C: int) -> np.ndarray:
    return np.bincount(y[mask].cpu().numpy(), minlength=C).astype(float)


def compute_class_weights(train_labels: torch.Tensor, num_classes: int, mode: str = "inverse",
                          beta: float = 0.9999) -> torch.Tensor:
    """Inverse-frequency or Class-Balanced (effective number, Cui et al. 2019) weights, mean 1."""
    counts = np.maximum(np.bincount(train_labels.cpu().numpy(), minlength=num_classes).astype(float), 1.0)
    if mode == "inverse":
        w = 1.0 / counts
    elif mode == "class_balanced":
        w = (1.0 - beta) / np.maximum(1.0 - np.power(beta, counts), 1e-12)
    else:
        w = np.ones(num_classes)
    w = w / w.sum() * num_classes
    return torch.from_numpy(w).float()


class FocalLoss(nn.Module):
    """Multiclass focal loss (Lin et al. 2017)."""
    def __init__(self, gamma: float = 2.0, weight: torch.Tensor | None = None):
        super().__init__()
        self.gamma, self.weight = gamma, weight

    def forward(self, logits, targets):
        ce = F.cross_entropy(logits, targets, weight=self.weight, reduction="none")
        pt = torch.exp(-F.cross_entropy(logits, targets, reduction="none"))
        return (((1.0 - pt) ** self.gamma) * ce).mean()


def tensors(data: Data) -> dict:
    t = {
        "x": data.x.to(DEV), "y": data.y.to(DEV), "ei": data.edge_index.to(DEV),
        "train": data.train_mask.to(DEV), "val": data.val_mask.to(DEV),
        "unl": data.unlabeled_mask.to(DEV) if getattr(data, "unlabeled_mask", None) is not None
        else torch.zeros(data.num_nodes, dtype=torch.bool, device=DEV),
    }
    t["N"], t["C"], t["D"] = data.num_nodes, data.num_classes, data.x.size(1)
    return t


def neighbor_lists(ei: torch.Tensor, N: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """CSR view (rowptr, col, deg) of edge_index sorted by source."""
    order = torch.argsort(ei[0])
    src, col = ei[0][order], ei[1][order]
    deg = torch.bincount(src, minlength=N)
    rowptr = torch.zeros(N + 1, dtype=torch.long, device=ei.device)
    rowptr[1:] = torch.cumsum(deg, 0)
    return rowptr, col, deg


def gather_neighbors(rowptr, col, deg, nodes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """For each position p in `nodes`, all neighbors of nodes[p]. Returns (owner_positions, neighbors)."""
    d = deg[nodes]
    owner = torch.repeat_interleave(torch.arange(len(nodes), device=nodes.device), d)
    starts = torch.repeat_interleave(rowptr[nodes], d)
    within = torch.arange(int(d.sum()), device=nodes.device) - torch.repeat_interleave(torch.cumsum(d, 0) - d, d)
    return owner, col[starts + within]


def synthetic_budget(counts: np.ndarray, n_train: int, target_ratio: float, cap_mult: float) -> np.ndarray:
    """Per-class number of synthetic nodes to reach target_ratio * n_max, scaled to the memory cap."""
    n_max = counts.max()
    need = np.maximum(0, np.round(n_max * target_ratio - counts)).astype(int)
    need[counts < 2] = 0
    cap = int(cap_mult * n_train)
    if need.sum() > cap > 0:
        need = np.floor(need * cap / need.sum()).astype(int)
    return need


def peak_mem_mb() -> float:
    return torch.cuda.max_memory_allocated(DEV) / 1024 ** 2 if torch.cuda.is_available() else 0.0


# ---------------------------------------------------------------------------
# Shared training engine (checkpointing + early stopping on validation macro-F1)
# ---------------------------------------------------------------------------
def torch_macro_f1(logits: torch.Tensor, y: torch.Tensor, C: int) -> float:
    """GPU macro-F1 over classes present in y_true or predictions; identical to common/metrics.py, in percent."""
    pred = logits.argmax(-1)
    cm = torch.bincount(y * C + pred, minlength=C * C).reshape(C, C).float()
    tp = cm.diag()
    denom = cm.sum(0) + cm.sum(1)
    f1 = torch.where(denom > 0, 2 * tp / denom.clamp(min=1), torch.zeros_like(tp))
    present = denom > 0  # class occurs in y_true or in the predictions (same rule as common/metrics.py)
    return round(float(f1[present].mean()) * 100.0, 4)


def fit(modules: dict, optimizer, step_fn, predict_fn, t: dict, hp: dict) -> dict:
    """
    step_fn(epoch) performs ONE optimisation step (zero_grad/backward/step) and may return a dict
    of per-epoch diagnostics. predict_fn() returns logits [N_original, C] (called in eval mode).
    """
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(DEV)
    best_val, best_epoch = -1.0, 0
    best_state = {k: copy.deepcopy(m.state_dict()) for k, m in modules.items()}
    best_diag: dict = {}
    t0 = time.time()
    epoch = 0
    for epoch in range(1, int(hp["epochs"]) + 1):
        for m in modules.values():
            m.train()
        diag = step_fn(epoch) or {}
        for m in modules.values():
            m.eval()
        with torch.no_grad():
            logits = predict_fn()
        val_f1 = torch_macro_f1(logits[t["val"]], t["y"][t["val"]], t["C"])
        if val_f1 > best_val:
            best_val, best_epoch, best_diag = val_f1, epoch, diag
            best_state = {k: copy.deepcopy(m.state_dict()) for k, m in modules.items()}
        elif epoch >= int(hp.get("min_epochs", 0)) and epoch - best_epoch >= int(hp["patience"]):
            break
    for k, m in modules.items():
        m.load_state_dict(best_state[k])
        m.eval()
    with torch.no_grad():
        probs = F.softmax(predict_fn(), dim=-1).cpu().numpy()
    return {
        "probs": probs, "train_time": time.time() - t0, "peak_mem": peak_mem_mb(),
        "best_epoch": best_epoch, "best_val": best_val, "epochs_run": epoch,
        "diag_at_best": best_diag,
    }


def make_backbone(name: str, t: dict, hp: dict) -> nn.Module:
    kw = dict(in_dim=t["D"], hidden_dim=int(hp["hidden"]), out_dim=t["C"], dropout=float(hp["dropout"]))
    if name == "gcn":
        return GCN(**kw)
    if name == "gat":
        return GAT(**kw, heads=4)
    if name == "sage":
        return GraphSAGE(**kw)
    if name == "gin":
        return GIN(**kw)
    if name == "appnp":
        return APPNPNet(**kw, K=int(hp.get("K", 10)), alpha=float(hp.get("alpha", 0.1)),
                        edge_dropout=float(hp.get("edge_dropout", 0.0)))
    if name == "gcnii":
        return GCNIINet(**kw, alpha=float(hp.get("alpha", 0.1)), theta=float(hp.get("theta", 0.5)))
    if name == "mlp":
        return MLP(**kw)
    raise ValueError(name)


def train_supervised(data: Data, hp: dict, backbone: str = "gcn", loss_fn=None,
                     train_index: torch.Tensor | None = None, logit_adjust: torch.Tensor | None = None,
                     node_weight: torch.Tensor | None = None) -> dict:
    """
    Generic supervised loop used by M01-M07, M11-M16, B02-B03.
      train_index : node indices used in the loss (may contain repeats -> oversampling multiplicity)
      logit_adjust: added to training logits only (logit-adjusted loss)
      node_weight : per-node loss weights aligned with train_index
    """
    t = tensors(data)
    model = make_backbone(backbone, t, hp).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=float(hp["lr"]), weight_decay=float(hp["wd"]))
    idx = torch.where(t["train"])[0] if train_index is None else train_index.to(DEV)
    la = logit_adjust.to(DEV) if logit_adjust is not None else None
    nw = node_weight.to(DEV) if node_weight is not None else None
    loss_fn = loss_fn or nn.CrossEntropyLoss()
    if getattr(loss_fn, "weight", None) is not None:
        loss_fn.weight = loss_fn.weight.to(DEV)

    def step(epoch):
        opt.zero_grad()
        out = model(t["x"], t["ei"])[idx]
        if la is not None:
            out = out + la
        if nw is not None:
            loss = (F.cross_entropy(out, t["y"][idx], reduction="none") * nw).mean()
        else:
            loss = loss_fn(out, t["y"][idx])
        loss.backward()
        opt.step()

    return fit({"model": model}, opt, step, lambda: model(t["x"], t["ei"]), t, hp)


# ---------------------------------------------------------------------------
# M01-M07: loss re-weighting and sampling on a GCN backbone
# ---------------------------------------------------------------------------
def run_M01(data, hp, rng):
    return train_supervised(data, hp, "gcn")


def run_M02(data, hp, rng):
    w = compute_class_weights(data.y[data.train_mask], data.num_classes, "inverse")
    return train_supervised(data, hp, "gcn", loss_fn=nn.CrossEntropyLoss(weight=w))


def run_M03(data, hp, rng):
    return train_supervised(data, hp, "gcn", loss_fn=FocalLoss(gamma=float(hp["gamma"])))


def run_M04(data, hp, rng):
    w = compute_class_weights(data.y[data.train_mask], data.num_classes, "class_balanced", beta=float(hp["beta"]))
    return train_supervised(data, hp, "gcn", loss_fn=nn.CrossEntropyLoss(weight=w))


def run_M05(data, hp, rng):
    """Logit-adjusted loss (Menon et al., ICLR 2021): train on f(x) + tau*log(prior); predict with f(x)."""
    counts = np.maximum(class_counts(data.y, data.train_mask, data.num_classes), 1.0)
    adj = torch.from_numpy(float(hp["tau"]) * np.log(counts / counts.sum())).float()
    return train_supervised(data, hp, "gcn", logit_adjust=adj)


def run_M06(data, hp, rng):
    """Random oversampling with replacement: every class resampled to target_ratio * n_max (multiplicity kept)."""
    tr = torch.where(data.train_mask)[0].numpy()
    ytr = data.y[tr].numpy()
    n_max = np.bincount(ytr).max()
    idx = []
    for c in np.unique(ytr):
        nodes = tr[ytr == c]
        target = max(len(nodes), int(round(n_max * float(hp["target_ratio"]))))
        extra = rng.choice(nodes, size=target - len(nodes), replace=True) if target > len(nodes) else []
        idx.extend(nodes.tolist() + list(extra))
    res = train_supervised(data, hp, "gcn", train_index=torch.tensor(idx, dtype=torch.long))
    res["diag_at_best"] = {"oversampled_train_size": len(idx)}
    return res


def run_M07(data, hp, rng):
    """Random undersampling: every class capped at factor * n_min."""
    tr = torch.where(data.train_mask)[0].numpy()
    ytr = data.y[tr].numpy()
    cap = int(float(hp["factor"]) * max(int(np.bincount(ytr)[np.unique(ytr)].min()), 1))
    keep = []
    for c in np.unique(ytr):
        nodes = tr[ytr == c]
        keep.extend(rng.choice(nodes, size=min(len(nodes), cap), replace=False).tolist())
    res = train_supervised(data, hp, "gcn", train_index=torch.tensor(sorted(keep), dtype=torch.long))
    res["diag_at_best"] = {"undersampled_train_size": len(keep)}
    return res


# ---------------------------------------------------------------------------
# M08: SMOTE-GCN (input-space SMOTE; synthetic node inherits the source node's edges)
# ---------------------------------------------------------------------------
def smote_pairs(feats: torch.Tensor, n_new: int, k: int, rng: np.random.RandomState) -> tuple[np.ndarray, np.ndarray]:
    """Classic SMOTE: random source, partner drawn from its k nearest same-class neighbours."""
    n = feats.size(0)
    kk = max(1, min(k, n - 1))
    with torch.no_grad():
        d = torch.cdist(feats, feats)
        d.fill_diagonal_(float("inf"))
        nn_idx = d.topk(kk, largest=False).indices.cpu().numpy()
    src = rng.randint(0, n, size=n_new)
    partner = nn_idx[src, rng.randint(0, kk, size=n_new)]
    return src, partner


def run_M08(data, hp, rng):
    t = tensors(data)
    N, C = t["N"], t["C"]
    tr = torch.where(t["train"])[0]
    counts = class_counts(t["y"], t["train"], C)
    need = synthetic_budget(counts, len(tr), float(hp["target_ratio"]), float(hp["syn_cap_mult"]))
    syn_x, syn_y, syn_src = [], [], []
    for c in range(C):
        if need[c] == 0:
            continue
        nodes = tr[t["y"][tr] == c]
        s, p = smote_pairs(t["x"][nodes], int(need[c]), int(hp["k_smote"]), rng)
        lam = torch.from_numpy(rng.uniform(0, 1, size=(len(s), 1))).float().to(DEV)
        syn_x.append(t["x"][nodes[s]] + lam * (t["x"][nodes[p]] - t["x"][nodes[s]]))
        syn_y.append(torch.full((len(s),), c, device=DEV))
        syn_src.append(nodes[s])
    if syn_x:
        sx, sy, ssrc = torch.cat(syn_x), torch.cat(syn_y), torch.cat(syn_src)
        S = sx.size(0)
        new_ids = torch.arange(N, N + S, device=DEV)
        rowptr, col, deg = neighbor_lists(t["ei"], N)
        owner, nbr = gather_neighbors(rowptr, col, deg, ssrc)
        e_new = torch.cat([torch.stack([new_ids[owner], nbr]), torch.stack([new_ids, ssrc])], dim=1)
        ei_aug = torch.cat([t["ei"], to_undirected(e_new, num_nodes=N + S)], dim=1)
        x_aug, y_aug = torch.cat([t["x"], sx]), torch.cat([t["y"], sy])
        train_idx = torch.cat([tr, new_ids])
    else:
        S, ei_aug, x_aug, y_aug, train_idx = 0, t["ei"], t["x"], t["y"], tr

    model = make_backbone("gcn", t, hp).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=float(hp["lr"]), weight_decay=float(hp["wd"]))

    def step(epoch):
        opt.zero_grad()
        F.cross_entropy(model(x_aug, ei_aug)[train_idx], y_aug[train_idx]).backward()
        opt.step()

    res = fit({"model": model}, opt, step, lambda: model(x_aug, ei_aug)[:N], t, hp)
    res["diag_at_best"] = {"synthetic_nodes": int(S), "synthetic_per_class": need.tolist()}
    return res


# ---------------------------------------------------------------------------
# M09: GraphSMOTE (Zhao, Zhang & Wang, WSDM 2021)
# ---------------------------------------------------------------------------
class EdgeDecoder(nn.Module):
    """Bilinear edge generator  A_uv = sigmoid(h_u^T S h_v)  (GraphSMOTE Eq. 4)."""
    def __init__(self, dim: int):
        super().__init__()
        self.S = nn.Parameter(torch.eye(dim) + 0.01 * torch.randn(dim, dim))

    def score(self, hu, hv):
        return torch.sigmoid(((hu @ self.S) * hv).sum(-1))


def edge_recon_loss(dec: EdgeDecoder, h: torch.Tensor, ei: torch.Tensor, max_pos: int = 50000) -> torch.Tensor:
    """BCE edge reconstruction on (sampled) existing edges vs. an equal number of random non-edges."""
    E = ei.size(1)
    pos = ei[:, torch.randint(0, E, (min(E, max_pos),), device=ei.device)]
    neg = torch.randint(0, h.size(0), pos.shape, device=ei.device)
    sp, sn = dec.score(h[pos[0]], h[pos[1]]), dec.score(h[neg[0]], h[neg[1]])
    return F.binary_cross_entropy(sp, torch.ones_like(sp)) + F.binary_cross_entropy(sn, torch.zeros_like(sn))


def run_M09(data, hp, rng):
    """
    Encoder (mean-aggregation GraphConv = GraphSAGE-style) -> SMOTE in embedding space with the
    nearest same-class neighbour -> edge generator links each synthetic node to original nodes
    (top-k predicted links with score > 0.5, soft weights keep the generator in the graph) ->
    GNN classifier on the augmented graph. Loss = CE + lambda_edge * L_edge. The encoder and edge
    generator are pre-trained on edge reconstruction first, as in the reference implementation.
    """
    t = tensors(data)
    N, C, H = t["N"], t["C"], int(hp["hidden"])
    enc = GraphConv(t["D"], H, aggr="mean").to(DEV)
    dec = EdgeDecoder(H).to(DEV)
    cls = GraphConv(H, C, aggr="mean").to(DEV)
    params = list(enc.parameters()) + list(dec.parameters()) + list(cls.parameters())
    opt = torch.optim.Adam(params, lr=float(hp["lr"]), weight_decay=float(hp["wd"]))
    tr = torch.where(t["train"])[0]
    counts = class_counts(t["y"], t["train"], C)
    need = synthetic_budget(counts, len(tr), float(hp["target_ratio"]), float(hp["syn_cap_mult"]))
    k_edges = int(hp["k_edges"])
    class_nodes = {c: tr[t["y"][tr] == c] for c in range(C) if need[c] > 0}

    pre_opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=float(hp["lr"]))
    for _ in range(int(hp["pretrain_epochs"])):
        pre_opt.zero_grad()
        edge_recon_loss(dec, F.relu(enc(t["x"], t["ei"])), t["ei"]).backward()
        pre_opt.step()

    refresh = max(1, int(hp["refresh_every"]))
    cache: dict = {}

    def resample(h):
        """SMOTE pairs (source, nearest same-class neighbour, lambda) + predicted links, refreshed periodically."""
        pairs = []
        for c, nodes in class_nodes.items():
            hc = h[nodes]
            d = torch.cdist(hc, hc)
            d.fill_diagonal_(float("inf"))
            nn1 = d.argmin(dim=1)
            s = torch.from_numpy(rng.randint(0, len(nodes), size=int(need[c]))).to(DEV)
            pairs.append((nodes[s], nodes[nn1[s]], torch.rand(len(s), 1, device=DEV),
                          torch.full((len(s),), c, device=DEV)))
        a_idx = torch.cat([p[0] for p in pairs])
        b_idx = torch.cat([p[1] for p in pairs])
        lam = torch.cat([p[2] for p in pairs])
        sy = torch.cat([p[3] for p in pairs])
        sh = h[a_idx] + lam * (h[b_idx] - h[a_idx])
        proj = sh @ dec.S
        # candidate link targets: all nodes on small graphs, a random pool of `cand_pool` nodes on large ones
        cand = torch.arange(N, device=DEV) if N <= int(hp["cand_pool"]) else             torch.randperm(N, device=DEV)[: int(hp["cand_pool"])]
        hc_t = h[cand].T
        src_list, dst_list = [], []
        for a in range(0, sh.size(0), 2048):
            v, i = torch.sigmoid(proj[a:a + 2048] @ hc_t).topk(min(k_edges, len(cand)), dim=1)
            r, cidx = torch.where(v > 0.5)
            src_list.append(r + a)
            dst_list.append(cand[i[r, cidx]])
        cache.update(a=a_idx, b=b_idx, lam=lam, sy=sy, s_idx=torch.cat(src_list), d_idx=torch.cat(dst_list))

    def step(epoch):
        opt.zero_grad()
        h = F.relu(enc(t["x"], t["ei"]))
        loss_edge = edge_recon_loss(dec, h, t["ei"])
        if class_nodes and (not cache or (epoch - 1) % refresh == 0):
            with torch.no_grad():
                resample(h)
        h_d = F.dropout(h, p=float(hp["dropout"]), training=True)
        if class_nodes:
            # synthetic embeddings and link weights are recomputed (differentiably) every epoch
            sh = h[cache["a"]] + cache["lam"] * (h[cache["b"]] - h[cache["a"]])
            sy = cache["sy"]
            S = sh.size(0)
            s_idx, d_idx = cache["s_idx"], cache["d_idx"]
            w = dec.score(sh[s_idx], h[d_idx])  # differentiable edge weights
            new_ids = N + s_idx
            ei_aug = torch.cat([t["ei"], torch.stack([new_ids, d_idx]), torch.stack([d_idx, new_ids]),
                                torch.stack([N + torch.arange(S, device=DEV)] * 2)], dim=1)
            ew = torch.cat([torch.ones(t["ei"].size(1), device=DEV), w, w, torch.ones(S, device=DEV)])
            out = cls(torch.cat([h_d, sh]), ei_aug, ew)
            logits = torch.cat([out[tr], out[N:]])
            labels = torch.cat([t["y"][tr], sy])
        else:
            logits, labels = cls(h_d, t["ei"])[tr], t["y"][tr]
        loss = F.cross_entropy(logits, labels) + float(hp["lambda_edge"]) * loss_edge
        loss.backward()
        opt.step()
        return {"synthetic_nodes": int(need.sum())}

    def predict():
        return cls(F.relu(enc(t["x"], t["ei"])), t["ei"])

    res = fit({"enc": enc, "dec": dec, "cls": cls}, opt, step, predict, t, hp)
    res["diag_at_best"] = {"synthetic_per_class": need.tolist(), "k_edges": k_edges}
    return res


# ---------------------------------------------------------------------------
# M10: GraphENS (Park, Song & Yang, ICLR 2022)
# ---------------------------------------------------------------------------
def run_M10(data, hp, rng):
    """
    After `warmup` epochs, every epoch synthesises minority ego-networks:
      * target (minority) node u drawn from each class deficit; partner v drawn from ALL training
        nodes with probability proportional to log(n_y)/n_y (as in the reference implementation);
      * node features: x_s = lam*x_u + (1-lam)*x_v, lam ~ Beta(2,2), except the partner's most
        SALIENT features (sampled from its normalised input-gradient saliency) are taken from u,
        so class-defining evidence of v is not transferred (saliency-based node mixing);
      * neighbours: deg(u) neighbours, each drawn from N(v) with probability (1-lam)*exp(-KL(p_u||p_v))
        and from N(u) otherwise (KL-weighted neighbour-distribution mixing);
      * the synthetic node is labelled with u's class.
    """
    t = tensors(data)
    N, C = t["N"], t["C"]
    model = make_backbone("gcn", t, hp).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=float(hp["lr"]), weight_decay=float(hp["wd"]))
    tr = torch.where(t["train"])[0]
    ytr = t["y"][tr]
    counts = class_counts(t["y"], t["train"], C)
    need = synthetic_budget(counts, len(tr), 1.0, float(hp["syn_cap_mult"]))
    rowptr, col, deg = neighbor_lists(t["ei"], N)
    cnt_t = torch.from_numpy(np.maximum(counts, 1.0)).float().to(DEV)
    partner_p = (torch.log(cnt_t) / cnt_t)[ytr]
    partner_p = partner_p.clamp(min=1e-8)
    n_mask = max(1, int(round(float(hp["mask_frac"]) * t["D"])))
    beta = torch.distributions.Beta(2.0, 2.0)

    def step(epoch):
        if epoch <= int(hp["warmup"]) or need.sum() == 0:
            opt.zero_grad()
            F.cross_entropy(model(t["x"], t["ei"])[tr], ytr).backward()
            opt.step()
            return {}
        # saliency + previous predictions
        x_req = t["x"].clone().requires_grad_(True)
        out0 = model(x_req, t["ei"])
        grad = torch.autograd.grad(F.cross_entropy(out0[tr], ytr), x_req)[0].abs()
        prob = F.softmax(out0.detach(), dim=-1)

        u_list = [tr[ytr == c][torch.from_numpy(rng.randint(0, int(counts[c]), size=int(need[c]))).to(DEV)]
                  for c in range(C) if need[c] > 0]
        u = torch.cat(u_list)
        v = tr[torch.multinomial(partner_p, len(u), replacement=True)]
        S = len(u)
        lam = beta.sample((S, 1)).to(DEV)
        sal = grad[v] + 1e-10
        mask_idx = torch.multinomial(sal / sal.sum(1, keepdim=True), n_mask, replacement=False)
        lam_mat = lam.expand(S, t["D"]).clone()
        lam_mat.scatter_(1, mask_idx, 1.0)
        x_syn = lam_mat * t["x"][u] + (1.0 - lam_mat) * t["x"][v]

        kl = (prob[u] * (torch.log(prob[u] + 1e-12) - torch.log(prob[v] + 1e-12))).sum(-1)
        p_take_v = (1.0 - lam.squeeze(1)) * torch.exp(-kl)
        d_u = deg[u].clamp(min=1)
        owner = torch.repeat_interleave(torch.arange(S, device=DEV), d_u)
        from_v = torch.rand(len(owner), device=DEV) < p_take_v[owner]
        base = torch.where(from_v, v[owner], u[owner])
        nb_deg = deg[base].clamp(min=1)
        pick = (torch.rand(len(owner), device=DEV) * nb_deg).long()
        nbr = torch.where(deg[base] > 0, col[(rowptr[base] + pick).clamp(max=col.numel() - 1)], base)
        new_ids = N + torch.arange(S, device=DEV)
        e_new = torch.stack([new_ids[owner], nbr])
        ei_aug = torch.cat([t["ei"], e_new, e_new.flip(0)], dim=1)

        opt.zero_grad()
        out = model(torch.cat([t["x"], x_syn]), ei_aug)
        logits = torch.cat([out[tr], out[N:]])
        labels = torch.cat([ytr, t["y"][u]])
        F.cross_entropy(logits, labels).backward()
        opt.step()
        return {"synthetic_nodes": int(S)}

    res = fit({"model": model}, opt, step, lambda: model(t["x"], t["ei"]), t, hp)
    res["diag_at_best"] = {**res["diag_at_best"], "synthetic_per_class": need.tolist()}
    return res


# ---------------------------------------------------------------------------
# M11: ReNode (Chen et al., NeurIPS 2021)
# ---------------------------------------------------------------------------
def ppr_apply(ei: torch.Tensor, N: int, V: torch.Tensor, alpha: float, iters: int) -> torch.Tensor:
    """Pi @ V with Pi = alpha (I - (1-alpha) A_hat)^-1, A_hat = sym-normalised (A + I), by power iteration."""
    loops = torch.arange(N, device=ei.device)
    row = torch.cat([ei[0], loops])
    col = torch.cat([ei[1], loops])
    deg = torch.bincount(row, minlength=N).float()
    w = deg[row].rsqrt() * deg[col].rsqrt()
    P = V.clone()
    for _ in range(iters):
        AP = torch.zeros_like(V)
        AP.index_add_(0, row, P[col] * w.unsqueeze(1))
        P = (1.0 - alpha) * AP + alpha * V
    return P


def renode_weights(data: Data, alpha: float = 0.15, iters: int = 30, w_min: float = 0.5,
                   w_max: float = 1.5) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Totoro conflict of each labeled node i:  T_i = sum_{c != y_i} (Pi @ g_c)_i, where g_c is the mean
    PPR influence of class c's labeled nodes. Nodes are ranked by T (ascending) and weighted
    w = w_min + 0.5 (w_max - w_min)(1 + cos(rank / (n-1) * pi)): LOW-conflict nodes (near their class
    centre) get the LARGEST weight, boundary nodes the smallest. Returns (train_idx, weights).
    """
    ei, y, C, N = data.edge_index.to(DEV), data.y.to(DEV), data.num_classes, data.num_nodes
    tr = torch.where(data.train_mask.to(DEV))[0]
    onehot = torch.zeros(N, C, device=DEV)
    onehot[tr, y[tr]] = 1.0
    onehot = onehot / onehot.sum(0, keepdim=True).clamp(min=1.0)
    g = ppr_apply(ei, N, onehot, alpha, iters)                 # [N, C] class influence
    Pg = ppr_apply(ei, N, g, alpha, iters)                     # Pi @ g_c for every class
    totoro = Pg[tr].sum(1) - Pg[tr, y[tr]]
    n = len(tr)
    rank = torch.empty(n, device=DEV)
    rank[torch.argsort(totoro)] = torch.arange(n, device=DEV, dtype=torch.float)
    w = w_min + 0.5 * (w_max - w_min) * (1.0 + torch.cos(rank / max(n - 1, 1) * np.pi))
    return tr, w, totoro


def run_M11(data, hp, rng):
    """ReNode topology re-weighting x inverse-frequency class re-weighting (quantity + topology imbalance)."""
    tr, w_topo, totoro = renode_weights(data, alpha=float(hp["ppr_alpha"]))
    cw = compute_class_weights(data.y[data.train_mask], data.num_classes, "inverse").to(DEV)
    w = w_topo * cw[data.y.to(DEV)[tr]]
    w = w / w.mean()
    res = train_supervised(data, hp, "gcn", train_index=tr, node_weight=w)
    res["diag_at_best"] = {"renode_weight_min": float(w_topo.min()), "renode_weight_max": float(w_topo.max())}
    return res


# ---------------------------------------------------------------------------
# M12-M16: architecture variants (plain CE)
# ---------------------------------------------------------------------------
def run_M12(data, hp, rng):
    return train_supervised(data, hp, "gat")


def run_M13(data, hp, rng):
    return train_supervised(data, hp, "sage")


def run_M14(data, hp, rng):
    return train_supervised(data, hp, "gin")


def run_M15(data, hp, rng):
    return train_supervised(data, hp, "appnp")


def run_M16(data, hp, rng):
    return train_supervised(data, hp, "gcnii")


# ---------------------------------------------------------------------------
# M17-M19: self-training on the unlabeled train pool
# ---------------------------------------------------------------------------
def mc_dropout(model, x, ei, passes: int = 5) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Mean predictive distribution over MC-dropout passes, its confidence/argmax and normalised entropy."""
    with torch.no_grad():
        was_training = model.training
        model.train()
        mp = torch.stack([F.softmax(model(x, ei), dim=-1) for _ in range(passes)]).mean(0)
        model.train(was_training)
    ent = -(mp * torch.log(mp + 1e-12)).sum(-1) / np.log(mp.size(1))
    conf, pred = mp.max(-1)
    return conf, pred, ent


def self_training(data: Data, hp: dict, select_fn) -> dict:
    """
    Shared loop: CE on labeled nodes + pseudo_weight * CE on pseudo-labeled unlabeled nodes
    (selected by select_fn after `warmup` epochs). Pseudo-labels are re-selected every epoch.
    """
    t = tensors(data)
    model = make_backbone("gcn", t, hp).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=float(hp["lr"]), weight_decay=float(hp["wd"]))
    tr = torch.where(t["train"])[0]
    stats = {"accepted_total": 0, "accepted_per_class": [0] * t["C"], "epochs_with_pseudo": 0}

    def step(epoch):
        opt.zero_grad()
        out = model(t["x"], t["ei"])
        loss = F.cross_entropy(out[tr], t["y"][tr])
        diag = {}
        if epoch > int(hp["warmup"]):
            idx, plabels, extra = select_fn(model, t, out, epoch)
            if len(idx) > 0:
                loss = loss + float(hp["pseudo_weight"]) * F.cross_entropy(out[idx], plabels)
                hist = torch.bincount(plabels, minlength=t["C"]).tolist()
                stats["accepted_total"] += len(idx)
                stats["accepted_per_class"] = [a + b for a, b in zip(stats["accepted_per_class"], hist)]
                stats["epochs_with_pseudo"] += 1
                acc = float((plabels == t["y"][idx]).float().mean())  # diagnostic only, never used for training
                diag = {"pseudo_accepted": len(idx), "pseudo_per_class": hist, "pseudo_label_accuracy": acc, **extra}
            else:
                diag = {"pseudo_accepted": 0, **extra}
        loss.backward()
        opt.step()
        return diag

    res = fit({"model": model}, opt, step, lambda: model(t["x"], t["ei"]), t, hp)
    res["diag_at_best"] = {**res["diag_at_best"], "cumulative": stats}
    return res


def run_M17(data, hp, rng):
    """GraphUAT: accept unlabeled nodes with MC-dropout confidence > tau AND normalised entropy < u."""
    def select(model, t, out, epoch):
        conf, pred, ent = mc_dropout(model, t["x"], t["ei"])
        m = t["unl"] & (conf > float(hp["conf_thresh"])) & (ent < float(hp["unc_thresh"]))
        idx = torch.where(m)[0]
        return idx, pred[idx], {}
    return self_training(data, hp, select)


def run_M18(data, hp, rng):
    """
    GraphUAT + Cluster. Starts from the M17 uncertainty criterion, then
      (1) class-balanced quota: at most Q = pl_rate * |unlabeled| / C nodes per PREDICTED class
          (most confident first), so the majority class cannot dominate the pseudo-labels;
      (2) cluster verification: a candidate is kept only if its predicted class equals the nearest
          labeled-class prototype in BOTH the input feature space (cosine) and the hidden space (L2).
    """
    feats_n = F.normalize(data.x.to(DEV), dim=-1)
    tr_cpu = data.train_mask
    proto_in = torch.stack([feats_n[(tr_cpu & (data.y == c)).to(DEV)].mean(0)
                            for c in range(data.num_classes)])
    proto_in = F.normalize(proto_in, dim=-1)

    def select(model, t, out, epoch):
        conf, pred, ent = mc_dropout(model, t["x"], t["ei"])
        cand = t["unl"] & (conf > float(hp["conf_thresh"])) & (ent < float(hp["unc_thresh"]))
        Q = max(1, int(float(hp["pl_rate"]) * int(t["unl"].sum()) / t["C"]))
        keep = []
        for c in range(t["C"]):
            ids = torch.where(cand & (pred == c))[0]
            if len(ids) > Q:
                ids = ids[torch.topk(conf[ids], Q).indices]
            keep.append(ids)
        idx = torch.cat(keep)
        n_quota = len(idx)
        if len(idx) == 0:
            return idx, pred[idx], {"after_quota": 0, "after_cluster": 0}
        with torch.no_grad():
            h = model.get_embeddings(t["x"], t["ei"])
            trm = t["train"]
            proto_h = torch.stack([h[trm & (t["y"] == c)].mean(0) for c in range(t["C"])])
            near_h = torch.cdist(h[idx], proto_h).argmin(1)
            near_in = (feats_n[idx] @ proto_in.T).argmax(1)
        ok = (near_h == pred[idx]) & (near_in == pred[idx])
        idx = idx[ok]
        return idx, pred[idx], {"after_quota": n_quota, "after_cluster": int(len(idx))}
    return self_training(data, hp, select)


def run_M19(data, hp, rng):
    """
    CBST: class-wise thresholds. Among unlabeled nodes PREDICTED as class c, keep the top p fraction
    by confidence (threshold = (1-p) quantile of that class's confidences); p grows linearly from
    p_start to p_end over training (curriculum).
    """
    def select(model, t, out, epoch):
        with torch.no_grad():
            prob = F.softmax(out.detach(), dim=-1)
            conf, pred = prob.max(-1)
            span = max(int(hp["epochs"]) - int(hp["warmup"]), 1)
            frac = min(1.0, (epoch - int(hp["warmup"])) / span)
            p = float(hp["p_start"]) + frac * (float(hp["p_end"]) - float(hp["p_start"]))
            keep = []
            for c in range(t["C"]):
                ids = torch.where(t["unl"] & (pred == c))[0]
                if len(ids) == 0:
                    continue
                thr = torch.quantile(conf[ids], 1.0 - p)
                keep.append(ids[conf[ids] >= thr])
            idx = torch.cat(keep) if keep else torch.zeros(0, dtype=torch.long, device=DEV)
        return idx, pred[idx], {"p": round(p, 3)}
    return self_training(data, hp, select)


# ---------------------------------------------------------------------------
# M20: Label Propagation (no trainable parameters)
# ---------------------------------------------------------------------------
def run_M20(data, hp, rng):
    """
    Zhou-style normalised propagation F <- alpha*A_hat F + (1-alpha) Y0 with labeled nodes clamped,
    followed by class mass normalisation (CMN, Zhu et al. 2003). Rows are normalised to probabilities
    (no softmax), so ROC-AUC/PR-AUC are computed on meaningful scores. Hyperparameter alpha is
    selected on validation macro-F1 from hp['alpha_grid'].
    """
    t0 = time.time()
    t = tensors(data)
    N, C = t["N"], t["C"]
    tr = t["train"]
    Y0 = torch.zeros(N, C, device=DEV)
    Y0[tr, t["y"][tr]] = 1.0
    row, col = t["ei"]
    deg = torch.bincount(row, minlength=N).float().clamp(min=1.0)
    w = deg[row].rsqrt() * deg[col].rsqrt()
    prior = Y0[tr].sum(0) / Y0[tr].sum()
    best = None
    for alpha in hp["alpha_grid"]:
        Fm = Y0.clone()
        for _ in range(int(hp["iters"])):
            AF = torch.zeros_like(Fm)
            AF.index_add_(0, row, Fm[col] * w.unsqueeze(1))
            Fm = alpha * AF + (1.0 - alpha) * Y0
            Fm[tr] = Y0[tr]
        Fn = Fm * (prior / Fm.sum(0).clamp(min=1e-12))
        rs = Fn.sum(1, keepdim=True)
        probs = torch.where(rs > 0, Fn / rs.clamp(min=1e-12), torch.full_like(Fn, 1.0 / C))
        v = compute_validation_macro_f1(probs[t["val"]], t["y"][t["val"]], C)
        if best is None or v > best[0]:
            best = (v, alpha, probs)
    return {"probs": best[2].cpu().numpy(), "train_time": time.time() - t0, "peak_mem": peak_mem_mb(),
            "best_epoch": 0, "best_val": best[0], "epochs_run": 0,
            "diag_at_best": {"selected_alpha": best[1]}}


# ---------------------------------------------------------------------------
# B01-B03: non-graph references (same features, same labeled set, same selection rule)
# ---------------------------------------------------------------------------
def run_B01(data, hp, rng):
    """Logistic regression with balanced class weights; C chosen on validation macro-F1."""
    from sklearn.linear_model import LogisticRegression
    t0 = time.time()
    X, y = data.x.numpy(), data.y.numpy()
    tr, va = data.train_mask.numpy(), data.val_mask.numpy()
    best = None
    for Cr in hp["C_grid"]:
        clf = LogisticRegression(C=Cr, max_iter=3000, class_weight="balanced")
        clf.fit(X[tr], y[tr])
        probs = np.zeros((len(y), data.num_classes))
        probs[:, clf.classes_] = clf.predict_proba(X)
        v = compute_validation_macro_f1(torch.from_numpy(probs[va]), torch.from_numpy(y[va]), data.num_classes)
        if best is None or v > best[0]:
            best = (v, Cr, probs)
    return {"probs": best[2], "train_time": time.time() - t0, "peak_mem": 0.0, "best_epoch": 0,
            "best_val": best[0], "epochs_run": 0, "diag_at_best": {"selected_C": best[1]}}


def run_B02(data, hp, rng):
    return train_supervised(data, hp, "mlp")


def run_B03(data, hp, rng):
    w = compute_class_weights(data.y[data.train_mask], data.num_classes, "inverse")
    return train_supervised(data, hp, "mlp", loss_fn=nn.CrossEntropyLoss(weight=w))


# ---------------------------------------------------------------------------
# Registry: names, groups, defaults and tuning grids
# ---------------------------------------------------------------------------
_LRWD = {"lr": [0.01, 0.005], "wd": [5e-4, 5e-5]}
_PSEUDO = {"warmup": 15, "pseudo_weight": 0.5, "unc_thresh": 0.25}

METHODS = {
    "M01": {"name": "Standard GCN", "fn": run_M01, "group": "Baseline", "defaults": {}, "grid": {}},
    "M02": {"name": "Class-Weighted CE", "fn": run_M02, "group": "Cost-Sensitive", "defaults": {}, "grid": {}},
    "M03": {"name": "Focal Loss", "fn": run_M03, "group": "Cost-Sensitive",
            "defaults": {"gamma": 2.0}, "grid": {"gamma": [1.0, 2.0]}},
    "M04": {"name": "Class-Balanced Loss", "fn": run_M04, "group": "Cost-Sensitive",
            "defaults": {"beta": 0.9999}, "grid": {"beta": [0.99, 0.999, 0.9999]}},
    "M05": {"name": "Logit Adjustment", "fn": run_M05, "group": "Cost-Sensitive",
            "defaults": {"tau": 1.0}, "grid": {"tau": [0.5, 1.0, 1.5]}},
    "M06": {"name": "Random Oversampling", "fn": run_M06, "group": "Sampling",
            "defaults": {"target_ratio": 1.0}, "grid": {"target_ratio": [0.5, 1.0]}},
    "M07": {"name": "Random Undersampling", "fn": run_M07, "group": "Sampling",
            "defaults": {"factor": 1.0}, "grid": {"factor": [1.0, 2.0]}},
    "M08": {"name": "SMOTE-GCN", "fn": run_M08, "group": "Sampling",
            "defaults": {"target_ratio": 1.0, "k_smote": 5}, "grid": {"k_smote": [3, 5]}},
    "M09": {"name": "GraphSMOTE", "fn": run_M09, "group": "Graph Imbalance",
            "defaults": {"target_ratio": 1.0, "lambda_edge": 1.0, "k_edges": 8, "pretrain_epochs": 50,
                         "refresh_every": 10, "cand_pool": 8192},
            "grid": {"lambda_edge": [0.1, 1.0]}},
    "M10": {"name": "GraphENS", "fn": run_M10, "group": "Graph Imbalance",
            "defaults": {"warmup": 5, "mask_frac": 0.05}, "grid": {"mask_frac": [0.01, 0.05]}},
    "M11": {"name": "ReNode", "fn": run_M11, "group": "Topology Reweight",
            "defaults": {"ppr_alpha": 0.15}, "grid": {}},
    "M12": {"name": "GAT", "fn": run_M12, "group": "Architecture", "defaults": {}, "grid": {}},
    "M13": {"name": "GraphSAGE", "fn": run_M13, "group": "Architecture", "defaults": {}, "grid": {}},
    "M14": {"name": "GIN", "fn": run_M14, "group": "Architecture", "defaults": {}, "grid": {}},
    "M15": {"name": "APPNP", "fn": run_M15, "group": "Architecture",
            "defaults": {"K": 10, "alpha": 0.1, "edge_dropout": 0.0}, "grid": {"alpha": [0.1, 0.2]}},
    "M16": {"name": "GCNII", "fn": run_M16, "group": "Architecture",
            "defaults": {"alpha": 0.1, "theta": 0.5}, "grid": {"alpha": [0.1, 0.2]}},
    "M17": {"name": "GraphUAT", "fn": run_M17, "group": "Semi-Supervised",
            "defaults": {**_PSEUDO, "conf_thresh": 0.85}, "grid": {"conf_thresh": [0.8, 0.9]}},
    "M18": {"name": "GraphUAT + Cluster", "fn": run_M18, "group": "Semi-Supervised",
            "defaults": {**_PSEUDO, "conf_thresh": 0.7, "pl_rate": 0.1}, "grid": {"conf_thresh": [0.6, 0.8]}},
    "M19": {"name": "CBST", "fn": run_M19, "group": "Semi-Supervised",
            "defaults": {"warmup": 15, "pseudo_weight": 0.5, "p_start": 0.2, "p_end": 0.5},
            "grid": {"p_end": [0.3, 0.5]}},
    "M20": {"name": "Label Propagation", "fn": run_M20, "group": "Baseline",
            "defaults": {"alpha_grid": [0.5, 0.7, 0.85, 0.95], "iters": 50}, "grid": {}, "trainable": False},
}

REFERENCES = {
    "B01": {"name": "LogReg (balanced)", "fn": run_B01, "group": "Reference (no graph)",
            "defaults": {"C_grid": [0.1, 1.0, 10.0]}, "grid": {}, "trainable": False},
    "B02": {"name": "MLP", "fn": run_B02, "group": "Reference (no graph)", "defaults": {}, "grid": {}},
    "B03": {"name": "MLP + Class-Weighted CE", "fn": run_B03, "group": "Reference (no graph)",
            "defaults": {}, "grid": {}},
}

ALL_METHODS = {**METHODS, **REFERENCES}


def tuning_grid(method_id: str) -> dict:
    entry = ALL_METHODS[method_id]
    if entry.get("trainable", True) is False:
        return {}
    return {**_LRWD, **entry["grid"]}


_TUNED_CACHE: dict | None = None


def load_tuned_hparams() -> dict:
    global _TUNED_CACHE
    if _TUNED_CACHE is None:
        _TUNED_CACHE = json.loads(TUNED_HP_PATH.read_text()) if TUNED_HP_PATH.exists() else {}
    return _TUNED_CACHE


def resolve_hparams(method_id: str, dataset_id: str | None = None, overrides: dict | None = None,
                    use_tuned: bool = True) -> dict:
    hp = {**DEFAULT_TRAIN, **ALL_METHODS[method_id]["defaults"]}
    if use_tuned and dataset_id is not None:
        hp.update(load_tuned_hparams().get(str(dataset_id), {}).get(method_id, {}))
    if overrides:
        hp.update(overrides)
    return hp


# ---------------------------------------------------------------------------
# Single-run harness (test-set evaluation happens only here, after selection)
# ---------------------------------------------------------------------------
def run_experiment(method_id: str, data: Data, seed: int = 42, epochs: int | None = None,
                   hp_overrides: dict | None = None, use_tuned: bool = True, **_ignored) -> dict:
    if method_id not in ALL_METHODS:
        raise ValueError(f"Unknown method ID {method_id}. Valid: {list(ALL_METHODS)}")
    entry = ALL_METHODS[method_id]
    overrides = dict(hp_overrides or {})
    if epochs is not None:
        overrides["epochs"] = epochs
    hp = resolve_hparams(method_id, getattr(data, "dataset_id", None), overrides, use_tuned)

    set_seed(seed)
    rng = np.random.RandomState(seed)
    res = entry["fn"](data, hp, rng)

    n = data.num_nodes
    probs = np.asarray(res["probs"])[:n]
    test_mask = data.test_mask.cpu().numpy()
    y_test = data.y.cpu().numpy()[test_mask]
    metrics = compute_metrics(y_test, probs[test_mask].argmax(-1), num_classes=data.num_classes,
                              class_names=data.class_names, y_prob=probs[test_mask])
    metrics.update({
        "method_id": method_id,
        "method": entry["name"],
        "group": entry["group"],
        "seed": seed,
        "train_time_s": round(float(res["train_time"]), 2),
        "peak_mem_mb": round(float(res["peak_mem"]), 2),
        "selected_epoch": int(res["best_epoch"]),
        "epochs_run": int(res["epochs_run"]),
        "best_val_f1": round(float(res["best_val"]), 2),
        "hparams": {k: v for k, v in hp.items()},
        "diagnostics": res.get("diag_at_best", {}),
    })
    return metrics
