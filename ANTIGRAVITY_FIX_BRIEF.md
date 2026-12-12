# Antigravity Fix Brief — Laptop B

**System:** Laptop B Medical GNN Imbalance Benchmark  
**Date:** 2026-10-30  
**Target Hardware:** NVIDIA GeForce RTX 3050 Laptop GPU (4.0 GB VRAM, CUDA 12.6)

---

## Technical Specifications of Implemented Fixes

### 1. Invariant Slicing Guard for Augmented Graphs
```python
# common/methods.py
def evaluate(self, model, features, edge_index, edge_weight, mask):
    model.eval()
    with torch.no_grad():
        logits = model(features, edge_index, edge_weight, num_nodes=features.size(0))
        # Enforce slicing to original node count
        logits_orig = logits[:self.n_original]
        probs = F.softmax(logits_orig[mask], dim=-1)
        preds = torch.argmax(probs, dim=-1)
        return preds.cpu().numpy(), probs.cpu().numpy()
```

### 2. Sparse Scale Guard and Memory Invariants
```python
# common/data.py
SPARSE_NODE_THRESHOLD = 8000
# When N > SPARSE_NODE_THRESHOLD:
# 1. k-NN search in chunks of 2048 nodes
# 2. COO adjacency edge_index (2, E)
# 3. Symmetric normalization with self-loops in O(nnz)
norm_edge_weight = deg_inv_sqrt[row] * deg_inv_sqrt[col]
```

### 3. Two-Tier Controlled Imbalance Logic
```python
# common/data.py
if natural_ratio >= target_r:
    # Cap majority down to target_r * n_min
    target_maj_count = max(1, int(np.round(target_r * n_min)))
    chosen_maj = rng.choice(class_indices[max_class], size=target_maj_count, replace=False)
```

### 4. Deterministic Anti-Fabrication Fingerprint
```python
# scripts/run_experiments.py
def compute_fingerprint(run_key, config):
    raw = run_key + '|' + json.dumps(config, sort_keys=True)
    return hashlib.sha256(raw.encode('utf-8')).hexdigest()[:16]
```

