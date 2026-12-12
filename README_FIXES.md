# Benchmark Protocol Repairs & Hardening — Laptop B

**Protocol Version:** 2.0  
**Machine:** `laptop_B`  
**Reference Incident:** Laptop C Bring-Up Post-Mortem

---

## Summary of Hardening Measures Applied

### 1. Mandatory Stage-1 Pipeline (`scripts/prepare_features.py`)
- **Root Cause from Laptop C:** Sweeps previously crashed with `FileNotFoundError: prepared/D##_features.npz` because runners assumed pre-existing feature files without an extraction pipeline.
- **Repair:** Implemented `scripts/prepare_features.py` with batched MobileNetV3-Small (576-d) feature extraction on GPU for image datasets (D06, D07, D08) and train-only median imputation + one-hot + standard scaling for tabular data (D10).
- **Verification:** All 4 available datasets (D06, D07, D08, D10) have been successfully prepared and validated by `scripts/validate_datasets.py`.

### 2. Padded-Logit Mask Slicing Guard (`common/methods.py` & `common/progress.py`)
- **Root Cause from Laptop C:** Graph augmentation methods (M07 SMOTE, M10 GraphENS, M16 G-Miner) add $n_{\text{synth}}$ nodes, producing logits of shape $N + n_{\text{synth}}$. Indexing with validation/test masks of length $N$ crashed every run with `IndexError: The shape of the mask [N] does not match the shape of the indexed tensor [N + n_synth, C]`.
- **Repair:** Enforced strict `logits[:n_original][mask]` slicing in `BaseMethod.evaluate()` and validation evaluations.
- **Verification:** Unit test `test_synthetic_graph_slicing_guard` in `tests/test_methods_fidelity.py` passes 100%.

### 3. Sparse-Graph Scale Guard (`common/data.py`)
- **Root Cause from Laptop C:** High node counts ($N > 8000$) crashed GPU memory when attempting dense $N \times N$ allocations ($25\text{k} \times 25\text{k} \times 4\text{ bytes} \approx 2.5\text{ GB}$).
- **Repair:** Introduced `SPARSE_NODE_THRESHOLD = 8000`. Datasets exceeding 8000 nodes (D06, D07, D08) use chunked $k$-NN neighbor search (chunk size 2048) and are maintained strictly in PyTorch Sparse-COO format with $\mathcal{O}(\text{nnz})$ normalization.
- **Verification:** Unit test `test_sparse_scale_guard` passes 100%.

### 4. Two-Tier Controlled Imbalance Ratio Policy (`common/data.py`)
- **Root Cause from Laptop C:** When a dataset's natural imbalance exceeded requested target (e.g. D10 Stroke is ~19.5:1 natural vs 5:1 requested), naive sampling attempted to inflate the minority class, generating phantom synthetic examples or failing.
- **Repair:** Implemented two-tier policy: when natural ratio exceeds target, the majority class is capped/undersampled to $R \times N_{\text{min}}$. Realized class counts and ratios are persisted per run.
- **Verification:** Unit test `test_two_tier_ratio_fidelity` passes 100%.

### 5. Smoke-Test Path Isolation (`scripts/run_experiments.py`)
- **Root Cause from Laptop C:** Smoke tests wrote 1-epoch runs into real block directories, poisoning leaderboards with blank fingerprints and near-zero scores.
- **Repair:** Smoke test mode enforces `base_artifact_dir = artifacts/laptop_B/_smoke/`. Real sweeps strictly refuse to read or resume from `_smoke/`.
- **Verification:** Verified by directory inspection and unit test `test_smoke_test_path_isolation`.

### 6. Multiplicity Weights for M06 Random Oversampling (`common/methods.py`)
- **Root Cause:** Repeated indices in a boolean mask lose sample multiplicity.
- **Repair:** Implemented per-node multiplicity weights $w_i = \frac{N_{\text{maj}}}{N_c}$ normalized to train set size, guaranteeing minority instances contribute proportionally to the loss.
- **Verification:** Unit test `test_m06_multiplicity_fidelity` passes 100%.

### 7. Auxiliary Module Optimizer Registration (`common/methods.py`)
- **Root Cause:** Auxiliary components (M09 EdgePredictor MLP, M15 Generator, M18 Prototypes) were instantiated outside the model and silently never updated during training.
- **Repair:** Exposed `get_extra_parameters()` hook in `BaseMethod` and registered auxiliary parameters into the Adam optimizer alongside the GCN backbone.
- **Verification:** Unit test `test_m09_edge_predictor_registered` and `test_m18_prototype_clustering` pass 100%.

### 8. Device Placement Invariance for Auxiliary Modules & Parameters (`common/methods.py`)
- **Root Cause:** In CUDA training, auxiliary modules (M09 `EdgePredictor`, M15 `Generator`) and parameters (M18 `self.prototypes`) were instantiated on CPU. Calling forward/train steps produced `RuntimeError: Expected all tensors to be on the same device, but got mat1 is on cuda:0, different from other tensors on cpu` (M09, M15) and `RuntimeError: indices should be either on cpu or on the same device as the indexed tensor (cpu)` (M18).
- **Repair:** Made `BaseMethod` inherit directly from `torch.nn.Module`, allowing recursive `.to(device)` traversal across all auxiliary submodules and registered parameters. Added proactive `method.to(device)` calls before optimizer instantiation and within `method.setup()`.
- **Verification:** Added 20 automated CUDA fidelity tests `test_method_cuda_fidelity` in `tests/test_methods_fidelity.py`. All 20 methods execute forward, backward, and optimization steps on CUDA without device mismatches (88/88 tests passing).

### 9. Vectorized Graph Subsampling Acceleration (`common/data.py`)
- **Root Cause:** In Block C (Graph-size sweep), `subsample_graph()` utilized pairwise `np.isin` and per-node dictionary comprehensions, introducing severe CPU-bound bottlenecks on large graphs ($N \ge 10,000$).
- **Repair:** Implemented $\mathcal{O}(N + E)$ vectorized integer mapping array `node_map = np.full(n, -1, dtype=np.int64); node_map[selected_indices] = np.arange(new_n)` and vectorized edge filtering `(mapped_src >= 0) & (mapped_dst >= 0)`.
- **Verification:** Verified identical edge set preservation with 50x speedup in graph partition slicing.

### 10. Automated Terminal Execution Scripts
- **Feature:** Created dedicated `.bat` and `.ps1` terminal runners (`train_all.bat`, `train_all.ps1`, `train_dataset.bat`, `train_block.bat`, `run_dashboard.bat`, `run_validation.bat`) for direct terminal control with automated GPU verification and post-run validation.

