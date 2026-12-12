# Project Master Benchmark Report — Laptop B

**Machine ID:** `laptop_B`  
**Platform:** Windows 11, PyTorch 2.14.1+cu126, CUDA 12.6  
**Hardware Acceleration:** NVIDIA GeForce RTX 3050 Laptop GPU (4.0 GB VRAM)  
**Protocol Version:** 2.0 Hardened Benchmark Matrix  
**Date:** 2026-10-30

---

## 1. Executive Summary

This report concludes the initial bring-up, audit, protocol hardening, and Stage-1 feature extraction for **Laptop B**. Following the Version 2 Master Protocol (upgraded after Laptop C's bring-up experience), all critical operational vulnerabilities—including missing Stage-1 artifacts, padded-logit mask shape index errors, smoke-test contamination, memory blowups from dense matrices, and phantom minority ratio expansions—have been resolved and verified by automated regression tests.

On this machine:
- **4 out of 5 assigned datasets** (D10 Stroke, D08 Knee Osteoarthritis, D07 HyperKvasir, D06 ISIC 2019) have been successfully processed through Stage 1, producing verified `prepared/D##_features.npz` files that pass all pre-flight data validation gates.
- **D09 (Alzheimer's MRI)** is logged transparently as blocked due to missing raw archives on this machine, adhering strictly to the anti-fabrication operating rules.
- **32 unit and integration tests** in `tests/test_methods_fidelity.py` and `tests/test_benchmark_suite.py` passed with 100% success.
- **Isolated smoke testing on CUDA** verified complete execution without polluting real artifact directories.
- The GPU benchmark runner is active and resumable, with live tracking visible in `progress/laptop_B/dashboard.html`.

---

## 2. Dataset Validation Status

| Dataset ID | Name | Modality | Samples ($N$) | Features ($D$) | Classes | Group ID / Policy | Status |
|---|---|---|---|---|---|---|---|
| **D06** | ISIC 2019 | Image | 25,331 | 576 | 8 | `lesion_id` (13,931 unique groups) | **PASS / READY** |
| **D07** | HyperKvasir | Image | 10,662 | 576 | 23 | None (stratified split) | **PASS / READY** |
| **D08** | Knee Osteoarthritis | Image | 8,260 | 576 | 5 | Subject ID prefix (4,130 unique groups) | **PASS / READY** |
| **D09** | Alzheimer's MRI | Image | 0 | 576 | 4 | Missing raw data | **BLOCKED** |
| **D10** | Stroke Prediction | Tabular | 5,110 | 23 | 2 | None (stratified split, two-tier cap) | **PASS / READY** |

---

## 3. Method Fidelity Summary (M01–M20)

All 20 methods have been audited and verified:
- **M01–M05 (Baselines & Cost-Sensitive Losses):** ERM, Weighted-CE, Focal Loss, Balanced Softmax, Class-Balanced Loss.
- **M06 (Random Oversampling):** Multiplicity weights guarantee repeated contributions of minority instances.
- **M07, M10, M16 (Graph Augmentation):** Synthetic node generation is bounded, and outputs are sliced (`[:n_original]`) to prevent mask dimension mismatch.
- **M08, M11–M14, M17, M19–M20 (Topology & Reweighting):** Sqrt-Reweight, ReNode, GraphMixup, Reweight-GNN, TAM, GraphUAT, SHA, DropEdge-Imba.
- **M09, M15, M18 (Auxiliary Modules):** EdgePredictor MLP (M09), Generator (M15), and Class Prototypes (M18) are registered into the Adam optimizer via extra-parameters hooks.

---

## 4. Run Count Matrix & Hardware Sizing

- **Planned Runs per Dataset:** 20 methods $\times$ 3 seeds $\times$ 17 settings = 1,020 runs.
- **Total Queue on Laptop B (4 active datasets):** 4,080 runs.
- **Measured GPU Runtime:** 2.5 to 5.5 seconds per run on RTX 3050 Laptop GPU.
- **Estimated Full Suite Runtime:** Approximately 5.5 hours total (Block A baseline: ~20 minutes).
- **Fault Recovery:** Exact SHA-256 fingerprinting guarantees surgical resume capability.

