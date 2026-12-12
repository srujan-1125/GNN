# Methods (M01–M20) and reference baselines (B01–B03)

Implementation: `common/methods.py`. Unless stated otherwise the backbone is a 2-layer GCN (hidden 128,
dropout 0.5), trained with the shared engine (`fit`): Adam, ≤300 epochs, early stopping (patience 50) on
validation macro-F1, best checkpoint restored. **Tuned** = selected on split 0 validation from
lr {1e-2, 5e-3} × wd {5e-4, 5e-5} × the listed parameter (`scripts/tune.py`).

Synthetic-node methods (M08–M10) balance every class to the majority count. The total number of synthetic
nodes is capped at 2× the labeled set (GPU memory guard, 6 GB). The cap only applies on D01 and is
logged per run (`diagnostics.synthetic_per_class`).

| ID | Method | Family | What the code does | Tuned parameter (default) |
|---|---|---|---|---|
| M01 | Standard GCN | baseline | GCN (Kipf & Welling 2017), unweighted CE | – |
| M02 | Class-Weighted CE | cost-sensitive | CE with inverse-frequency weights (mean 1) | – |
| M03 | Focal Loss | cost-sensitive | Lin et al. 2017, multiclass, no α | γ ∈ {1, 2} (2) |
| M04 | Class-Balanced Loss | cost-sensitive | Cui et al. 2019, effective-number weights | β ∈ {0.99, 0.999, 0.9999} (0.9999) |
| M05 | Logit Adjustment | cost-sensitive | Menon et al. 2021 logit-adjusted loss: train on f(x)+τ·log π, predict with f(x) | τ ∈ {0.5, 1, 1.5} (1) |
| M06 | Random Oversampling | sampling | each class resampled with replacement to ratio × n_max; repeats kept in the loss | ratio ∈ {0.5, 1} (1) |
| M07 | Random Undersampling | sampling | each class capped at factor × n_min | factor ∈ {1, 2} (1) |
| M08 | SMOTE-GCN | sampling | SMOTE in input space (random source + one of its k nearest same-class neighbours, λ~U(0,1)). The synthetic node inherits the source node's edges (the "GCN+SMOTE" baseline of Zhao et al. 2021) | k ∈ {3, 5} (5) |
| M09 | GraphSMOTE | graph imbalance | Zhao, Zhang & Wang, WSDM 2021. Mean-aggregation GraphConv encoder → SMOTE in embedding space with the nearest same-class neighbour → bilinear edge generator σ(hᵤᵀSh_v), pre-trained 50 epochs on edge reconstruction, links each synthetic node to its top-8 predicted original nodes with score > 0.5 (soft, differentiable weights) → GraphConv classifier. Loss = CE + λ·L_edge (BCE on edges vs. sampled non-edges) | λ ∈ {0.1, 1} (1) |
| M10 | GraphENS | graph imbalance | Park, Song & Yang, ICLR 2022. After 5 warm-up epochs, each epoch: minority target u, partner v drawn from all labeled nodes with p ∝ log(n_y)/n_y, λ~Beta(2,2). Saliency mixing: the partner's most salient input features (sampled from its normalised |∂L/∂x|) are taken from u. Ego-network: deg(u) neighbours, each from N(v) with prob. (1−λ)·exp(−KL(p_u‖p_v)), else from N(u). The synthetic node gets u's label | masked feature fraction ∈ {0.01, 0.05} (0.05) |
| M11 | ReNode | topology re-weighting | Chen et al., NeurIPS 2021. PPR (α=0.15, 30 power iterations) class influence; Totoro conflict per labeled node; cosine-annealed rank weight w ∈ [0.5, 1.5], **lowest conflict → highest weight**; multiplied by inverse-frequency class weights (paper's quantity + topology setting) | – |
| M12 | GAT | architecture | 2 layers, 4 heads × 32, plain CE | – |
| M13 | GraphSAGE | architecture | mean aggregation, plain CE | – |
| M14 | GIN | architecture | MLP aggregators with BatchNorm, learnable ε, plain CE | – |
| M15 | APPNP | architecture | MLP + PPR propagation K=10; **no edge dropout** (see note) | α ∈ {0.1, 0.2} (0.1) |
| M16 | GCNII | architecture | initial residual + identity mapping, 2 propagation layers | α ∈ {0.1, 0.2} (0.1) |
| M17 | GraphUAT | semi-supervised | uncertainty-aware self-training: after 15 epochs, unlabeled pool nodes with MC-dropout (5 passes) confidence > τ **and** normalised entropy < 0.25 get pseudo-labels (weight 0.5), re-selected every epoch | τ ∈ {0.8, 0.9} (0.85) |
| M18 | GraphUAT + Cluster | semi-supervised | M17's uncertainty criterion plus (1) a **class-balanced quota**: at most Q = 0.1·\|unlabeled\|/C per predicted class, most confident first, and (2) **cluster verification**: the predicted class must equal the nearest labeled-class prototype in both input space (cosine) and hidden space (L2) | τ ∈ {0.6, 0.8} (0.7) |
| M19 | CBST | semi-supervised | Zou et al., ECCV 2018. Class-wise thresholds: among unlabeled nodes predicted as c, keep the top p fraction by confidence; p grows linearly from 0.2 to p_end | p_end ∈ {0.3, 0.5} (0.5) |
| M20 | Label Propagation | graph baseline (no parameters) | Zhou et al. 2004 normalised propagation with clamped labels and class mass normalisation (Zhu et al. 2003). Scores are row-normalised (no softmax); α chosen on validation from {0.5, 0.7, 0.85, 0.95} | – |
| B01 | LogReg (balanced) | reference, no graph | scikit-learn logistic regression, balanced weights, C ∈ {0.1, 1, 10} chosen on validation | – |
| B02 | MLP | reference, no graph | 2-layer MLP, CE | lr/wd only |
| B03 | MLP + CW-CE | reference, no graph | 2-layer MLP, inverse-frequency CE | lr/wd only |

## Implementation notes and known deviations (state these in the paper)

* **M09 GraphSMOTE.** The reference code reconstructs the dense adjacency. For N up to 79k we train the edge
  generator on sampled positive/negative pairs and connect synthetic nodes through their top-8 predicted links.
  SMOTE pairs and predicted links are refreshed every 10 epochs (embeddings and link weights are recomputed,
  differentiably, every epoch). On graphs with > 8,192 nodes (D01 only), link targets are searched in a random
  pool of 8,192 nodes per refresh instead of all nodes (one D01 run: 44 min -> 2.5 min).
  The classifier uses mean-aggregation `GraphConv` with edge weights (GraphSAGE-style).
* **M10 GraphENS.** Neighbour sampling uses 1-hop neighbourhoods. KL-weighted mixing follows the paper's idea
  in a simplified closed form (above). The backbone is a GCN.
* **M11 ReNode.** PPR is computed by power iteration (no dense inverse); the conflict formula is unchanged.
* **M15 APPNP.** PyG's `APPNP(dropout=p)` drops edges at each of the K steps. With p = 0.5, K = 10 the model
  did not train on these graphs (train loss stuck at ≈1.57; APTOS test AUC 0.67 → 0.89 without it), so
  edge dropout is 0. Feature dropout is unchanged.
* **M17/M18 naming.** "GraphUAT" is this benchmark's name for MC-dropout uncertainty-aware self-training on
  graphs, not a single canonical paper. Cite MC dropout (Gal & Ghahramani 2016) and uncertainty-aware
  self-training (Mukherjee & Awadallah 2020). M18 is the benchmark's class-balanced, prototype-verified variant.
  In version 1, M18 was effectively identical to M17 (its cluster filter never rejected a node). v3 fixes this.
* Pseudo-label accuracy is logged for diagnostics only (computed against unlabeled-pool labels after the
  fact). It is never used for training or selection.

## Version-1 → v3 changes affecting methods

| ID | v1 behaviour | v3 |
|---|---|---|
| M06 | balanced to 0.5 × n_max | 1.0 × n_max (tuned {0.5, 1}) |
| M07 | capped at 2 × n_min | factor tuned {1, 2} |
| M08 | random same-class partner (not SMOTE), ≤300 synthetic nodes total, self-loops only | true k-NN SMOTE, full balancing, inherits source edges |
| M09 | edge predictor created but never used; ≤50 nodes/class | edge generator trained (pretrain + λ·L_edge) and used to wire synthetic nodes |
| M10 | saliency ≈ sigmoid(|grad|) ≈ 0.5 everywhere (plain 50/50 mixup); ≤50 nodes/class | Beta(2,2) mixing, saliency-sampled feature masking, KL-weighted ego-network |
| M11 | weight exp(1 − p_c): **boundary nodes up-weighted** (reverse of ReNode), 5 PPR iterations | Totoro conflict + cosine rank weights (low conflict up-weighted), 30 iterations, × class weights |
| M15 | 50% edge dropout at every propagation step (did not train) | no edge dropout |
| M18 | identical to M17 | class-balanced quota + dual-space prototype check |
| M19 | threshold from all nodes' class-c probability | threshold within nodes predicted as c, curriculum p |
| M20 | softmax over tiny normalised scores (AUC not meaningful) | row-normalised scores, α chosen on validation |
| all | 80 epochs (most runs still improving), no tuning | 300 epochs + early stopping, equal-budget tuning |
