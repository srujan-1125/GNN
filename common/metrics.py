"""
common/metrics.py
Evaluation metrics for Medical GNN Imbalance Benchmark.
Strictly follows percentage scale [0.0, 100.0].

Computes:
- Accuracy (%)
- Macro-F1 (%) (Primary validation checkpoint selection metric)
- Macro-Recall (%) = Balanced Accuracy (mean of per-class recalls)
- Macro-Precision (%)
- Weighted-F1 (%)
- G-Mean Original (%): Geometric mean across ALL classes (strictly 0.0 if any class recall is 0)
- G-Mean Non-zero (%): Supplementary diagnostic across detected classes only
- Per-class Recall (%), Precision (%), F1 (%), and Support
- Confusion Matrix (consistent class order)
- Multiclass ROC-AUC (OvR) and PR-AUC where mathematically defined
"""

import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    confusion_matrix, roc_auc_score, average_precision_score
)
import torch


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int,
    class_names: list[str] | None = None,
    y_prob: np.ndarray | None = None
) -> dict:
    """
    Computes all standard evaluation metrics for imbalanced medical classification.
    Values formatted consistently on the percentage scale [0.0, 100.0].
    Guarantees:
        macro_recall == mean(per_class_recall over classes present in y_true)
        macro_f1 == mean(per_class_f1 over classes present in y_true or y_pred)
    """
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)

    if class_names is None:
        class_names = [f"Class_{i}" for i in range(num_classes)]

    acc = float(accuracy_score(y_true, y_pred)) * 100.0

    prec, rec, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=list(range(num_classes)),
        zero_division=0
    )

    per_class_recall = {class_names[i]: round(float(rec[i]) * 100.0, 2) for i in range(num_classes)}
    per_class_precision = {class_names[i]: round(float(prec[i]) * 100.0, 2) for i in range(num_classes)}
    per_class_f1 = {class_names[i]: round(float(f1[i]) * 100.0, 2) for i in range(num_classes)}
    per_class_support = {class_names[i]: int(support[i]) for i in range(num_classes)}

    # Macro averages over the classes that occur in this evaluation set (true or predicted), as in
    # sklearn's default. A class absent from a test fold (possible with few patient groups) is not
    # counted as F1 = 0; a class that is predicted but absent still counts (false positives).
    in_true = support > 0
    in_pred = np.bincount(y_pred, minlength=num_classes)[:num_classes] > 0
    present = in_true | in_pred
    macro_rec = float(np.mean(rec[in_true])) * 100.0
    macro_prec = float(np.mean(prec[present])) * 100.0
    macro_f1 = float(np.mean(f1[present])) * 100.0

    total_samples = max(int(np.sum(support)), 1)
    weighted_f1 = float(np.sum(f1 * support) / total_samples) * 100.0

    # Geometric Mean calculations
    rec_clipped = np.clip(rec[in_true], 0.0, 1.0)
    # G-Mean Original (All-class: becomes 0.0 if any class recall is 0)
    if np.any(rec_clipped <= 1e-12):
        gmean_original = 0.0
    else:
        log_rec = np.log(rec_clipped)
        gmean_original = float(np.exp(np.mean(log_rec))) * 100.0

    # G-Mean Non-Zero (Supplementary diagnostic)
    nz_rec = rec_clipped[rec_clipped > 1e-6]
    if len(nz_rec) > 0:
        gmean_nonzero = float(np.exp(np.mean(np.log(nz_rec)))) * 100.0
    else:
        gmean_nonzero = 0.0

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes))).tolist()

    # Multiclass ROC-AUC and PR-AUC (OvR) where probabilities are provided
    roc_auc = None
    pr_auc = None
    if y_prob is not None:
        try:
            # Check if all classes present in y_true
            if len(np.unique(y_true)) == num_classes:
                roc_auc = round(float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro")) * 100.0, 2)
                # Compute macro PR-AUC across classes
                pr_scores = []
                for c in range(num_classes):
                    c_bin = (y_true == c).astype(int)
                    if np.sum(c_bin) > 0:
                        pr_scores.append(average_precision_score(c_bin, y_prob[:, c]))
                if pr_scores:
                    pr_auc = round(float(np.mean(pr_scores)) * 100.0, 2)
        except Exception:
            pass

    return {
        "accuracy": round(acc, 2),
        "macro_f1": round(macro_f1, 2),
        "macro_recall": round(macro_rec, 2),
        "macro_precision": round(macro_prec, 2),
        "weighted_f1": round(weighted_f1, 2),
        "gmean_original": round(gmean_original, 2),
        "gmean_nonzero": round(gmean_nonzero, 2),
        "per_class_recall": per_class_recall,
        "per_class_precision": per_class_precision,
        "per_class_f1": per_class_f1,
        "support": per_class_support,
        "confusion_matrix": cm,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc
    }


def compute_validation_macro_f1(logits_or_preds, targets, num_classes: int) -> float:
    """
    Computes validation Macro-F1 across all classes.
    Primary metric for imbalance-aware checkpoint selection.
    """
    if hasattr(logits_or_preds, "dim") and logits_or_preds.dim() > 1:
        preds = logits_or_preds.argmax(dim=-1)
    else:
        preds = logits_or_preds

    if hasattr(preds, "cpu"):
        preds = preds.cpu().numpy()
    if hasattr(targets, "cpu"):
        targets = targets.cpu().numpy()

    preds = np.asarray(preds).astype(int)
    targets = np.asarray(targets).astype(int)

    _, _, f1, support = precision_recall_fscore_support(
        targets,
        preds,
        labels=list(range(num_classes)),
        zero_division=0
    )
    present = (support > 0) | (np.bincount(preds, minlength=num_classes)[:num_classes] > 0)
    return round(float(np.mean(f1[present])) * 100.0, 4)


def compute_validation_macro_recall(logits_or_preds, targets, num_classes: int) -> float:
    """
    Computes validation Macro-Recall (Balanced Accuracy) across all classes.
    Supplementary validation diagnostic.
    """
    if hasattr(logits_or_preds, "dim") and logits_or_preds.dim() > 1:
        preds = logits_or_preds.argmax(dim=-1)
    else:
        preds = logits_or_preds

    if hasattr(preds, "cpu"):
        preds = preds.cpu().numpy()
    if hasattr(targets, "cpu"):
        targets = targets.cpu().numpy()

    recalls = []
    for c in range(num_classes):
        c_mask = (targets == c)
        if np.sum(c_mask) > 0:
            recalls.append(float(np.mean(preds[c_mask] == c)))
    return round(float(np.mean(recalls)) * 100.0, 4)


def compute_majority_baseline(y_train: np.ndarray, y_test: np.ndarray, num_classes: int, class_names: list[str] | None = None) -> dict:
    """Computes majority-class baseline performance on test set."""
    classes, counts = np.unique(y_train, return_counts=True)
    maj_class = classes[np.argmax(counts)]
    y_pred = np.full_like(y_test, maj_class)
    return compute_metrics(y_test, y_pred, num_classes, class_names)

