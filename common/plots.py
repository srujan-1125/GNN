"""
common/plots.py
Publication-quality plotting functions for Medical GNN Imbalance Benchmark.
Saves in both PNG (300 DPI) and PDF vector formats.
"""

from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

# Set publication style
sns.set_theme(style="whitegrid", font="sans-serif")
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
plt.rcParams["axes.edgecolor"] = "#333333"
plt.rcParams["axes.linewidth"] = 0.8


def _save_dual_format(fig, path: Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    pdf_path = path.with_suffix(".pdf")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)


def plot_blockA_grouped_bar(df_summary: pd.DataFrame, out_path: Path, title: str):
    """Grouped bar plot comparing Macro-Recall and Macro-F1 across 20 methods."""
    fig, ax = plt.subplots(figsize=(14, 6), dpi=300)
    df_sorted = df_summary.sort_values("macro_f1_mean", ascending=False).reset_index(drop=True)

    x = np.arange(len(df_sorted))
    width = 0.38

    rec_bars = ax.bar(x - width/2, df_sorted["macro_recall_mean"], width, yerr=df_sorted.get("macro_recall_std", None),
                      label="Macro-Recall (Balanced Acc)", color="#2b5c8f", capsize=3, alpha=0.9)
    f1_bars = ax.bar(x + width/2, df_sorted["macro_f1_mean"], width, yerr=df_sorted.get("macro_f1_std", None),
                     label="Macro-F1", color="#e06666", capsize=3, alpha=0.9)

    ax.set_ylabel("Score (%)", fontsize=12)
    ax.set_title(f"Block A: Performance Across 20 GNN Methods on {title} (Natural Imbalance)", fontsize=13, pad=12)
    ax.set_xticks(x)
    labels = [f"{mid}\n{name}" for mid, name in zip(df_sorted["method_id"], df_sorted["method"])]
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=9)
    ax.set_ylim(0, 105)
    ax.legend(frameon=True, loc="upper right")
    plt.tight_layout()
    _save_dual_format(fig, out_path)


def plot_blockA_heatmaps(df_per_class: pd.DataFrame, out_recall: Path, out_f1: Path, title: str):
    """Heatmaps showing per-class recall and per-class F1 for each method."""
    rec_cols = [c for c in df_per_class.columns if c.startswith("recall_")]
    f1_cols = [c for c in df_per_class.columns if c.startswith("f1_")]

    if rec_cols:
        fig, ax = plt.subplots(figsize=(10, 8), dpi=300)
        rec_data = df_per_class.set_index("method")[rec_cols]
        rec_data.columns = [c.replace("recall_", "") for c in rec_cols]
        sns.heatmap(rec_data, annot=True, fmt=".1f", cmap="Blues", cbar_kws={"label": "Recall (%)"}, ax=ax)
        ax.set_title(f"Block A: Per-Class Recall Heatmap ({title})", fontsize=12, pad=10)
        ax.set_ylabel("Method")
        plt.tight_layout()
        _save_dual_format(fig, out_recall)

    if f1_cols:
        fig, ax = plt.subplots(figsize=(10, 8), dpi=300)
        f1_data = df_per_class.set_index("method")[f1_cols]
        f1_data.columns = [c.replace("f1_", "") for c in f1_cols]
        sns.heatmap(f1_data, annot=True, fmt=".1f", cmap="Reds", cbar_kws={"label": "F1-Score (%)"}, ax=ax)
        ax.set_title(f"Block A: Per-Class F1-Score Heatmap ({title})", fontsize=12, pad=10)
        ax.set_ylabel("Method")
        plt.tight_layout()
        _save_dual_format(fig, out_f1)


def plot_blockB_imbalance_lines(df_b: pd.DataFrame, out_path: Path, title: str):
    """Imbalance-ratio sweep curve."""
    fig, ax = plt.subplots(figsize=(10, 6), dpi=300)
    for mid, grp in df_b.groupby("method_id"):
        grp_sorted = grp.sort_values("ratio_num")
        m_name = grp["method"].iloc[0]
        y_val = grp_sorted["macro_f1_mean"] if "macro_f1_mean" in grp_sorted else grp_sorted["macro_f1"]
        ax.plot(grp_sorted["ratio_num"], y_val, marker="o", label=f"{mid} ({m_name})")

    ax.set_xscale("log")
    ax.set_xlabel("Imbalance Ratio (Max / Min Class Count)", fontsize=11)
    ax.set_ylabel("Macro-F1 (%)", fontsize=11)
    ax.set_title(f"Block B: Robustness to Controlled Imbalance Ratios ({title})", fontsize=12, pad=10)
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    plt.tight_layout()
    _save_dual_format(fig, out_path)


def plot_blockB_imbalance_heatmap(df_b: pd.DataFrame, out_path: Path, title: str):
    """Heatmap of methods vs imbalance ratios."""
    fig, ax = plt.subplots(figsize=(10, 7), dpi=300)
    val_col = "macro_f1_mean" if "macro_f1_mean" in df_b else "macro_f1"
    pivot_df = df_b.pivot(index="method", columns="ratio_label", values=val_col)
    sns.heatmap(pivot_df, annot=True, fmt=".1f", cmap="YlOrRd", cbar_kws={"label": "Macro-F1 (%)"}, ax=ax)
    ax.set_title(f"Block B: Method Performance vs Imbalance Ratio ({title})", fontsize=12, pad=10)
    ax.set_ylabel("Method")
    plt.tight_layout()
    _save_dual_format(fig, out_path)


def plot_blockC_size_lines(df_c: pd.DataFrame, out_path: Path, title: str):
    """Graph size fraction vs Macro-F1."""
    fig, ax = plt.subplots(figsize=(10, 6), dpi=300)
    for mid, grp in df_c.groupby("method_id"):
        grp_sorted = grp.sort_values("fraction")
        m_name = grp["method"].iloc[0]
        y_val = grp_sorted["macro_f1_mean"] if "macro_f1_mean" in grp_sorted else grp_sorted["macro_f1"]
        ax.plot(grp_sorted["fraction"] * 100, y_val, marker="s", label=f"{mid} ({m_name})")

    ax.set_xlabel("Graph Size (% of Nodes)", fontsize=11)
    ax.set_ylabel("Macro-F1 (%)", fontsize=11)
    ax.set_title(f"Block C: Scalability Across Graph Size Fractions ({title})", fontsize=12, pad=10)
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    plt.tight_layout()
    _save_dual_format(fig, out_path)


def plot_blockC_time_memory(df_c: pd.DataFrame, out_path: Path, title: str):
    """Training time and memory scaling curves."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), dpi=300)
    for mid, grp in df_c.groupby("method_id"):
        grp_sorted = grp.sort_values("fraction")
        m_name = grp["method"].iloc[0]
        t_val = grp_sorted["train_time_s_mean"] if "train_time_s_mean" in grp_sorted else grp_sorted.get("train_time_s", 0)
        mem_val = grp_sorted["peak_mem_mb_mean"] if "peak_mem_mb_mean" in grp_sorted else grp_sorted.get("peak_mem_mb", 0)
        ax1.plot(grp_sorted["fraction"] * 100, t_val, marker="^", label=f"{mid}")
        ax2.plot(grp_sorted["fraction"] * 100, mem_val, marker="v", label=f"{mid}")

    ax1.set_xlabel("Graph Size (%)")
    ax1.set_ylabel("Training Time (seconds)")
    ax1.set_title("Training Time vs Graph Size")
    ax1.legend(fontsize=8)

    ax2.set_xlabel("Graph Size (%)")
    ax2.set_ylabel("Peak VRAM Memory (MB)")
    ax2.set_title("Peak VRAM vs Graph Size")
    ax2.legend(fontsize=8)

    plt.suptitle(f"Block C Computational Scalability ({title})", fontsize=13)
    plt.tight_layout()
    _save_dual_format(fig, out_path)


def plot_blockD_k_sensitivity(df_k: pd.DataFrame, out_path: Path, title: str):
    """k-NN connectivity sensitivity curve."""
    fig, ax = plt.subplots(figsize=(10, 6), dpi=300)
    for mid, grp in df_k.groupby("method_id"):
        grp_sorted = grp.sort_values("k")
        m_name = grp["method"].iloc[0]
        y_val = grp_sorted["macro_f1_mean"] if "macro_f1_mean" in grp_sorted else grp_sorted["macro_f1"]
        ax.plot(grp_sorted["k"], y_val, marker="D", label=f"{mid} ({m_name})")

    ax.set_xlabel("k-NN Connectivity Parameter (k)", fontsize=11)
    ax.set_ylabel("Macro-F1 (%)", fontsize=11)
    ax.set_title(f"Block D: Sensitivity to k-NN Neighborhood Size ({title})", fontsize=12, pad=10)
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    plt.tight_layout()
    _save_dual_format(fig, out_path)

