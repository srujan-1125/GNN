"""
scripts/statistics.py
Statistical analysis of the benchmark (run after scripts/aggregate_results.py).

Block A (natural imbalance)
  * Friedman test over (dataset x split) units (seeds averaged), all methods incl. references.
  * Average ranks + Nemenyi critical difference (alpha = 0.05) and CD diagram.
  * Wilcoxon signed-rank tests over paired (dataset, split, seed) runs, Holm-corrected:
      every method vs M01 (Standard GCN)  -> "does the imbalance method help?"
      every method vs B03 (MLP + CW-CE)   -> "does the graph help?"
Block B (ratio at fixed budget): slope of macro-F1 vs log10(rho) and drop from 5:1 to the largest ratio.
Block C (labeled fraction):       normalised area under the macro-F1 vs labeled-fraction curve.
Block D (k):                      macro-F1 range across k, best k, and edge homophily per k.
Backbone ablation (if present):   per-method Block A macro-F1 MobileNetV3 vs DINOv2 + paired Wilcoxon.

Outputs: analysis_output/stats_*.csv and analysis_output/figures/*.png (300 dpi) + .pdf
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))
from common.config import ARTIFACTS_DIR  # noqa: E402
RUNS = ARTIFACTS_DIR / "all_runs_summary.csv"
OUT = ROOT_DIR / "analysis_output"
FIG = OUT / "figures"
MAIN = "main"

# Validated categorical slots 1-3 (dataviz reference palette, all-pairs CVD-safe); others recede to grey.
HIGHLIGHT = ["#2a78d6", "#eb6834", "#1baf7a"]
GREY = "#c9c8c3"
INK, INK2 = "#0b0b0b", "#52514e"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#ebeae6", "grid.linewidth": 0.6, "figure.dpi": 100})


def save(fig, name: str):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def holm(pvals: pd.Series) -> pd.Series:
    order = pvals.sort_values().index
    m = len(pvals)
    adj, running = {}, 0.0
    for i, idx in enumerate(order):
        running = max(running, min(1.0, (m - i) * pvals[idx]))
        adj[idx] = running
    return pd.Series(adj)[pvals.index]


# ---------------------------------------------------------------------------
# Block A
# ---------------------------------------------------------------------------
def block_a(df: pd.DataFrame) -> list[str]:
    a = df[(df.block == "Block_A") & (df.backbone == MAIN)]
    unit = a.groupby(["dataset_id", "split", "method_id"]).macro_f1.mean().unstack("method_id").dropna(axis=1)
    methods = list(unit.columns)
    fried = stats.friedmanchisquare(*[unit[m].to_numpy() for m in methods])
    ranks = unit.rank(axis=1, ascending=False)
    avg_rank = ranks.mean().sort_values()
    k, n = len(methods), len(unit)
    q = stats.studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2)
    cd = q * np.sqrt(k * (k + 1) / (6 * n))
    pd.DataFrame({"avg_rank": avg_rank.round(3)}).to_csv(OUT / "stats_blockA_avg_ranks.csv")
    names = a.drop_duplicates("method_id").set_index("method_id")["method"]

    paired = a.pivot_table(index=["dataset_id", "split", "seed"], columns="method_id", values="macro_f1").dropna()
    rows = []
    for ref in ["M01", "B03"]:
        if ref not in paired:
            continue
        res = {}
        for m in paired.columns:
            if m == ref:
                continue
            diff = paired[m] - paired[ref]
            p = stats.wilcoxon(diff).pvalue if np.any(diff != 0) else 1.0
            res[m] = (diff.mean(), diff.median(), (diff > 0).mean(), p)
        pv = holm(pd.Series({m: r[3] for m, r in res.items()}))
        for m, r in res.items():
            rows.append({"reference": ref, "method_id": m, "method": names.get(m), "mean_diff_f1": round(r[0], 2),
                         "median_diff_f1": round(r[1], 2), "win_rate": round(r[2], 3), "p_wilcoxon": r[3],
                         "p_holm": pv[m], "significant_0.05": bool(pv[m] < 0.05)})
    pd.DataFrame(rows).to_csv(OUT / "stats_blockA_wilcoxon_holm.csv", index=False)

    lb = a.groupby(["dataset_id", "method_id"]).macro_f1.agg(["mean", "std"]).round(2)
    lb = lb["mean"].astype(str) + " ± " + lb["std"].astype(str)
    lb.unstack("dataset_id").to_csv(OUT / "stats_blockA_leaderboard_macro_f1.csv")

    cd_diagram(avg_rank, cd, names, f"Block A — average rank over {n} dataset×split units "
                                    f"(Friedman p={fried.pvalue:.1e}, Nemenyi CD={cd:.2f})")
    return [f"Block A: Friedman chi2={fried.statistic:.1f}, p={fried.pvalue:.2e}, k={k}, N={n}, CD={cd:.2f}",
            f"  best average ranks: " + ", ".join(f"{m} {names.get(m)} ({r:.1f})" for m, r in avg_rank.head(5).items())]


def cd_diagram(avg_rank: pd.Series, cd: float, names: pd.Series, title: str):
    k = len(avg_rank)
    fig, ax = plt.subplots(figsize=(10, 0.28 * k + 1.6))
    ax.set_xlim(1, k)
    ax.set_ylim(-1, k + 1)
    ax.invert_xaxis()
    ax.grid(False)
    ax.spines[["left", "bottom"]].set_visible(False)
    ax.set_yticks([])
    ax.xaxis.tick_top()
    ax.set_xlabel("average rank (1 = best)", color=INK2)
    ax.xaxis.set_label_position("top")
    for i, (m, r) in enumerate(avg_rank.items()):
        y = k - i
        ref = m.startswith("B")
        ax.plot([r], [y], "o", ms=5, color=HIGHLIGHT[2] if ref else HIGHLIGHT[0])
        ax.text(r - 0.15, y, f"{m} {names.get(m, '')}" + ("  [no graph]" if ref else ""), va="center",
                fontsize=8, color=INK)
    best = avg_rank.iloc[0]
    end = min(best + cd, k)  # clip: with few units the CD can exceed the rank range
    ax.plot([best, end], [k + 0.6] * 2, color=INK, lw=2)
    ax.text((best + end) / 2, k + 0.85, f"CD = {cd:.2f}" + (" (wider than the axis)" if best + cd > k else ""),
            ha="center", fontsize=8, color=INK2)
    # methods not significantly different from the best (within CD)
    ax.axvspan(best, end, color="#f1f0ec", zorder=0)
    ax.set_title(title, fontsize=9, color=INK, pad=28)
    save(fig, "blockA_critical_difference")


# ---------------------------------------------------------------------------
# Curves for Blocks B-D (grey context + 3 highlighted, directly labelled series)
# ---------------------------------------------------------------------------
def highlight_set(df: pd.DataFrame) -> list[str]:
    path = OUT / "stats_blockA_avg_ranks.csv"
    best_gnn = "M13"
    if path.exists():
        r = pd.read_csv(path, index_col=0)
        gnn = [m for m in r.index if m.startswith("M") and m != "M01"]
        best_gnn = gnn[0] if gnn else best_gnn
    return ["M01", best_gnn, "B03"]


def curves(df: pd.DataFrame, block: str, xcol: str, xlabel: str, name: str, logx: bool = False):
    sub = df[(df.block == block) & (df.backbone == MAIN)].copy()
    if sub.empty:
        return
    datasets = sorted(sub.dataset_id.unique())
    hl = highlight_set(df)
    names = sub.drop_duplicates("method_id").set_index("method_id")["method"]
    fig, axes = plt.subplots(1, len(datasets), figsize=(3.1 * len(datasets), 2.9), sharey=False, squeeze=False)
    for ax, ds in zip(axes[0], datasets):
        d = sub[sub.dataset_id == ds]
        g = d.groupby(["method_id", xcol]).macro_f1.mean().reset_index()
        for m, gm in g.groupby("method_id"):
            if m in hl:
                continue
            ax.plot(gm[xcol], gm.macro_f1, color=GREY, lw=1, zorder=1)
        ends = []
        for color, m in zip(HIGHLIGHT, hl):
            gm = g[g.method_id == m].sort_values(xcol)
            if gm.empty:
                continue
            ax.plot(gm[xcol], gm.macro_f1, color=color, lw=2, marker="o", ms=4, zorder=3,
                    label=f"{m} {names.get(m, '')}")
            ends.append([gm.macro_f1.iloc[-1], m, gm[xcol].iloc[-1]])
        # direct end labels, nudged apart so they never overlap
        lo, hi = d.macro_f1.min(), d.macro_f1.max()
        gap = 0.05 * max(hi - lo, 1.0)
        ends.sort()
        for i in range(1, len(ends)):
            ends[i][0] = max(ends[i][0], ends[i - 1][0] + gap)
        for y, m, x in ends:
            ax.annotate(m, (x, y), xytext=(5, 0), textcoords="offset points", fontsize=7, color=INK, va="center",
                        annotation_clip=False)
        xs = sorted(g[xcol].dropna().unique())
        if logx:
            ax.set_xscale("log")
            ax.minorticks_off()
        ax.set_xticks(xs)
        ax.set_xticklabels([f"{v:g}" for v in xs])
        ax.set_title(ds, fontsize=9, color=INK)
        ax.set_xlabel(xlabel)
    axes[0][0].set_ylabel("test macro-F1 (%)")
    handles, labels = axes[0][0].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], color=GREY, lw=1))
    labels.append("other methods")
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout()
    save(fig, name)


def block_b(df: pd.DataFrame) -> list[str]:
    b = df[(df.block == "Block_B") & (df.backbone == MAIN)].copy()
    if b.empty:
        return []
    b = b[b.setting != "Natural"].copy()
    b["rho"] = b.setting.str.split(":").str[0].astype(float)
    b["log_rho"] = np.log10(b.rho)
    rows = []
    for (ds, m), g in b.groupby(["dataset_id", "method_id"]):
        cell = g.groupby("rho").macro_f1.mean()
        slope = stats.linregress(np.log10(cell.index), cell.values).slope if len(cell) > 1 else np.nan
        rows.append({"dataset_id": ds, "method_id": m, "slope_f1_per_decade_rho": round(slope, 2),
                     "f1_at_5": round(cell.get(5.0, np.nan), 2), "f1_at_max_rho": round(cell.iloc[-1], 2),
                     "max_rho": cell.index.max(), "drop_5_to_max": round(cell.get(5.0, np.nan) - cell.iloc[-1], 2)})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "stats_blockB_robustness.csv", index=False)
    curves(df.assign(rho=pd.to_numeric(df.setting.str.split(":").str[0], errors="coerce")), "Block_B", "rho",
           "imbalance ratio ρ (fixed labeled budget)", "blockB_ratio_curves", logx=True)
    best = t.groupby("method_id").slope_f1_per_decade_rho.mean().sort_values(ascending=False)
    return ["Block B: least ratio-sensitive (mean slope, F1 per decade of ρ): " +
            ", ".join(f"{m} ({s:.1f})" for m, s in best.head(5).items())]


def block_c(df: pd.DataFrame) -> list[str]:
    c = df[(df.block == "Block_C") & (df.backbone == MAIN)].copy()
    if c.empty:
        return []
    c["frac"] = c.setting.str.rstrip("%").astype(float) / 100
    rows = []
    for (ds, m), g in c.groupby(["dataset_id", "method_id"]):
        cell = g.groupby("frac").macro_f1.mean().sort_index()
        x = cell.index.to_numpy()
        auc = np.trapezoid(cell.values, x) / (x.max() - x.min()) if len(x) > 1 else np.nan
        rows.append({"dataset_id": ds, "method_id": m, "normalised_auc_f1": round(auc, 2),
                     "f1_at_min_frac": round(cell.iloc[0], 2), "f1_at_max_frac": round(cell.iloc[-1], 2)})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "stats_blockC_label_efficiency.csv", index=False)
    curves(df.assign(frac=pd.to_numeric(df.setting.str.rstrip("%"), errors="coerce")), "Block_C", "frac",
           "labeled nodes (% of train pool)", "blockC_label_fraction_curves", logx=True)
    best = t.groupby("method_id").normalised_auc_f1.mean().sort_values(ascending=False)
    return ["Block C: best label efficiency (mean normalised AUC): " +
            ", ".join(f"{m} ({s:.1f})" for m, s in best.head(5).items())]


def block_d(df: pd.DataFrame) -> list[str]:
    d = df[(df.block == "Block_D") & (df.backbone == MAIN)].copy()
    if d.empty:
        return []
    d["kk"] = d.setting.str.replace("k=", "").astype(int)
    rows = []
    for (ds, m), g in d.groupby(["dataset_id", "method_id"]):
        cell = g.groupby("kk").macro_f1.mean()
        rows.append({"dataset_id": ds, "method_id": m, "range_f1_over_k": round(cell.max() - cell.min(), 2),
                     "best_k": int(cell.idxmax()), "f1_best_k": round(cell.max(), 2)})
    pd.DataFrame(rows).to_csv(OUT / "stats_blockD_k_sensitivity.csv", index=False)
    hom = d.groupby(["dataset_id", "kk"]).edge_homophily.first().unstack("kk")
    hom.to_csv(OUT / "stats_blockD_edge_homophily.csv")
    curves(df.assign(kk=pd.to_numeric(df.setting.str.replace("k=", ""), errors="coerce")), "Block_D", "kk",
           "k (nearest neighbours)", "blockD_k_curves")
    return ["Block D: edge homophily by k\n" + hom.round(3).to_string()]


def backbone_ablation(df: pd.DataFrame) -> list[str]:
    a = df[df.block == "Block_A"]
    if a.backbone.nunique() < 2:
        return []
    p = a.pivot_table(index=["dataset_id", "split", "seed", "method_id"], columns="backbone",
                      values="macro_f1").dropna()
    other = [c for c in p.columns if c != MAIN][0]
    rows = []
    for m, g in p.groupby(level="method_id"):
        diff = g[other] - g[MAIN]
        rows.append({"method_id": m, f"f1_{MAIN}": round(g[MAIN].mean(), 2), f"f1_{other}": round(g[other].mean(), 2),
                     "mean_gain": round(diff.mean(), 2),
                     "p_wilcoxon": stats.wilcoxon(diff).pvalue if np.any(diff != 0) else 1.0})
    t = pd.DataFrame(rows)
    t["p_holm"] = holm(t.set_index("method_id").p_wilcoxon).values
    t.to_csv(OUT / "stats_backbone_ablation.csv", index=False)
    per_ds = p.groupby(level="dataset_id").mean().round(2)
    per_ds.to_csv(OUT / "stats_backbone_ablation_per_dataset.csv")
    return [f"Backbone ablation ({other} vs {MAIN}), mean Block A macro-F1 per dataset:\n{per_ds.to_string()}"]


def main():
    import argparse
    global OUT, FIG
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(RUNS), help="all_runs_summary.csv")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    OUT, FIG = Path(a.out), Path(a.out) / "figures"
    df = pd.read_csv(a.runs)
    OUT.mkdir(exist_ok=True)
    lines = []
    for fn in (block_a, block_b, block_c, block_d, backbone_ablation):
        try:
            lines += fn(df)
        except Exception as e:  # noqa: BLE001 - keep going so partial sweeps can be analysed
            lines.append(f"[{fn.__name__} skipped: {e}]")
    report = "\n".join(lines)
    (OUT / "stats_report.txt").write_text(report, encoding="utf-8")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows consoles default to cp1252
    print(report)


if __name__ == "__main__":
    main()
