"""
scripts/generate_notebooks.py
Generates the per-dataset analysis notebooks (notebooks/D##_<name>.ipynb) for the datasets in configs/laptop.json,
plus the cross-dataset summary:
- notebooks/06_Cross_Dataset_Summary.ipynb
- ML-DS_Results_Analysis_<laptop_id>.ipynb
"""

import json
from pathlib import Path

NOTEBOOKS_DIR = Path("notebooks")
NOTEBOOKS_DIR.mkdir(parents=True, exist_ok=True)

import sys
import numpy as np
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))
from common.config import LAPTOP_ID, DATASET_LIST, PREPARED_DIR  # noqa: E402


def _dataset_configs() -> list[dict]:
    """Per-dataset notebook settings, read from configs/laptop.json and the prepared artifacts."""
    out = []
    for d in DATASET_LIST:
        npz = PREPARED_DIR / f"{d['id']}_features.npz"
        classes, has_groups = [], False
        if npz.exists():
            z = np.load(npz, allow_pickle=True)
            classes = [str(c) for c in z["class_names"]]
            has_groups = any(str(g) not in ('', '-1', 'None', 'nan') for g in z['groups'])
        safe = "".join(ch if ch.isalnum() else "_" for ch in d["name"]).strip("_")
        out.append({**d, "classes": classes, "num_classes": len(classes), "has_groups": has_groups,
                    "filename": f"{d['id']}_{safe}.ipynb"})
    return out


DATASET_CONFIGS = _dataset_configs()


def make_cell(cell_type: str, source: str) -> dict:
    lines = [line + "\n" for line in source.split("\n")]
    if lines and lines[-1] == "\n":
        lines[-1] = ""
    cell = {
        "cell_type": cell_type,
        "metadata": {},
        "source": lines
    }
    if cell_type == "code":
        cell["execution_count"] = None
        cell["outputs"] = []
    return cell


def generate_dataset_notebook(cfg: dict) -> dict:
    cells = []

    # Title & Metadata
    title_md = f"""# Benchmark Analysis: {cfg['name']} ({cfg['id']})
**Machine:** {LAPTOP_ID}  
**Modality:** {cfg['modality']}  
**Classes ({cfg['num_classes']}):** {', '.join(cfg['classes'])}  
**Patient Disjoint Groups:** {'Enforced (Patient-level split)' if cfg['has_groups'] else 'Stratified Random Split'}  

This notebook inspects the prepared graph dataset, displays class distributions and topological properties, and loads benchmark results across **Blocks A, B, C, and D** for all 20 GNN imbalance methods (M01-M20)."""
    cells.append(make_cell("markdown", title_md))

    # Cell 1: Environment & Imports
    c1 = """import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch

# Ensure project root is in path
ROOT_DIR = Path("..").resolve()
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from common.data import load_dataset
from common.metrics import compute_metrics
from common.methods import METHODS

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Active Device: {device} | CUDA Available: {torch.cuda.is_available()}")"""
    cells.append(make_cell("code", c1))

    # Cell 2: Data Loading & Summary
    c2 = f"""# Load prepared {cfg['id']} Graph Dataset
dataset_slug = "{cfg['slug']}"
data = load_dataset(dataset_slug)

print("=" * 60)
print(f"Dataset: {{data.dataset_name}} ({{data.dataset_id}})")
print(f"Nodes: {{data.num_nodes:,}} | Edges: {{data.edge_index.size(1):,}}")
print(f"Features: {{data.x.shape}} | Classes: {{data.num_classes}}")
print(f"Train nodes: {{data.train_mask.sum().item():,}} | Val: {{data.val_mask.sum().item():,}} | Test: {{data.test_mask.sum().item():,}}")
print("=" * 60)"""
    cells.append(make_cell("code", c2))

    # Cell 3: Class Distribution Plot
    c3 = f"""# Plot Class Distribution
labels_np = data.y.numpy()
classes, counts = np.unique(labels_np, return_counts=True)
class_names = data.class_names if hasattr(data, "class_names") else [f"C{{c}}" for c in classes]

plt.figure(figsize=(9, 4), dpi=150)
sns.barplot(x=list(class_names), y=counts, palette="Blues_r")
plt.title(f"Class Distribution: {{data.dataset_name}}", fontsize=14, fontweight="bold")
plt.ylabel("Sample Count")
plt.xticks(rotation=25, ha="right")
for i, count in enumerate(counts):
    plt.text(i, count + max(counts)*0.01, f"{{count:,}}", ha="center", fontsize=10)
plt.tight_layout()
plt.show()

imbalance_ratio = max(counts) / min(counts)
print(f"Natural Imbalance Ratio: {{imbalance_ratio:.2f}} : 1")"""
    cells.append(make_cell("code", c3))

    # Cell 4: Load Results from Artifacts
    c4 = f"""# Load completed runs for {cfg['id']} (protocol v3; run scripts/aggregate_results.py first)
runs_csv = ROOT_DIR / "artifacts" / "{LAPTOP_ID}" / "all_runs_summary.csv"
if runs_csv.exists():
    df_all = pd.read_csv(runs_csv)
    df_dataset = df_all[(df_all["dataset_id"] == "{cfg['id']}") & (df_all["backbone"] == "main")].copy()
    print(f"Loaded {{len(df_dataset)}} runs for {cfg['id']} (splits: {{sorted(df_dataset.split.unique())}})")
else:
    df_dataset = pd.DataFrame()
    print("all_runs_summary.csv not found yet - run scripts/aggregate_results.py")

df_dataset.head()"""
    cells.append(make_cell("code", c4))

    # Cell 5: Block A Analysis
    c5 = f"""# Block A: Natural Imbalance Comparison (M01 - M20)
if not df_dataset.empty:
    df_blockA = df_dataset[df_dataset["block"] == "Block_A"]
    if not df_blockA.empty:
        summary_A = df_blockA.groupby(["method_id", "method"]).agg({{
            "macro_f1": ["mean", "std"],
            "macro_recall": ["mean", "std"],
            "accuracy": ["mean", "std"]
        }}).round(2)
        display(summary_A)
        
        plt.figure(figsize=(12, 5), dpi=150)
        mean_f1 = df_blockA.groupby("method_id")["macro_f1"].mean().sort_values(ascending=False)
        colors = ["#1baf7a" if m.startswith("B") else "#2a78d6" for m in mean_f1.index]  # green = no-graph reference
        plt.bar(mean_f1.index, mean_f1.values, color=colors)
        plt.title(f"Block A: test macro-F1, 20 methods + 3 no-graph references ({cfg['name']})", fontsize=14, fontweight="bold")
        plt.ylabel("Macro-F1 (%)")
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()
        plt.show()"""
    cells.append(make_cell("code", c5))

    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "name": "python",
                "version": "3.13.5"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 5
    }


def generate_cross_dataset_notebook() -> dict:
    cells = []
    cells.append(make_cell("markdown", """# Cross-dataset benchmark summary (protocol v3)
**Datasets:** see `configs/laptop.json` (this notebook works on any laptop)
**Methods:** M01-M20, plus no-graph references B01-B03
**Blocks:** A natural imbalance, B imbalance ratio at a fixed labeled budget, C labeled-data fraction, D k-NN neighbours
**Runs per cell:** 5 outer splits x 3 seeds

Run `python scripts/aggregate_results.py` and `python scripts/statistics.py` first. See docs/experiment_protocol.md."""))
    cells.append(make_cell("code", """from pathlib import Path
import pandas as pd
from IPython.display import Image, display

ROOT_DIR = Path("..").resolve() if Path("..").resolve().name == "ML-DS Project" else Path(".").resolve()
OUT = ROOT_DIR / "analysis_output"
import json, sys
sys.path.insert(0, str(ROOT_DIR))
from common.config import ARTIFACTS_DIR
df = pd.read_csv(ARTIFACTS_DIR / "all_runs_summary.csv")
print(len(df), "runs |", df.groupby(["backbone", "block"]).size().to_dict())"""))
    cells.append(make_cell("code", """# Block A leaderboard (mean +- std test macro-F1 over 15 runs) and average ranks
display(pd.read_csv(OUT / "stats_blockA_leaderboard_macro_f1.csv", index_col=0))
display(pd.read_csv(OUT / "stats_blockA_avg_ranks.csv", index_col=0))
display(Image(filename=str(OUT / "figures" / "blockA_critical_difference.png")))"""))
    cells.append(make_cell("code", """# Wilcoxon signed-rank vs M01 (does the imbalance method help?) and vs B03 (does the graph help?), Holm-corrected
w = pd.read_csv(OUT / "stats_blockA_wilcoxon_holm.csv")
display(w[w.reference == "M01"].sort_values("mean_diff_f1", ascending=False))
display(w[w.reference == "B03"].sort_values("mean_diff_f1", ascending=False))"""))
    cells.append(make_cell("code", """# Blocks B, C, D
for name in ["blockB_ratio_curves", "blockC_label_fraction_curves", "blockD_k_curves"]:
    p = OUT / "figures" / f"{name}.png"
    if p.exists():
        display(Image(filename=str(p)))
for t in ["stats_blockB_robustness", "stats_blockC_label_efficiency", "stats_blockD_k_sensitivity",
          "stats_blockD_edge_homophily", "stats_backbone_ablation"]:
    p = OUT / f"{t}.csv"
    if p.exists():
        print(t); display(pd.read_csv(p).head(30))
print((OUT / "stats_report.txt").read_text())"""))
    return {
        "cells": cells,
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                     "language_info": {"name": "python", "version": "3.13"}},
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main():
    for cfg in DATASET_CONFIGS:
        nb = generate_dataset_notebook(cfg)
        out_path = NOTEBOOKS_DIR / cfg["filename"]
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(nb, f, indent=2)
        print(f"Generated {out_path}")

    # Generate cross-dataset summary
    cross_nb = generate_cross_dataset_notebook()
    out_cross = NOTEBOOKS_DIR / "06_Cross_Dataset_Summary.ipynb"
    with open(out_cross, "w", encoding="utf-8") as f:
        json.dump(cross_nb, f, indent=2)
    print(f"Generated {out_cross}")

    # Generate root analysis notebook ML-DS_Results_Analysis_laptop_A.ipynb
    root_analysis = NOTEBOOKS_DIR.parent / f"ML-DS_Results_Analysis_{LAPTOP_ID}.ipynb"
    with open(root_analysis, "w", encoding="utf-8") as f:
        json.dump(cross_nb, f, indent=2)
    print(f"Generated {root_analysis}")


if __name__ == "__main__":
    main()

