"""
scripts/make_train_notebook.py
Generates notebooks/00_Train_Everything.ipynb, the single notebook that runs the whole benchmark
(feature extraction -> checks -> tuning -> sweep -> DINOv2 ablation -> statistics -> results).
The notebook drives the tested scripts via subprocess, so it is resumable and identical to the CLI.
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": s.strip("\n").splitlines(True)})


md(r"""
# Train everything: Medical GNN Class-Imbalance Benchmark (protocol v3)

This notebook runs the whole benchmark end to end:

| Step | What it does | Output |
|---|---|---|
| 1 | Stage 1 features (frozen MobileNetV3 for images; prepared features for tabular/omics) | `prepared/D##_features.npz` |
| 2 | Checks: dataset validation, unit tests, smoke test | console |
| 3 | Hyperparameter tuning (split 0, validation only) | `configs/tuned_hparams.json` |
| 4 | Main sweep: this laptop's datasets × Blocks A–D × 5 splits × 3 seeds × 23 methods | `artifacts/<laptop_id>/main/` |
| 5 | DINOv2 backbone ablation (Block A, image datasets only) | `artifacts/<laptop_id>/dinov2_vits14/` |
| 6 | Aggregation + statistics | `analysis_output/` |
| 7 | Results: leaderboard, ranks, significance tests, figures | shown below |

**Everything is resumable.** Every finished run is saved and fingerprinted. If you interrupt a cell (■ stop
button), close the notebook or restart the laptop, run the same cell again: finished runs are skipped.
**Run the cells in order.** Steps you have already completed are skipped automatically.

The datasets and the laptop ID come from `configs/laptop.json`. Run time grows with the number of
nodes; graphs above ~20k nodes dominate. As a reference, on an RTX 3050 6 GB, Laptop A (780–79k nodes)
needs ≈ 4 h of tuning and ≈ 45–50 h for the full sweep. Run it over several sessions; keep the laptop plugged in and
stop it from sleeping.

The protocol is described in `docs/experiment_protocol.md`, the methods in `docs/methods.md`.
""")

md("## 0. Settings\nChange these if you want to run only part of the benchmark (e.g. one dataset). "
   "The defaults run the full benchmark.")
code(r"""
DATASETS = "all"                    # "all" = every dataset in configs/laptop.json (small -> large), or a list of slugs
SPLITS   = [0, 1, 2, 3, 4]          # 5 outer splits
SEEDS    = [42, 43, 44]             # 3 seeds per split  -> 15 runs per cell
BLOCKS   = ["A", "B", "C", "D"]     # A natural | B imbalance ratio | C labeled fraction | D k neighbours
METHODS  = "all"                    # "all" = M01-M20 + B01-B03, "core" = M01-M20, or e.g. "M01,M09,B03"

# Which steps to run (set to False to skip a step)
RUN_FEATURES = True     # step 1 (skips datasets whose features already exist)
RUN_CHECKS   = True     # step 2
RUN_TUNING   = True     # step 3 (skips trials already in configs/tuning_log.jsonl)
RUN_SWEEP    = True     # step 4
RUN_DINOV2   = True     # step 5, image datasets only (downloads DINOv2 ViT-S/14 once, ~85 MB)
RUN_ANALYSIS = True     # steps 6-7

PRINT_EVERY = 25        # print one line per N finished runs (keeps the notebook small)
""")

md("## Setup")
code(r"""
import json, os, subprocess, sys, time
from pathlib import Path
import torch

ROOT = Path.cwd()
while not (ROOT / "common" / "methods.py").exists() and ROOT != ROOT.parent:
    ROOT = ROOT.parent
assert (ROOT / "common" / "methods.py").exists(), "Open this notebook from inside the project folder"
os.chdir(ROOT)
print("Project:", ROOT)
print("Python :", sys.executable)
print("PyTorch:", torch.__version__, "| CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print(f"GPU    : {p.name}, {p.total_memory / 1024**3:.1f} GB")
else:
    print("WARNING: no GPU found - training will be very slow on CPU.")

sys.path.insert(0, str(ROOT))
from common.config import LAPTOP_ID, DATASET_ORDER, IMAGE_DATASETS, ARTIFACTS_DIR, PROGRESS_DIR
if DATASETS == "all":
    DATASETS = list(DATASET_ORDER)
print("Laptop :", LAPTOP_ID, "| datasets:", DATASETS)


def run(args, print_every=PRINT_EVERY):
    # Runs a project script and streams its output. Stop the cell to interrupt; the work is resumable.
    cmd = [sys.executable, "-u"] + [str(a) for a in args]
    print("$", " ".join(cmd[2:]), flush=True)
    t0, n_runs = time.time(), 0
    env = {**os.environ, "PYTHONWARNINGS": "ignore", "PYTHONIOENCODING": "utf-8"}
    proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            bufsize=1, env=env, encoding="utf-8", errors="replace")
    try:
        for line in proc.stdout:
            line = line.rstrip()
            if "-> F1=" in line:           # one line per finished run: print only every Nth
                n_runs += 1
                if n_runs % print_every == 0:
                    print(f"  [{n_runs} runs, {(time.time() - t0) / 60:.1f} min] {line[22:]}", flush=True)
            elif line and "Warning" not in line and "warnings.warn" not in line:
                print(line, flush=True)
        proc.wait()
    except KeyboardInterrupt:
        proc.terminate()
        proc.wait()
        print("\nInterrupted - finished runs are saved; run the cell again to resume.")
        return 1
    print(f"-> exit code {proc.returncode}, {n_runs} new runs, {(time.time() - t0) / 60:.1f} min\n", flush=True)
    if proc.returncode != 0:
        raise RuntimeError(f"{args[0]} failed (exit {proc.returncode}); see the output above")
    return proc.returncode


def csv(xs):
    return ",".join(str(x) for x in xs)
""")

md("## 1. Feature extraction (Stage 1)\nExtracts frozen MobileNetV3-Small features. "
   "Datasets that are already extracted are skipped.")
code(r"""
if RUN_FEATURES:
    for did in [d.split("_")[0].upper() for d in DATASETS]:
        if (ROOT / "prepared" / f"{did}_features.npz").exists():
            print(f"{did}: features already exist - skipped")
        else:
            run(["scripts/prepare_features.py", "--dataset", did, "--batch-size", 64])
""")

md("## 2. Checks\nDataset validation, the unit tests (protocol invariants and method fidelity) and an isolated "
   "smoke test. The smoke test writes only to `artifacts/<laptop_id>/_smoke/`, which is never used in the results.")
code(r"""
if RUN_CHECKS:
    run(["scripts/validate_datasets.py"])
    run(["-m", "pytest", "tests", "-q", "-p", "no:warnings", "--color=no"])
    run(["scripts/run_experiments.py", "--smoke"], print_every=1)
""")

md("## 3. Hyperparameter tuning\nEvery method gets the same small grid (lr × weight decay × one method "
   "parameter). Values are selected on **split 0 validation macro-F1 only**. The result is saved to "
   "`configs/tuned_hparams.json` and then frozen for all later runs.\n\n"
   "Do not change `configs/tuned_hparams.json` after step 4 has started. Changing it changes the run "
   "fingerprints, so the affected runs would be redone.")
code(r"""
if RUN_TUNING:
    run(["scripts/tune.py", "--dataset", csv(DATASETS)], print_every=1)
tuned_path = ROOT / "configs" / "tuned_hparams.json"
if tuned_path.exists():
    tuned = json.loads(tuned_path.read_text())
    print({d: len(v) for d, v in tuned.items()}, "methods tuned per dataset")
else:
    print("No tuned hyperparameters yet - step 4 would use the defaults.")
""")

md("## 4. Main sweep (MobileNetV3 features)\nOne dataset at a time, small to large. You can stop and resume "
   "at any point. Progress is also visible in `progress/<laptop_id>/dashboard.html`, or run the *Progress* cell "
   "at the bottom (e.g. from a second copy of this notebook).")
code(r"""
if RUN_SWEEP:
    for ds in DATASETS:
        print("=" * 80 + f"\n{ds}\n" + "=" * 80)
        run(["scripts/run_experiments.py", "--dataset", ds, "--splits", csv(SPLITS), "--seeds", csv(SEEDS),
             "--blocks", csv(BLOCKS), "--methods", METHODS])
""")

md("## 5. Backbone ablation (DINOv2 ViT-S/14, Block A)\nTests whether stronger frozen features change the "
   "conclusions, especially on NIH. Downloads the DINOv2 weights once through `torch.hub` (internet needed).")
code(r"""
IMG = [d for d in DATASETS if d in IMAGE_DATASETS]
print("Image datasets for the ablation:", IMG)
if RUN_DINOV2 and IMG:
    for did in [d.split("_")[0].upper() for d in IMG]:
        if not (ROOT / "prepared" / f"{did}_features_dinov2.npz").exists():
            run(["scripts/prepare_features.py", "--dataset", did, "--backbone", "dinov2_vits14", "--batch-size", 64])
    for ds in IMG:
        run(["scripts/run_experiments.py", "--dataset", ds, "--splits", csv(SPLITS), "--seeds", csv(SEEDS),
             "--blocks", "A", "--methods", METHODS, "--backbone", "dinov2_vits14"])
""")

md("## 6. Aggregation and statistics")
code(r"""
if RUN_ANALYSIS:
    run(["scripts/aggregate_results.py"], print_every=1)
    run(["scripts/statistics.py"], print_every=1)
""")

md("## 7. Results\n### Data-integrity report\nExpect `duplicate_cells: 0`, `invalid_macro_f1: 0`, "
   "`trainable_runs_with_selected_epoch_0: 0` and 15 runs per cell.")
code(r"""
import pandas as pd
from IPython.display import Image, display
pd.set_option("display.max_rows", 200, "display.max_columns", 50, "display.width", 200)
OUT = ROOT / "analysis_output"
print((ARTIFACTS_DIR / "results_validation_report.json").read_text())
fails = PROGRESS_DIR / "failures.csv"
if fails.exists():
    f = pd.read_csv(fails)
    print(f"{len(f)} failed runs" + ("" if f.empty else " - see " + str(fails)))
""")

md("### Block A: natural imbalance\nTest macro-F1, mean ± std over 5 splits × 3 seeds. "
   "B01–B03 are the no-graph references.")
code(r"""
display(pd.read_csv(OUT / "stats_blockA_leaderboard_macro_f1.csv", index_col=0))
print((OUT / "stats_report.txt").read_text())
display(Image(filename=str(OUT / "figures" / "blockA_critical_difference.png")))
""")

md("### Significance: does the imbalance method help (vs M01)? Does the graph help (vs B03 MLP)?\n"
   "Wilcoxon signed-rank tests over paired runs, Holm-corrected.")
code(r"""
w = pd.read_csv(OUT / "stats_blockA_wilcoxon_holm.csv")
for ref, title in [("M01", "vs M01 Standard GCN"), ("B03", "vs B03 MLP + class-weighted CE (no graph)")]:
    print(title)
    display(w[w.reference == ref].sort_values("mean_diff_f1", ascending=False)
            [["method_id", "method", "mean_diff_f1", "win_rate", "p_holm", "significant_0.05"]])
""")

md("### Blocks B, C, D")
code(r"""
for fig, table, value in [("blockB_ratio_curves", "stats_blockB_robustness", "slope_f1_per_decade_rho"),
                          ("blockC_label_fraction_curves", "stats_blockC_label_efficiency", "normalised_auc_f1"),
                          ("blockD_k_curves", "stats_blockD_k_sensitivity", "range_f1_over_k")]:
    p = OUT / "figures" / f"{fig}.png"
    if p.exists():
        display(Image(filename=str(p)))
        t = pd.read_csv(OUT / f"{table}.csv")
        print(value)
        display(t.pivot(index="method_id", columns="dataset_id", values=value))
hp = OUT / "stats_blockD_edge_homophily.csv"
if hp.exists():
    print("Edge homophily of the k-NN graph:")
    display(pd.read_csv(hp, index_col=0))
""")

md("### Backbone ablation (MobileNetV3 vs DINOv2)")
code(r"""
p = OUT / "stats_backbone_ablation.csv"
if p.exists():
    display(pd.read_csv(p))
    display(pd.read_csv(OUT / "stats_backbone_ablation_per_dataset.csv", index_col=0))
else:
    print("Run step 5 first.")
""")

md("### Per-cell summary tables (mean, std, 95% CI)\nAll metrics per dataset × block × setting × method are in "
   "`analysis_output/summary_Block_*.csv`.")
code(r"""
s = pd.read_csv(OUT / "summary_Block_A.csv")
display(s[s.backbone == "main"][["dataset_id", "method_id", "method", "n_runs", "macro_f1_mean",
         "macro_f1_std", "macro_f1_ci95_low", "macro_f1_ci95_high", "macro_recall_mean", "roc_auc_mean",
         "min_class_recall_mean"]])
""")

md("## Progress\nRun this cell at any time, e.g. from a second copy of this notebook while a sweep is running.")
code(r"""
import json
import pandas as pd
prog = PROGRESS_DIR / "progress.csv"
if prog.exists():
    p = pd.read_csv(prog)
    p = p[p.status == "SUCCESS"]
    print(f"{len(p)} runs finished")
    if len(p):
        display(p.groupby(["backbone", "dataset", "block"]).size().unstack("block").fillna(0).astype(int))
st = PROGRESS_DIR / "status.json"
if st.exists():
    print(json.dumps(json.loads(st.read_text()), indent=1))
""")

nb = {"cells": cells,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python", "version": "3.13"}},
      "nbformat": 4, "nbformat_minor": 5}
out = ROOT / "notebooks" / "00_Train_Everything.ipynb"
out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print(f"Wrote {out} ({len(cells)} cells)")
