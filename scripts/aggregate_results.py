"""
scripts/aggregate_results.py
Collects every production run JSON (protocol v3) into tidy tables.

Reads   artifacts/<laptop_id>/<backbone>/<D##>/<Block_X>/*.json
Skips   artifacts/<laptop_id>/_smoke/**  and any *_archive* directory (old protocol results)
Writes  artifacts/<laptop_id>/all_runs_summary.csv           one row per run
        analysis_output/summary_<block>.csv                mean, std, 95% bootstrap CI per cell
        analysis_output/coverage.csv                       runs per dataset x block x method
        artifacts/<laptop_id>/results_validation_report.json  integrity checks
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))
from common.config import ARTIFACTS_DIR  # noqa: E402
ANALYSIS_DIR = ROOT_DIR / "analysis_output"
EXCLUDED_PARTS = ("_smoke",)

METRICS = ["macro_f1", "macro_recall", "accuracy", "weighted_f1", "gmean_original", "roc_auc", "pr_auc",
           "min_class_recall"]


def is_excluded(path: Path) -> bool:
    return any(p in EXCLUDED_PARTS or "archive" in p for p in path.parts)


def flatten(rec: dict) -> dict:
    cfg, met = rec["config"], rec["metrics"]
    info = rec.get("setting_info", {}) or {}
    recalls = list((met.get("per_class_recall") or {}).values())
    diag = met.get("diagnostics", {}) or {}
    cum = diag.get("cumulative", {}) if isinstance(diag, dict) else {}
    return {
        "fingerprint": rec.get("fingerprint"),
        "dataset_id": str(cfg["dataset"]).split("_")[0].upper(),
        "backbone": cfg.get("backbone", "main"),
        "block": cfg["block"],
        "setting": cfg["setting"],
        "split": int(cfg["split"]),
        "seed": int(cfg["seed"]),
        "k": cfg.get("k"),
        "method_id": cfg["method_id"],
        "method": met.get("method"),
        "group": met.get("group"),
        "macro_f1": met.get("macro_f1"),
        "macro_recall": met.get("macro_recall"),
        "accuracy": met.get("accuracy"),
        "weighted_f1": met.get("weighted_f1"),
        "gmean_original": met.get("gmean_original"),
        "roc_auc": met.get("roc_auc"),
        "pr_auc": met.get("pr_auc"),
        "min_class_recall": min(recalls) if recalls else None,
        "selected_epoch": met.get("selected_epoch"),
        "epochs_run": met.get("epochs_run"),
        "best_val_f1": met.get("best_val_f1"),
        "train_time_s": met.get("train_time_s"),
        "peak_mem_mb": met.get("peak_mem_mb"),
        "labeled_total": info.get("labeled_total"),
        "realized_ratio": info.get("realized_ratio"),
        "label_fraction": info.get("label_fraction_of_pool"),
        "edge_homophily": info.get("edge_homophily"),
        "pseudo_accepted_total": cum.get("accepted_total"),
        "pseudo_per_class_total": json.dumps(cum.get("accepted_per_class")) if cum else None,
        "protocol": cfg.get("protocol"),
        "timestamp": rec.get("timestamp"),
    }


def aggregate_all_runs(root: Path = ARTIFACTS_DIR) -> pd.DataFrame:
    rows = []
    for p in sorted(root.rglob("*.json")):
        if is_excluded(p.relative_to(root)) or p.name in ("results_validation_report.json", "status.json"):
            continue
        try:
            rec = json.loads(p.read_text(encoding="utf-8"))
            if "metrics" in rec and "config" in rec and "split" in rec["config"]:
                rows.append(flatten(rec))
        except Exception as e:  # noqa: BLE001
            print(f"[warn] unreadable {p}: {e}", file=sys.stderr)
    return pd.DataFrame(rows)


def bootstrap_ci(values: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    if len(v) < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = rng.choice(v, size=(n_boot, len(v)), replace=True).mean(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    keys = ["backbone", "dataset_id", "block", "setting", "method_id", "method", "group"]
    out = []
    for key, g in df.groupby(keys, dropna=False):
        row = dict(zip(keys, key))
        row["n_runs"] = len(g)
        for m in METRICS:
            vals = pd.to_numeric(g[m], errors="coerce").to_numpy()
            row[f"{m}_mean"] = round(float(np.nanmean(vals)), 2) if np.isfinite(vals).any() else None
            row[f"{m}_std"] = round(float(np.nanstd(vals, ddof=1)), 2) if np.isfinite(vals).sum() > 1 else None
        lo, hi = bootstrap_ci(pd.to_numeric(g["macro_f1"], errors="coerce").to_numpy())
        row["macro_f1_ci95_low"], row["macro_f1_ci95_high"] = round(lo, 2), round(hi, 2)
        row["selected_epoch_mean"] = round(float(pd.to_numeric(g["selected_epoch"]).mean()), 1)
        row["train_time_s_mean"] = round(float(pd.to_numeric(g["train_time_s"]).mean()), 2)
        out.append(row)
    return pd.DataFrame(out)


def validate(df: pd.DataFrame) -> dict:
    dup = int(df.duplicated(["backbone", "dataset_id", "block", "setting", "split", "seed", "method_id"]).sum())
    trainable = df[~df["method_id"].isin(["M20", "B01"])]
    return {
        "total_runs": int(len(df)),
        "duplicate_cells": dup,
        "protocols": sorted(df["protocol"].dropna().unique().tolist()),
        "trainable_runs_with_selected_epoch_0": int((trainable["selected_epoch"] == 0).sum()),
        "runs_stopped_at_max_epochs": int((trainable["epochs_run"] >= 300).sum()),
        "invalid_macro_f1": int(((df["macro_f1"] < 0) | (df["macro_f1"] > 100) | df["macro_f1"].isna()).sum()),
        "datasets": sorted(df["dataset_id"].unique().tolist()),
        "methods": int(df["method_id"].nunique()),
        "runs_per_cell": df.groupby(["backbone", "dataset_id", "block", "setting", "method_id"]).size()
                           .value_counts().to_dict(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts-dir", default=str(ARTIFACTS_DIR))
    ap.add_argument("--analysis-dir", default=None, help="default: analysis_output/ (or <artifacts-dir>/analysis)")
    a = ap.parse_args()
    root = Path(a.artifacts_dir)
    global ANALYSIS_DIR
    if a.analysis_dir:
        ANALYSIS_DIR = Path(a.analysis_dir)
    elif root.resolve() != ARTIFACTS_DIR.resolve():
        ANALYSIS_DIR = root / "analysis"
    df = aggregate_all_runs(root)
    if df.empty:
        print("No production runs found.")
        return
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(root / "all_runs_summary.csv", index=False)
    summ = summarise(df)
    for block, g in summ.groupby("block"):
        g.to_csv(ANALYSIS_DIR / f"summary_{block}.csv", index=False)
    df.groupby(["backbone", "dataset_id", "block", "method_id"]).size().rename("runs").reset_index() \
      .to_csv(ANALYSIS_DIR / "coverage.csv", index=False)
    report = validate(df)
    (root / "results_validation_report.json").write_text(json.dumps(report, indent=2, default=str))
    print(f"Aggregated {len(df)} runs -> {root / 'all_runs_summary.csv'}")
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
