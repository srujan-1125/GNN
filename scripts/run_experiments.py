"""
scripts/run_experiments.py
Stage 2 experiment runner (protocol v3) for the Medical GNN Class-Imbalance Benchmark.

Grid: datasets x outer splits (5) x seeds (3) x blocks x settings x methods (M01-M20 + B01-B03).
  Block A  natural imbalance (Block A labeled set = stratified 3/7 of the train pool)
  Block B  imbalance ratio {Natural, 5, 10, 20, 50, 100} at a FIXED labeled budget
  Block C  labeled-data fraction of the train pool {5, 10, 20, 40, 60, 80}%
  Block D  k-NN neighbours k in {3, 5, 8, 12, 20}

Outputs: artifacts/<laptop_id>/<backbone>/<D##>/<Block_X>/<MID>_<name>_<setting>_split<s>_seed<seed>.json
Smoke runs go to artifacts/<laptop_id>/_smoke/ and are never aggregated.
Runs are fingerprinted (config + resolved hyperparameters) and resumable.

Examples
  python scripts/run_experiments.py --smoke
  python scripts/run_experiments.py --dataset d05_busi,d04_padufes --blocks A,B,C,D
  python scripts/run_experiments.py --dataset all --backbone dinov2_vits14 --blocks A
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
os.chdir(ROOT_DIR)

import numpy as np
import torch

from common.data import (load_dataset, plan_block_b, apply_block_b_setting, apply_label_fraction,
                         rebuild_knn_graph, BLOCK_B_RATIOS, BLOCK_C_FRACTIONS, N_SPLITS, edge_homophily)
from common.methods import ALL_METHODS, run_experiment, resolve_hparams
from common.dashboard import generate_dashboard_html
from common.config import LAPTOP_ID, DATASET_ORDER, ARTIFACTS_DIR, PROGRESS_DIR

PROTOCOL_VERSION = "v4_5split_fixedbudget_labelfrac_tuned_minep100"
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SMOKE_DIR = ARTIFACTS_DIR / "_smoke"

DEFAULT_SEEDS = [42, 43, 44]
BLOCK_D_K_VALUES = [3, 5, 8, 12, 20]
DEFAULT_K = 8

METHOD_SHORT_NAMES = {
    "M01": "GCN", "M02": "CW_CE", "M03": "Focal", "M04": "ClassBalanced",
    "M05": "LogitAdjust", "M06": "RandomOversample", "M07": "RandomUndersample",
    "M08": "SMOTE_GCN", "M09": "GraphSMOTE", "M10": "GraphENS",
    "M11": "ReNode", "M12": "GAT", "M13": "GraphSAGE", "M14": "GIN",
    "M15": "APPNP", "M16": "GCNII", "M17": "GraphUAT", "M18": "GraphUAT_Cluster",
    "M19": "CBST", "M20": "LabelProp", "B01": "LogReg", "B02": "MLP", "B03": "MLP_CW",
}


def sanitize(setting: str) -> str:
    return str(setting).strip().replace(":", "to").replace("%", "pct").replace("=", "").replace(" ", "_")


def fingerprint(config: dict) -> str:
    return hashlib.sha256(json.dumps(config, sort_keys=True, default=str).encode()).hexdigest()[:16]


def write_atomic_json(path: Path, payload: dict, retries: int = 5):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=str)
    for attempt in range(retries):
        try:
            tmp.replace(path)
            return
        except OSError:
            time.sleep(0.05 * (attempt + 1))
    raise OSError(f"Could not write {path}")


class ExperimentRunner:
    def __init__(self, datasets, splits, seeds, blocks, methods, backbone="main",
                 is_smoke=False, epochs=None, use_tuned=True, out_dir=None):
        self.is_smoke = is_smoke
        self.datasets = [DATASET_ORDER[0]] if is_smoke else datasets
        self.splits = [0] if is_smoke else splits
        self.seeds = [42] if is_smoke else seeds
        self.blocks = ["A"] if is_smoke else blocks
        self.methods = methods
        self.backbone = backbone
        self.epochs = 3 if is_smoke else epochs
        self.use_tuned = use_tuned
        base = Path(out_dir) if out_dir else ARTIFACTS_DIR
        self.out_root = SMOKE_DIR if is_smoke else base / backbone
        self.base_dir = base

        PROGRESS_DIR.mkdir(parents=True, exist_ok=True)
        self.status_file = PROGRESS_DIR / "status.json"
        self.progress_file = PROGRESS_DIR / ("progress_smoke.csv" if is_smoke
                                             else "progress.csv" if out_dir is None else "progress_outdir.csv")
        self.failures_file = PROGRESS_DIR / "failures.csv"
        self.run_log_file = PROGRESS_DIR / "run.log"
        if not self.progress_file.exists():
            self.progress_file.write_text("timestamp,status,dataset,backbone,block,method,setting,split,seed,"
                                          "macro_f1,macro_recall,accuracy,duration_s,fingerprint,error\n")
        if not self.failures_file.exists():
            self.failures_file.write_text("timestamp,dataset,block,method,setting,split,seed,fingerprint,error\n")
        generate_dashboard_html()

        self.done = set()
        if not is_smoke:
            for line in self.progress_file.read_text(encoding="utf-8").splitlines()[1:]:
                parts = line.split(",")
                if len(parts) > 13 and parts[1] == "SUCCESS":
                    self.done.add(parts[13])
        self.n_done = self.n_fail = self.n_skip = 0
        self.timings: list[float] = []
        self.t_start = time.time()

    # ------------------------------------------------------------------ logging
    def log(self, msg: str):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        with open(self.run_log_file, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def status(self, **current):
        avg = float(np.mean(self.timings[-100:])) if self.timings else None
        payload = {
            "laptop": LAPTOP_ID, "status": current.pop("status", "RUNNING"), "is_smoke": self.is_smoke,
            "protocol": PROTOCOL_VERSION, "backbone": self.backbone,
            "completed_runs": self.n_done, "skipped_existing": self.n_skip, "failures": self.n_fail,
            "elapsed_seconds": round(time.time() - self.t_start, 1), "avg_run_seconds": avg,
            "device": str(DEV), "last_updated": time.strftime("%Y-%m-%dT%H:%M:%S"), **current,
        }
        try:
            write_atomic_json(self.status_file, payload)
        except OSError:
            pass

    # ------------------------------------------------------------------ one run
    def run_one(self, mid: str, data, cfg: dict, extra: dict | None = None):
        hp = resolve_hparams(mid, data.dataset_id, {"epochs": self.epochs} if self.epochs else None, self.use_tuned)
        config = {**cfg, "method_id": mid, "backbone": self.backbone, "protocol": PROTOCOL_VERSION, "hparams": hp}
        fp = fingerprint(config)
        fname = (f"{mid}_{METHOD_SHORT_NAMES.get(mid, mid)}_{sanitize(cfg['setting'])}"
                 f"_split{cfg['split']}_seed{cfg['seed']}.json")
        path = self.out_root / data.dataset_id / cfg["block"] / fname
        if not self.is_smoke and (fp in self.done or (path.exists() and json.loads(path.read_text()).get("fingerprint") == fp)):
            self.n_skip += 1
            return
        self.status(dataset=cfg["dataset"], block=cfg["block"], method=mid, setting=cfg["setting"],
                    split=cfg["split"], seed=cfg["seed"])
        t0 = time.time()
        try:
            res = run_experiment(mid, data, seed=cfg["seed"], epochs=self.epochs, use_tuned=self.use_tuned)
            dur = time.time() - t0
            write_atomic_json(path, {"fingerprint": fp, "config": config, "setting_info": extra or {},
                                     "metrics": res, "duration_s": round(dur, 2),
                                     "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S")})
            with open(self.progress_file, "a", encoding="utf-8") as f:
                f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')},SUCCESS,{cfg['dataset']},{self.backbone},"
                        f"{cfg['block']},{mid},{sanitize(cfg['setting'])},{cfg['split']},{cfg['seed']},"
                        f"{res['macro_f1']},{res['macro_recall']},{res['accuracy']},{dur:.2f},{fp},\n")
            self.done.add(fp)
            self.n_done += 1
            self.timings.append(dur)
            self.log(f"[{mid} {ALL_METHODS[mid]['name']:24s}] {cfg['dataset']} {cfg['block']} {cfg['setting']:>8s} "
                     f"split={cfg['split']} seed={cfg['seed']} -> F1={res['macro_f1']:.2f} "
                     f"(ep {res['selected_epoch']}/{res['epochs_run']}, {dur:.1f}s)")
        except Exception as e:  # noqa: BLE001 - record and continue
            self.n_fail += 1
            tb = traceback.format_exc().replace("\n", " | ").replace(",", ";")
            with open(self.failures_file, "a", encoding="utf-8") as f:
                f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')},{cfg['dataset']},{cfg['block']},{mid},"
                        f"{sanitize(cfg['setting'])},{cfg['split']},{cfg['seed']},{fp},\"{tb}\"\n")
            self.log(f"[ERROR] {mid} {cfg['dataset']} {cfg['block']} {cfg['setting']} split={cfg['split']}: {e}")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def run_methods(self, data, cfg, extra=None):
        for mid in self.methods:
            self.run_one(mid, data, cfg, extra)

    # ------------------------------------------------------------------ blocks
    def block_A(self, ds, data, split):
        for seed in self.seeds:
            self.run_methods(data, {"dataset": ds, "block": "Block_A", "setting": "Natural", "split": split,
                                    "seed": seed, "k": DEFAULT_K})

    def block_B(self, ds, data, split):
        plan = plan_block_b(data, BLOCK_B_RATIOS)
        self.log(f"  Block B plan (split {split}): budget={plan['budget']} settings={list(plan['settings'])} "
                 f"infeasible={plan['infeasible']}")
        for setting in plan["settings"]:
            for seed in self.seeds:
                d_b, info = apply_block_b_setting(data, setting, plan, seed)
                self.run_methods(d_b, {"dataset": ds, "block": "Block_B", "setting": setting, "split": split,
                                       "seed": seed, "k": DEFAULT_K}, info)

    def block_C(self, ds, data, split):
        for frac in BLOCK_C_FRACTIONS:
            for seed in self.seeds:
                d_c, info = apply_label_fraction(data, frac, seed)
                self.run_methods(d_c, {"dataset": ds, "block": "Block_C", "setting": f"{int(round(frac * 100))}%",
                                       "split": split, "seed": seed, "k": DEFAULT_K}, info)

    def block_D(self, ds, data, split):
        for k in BLOCK_D_K_VALUES:
            d_k = rebuild_knn_graph(data, k)
            info = {"k": k, "num_edges": int(d_k.edge_index.size(1)),
                    "edge_homophily": round(edge_homophily(d_k.edge_index, d_k.y), 4)}
            for seed in self.seeds:
                self.run_methods(d_k, {"dataset": ds, "block": "Block_D", "setting": f"k={k}", "split": split,
                                       "seed": seed, "k": k}, info)

    def run_all(self):
        self.log("=" * 90)
        self.log(f"{'SMOKE TEST' if self.is_smoke else 'BENCHMARK SWEEP'} | protocol {PROTOCOL_VERSION} | "
                 f"backbone {self.backbone} | device {DEV}")
        self.log(f"datasets={self.datasets} splits={self.splits} seeds={self.seeds} blocks={self.blocks} "
                 f"methods={len(self.methods)} tuned_hparams={self.use_tuned}")
        self.log("=" * 90)
        for ds in self.datasets:
            for split in self.splits:
                try:
                    data = load_dataset(ds, split_id=split, k=DEFAULT_K, backbone=self.backbone)
                except Exception as e:  # noqa: BLE001
                    self.log(f"[CRITICAL] cannot load {ds} split {split}: {e}")
                    break
                self.log(f"--- {ds} split {split}: {data.num_nodes:,} nodes, {data.edge_index.size(1):,} edges, "
                         f"labeled={int(data.train_mask.sum())} val={int(data.val_mask.sum())} "
                         f"test={int(data.test_mask.sum())}")
                for b in self.blocks:
                    getattr(self, f"block_{b}")(ds, data, split)
        self.status(status="COMPLETED")
        self.log(f"DONE in {(time.time() - self.t_start) / 60:.1f} min | new runs {self.n_done} | "
                 f"skipped (already done) {self.n_skip} | failures {self.n_fail}")
        if not self.is_smoke:
            subprocess.run([sys.executable, str(ROOT_DIR / "scripts" / "aggregate_results.py"),
                            "--artifacts-dir", str(self.base_dir)], check=False)


def _csv(s: str) -> list[str]:
    return [x.strip() for x in s.split(",") if x.strip()]


def main():
    p = argparse.ArgumentParser(description="Stage 2 runner (protocol v3)")
    p.add_argument("--dataset", default="all", help="comma-separated slugs (e.g. d05_busi,d03_aptos) or 'all'")
    p.add_argument("--splits", default=",".join(str(i) for i in range(N_SPLITS)))
    p.add_argument("--seeds", default="42,43,44")
    p.add_argument("--blocks", default="A,B,C,D")
    p.add_argument("--methods", default="all", help="comma-separated IDs, 'all' (M01-M20 + B01-B03) or 'core'")
    p.add_argument("--backbone", default="main", choices=["main", "dinov2_vits14"],
                   help="main = prepared/D##_features.npz; dinov2_vits14 = image-backbone ablation")
    p.add_argument("--epochs", type=int, default=None, help="override max epochs (default: protocol 300)")
    p.add_argument("--no-tuned", action="store_true", help="ignore configs/tuned_hparams.json")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--out-dir", default=None, help="alternative artifacts root (for pipeline tests)")
    a = p.parse_args()

    datasets = DATASET_ORDER if a.dataset == "all" else [d.lower() for d in _csv(a.dataset)]
    if a.methods == "all":
        methods = list(ALL_METHODS)
    elif a.methods == "core":
        methods = [m for m in ALL_METHODS if m.startswith("M")]
    else:
        methods = _csv(a.methods)
    runner = ExperimentRunner(datasets, [int(s) for s in _csv(a.splits)], [int(s) for s in _csv(a.seeds)],
                              [b.upper() for b in _csv(a.blocks)], methods, a.backbone, a.smoke, a.epochs,
                              not a.no_tuned, a.out_dir)
    runner.run_all()


if __name__ == "__main__":
    main()
