"""
scripts/tune.py
Light, equal-budget hyperparameter tuning for every method (M01-M20, B02-B03).

* Data: outer split 0, Block A labeled set, seed 42.
* Selection criterion: best VALIDATION macro-F1 only (the test split is never inspected here).
* Grid: lr in {1e-2, 5e-3} x weight decay in {5e-4, 5e-5} x one method-specific parameter
  (see common/methods.py: METHODS[...]['grid']). Non-trainable methods (M20, B01) select their
  single hyperparameter internally on validation and are not tuned here.
* Output: configs/tuned_hparams.json  {dataset_id: {method_id: {param: value}}}, frozen and used
  for every block, split and seed. Each trial is logged to configs/tuning_log.jsonl (resumable).

Usage:  python scripts/tune.py --dataset all
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from common.data import load_dataset, canonical_dataset_id
from common.methods import ALL_METHODS, run_experiment, tuning_grid
from common.config import DATASET_ORDER

CONFIG_DIR = ROOT_DIR / "configs"
LOG_PATH = CONFIG_DIR / "tuning_log.jsonl"
OUT_PATH = CONFIG_DIR / "tuned_hparams.json"
DATASETS = DATASET_ORDER


def load_log() -> dict:
    done = {}
    if LOG_PATH.exists():
        for line in LOG_PATH.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done[(r["dataset_id"], r["method_id"], json.dumps(r["params"], sort_keys=True))] = r
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="all")
    ap.add_argument("--methods", default="all")
    a = ap.parse_args()
    CONFIG_DIR.mkdir(exist_ok=True)
    datasets = DATASETS if a.dataset == "all" else a.dataset.split(",")
    methods = [m for m in ALL_METHODS if tuning_grid(m)] if a.methods == "all" else a.methods.split(",")
    done = load_log()
    tuned = json.loads(OUT_PATH.read_text()) if OUT_PATH.exists() else {}

    for ds in datasets:
        did = canonical_dataset_id(ds)
        data = load_dataset(ds, split_id=0)
        for mid in methods:
            grid = tuning_grid(mid)
            keys = sorted(grid)
            best = None
            for values in itertools.product(*(grid[k] for k in keys)):
                params = dict(zip(keys, values))
                key = (did, mid, json.dumps(params, sort_keys=True))
                if key in done:
                    rec = done[key]
                else:
                    t0 = time.time()
                    m = run_experiment(mid, data, seed=42, hp_overrides=params, use_tuned=False)
                    rec = {"dataset_id": did, "method_id": mid, "params": params, "val_macro_f1": m["best_val_f1"],
                           "selected_epoch": m["selected_epoch"], "seconds": round(time.time() - t0, 1)}
                    with open(LOG_PATH, "a", encoding="utf-8") as f:
                        f.write(json.dumps(rec) + "\n")
                    done[key] = rec
                if best is None or rec["val_macro_f1"] > best["val_macro_f1"]:
                    best = rec
            tuned.setdefault(did, {})[mid] = best["params"]
            OUT_PATH.write_text(json.dumps(tuned, indent=2, sort_keys=True))
            print(f"{did} {mid:4s} best val macro-F1 {best['val_macro_f1']:.2f} with {best['params']}", flush=True)
    print(f"Saved {OUT_PATH}")


if __name__ == "__main__":
    main()
