"""
scripts/check_isic_timing.py
Times 1 run of each of the 23 methods on D06 ISIC 2019 (split 0, seed 42) to verify runtimes.
Checks whether any method exceeds 10 minutes (600s).
"""

import time
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import torch
import pandas as pd

from common.data import load_dataset
from common.methods import run_experiment, ALL_METHODS

def main():
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"Device: {torch.cuda.get_device_name(0)}")

    print("Loading d06_isic2019 split 0...")
    t0 = time.time()
    data = load_dataset("d06_isic2019", split_id=0)
    print(f"Loaded in {time.time() - t0:.2f}s: {data.num_nodes:,} nodes, {data.edge_index.size(1):,} edges, {data.num_classes} classes.")

    results = []
    print("\n" + "=" * 70)
    print(f"{'Method':<8} {'Name':<28} {'Time (s)':<10} {'F1 (%)':<10} {'> 10 min?'}")
    print("=" * 70)

    for mid in ALL_METHODS:
        name = ALL_METHODS[mid]["name"]
        t_start = time.time()
        try:
            res = run_experiment(mid, data, seed=42)
            dur = time.time() - t_start
            f1 = res.get("macro_f1", 0.0)
            exceeds = dur > 600.0
            print(f"{mid:<8} {name:<28} {dur:<10.2f} {f1:<10.2f} {'YES' if exceeds else 'NO'}")
            results.append({
                "method_id": mid,
                "name": name,
                "duration_sec": round(dur, 2),
                "macro_f1": round(f1, 2),
                "epochs_run": res.get("epochs_run", 0),
                "selected_epoch": res.get("selected_epoch", 0),
                "exceeds_10min": exceeds,
                "status": "SUCCESS"
            })
        except Exception as e:
            dur = time.time() - t_start
            print(f"{mid:<8} {name:<28} {dur:<10.2f} FAILED: {e}")
            results.append({
                "method_id": mid,
                "name": name,
                "duration_sec": round(dur, 2),
                "macro_f1": None,
                "epochs_run": None,
                "selected_epoch": None,
                "exceeds_10min": False,
                "status": f"FAILED: {e}"
            })

    print("=" * 70)
    df = pd.DataFrame(results)
    out_path = Path("artifacts") / "isic2019_timing_check.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"\nTiming results saved to {out_path}")
    total_time = df["duration_sec"].sum()
    print(f"Total time for all 23 methods on ISIC split 0: {total_time:.1f}s ({total_time / 60:.2f} min)")

    any_exceed = df["exceeds_10min"].any()
    if any_exceed:
        slow = df[df["exceeds_10min"]]["method_id"].tolist()
        print(f"WARNING: The following methods exceeded 10 min: {slow}")
    else:
        print("ALL 23 METHODS FINISHED WITHIN 10 MINUTES! (Max: {:.2f}s by {})".format(
            df["duration_sec"].max(),
            df.loc[df["duration_sec"].idxmax(), "method_id"]
        ))

if __name__ == "__main__":
    main()
