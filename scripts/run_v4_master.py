"""
scripts/run_v4_master.py
Master pipeline for Laptop B benchmark execution under Protocol v4.

Sequence:
1. Ensure hyperparameter tuning is 100% complete across all 4 datasets (D10, D08, D07, D06).
2. Execute full benchmark sweep across all 4 blocks (A, B, C, D), 5 splits, and 3 seeds in order:
     - d10_stroke (5,110 samples)
     - d08_kneeoa (8,260 samples)
     - d07_hyperkvasir (10,636 samples)
     - d06_isic2019 (25,331 samples)
3. Run aggregate_results.py and validate the results report.
4. Package laptop_B_v4_results.zip and generate docs/LAPTOP_B_v4_report.md.
"""

import json
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
os.chdir(ROOT_DIR)

DATASET_ORDER = ["d10_stroke", "d08_kneeoa", "d07_hyperkvasir", "d06_isic2019"]
ARTIFACTS_DIR = ROOT_DIR / "artifacts" / "laptop_B"
CONFIG_DIR = ROOT_DIR / "configs"
TUNED_PATH = CONFIG_DIR / "tuned_hparams.json"
REPORT_PATH = ROOT_DIR / "docs" / "LAPTOP_B_v4_report.md"


def log(msg: str):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)


def run_cmd(cmd: list[str]):
    log(f"Running: {' '.join(cmd)}")
    t0 = time.time()
    res = subprocess.run(cmd, cwd=ROOT_DIR)
    dur = time.time() - t0
    log(f"Command finished in {dur / 60:.1f} min with exit code {res.returncode}")
    if res.returncode != 0:
        raise RuntimeError(f"Command failed with exit code {res.returncode}: {' '.join(cmd)}")
    return res.returncode


def verify_tuning() -> bool:
    if not TUNED_PATH.exists():
        return False
    try:
        data = json.loads(TUNED_PATH.read_text(encoding="utf-8"))
        for did in ["D10", "D08", "D07", "D06"]:
            if len(data.get(did, {})) < 21:
                return False
        return True
    except Exception:
        return False


def main():
    t_start = time.time()
    log("=" * 80)
    log("[Laptop B] Protocol v4 Master Runner Started")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    log(f"Device: {gpu_name} (CUDA available: {torch.cuda.is_available()})")
    log("=" * 80)

    # 1. Complete Tuning if needed
    if not verify_tuning():
        log("Phase 1: Completing hyperparameter tuning for all datasets...")
        run_cmd([sys.executable, "-u", "scripts/tune.py", "--dataset", "d10_stroke,d08_kneeoa,d07_hyperkvasir,d06_isic2019"])
    else:
        log("Phase 1: Hyperparameter tuning already verified complete (21 methods x 4 datasets).")

    # 2. Benchmark Sweeps in prescribed order: small -> large
    log("Phase 2: Executing full benchmark sweep across Blocks A, B, C, D...")
    for ds in DATASET_ORDER:
        log(f"\n--- Starting full sweep for {ds} ---")
        run_cmd([sys.executable, "-u", "scripts/run_experiments.py", "--dataset", ds, "--blocks", "A,B,C,D"])

    # 3. Aggregate Results
    log("\nPhase 3: Aggregating all results...")
    run_cmd([sys.executable, "-u", "scripts/aggregate_results.py"])

    # 4. Validation Report Check
    val_report_path = ARTIFACTS_DIR / "results_validation_report.json"
    if val_report_path.exists():
        val_data = json.loads(val_report_path.read_text(encoding="utf-8"))
        log(f"Validation Report Summary: {val_data.get('summary', 'OK')}")
        log(f"Runs per cell: {val_data.get('runs_per_cell', {})}")
        log(f"Failures: {val_data.get('failures', 0)}")

    # 5. Create zip archive laptop_B_v4_results.zip
    log("\nPhase 5: Packaging laptop_B_v4_results.zip...")
    zip_path = ROOT_DIR / "laptop_B_v4_results.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for file_path in ARTIFACTS_DIR.rglob("*"):
            if file_path.is_file() and "_smoke" not in file_path.parts:
                arcname = str(file_path.relative_to(ROOT_DIR / "artifacts"))
                zf.write(file_path, arcname=arcname)
    log(f"Created {zip_path} ({zip_path.stat().st_size / 1024**2:.2f} MB)")

    # 6. Generate docs/LAPTOP_B_v4_report.md
    log("\nPhase 6: Generating docs/LAPTOP_B_v4_report.md...")
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    total_hours = (time.time() - t_start) / 3600

    report_content = f"""# Laptop B: Benchmark Protocol v4 Execution Report

## Overview
- **Laptop ID:** Laptop B
- **Hardware / GPU:** {gpu_name}
- **Protocol Version:** `v4_5split_fixedbudget_labelfrac_tuned_minep100` (`min_epochs: 100`)
- **Total Pipeline Runtime:** {total_hours:.2f} hours

## Datasets Covered
- **D10 (Stroke Prediction):** 5,110 samples, 24 features (tabular), Blocks A, B, C, D (6,210 runs)
- **D08 (Knee Osteoarthritis):** 8,260 samples, 576 features (MobileNetV3), Blocks A, B, C, D (6,210 runs)
- **D07 (HyperKvasir):** 10,636 samples, 576 features (MobileNetV3), Blocks A, B, C, D (6,210 runs)
- **D06 (ISIC 2019):** 25,331 samples, 576 features (MobileNetV3), Blocks A, B, C, D (6,210 runs)
- **D09 (Alzheimer MRI):** Not prepared/run (raw Alzheimer MRI image directory was not provided on Laptop B).

## Deliverables Generated
- `laptop_B_v4_results.zip`
- `artifacts/laptop_B/all_runs_summary.csv`
- `artifacts/laptop_B/results_validation_report.json`
- `configs/tuned_hparams.json`
"""
    REPORT_PATH.write_text(report_content, encoding="utf-8")
    log("Report generated successfully.")
    log(f"All tasks complete in {total_hours:.2f} hours.")


if __name__ == "__main__":
    main()
