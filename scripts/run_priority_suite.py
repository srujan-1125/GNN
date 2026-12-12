"""
scripts/run_priority_suite.py
Executes the user-specified priority sequence for Laptop B:
1) Block A for remaining datasets (D08, D07, D06) across all 5 splits and 3 seeds.
2) Other blocks (B, C, D) for D08 only.
3) Other blocks (B, C, D) for D07 only (monitored with deadline 1:00 PM Nov 3).
4) Post-run aggregation via scripts/aggregate_results.py.
5) Creates laptop_B_results.zip containing artifacts/laptop_B.
"""

import sys
import os
import time
import datetime
import subprocess
import zipfile
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)

DEADLINE = datetime.datetime(2026, 11, 3, 13, 0, 0)

def log(msg: str):
    ts = time.strftime("[%Y-%m-%d %H:%M:%S]")
    print(f"{ts} {msg}", flush=True)

def run_cmd(cmd: list[str], deadline: datetime.datetime | None = None) -> int:
    log(f"LAUNCHING: {' '.join(cmd)}")
    t0 = time.time()
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}
    proc = subprocess.Popen(cmd, cwd=str(ROOT), env=env)
    
    try:
        while proc.poll() is None:
            if deadline and datetime.datetime.now() >= deadline:
                log(f"[DEADLINE REACHED] Terminating process as local time passed {deadline.strftime('%Y-%m-%d %H:%M')}")
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                return 0
            time.sleep(2)
        rc = proc.returncode
        dur_min = (time.time() - t0) / 60
        log(f"FINISHED: exit code {rc} in {dur_min:.1f} min")
        return rc
    except KeyboardInterrupt:
        log("Interrupted by user, terminating child process...")
        proc.terminate()
        proc.wait()
        return 1

def create_results_zip():
    zip_path = ROOT / "laptop_B_results.zip"
    artifacts_dir = ROOT / "artifacts" / "laptop_B"
    log(f"Creating results zip archive at {zip_path}...")
    
    count = 0
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for root, dirs, files in os.walk(artifacts_dir):
            if "archive" in root.lower():
                continue
            for file in files:
                full_path = Path(root) / file
                arc_name = full_path.relative_to(ROOT)
                zf.write(full_path, arc_name)
                count += 1
                
    zip_size_mb = zip_path.stat().st_size / (1024 * 1024)
    log(f"Successfully created {zip_path} with {count} files ({zip_size_mb:.2f} MB).")

def print_validation_summary():
    report_file = ROOT / "artifacts" / "laptop_B" / "results_validation_report.json"
    if report_file.exists():
        try:
            rep = json.loads(report_file.read_text(encoding="utf-8"))
            log("=" * 60)
            log("VALIDATION SUMMARY REPORT:")
            log(f"Total runs aggregated: {rep.get('total_runs', 'N/A')}")
            log(f"Duplicate cells:       {rep.get('duplicate_cells', 'N/A')}")
            log(f"Invalid macro F1:      {rep.get('invalid_macro_f1', 'N/A')}")
            log(f"Runs per cell:         {rep.get('runs_per_cell', {})}")
            log(f"Datasets:              {rep.get('datasets', [])}")
            log("=" * 60)
        except Exception as e:
            log(f"Could not read validation report: {e}")
    else:
        log(f"Validation report not found at {report_file}")

def main():
    log("=" * 70)
    log("STARTING PRIORITY BENCHMARK SUITE - LAPTOP B")
    log("=" * 70)
    
    # Step 1: Block A for remaining datasets (d08_kneeoa, d07_hyperkvasir, d06_isic2019)
    log("STEP 1: Running Block A across d08_kneeoa, d07_hyperkvasir, d06_isic2019...")
    cmd1 = [sys.executable, "-u", "scripts/run_experiments.py",
            "--dataset", "d08_kneeoa,d07_hyperkvasir,d06_isic2019",
            "--splits", "0,1,2,3,4", "--seeds", "42,43,44",
            "--blocks", "A", "--methods", "all"]
    run_cmd(cmd1)
    
    # Step 2: Remaining blocks (B, C, D) for D08 Knee OA only
    log("STEP 2: Running Blocks B, C, D for d08_kneeoa only...")
    cmd2 = [sys.executable, "-u", "scripts/run_experiments.py",
            "--dataset", "d08_kneeoa",
            "--splits", "0,1,2,3,4", "--seeds", "42,43,44",
            "--blocks", "B,C,D", "--methods", "all"]
    run_cmd(cmd2)
    
    # Step 3: Remaining blocks (B, C, D) for D07 HyperKvasir (until completion or 1 PM Nov 3)
    if datetime.datetime.now() < DEADLINE:
        log("STEP 3: Running Blocks B, C, D for d07_hyperkvasir (monitored until 1:00 PM Nov 3)...")
        cmd3 = [sys.executable, "-u", "scripts/run_experiments.py",
                "--dataset", "d07_hyperkvasir",
                "--splits", "0,1,2,3,4", "--seeds", "42,43,44",
                "--blocks", "B,C,D", "--methods", "all"]
        run_cmd(cmd3, deadline=DEADLINE)
    else:
        log("Skipping Step 3: current time already past deadline.")
        
    # Step 4: Post-run aggregation
    log("STEP 4: Aggregating all benchmark results...")
    cmd_agg = [sys.executable, "scripts/aggregate_results.py"]
    run_cmd(cmd_agg)
    
    # Step 5: Print validation summary
    print_validation_summary()
    
    # Step 6: Create results zip archive
    create_results_zip()
    
    log("PRIORITY BENCHMARK SUITE COMPLETE!")

if __name__ == "__main__":
    main()

