# ==============================================================================
# [Laptop B] Medical GNN Imbalance Benchmark - Master Runner (PowerShell / Protocol v3)
# ==============================================================================

Write-Host "==============================================================================" -ForegroundColor Cyan
Write-Host "[Laptop B] Medical GNN Imbalance Benchmark - Master Runner (Protocol v3)" -ForegroundColor Green
Write-Host "Target Hardware: NVIDIA RTX 3050 Laptop GPU (CUDA)" -ForegroundColor Yellow
Write-Host "Assigned Datasets: D10, D08, D07, D06" -ForegroundColor Yellow
Write-Host "Blocks: A, B, C, D | Methods: M01-M20 + B01-B03 | Seeds: 42, 43, 44 | Splits: 0-4" -ForegroundColor Yellow
Write-Host "==============================================================================" -ForegroundColor Cyan

# 1. Environment check
python -c "import torch; print(f'PyTorch: {torch.__version__} | CUDA available: {torch.cuda.is_available()} | GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"None\"}')"
if ($LASTEXITCODE -ne 0) {
    Write-Host "[ERROR] Environment verification failed." -ForegroundColor Red
    exit 1
}

# 2. Hyperparameter Tuning
if (-not (Test-Path "configs/tuned_hparams.json")) {
    Write-Host "`nRunning Hyperparameter Tuning (split 0 validation only)..." -ForegroundColor Green
    python scripts/tune.py --dataset all
} else {
    Write-Host "`nconfigs/tuned_hparams.json already exists - skipping tuning." -ForegroundColor Cyan
}

# 3. Full Sweep (Blocks A, B, C, D)
Write-Host "`nLaunching Benchmark Execution Suite (Resuming from checkpoints)..." -ForegroundColor Green
python scripts/run_experiments.py --dataset all --blocks A,B,C,D

# 4. Backbone Ablation (DINOv2)
Write-Host "`nDINOv2 Feature Extraction & Backbone Ablation (Block A)..." -ForegroundColor Green
python scripts/prepare_features.py --dataset all --backbone dinov2_vits14
python scripts/run_experiments.py --dataset all --blocks A --backbone dinov2_vits14

# 5. Aggregation and Statistics
Write-Host "`nPost-Run Aggregation and Statistics..." -ForegroundColor Green
python scripts/aggregate_results.py
python scripts/statistics.py
python scripts/generate_notebooks.py

Write-Host "`n==============================================================================" -ForegroundColor Cyan
Write-Host "[Laptop B] Benchmark finished! View artifacts/laptop_B/all_runs_summary.csv" -ForegroundColor Green
Write-Host "Dashboard: progress/laptop_B/dashboard.html" -ForegroundColor Green
Write-Host "==============================================================================" -ForegroundColor Cyan
