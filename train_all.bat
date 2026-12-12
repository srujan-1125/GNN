@echo off
setlocal enabledelayedexpansion

echo ==============================================================================
echo [Laptop B] Medical GNN Imbalance Benchmark - Master Runner (Protocol v3)
echo Target Hardware: NVIDIA RTX 3050 Laptop GPU (CUDA)
echo Assigned Datasets: D10, D08, D07, D06
echo Sweep Blocks: A, B, C, D
echo Methods: M01 to M20 + B01 to B03 | Seeds: 42, 43, 44 | Splits: 0 to 4
echo ==============================================================================

echo [1/5] Verifying Python and PyTorch CUDA environment...
python -c "import torch; print(f'PyTorch: {torch.__version__} | CUDA available: {torch.cuda.is_available()} | GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"None\"}')"
if %ERRORLEVEL% neq 0 (
    echo [ERROR] Python or PyTorch check failed! Ensure 'python' is in PATH.
    pause
    exit /b 1
)

echo.
echo [2/5] Hyperparameter Tuning on Split 0 Validation (configs\tuned_hparams.json)...
if not exist "configs\tuned_hparams.json" (
    echo Running hyperparameter tuning grid across datasets...
    python scripts\tune.py --dataset all
) else (
    echo configs\tuned_hparams.json already exists - skipping tuning.
)

echo.
echo [3/5] Launching Full Benchmark Sweep (Blocks A, B, C, D)...
echo Resuming from existing checkpoints. Completed runs will be skipped automatically.
python scripts\run_experiments.py --dataset all --blocks A,B,C,D

echo.
echo [4/5] DINOv2 ViT-S/14 Feature Extraction & Backbone Ablation (Block A)...
python scripts\prepare_features.py --dataset all --backbone dinov2_vits14
python scripts\run_experiments.py --dataset all --blocks A --backbone dinov2_vits14

echo.
echo [5/5] Aggregating Results and Computing Statistics...
python scripts\aggregate_results.py
python scripts\statistics.py
python scripts\generate_notebooks.py

echo.
echo ==============================================================================
echo [Laptop B] Benchmark session complete!
echo Master summary: artifacts\laptop_B\all_runs_summary.csv
echo Dashboard: progress\laptop_B\dashboard.html
echo Analysis output: analysis_output\
echo ==============================================================================
pause
