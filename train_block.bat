@echo off
setlocal enabledelayedexpansion

echo ==============================================================================
echo [Laptop B] Block-Specific Benchmark Runner (Protocol v3)
echo Options: A (Natural Baseline), B (Ratio Sweep), 
echo          C (Label Fraction Sweep), D (k-NN Density Sweep)
echo ==============================================================================

set BLOCK=%1
set DATASET=%2

if "%BLOCK%"=="" (
    echo Available blocks: A, B, C, D
    set /p BLOCK="Enter Block letter (e.g. A): "
)

if "%DATASET%"=="" (
    echo Available datasets: d10_stroke, d08_kneeoa, d07_hyperkvasir, d06_isic2019, all
    set /p DATASET="Enter Dataset slug or all (default all): "
)

if "%DATASET%"=="" (
    set DATASET=all
)

echo.
echo Running block %BLOCK% on dataset(s) %DATASET%...
python scripts\run_experiments.py --dataset %DATASET% --blocks %BLOCK%

echo.
echo Aggregating results...
python scripts\aggregate_results.py
python scripts\statistics.py
pause
