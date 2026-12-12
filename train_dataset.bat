@echo off
setlocal enabledelayedexpansion

echo ==============================================================================
echo [Laptop B] Dataset-Specific Benchmark Runner (Protocol v3)
echo Options: d10_stroke, d08_kneeoa, d07_hyperkvasir, d06_isic2019
echo ==============================================================================

set DATASET=%1
if "%DATASET%"=="" (
    echo Available datasets: d10_stroke, d08_kneeoa, d07_hyperkvasir, d06_isic2019
    set /p DATASET="Enter Dataset slug or ID (e.g. d10_stroke or D10): "
)

echo.
echo Running dataset %DATASET% across Blocks A, B, C, D...
python scripts\run_experiments.py --dataset %DATASET% --blocks A,B,C,D

echo.
echo Aggregating results...
python scripts\aggregate_results.py
python scripts\statistics.py

echo.
echo Dataset %DATASET% run complete!
pause
