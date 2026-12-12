@echo off
setlocal enabledelayedexpansion

echo ==============================================================================
echo [Laptop B] Priority Benchmark Suite Runner
echo Sequence:
echo   1. Block A for d08_kneeoa, d07_hyperkvasir, d06_isic2019
echo   2. Blocks B, C, D for d08_kneeoa only
echo   3. Blocks B, C, D for d07_hyperkvasir (deadline 1:00 PM Nov 3)
echo   4. Aggregate results and create laptop_B_results.zip
echo ==============================================================================

python -u scripts\run_priority_suite.py
pause

