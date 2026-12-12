@echo off
setlocal enabledelayedexpansion

echo ==============================================================================
echo [Laptop B] Protocol v4 Master Benchmark Pipeline
echo Datasets: D10 (Stroke), D08 (Knee OA), D07 (HyperKvasir), D06 (ISIC 2019)
echo Protocol: v4 (min_epochs: 100)
echo ==============================================================================

python -u scripts\run_v4_master.py
pause
