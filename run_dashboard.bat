@echo off
echo ==============================================================================
echo [Laptop B] Launching Benchmark Progress Dashboard (protocol v3)
echo ==============================================================================

if exist "progress\laptop_B\dashboard.html" (
    echo Opening dashboard in default browser...
    start "" "progress\laptop_B\dashboard.html"
) else if exist "artifacts\laptop_B\_progress\dashboard.html" (
    echo Opening dashboard in default browser...
    start "" "artifacts\laptop_B\_progress\dashboard.html"
) else (
    echo Dashboard file not found yet. Run an experiment or start tuning first!
)
pause
