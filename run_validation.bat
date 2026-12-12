@echo off
echo ==============================================================================
echo [Laptop B] Running Results Integrity & Completeness Validation (Protocol v3)
echo ==============================================================================

python scripts\aggregate_results.py
python scripts\statistics.py

echo.
echo Check reports in:
echo   - artifacts\laptop_B\all_runs_summary.csv
echo   - artifacts\laptop_B\results_validation_report.json
echo   - analysis_output\
echo ==============================================================================
pause
