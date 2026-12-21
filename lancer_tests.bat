@echo off
cd /d "%~dp0"
echo === Tests hors-ligne + Simulateur 100 parties + Stats ===
echo.
".venv\Scripts\python.exe" tests/test_strategy_sim.py
if errorlevel 1 goto end
echo.
".venv\Scripts\python.exe" tests/test_stats_report.py
:end
echo.
pause
