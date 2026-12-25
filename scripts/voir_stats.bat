@echo off
cd /d "%~dp0.."
echo === Merge Tactics Bot - Tableau de Bord Statistiques ===
echo.
".venv\Scripts\python.exe" utils\stats_report.py %*
echo.
pause
