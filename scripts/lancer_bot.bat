@echo off
cd /d "%~dp0.."
echo === Merge Tactics Bot (Tablette - Mode Continu - Roi Royal) ===
echo Appuie sur Ctrl+C pour arreter proprement et restaurer la resolution.
echo.
".venv\Scripts\python.exe" -u run_tablet.py --ruler royale_king %*
echo.
pause
