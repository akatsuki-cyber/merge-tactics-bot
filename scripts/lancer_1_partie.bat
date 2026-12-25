@echo off
cd /d "%~dp0.."
echo === Merge Tactics Bot (Tablette - 1 Partie - Roi Royal) ===
echo Le bot s'arretera automatiquement sur l'ecran des resultats et restaurera l'ecran.
echo.
".venv\Scripts\python.exe" -u run_tablet.py --ruler royale_king --matches 1 %*
echo.
pause
