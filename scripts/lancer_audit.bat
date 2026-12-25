@echo off
cd /d "%~dp0.."
echo === Merge Tactics Bot - Auto-Audit + Synchro Registre Bugs ===
echo.
".venv\Scripts\python.exe" utils\auto_audit.py --last 5 --sync-bugs %*
echo.
pause
