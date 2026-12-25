@echo off
cd /d "%~dp0.."
echo === Verification syntaxe + Suite complete de tests unitaires ===
echo.
".venv\Scripts\python.exe" -m compileall -q bot.py run_tablet.py config core sim ml tests utils
if errorlevel 1 goto end
echo.
".venv\Scripts\python.exe" -m unittest discover -s tests -p "test_*.py"
:end
echo.
pause
