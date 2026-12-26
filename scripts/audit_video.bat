@echo off
cd /d "%~dp0.."
echo === Merge Tactics Bot - Audit Video Hors-Ligne (Stockfish P1) ===
echo.
if not "%~1"=="" (
    ".venv\Scripts\python.exe" utils\audit_video.py "%~1" %2 %3 %4
) else (
    for /f "delims=" %%F in ('dir /b /o-d logs\recordings\*.mp4 2^>nul') do (
        echo Derniere video detectee : logs\recordings\%%F
        echo.
        ".venv\Scripts\python.exe" utils\audit_video.py "logs\recordings\%%F"
        goto done
    )
    echo Aucune video .mp4 trouvee dans logs\recordings\
)
:done
echo.
pause
