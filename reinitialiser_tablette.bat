@echo off
echo Restauration de la resolution d'origine de la tablette...
adb shell wm size reset
adb shell wm size
echo.
echo Termine !
pause
