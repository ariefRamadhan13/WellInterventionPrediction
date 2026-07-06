@echo off
setlocal

set "ROOT=%~dp0"
set "APP_DIR=%ROOT%Code\2. Master Code"
set "PYTHONW=C:\Users\Arief Ramadhan\AppData\Local\Programs\Python\Python310\pythonw.exe"

if not exist "%PYTHONW%" (
    echo Python launcher tidak ditemukan:
    echo %PYTHONW%
    echo.
    echo Pastikan Python 3.10 terpasang di lokasi default.
    pause
    exit /b 1
)

if not exist "%APP_DIR%\main_gui.py" (
    echo File main_gui.py tidak ditemukan:
    echo %APP_DIR%\main_gui.py
    echo.
    pause
    exit /b 1
)

cd /d "%APP_DIR%"
start "" "%PYTHONW%" "%APP_DIR%\main_gui.py"

endlocal
