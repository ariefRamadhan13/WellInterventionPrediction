@echo off
echo ====================================================
echo Setting up Environment for Well Intervention GUI
echo ====================================================

REM Create virtual environment if it doesn't exist
if not exist "venv" (
    echo Creating virtual environment...
    python -m venv venv
)

REM Activate virtual environment
echo Activating virtual environment...
call venv\Scripts\activate

REM Upgrade pip
echo Upgrading pip...
python -m pip install --upgrade pip

REM Install requirements
echo Installing required libraries...
pip install -r requirements.txt

echo.
echo ====================================================
echo Setup Complete!
echo To run the GUI, use: venv\Scripts\python main_gui.py
echo ====================================================
pause
