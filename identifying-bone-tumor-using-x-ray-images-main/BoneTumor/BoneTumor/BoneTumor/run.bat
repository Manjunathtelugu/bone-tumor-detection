@echo off
cd /d "%~dp0"
if not exist ".venv313\Scripts\python.exe" (
    echo Python 3.13 environment not found. Install requirements.txt into .venv313.
    pause
    exit /b 1
)
set TF_USE_LEGACY_KERAS=1
".venv313\Scripts\python.exe" BoneTumor.py
if errorlevel 1 pause
