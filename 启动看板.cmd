@echo off
cd /d "%~dp0"
set PYTHONUTF8=1
set "PYTHON_EXE=D:\codes\code_judge\.venv\Scripts\python.exe"
if not exist "%PYTHON_EXE%" set "PYTHON_EXE=%~dp0.env\Scripts\python.exe"
if not exist "%PYTHON_EXE%" (
    echo No Python environment found. Set up the project environment before starting the dashboard.
    pause
    exit /b 1
)
"%PYTHON_EXE%" -m pork_research --serve --open
if errorlevel 1 pause