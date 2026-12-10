@echo off
cd /d "%~dp0"
set PYTHONUTF8=1
"D:\codes\code_judge\.venv\Scripts\python.exe" -m pork_research --serve --open
if errorlevel 1 pause