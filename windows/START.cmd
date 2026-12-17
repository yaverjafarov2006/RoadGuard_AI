@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
 echo Extract the ZIP first. Run SETUP.cmd once.
 pause
 exit /b 1
)
".venv\Scripts\python.exe" app\server.py
if errorlevel 1 pause
