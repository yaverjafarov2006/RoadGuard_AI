@echo off
setlocal
cd /d "%~dp0"
echo RoadGuard AI - Private Windows setup
echo This installs CPU packages in a dedicated environment in this folder.
if exist ".venv\Scripts\python.exe" goto install
py -3.12 -c "import platform,struct,sys;sys.exit(not (struct.calcsize('P')==8 and platform.machine().upper()=='AMD64'))" >nul 2>nul
if errorlevel 1 goto fallback
py -3.12 -m venv .venv
if errorlevel 1 goto failed
goto install
:fallback
python -c "import sys,platform,struct;sys.exit(not (sys.version_info[:2]==(3,12) and struct.calcsize('P')==8 and platform.machine().upper()=='AMD64'))" >nul 2>nul
if errorlevel 1 goto nopython
python -m venv .venv
if errorlevel 1 goto failed
:install
set "PY=.venv\Scripts\python.exe"
"%PY%" -m pip install --disable-pip-version-check --index-url https://download.pytorch.org/whl/cpu torch==2.11.0+cpu torchvision==0.26.0+cpu
if errorlevel 1 goto failed
"%PY%" -m pip install --disable-pip-version-check -r requirements.txt
if errorlevel 1 goto failed
"%PY%" -m pip check
if errorlevel 1 goto failed
"%PY%" -m pip freeze > ".venv\roadguard-installed.txt"
"%PY%" app\server.py --self-check
if errorlevel 1 goto failed
echo SETUP COMPLETE - Open START.cmd in this folder.
pause
exit /b 0
:nopython
echo Install 64-bit Python 3.12 for Windows x64 from python.org, then run SETUP.cmd again.
pause
exit /b 2
:failed
echo Setup stopped. Keep the error above for diagnosis. No Academy changes were made.
pause
exit /b 1
