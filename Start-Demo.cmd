@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" goto launch
where py.exe >nul 2>&1
if not errorlevel 1 (
    py -3.11 -m venv .venv
    if errorlevel 1 py -3.12 -m venv .venv
)
if not exist ".venv\Scripts\python.exe" python -m venv .venv
if not exist ".venv\Scripts\python.exe" (
    echo Install Python 3.11 or 3.12 and run this launcher again.
    pause
    exit /b 1
)
:launch
".venv\Scripts\python.exe" -c "import sklearn; assert sklearn.__version__ == '1.7.2'" >nul 2>&1
if errorlevel 1 (
    ".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -r requirements.txt
    if errorlevel 1 goto failed
)
".venv\Scripts\python.exe" scripts\launch_demo.py
if errorlevel 1 goto failed
exit /b 0
:failed
echo Could not start FingerprintAgent. See the error above.
pause
exit /b 1
