@echo off
setlocal
cd /d "%~dp0"
if not exist .venv (
    echo Creating virtual environment...
    python -m venv .venv
    if errorlevel 1 goto :error
)
call .venv\Scripts\activate.bat
if not exist .venv\.installed (
    echo Installing requirements...
    pip install --disable-pip-version-check -q -r requirements.txt
    if errorlevel 1 goto :error
    type nul > .venv\.installed
)
echo.
echo Starting app at http://127.0.0.1:5000  (press Ctrl+C to stop)
echo.
python app.py
goto :end
:error
echo.
echo Setup failed. See messages above.
:end
pause
