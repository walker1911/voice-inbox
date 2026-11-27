@echo off
setlocal
cd /d "%~dp0"
set "PYTHONDONTWRITEBYTECODE=1"
set "PYTHONUTF8=1"
if exist "runtime\python.exe" (
    "runtime\python.exe" -B "%~dp0inbox.py" %*
    goto done
)
python -c "import sys; sys.exit(0 if sys.version_info >= (3,10) else 1)" >nul 2>&1
if not errorlevel 1 (
    python -B "%~dp0inbox.py" %*
    goto done
)
py -3 -c "import sys; sys.exit(0 if sys.version_info >= (3,10) else 1)" >nul 2>&1
if not errorlevel 1 (
    py -3 -B "%~dp0inbox.py" %*
    goto done
)
echo This source package requires Python 3.10 or newer.
pause
exit /b 1
:done
if errorlevel 1 pause
