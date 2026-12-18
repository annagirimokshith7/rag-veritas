@echo off
rem RAG-Veritas one-click installer / updater for Windows.
rem
rem Download install.bat and double-click it (or run from a terminal).
rem
rem What it does:
rem   1. Downloads the latest released wheel from the GitHub Releases page.
rem   2. Creates a virtual environment in %USERPROFILE%\rag-veritas (first run only).
rem   3. Installs or UPDATES RAG-Veritas (rerunning this script = updating).
rem   4. Starts the web app on http://localhost:8501

setlocal enabledelayedexpansion
set REPO=annagirimokshith7/rag-veritas
set APPDIR=%USERPROFILE%\rag-veritas

echo ==^> RAG-Veritas installer / updater (Windows)

where python >nul 2>nul
if errorlevel 1 (
  echo ERROR: Python not found. Install Python 3.10+ from https://www.python.org/downloads/
  echo        tick "Add python.exe to PATH" during setup, then re-run this file.
  exit /b 1
)

if not exist "%APPDIR%" mkdir "%APPDIR%"
cd /d "%APPDIR%"

echo ==^> Fetching the latest release wheel...
set "WHEEL_URL="
for /f "usebackq delims=" %%i in (`powershell -NoProfile -Command "(Invoke-RestMethod 'https://api.github.com/repos/%REPO%/releases/latest').assets | Where-Object { $_.name -like '*.whl' } | Select-Object -First 1 -ExpandProperty browser_download_url"`) do set "WHEEL_URL=%%i"
if "%WHEEL_URL%"=="" (
  echo ERROR: could not find a release wheel. Check https://github.com/%REPO%/releases
  exit /b 1
)

set "WHEEL=%APPDIR%\rag_veritas-latest.whl"
echo ==^> Downloading %WHEEL_URL%
powershell -NoProfile -Command "[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12; Invoke-WebRequest -Uri '%WHEEL_URL%' -OutFile '%WHEEL%'"

if not exist "%APPDIR%\.venv\Scripts\python.exe" (
  echo ==^> Creating virtual environment in %APPDIR%\.venv ...
  python -m venv "%APPDIR%\.venv"
)

echo ==^> Installing / updating RAG-Veritas (dependencies download on first run)
"%APPDIR%\.venv\Scripts\python.exe" -m pip install --upgrade pip
"%APPDIR%\.venv\Scripts\python.exe" -m pip install --upgrade "%WHEEL%"

echo ==^> Environment check
"%APPDIR%\.venv\Scripts\veritas.exe" doctor

echo ==^> Starting the web app on http://localhost:8501 (close this window to stop)
echo ==^> Tip: later, run the benchmark with: "%APPDIR%\.venv\Scripts\veritas.exe" run-all --dataset halueval --limit 200
"%APPDIR%\.venv\Scripts\veritas.exe" app
