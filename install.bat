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

rem pip requires a valid wheel filename (name-version-tags.whl),
rem so keep the release asset's own name instead of a fixed alias.
for /f "usebackq delims=" %%i in (`powershell -NoProfile -Command "Split-Path -Leaf '%WHEEL_URL%'"`) do set "WHEEL_NAME=%%i"
if "%WHEEL_NAME%"=="" set "WHEEL_NAME=rag_veritas-latest.whl"
set "WHEEL=%APPDIR%\%WHEEL_NAME%"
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
if exist "%APPDIR%\.venv\Scripts\veritas.exe" (
  "%APPDIR%\.venv\Scripts\veritas.exe" doctor
) else (
  "%APPDIR%\.venv\Scripts\python.exe" -m veritas doctor
)

rem Create a simple launcher so `rag-veritas` works from any terminal.
> "%APPDIR%\rag-veritas.bat" (
  echo @echo off
  echo if exist "%%~dp0.venv\Scripts\veritas.exe" goto exe
  echo "%%~dp0.venv\Scripts\python.exe" -m veritas %%*
  echo goto :eof
  echo :exe
  echo "%%~dp0.venv\Scripts\veritas.exe" %%*
)

echo.
echo =====================================================================
echo  Installed. The veritas command lives INSIDE the private venv, so it
echo  is not on your system PATH. Use it like this from any terminal:
echo.
echo    %APPDIR%\rag-veritas.bat app        ^(web UI on http://localhost:8501^)
echo    %APPDIR%\rag-veritas.bat doctor     ^(environment check^)
echo    %APPDIR%\rag-veritas.bat run-all --dataset halueval --limit 200
echo.
echo  Or activate the venv in a terminal first:
echo    & "%APPDIR%\.venv\Scripts\Activate.ps1"   then run:  veritas app
echo =====================================================================
echo.
echo ==^> Starting the web app on http://localhost:8501 (close this window to stop)
if exist "%APPDIR%\.venv\Scripts\veritas.exe" (
  "%APPDIR%\.venv\Scripts\veritas.exe" app
) else (
  "%APPDIR%\.venv\Scripts\python.exe" -m veritas app
)
