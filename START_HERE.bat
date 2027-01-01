@echo off
setlocal
cd /d "%~dp0"
title Machine Failure Prediction - Setup and Run

echo ==============================================
echo      MACHINE FAILURE PREDICTION PROJECT
echo ==============================================
echo.

where py >nul 2>nul
if errorlevel 1 (
  echo ERROR: Python Launcher was not found.
  echo Install Python 3.10 64-bit from python.org and select "Add Python to PATH".
  pause
  exit /b 1
)

py -3.10 --version >nul 2>nul
if errorlevel 1 (
  echo ERROR: Python 3.10 was not found.
  echo Install Python 3.10 64-bit, then double-click this file again.
  pause
  exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
  echo [1/3] Creating a private Python environment...
  py -3.10 -m venv .venv
  if errorlevel 1 goto failed
)

echo [2/3] Installing required packages (first run only; internet required)...
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -r requirements.txt
if errorlevel 1 goto failed

echo.
echo [3/3] Running machine failure prediction...
echo ----------------------------------------------
".venv\Scripts\python.exe" main.py
if errorlevel 1 goto failed

echo.
echo ==============================================
echo SUCCESS! Results are saved in the outputs folder.
echo ==============================================
start "" "%~dp0outputs"
pause
exit /b 0

:failed
echo.
echo The project could not finish. Read the error above.
echo Check your internet connection and make sure Python 3.10 64-bit is installed.
pause
exit /b 1
