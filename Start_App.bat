@echo off
title SO Analysis Platform
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo The environment is missing. Run Setup_Once.bat first.
  pause
  exit /b 1
)
echo Starting the app, do not close this window...
echo.
.venv\Scripts\python.exe -m streamlit run app.py
echo.
echo The app has stopped. Press any key to close.
pause >nul
