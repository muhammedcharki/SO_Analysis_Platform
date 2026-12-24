@echo off
title Setup - SO Analysis Platform
cd /d "%~dp0"
echo Creating a Python 3.13 environment...
echo.
py -3.13 -m venv .venv
if errorlevel 1 goto fail
echo.
echo Installing the requirements. This takes a minute or two, leave it running...
echo.
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 goto fail
echo.
echo Done. Close this window and run Start_App.bat
pause
exit /b 0
:fail
echo.
echo Something failed above. Take a photo of this window.
pause
exit /b 1
