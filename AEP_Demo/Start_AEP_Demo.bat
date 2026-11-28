@echo off
title AEP Demo (MNE-Python) - close this window to stop
cd /d "%~dp0"
set PYTHONHOME=
set PYTHONPATH=
set PYTHONNOUSERSITE=1
set PYTHONDONTWRITEBYTECODE=1
"%~dp0python\python.exe" -E -s "%~dp0app\server.py"
if errorlevel 1 pause
