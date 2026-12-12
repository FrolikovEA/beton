@echo off
title Beton UI
cd /d "%~dp0"
set "PY=%~dp0..\terminal\.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=%~dp0..\strata\terminal\.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" "%~dp0beton_ui.py" --open
if errorlevel 1 pause
