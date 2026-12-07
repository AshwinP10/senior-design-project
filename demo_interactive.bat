@echo off
cd /d "%~dp0"
set "DEMO_PYTHON=python"
if exist "%USERPROFILE%\Anaconda3\python.exe" set "DEMO_PYTHON=%USERPROFILE%\Anaconda3\python.exe"
if defined CONDA_PREFIX if exist "%CONDA_PREFIX%\python.exe" set "DEMO_PYTHON=%CONDA_PREFIX%\python.exe"
if defined VIRTUAL_ENV if exist "%VIRTUAL_ENV%\Scripts\python.exe" set "DEMO_PYTHON=%VIRTUAL_ENV%\Scripts\python.exe"
if exist "%~dp0.venv\Scripts\python.exe" set "DEMO_PYTHON=%~dp0.venv\Scripts\python.exe"
"%DEMO_PYTHON%" -m scripts.demo_interactive %*
if errorlevel 1 pause
