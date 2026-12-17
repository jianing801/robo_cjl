@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "PYTHONUTF8=1"
if exist "%USERPROFILE%\miniconda3\envs\env_isaaclab\python.exe" (
    "%USERPROFILE%\miniconda3\envs\env_isaaclab\python.exe" sim.py %*
) else if exist "%USERPROFILE%\anaconda3\envs\env_isaaclab\python.exe" (
    "%USERPROFILE%\anaconda3\envs\env_isaaclab\python.exe" sim.py %*
) else (
    python sim.py %*
)
if errorlevel 1 (
    echo Check the simulator setup in docs.
    pause
    exit /b 1
)
