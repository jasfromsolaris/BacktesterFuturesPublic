@echo off
REM BananaAlgo Backtester - Desktop App Launcher
REM Double-click this file to start the application

cd /d "%~dp0"
python run_desktop_app.py
if errorlevel 1 (
    echo.
    echo Error starting the application.
    echo Make sure Python is installed and all dependencies are installed.
    echo.
    pause
)
