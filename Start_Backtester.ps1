# BananaAlgo Backtester - Desktop App Launcher (PowerShell)
# Double-click this file to start the application

Set-Location $PSScriptRoot
python run_desktop_app.py

if ($LASTEXITCODE -ne 0) {
    Write-Host "`nError starting the application." -ForegroundColor Red
    Write-Host "Make sure Python is installed and all dependencies are installed.`n" -ForegroundColor Yellow
    Read-Host "Press Enter to exit"
}
