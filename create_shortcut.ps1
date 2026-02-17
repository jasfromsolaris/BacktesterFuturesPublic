# Create a Windows shortcut for the Backtester app
# Run this script once to create a desktop shortcut

$WshShell = New-Object -ComObject WScript.Shell
$Shortcut = $WshShell.CreateShortcut("$env:USERPROFILE\Desktop\BananaAlgo.lnk")
$Shortcut.TargetPath = "python"
$Shortcut.Arguments = "`"$PSScriptRoot\run_desktop_app.py`""
$Shortcut.WorkingDirectory = $PSScriptRoot
$Shortcut.Description = "BananaAlgo - Trading Strategy Backtesting Application"

# Use custom icon if available, otherwise fall back to Python icon
$iconPath = Join-Path $PSScriptRoot "app_icon.ico"
if (Test-Path $iconPath) {
    $Shortcut.IconLocation = $iconPath
} else {
    $Shortcut.IconLocation = "python.exe,0"
}

$Shortcut.Save()

Write-Host "Shortcut created on Desktop: BananaAlgo.lnk" -ForegroundColor Green
Write-Host "You can now double-click the shortcut to start the app!" -ForegroundColor Green
