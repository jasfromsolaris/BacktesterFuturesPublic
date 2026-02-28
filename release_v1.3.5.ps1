# Release v1.3.5 to Public
# Run from project root. Requires: Python, gh CLI (for GitHub release)
# Close any running BananaAlgo.exe or PyInstaller before running.

param(
    [string]$Version = "v1.3.5"
)

$ErrorActionPreference = "Stop"

Write-Host "=== BananaAlgo Release $Version ===" -ForegroundColor Cyan

# 1. Build exe
Write-Host "`n1. Building executable..." -ForegroundColor Yellow
python build_exe.py --version $Version
if ($LASTEXITCODE -ne 0) {
    Write-Host "Build failed. Close any running PyInstaller/Python processes and try again." -ForegroundColor Red
    exit 1
}

# 2. Create zip
Write-Host "`n2. Creating distribution zip..." -ForegroundColor Yellow
.\create_distribution.ps1 -Version $Version
if ($LASTEXITCODE -ne 0) { exit 1 }

# 3. Commit and tag (private repo)
Write-Host "`n3. Committing and tagging..." -ForegroundColor Yellow
git add build_exe.py
if (git status --porcelain | Select-String "build_exe") {
    git commit -m "Build script: --version for release builds"
    git push origin main
}
git tag -f $Version
git push origin main
git push origin $Version

# 4. Create GitHub release on PUBLIC repo
$zipPath = "dist\BananaAlgo_$Version.zip"
if (-not (Test-Path $zipPath)) {
    Write-Host "ZIP not found: $zipPath" -ForegroundColor Red
    exit 1
}

Write-Host "`n4. Creating GitHub release on BacktesterFuturesPublic..." -ForegroundColor Yellow
gh release create $Version $zipPath `
    --repo jasfromsolaris/BacktesterFuturesPublic `
    --title "BananaAlgo $Version" `
    --notes "Release $Version`n`n- Intrabar drawdown exit (cap loss at limit price)`n- Trade chart fix when loading saved backtests`n- Build script --version for releases"

Write-Host "`n=== Release $Version complete ===" -ForegroundColor Green
Write-Host "ZIP: $zipPath"
Write-Host "Public: https://github.com/jasfromsolaris/BacktesterFuturesPublic/releases/tag/$Version"
