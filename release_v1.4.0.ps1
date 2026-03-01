# Release v1.4.0 to Public
# Run from project root. Requires: Python, gh CLI (for GitHub release)
# Close any running BananaAlgo.exe or PyInstaller before running.

param(
    [string]$Version = "v1.4.0"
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
git add VERSION.txt
if (git status --porcelain | Select-String "VERSION") {
    git commit -m "Release v1.4.0"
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

$notes = @"
Release $Version

- Community: tags and filters for shared presets (create/add tags, filter by tag)
- Community: shared optimization templates (share/import optimizer configs with tags)
- Consecutive loss stop always enabled when loading a saved preset on Backtest tab
- Community: fallback when Supabase tags column not yet added (run migration for full tags support)
- Schema migrations: 001_add_tags.sql, 002_community_optimizer_templates.sql (see docs/COMMUNITY_SETUP.md)
"@

Write-Host "`n4. Creating GitHub release on BacktesterFuturesPublic..." -ForegroundColor Yellow
gh release create $Version $zipPath `
    --repo jasfromsolaris/BacktesterFuturesPublic `
    --title "BananaAlgo $Version" `
    --notes $notes

Write-Host "`n=== Release $Version complete ===" -ForegroundColor Green
Write-Host "ZIP: $zipPath"
Write-Host "Public: https://github.com/jasfromsolaris/BacktesterFuturesPublic/releases/tag/$Version"
