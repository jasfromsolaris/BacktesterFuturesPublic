# Release v1.5.2: build exe, create zip, tag, push, create GitHub release
# Run from project root. Ensure you have: (1) built exe in dist/ or run build first, (2) gh CLI installed for release creation.

param(
    [switch]$SkipBuild,   # Use existing dist/BananaAlgo.exe if present
    [switch]$SkipPush     # Only build and zip; do not push or create release
)

$ErrorActionPreference = "Stop"
$Version = "v1.5.2"
$projectRoot = $PSScriptRoot

Set-Location $projectRoot

# Step 1: Build (unless skip)
if (-not $SkipBuild) {
    Write-Host "Building executable (this may take 10+ minutes)..." -ForegroundColor Cyan
    python build_exe.py --version $Version
    if ($LASTEXITCODE -ne 0) { exit 1 }
}

if (-not (Test-Path "dist\BananaAlgo.exe")) {
    Write-Host "ERROR: dist\BananaAlgo.exe not found. Run without -SkipBuild to build first." -ForegroundColor Red
    exit 1
}

# Step 2: Create distribution zip
Write-Host "Creating distribution package BananaAlgo_$Version.zip..." -ForegroundColor Cyan
.\create_distribution.ps1 -Version $Version
if ($LASTEXITCODE -ne 0) { exit 1 }

$zipPath = "dist\BananaAlgo_$Version.zip"
if (-not (Test-Path $zipPath)) {
    Write-Host "ERROR: $zipPath not found." -ForegroundColor Red
    exit 1
}
Write-Host "Package ready: $zipPath" -ForegroundColor Green

if ($SkipPush) {
    Write-Host "Skipping git push and release ( -SkipPush )." -ForegroundColor Yellow
    exit 0
}

# Step 3: Commit VERSION.txt if changed, tag, push
$versionContent = Get-Content "VERSION.txt" -Raw
if ($versionContent -notmatch $Version) {
    Set-Content -Path "VERSION.txt" -Value $Version -NoNewline
    git add VERSION.txt
    git commit -m "Release $Version"
}
git tag -f $Version
git push origin main
git push origin $Version

# Step 4: Create GitHub release with zip (if gh is installed)
$gh = Get-Command gh -ErrorAction SilentlyContinue
if ($gh) {
    Write-Host "Creating GitHub release $Version with asset $zipPath..." -ForegroundColor Cyan
    gh release create $Version $zipPath --title $Version --notes "BananaAlgo $Version. Extract the ZIP and run BananaAlgo.exe."
} else {
    Write-Host "gh CLI not found. Create the release manually:" -ForegroundColor Yellow
    Write-Host "  1. Go to https://github.com/jasfromsolaris/BacktesterFutures/releases/new" -ForegroundColor White
    Write-Host "  2. Choose tag: $Version" -ForegroundColor White
    Write-Host "  3. Title: $Version" -ForegroundColor White
    Write-Host "  4. Upload: $zipPath" -ForegroundColor White
    Write-Host "  5. Publish release" -ForegroundColor White
}

Write-Host "Done." -ForegroundColor Green
