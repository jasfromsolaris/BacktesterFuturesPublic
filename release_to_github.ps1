# Create a GitHub Release on BacktesterFuturesPublic and upload the distribution zip.
# Requires: GitHub CLI (gh) installed and authenticated: https://cli.github.com/
#
# One-time: gh auth login. Repo: https://github.com/jasfromsolaris/BacktesterFuturesPublic (releases only; can be empty).
#
# Usage:
#   .\release_to_github.ps1 -Version "v1.3.0"           # Build, package, then create release and upload zip
#   .\release_to_github.ps1 -Version "v1.3.0" -SkipBuild # Only create release + upload (zip must already exist)
#   .\release_to_github.ps1 -Version "v1.3.0" -MacZipPath "dist\BananaAlgo_v1.3.0-mac.zip"  # Upload Mac zip only (no build)
#
# Version must be the exact tag you want on GitHub (e.g. v1.3.0). Same value is written to VERSION.txt in the
# package so the in-app updater can compare and show "Update available" when a newer release exists.

param(
    [Parameter(Mandatory = $true)]
    [string]$Version,
    [switch]$SkipBuild,
    [string]$MacZipPath = ""   # If set, only upload this Mac zip to the existing release (no build, no Windows zip)
)

$ErrorActionPreference = "Stop"
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $scriptDir

$repo = "jasfromsolaris/BacktesterFuturesPublic"
$zipName = "BananaAlgo_$Version.zip"
$zipPath = Join-Path "dist" $zipName

# Upload Mac zip only (to existing release)
if ($MacZipPath -and $MacZipPath.Trim() -ne "") {
    $macPath = $MacZipPath
    if (-not [System.IO.Path]::IsPathRooted($macPath)) { $macPath = Join-Path $scriptDir $macPath }
    if (-not (Test-Path $macPath)) {
        Write-Host "ERROR: Mac zip not found: $macPath" -ForegroundColor Red
        exit 1
    }
    $gh = Get-Command gh -ErrorAction SilentlyContinue
    if (-not $gh) {
        Write-Host "ERROR: GitHub CLI (gh) not found. Install: winget install GitHub.cli" -ForegroundColor Red
        exit 1
    }
    Write-Host "Uploading Mac build to release $Version on $repo..." -ForegroundColor Green
    & gh release upload $Version $macPath --repo $repo --clobber
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    Write-Host "Done. Release: https://github.com/$repo/releases/tag/$Version" -ForegroundColor Green
    exit 0
}

if (-not $SkipBuild) {
    # Build Tailwind CSS for production (required; CDN is not used)
    if (Get-Command npm -ErrorAction SilentlyContinue) {
        Write-Host "Building Tailwind CSS..." -ForegroundColor Cyan
        $prevErr = $ErrorActionPreference
        $ErrorActionPreference = 'Continue'
        & npm run build:css 2>&1 | Out-Null
        $ErrorActionPreference = $prevErr
        if ($LASTEXITCODE -ne 0) { & npm run build:css }
    } else {
        Write-Host "WARNING: npm not found. Run 'npm install' and 'npm run build:css' so static/tailwind.css exists." -ForegroundColor Yellow
    }
    # Try to remove previous build artifacts (avoids "file in use" if nothing has the folder open)
    foreach ($dir in @("build", "dist")) {
        $path = Join-Path $scriptDir $dir
        if (Test-Path $path) {
            try {
                Remove-Item -Recurse -Force $path -ErrorAction Stop
                Write-Host "Cleaned $dir" -ForegroundColor Gray
            } catch {
                Write-Host "Note: could not remove $dir (may be in use). If build fails, close Cursor/terminals and retry." -ForegroundColor Yellow
            }
        }
    }
    Write-Host "Building executable..." -ForegroundColor Cyan
    python build_exe.py --version $Version
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    Write-Host "Creating distribution package..." -ForegroundColor Cyan
    & .\create_distribution.ps1 -Version $Version
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

if (-not (Test-Path $zipPath)) {
    Write-Host "ERROR: Zip not found: $zipPath" -ForegroundColor Red
    Write-Host "Run: .\create_distribution.ps1 -Version $Version" -ForegroundColor Yellow
    exit 1
}

# Check for gh
$gh = Get-Command gh -ErrorAction SilentlyContinue
if (-not $gh) {
    Write-Host "ERROR: GitHub CLI (gh) not found." -ForegroundColor Red
    Write-Host "Install: winget install GitHub.cli  then run: gh auth login" -ForegroundColor Yellow
    exit 1
}

# Verify auth (optional but helpful)
$authStatus = & gh auth status 2>&1
if ($LASTEXITCODE -ne 0) {
    Write-Host "WARNING: gh auth status failed. Run: gh auth login" -ForegroundColor Yellow
}

Write-Host "Creating release $Version on $repo..." -ForegroundColor Green
& gh release create $Version --repo $repo --title "BananaAlgo $Version" --notes "BananaAlgo $Version. Extract the zip and run BananaAlgo.exe." $zipPath
if ($LASTEXITCODE -ne 0) {
    Write-Host "Release failed. Run: gh auth login" -ForegroundColor Red
    exit $LASTEXITCODE
}
Write-Host "Done. Release: https://github.com/$repo/releases/tag/$Version" -ForegroundColor Green
