# Create Distribution Package Script
# Packages the built executable for distribution.
# For public releases repo: pass -Version "v1.3.0" so VERSION.txt matches the GitHub Release tag.

param(
    [string]$Version = ""   # e.g. "v1.3.0" - write this to VERSION.txt in the package (must match release tag on GitHub)
)

$ErrorActionPreference = "Stop"

$distDir = "dist"
$packageName = if ($Version) { "BananaAlgo_$Version" } else { "BananaAlgo_v1.3.0" }
$exeName = "BananaAlgo.exe"

Write-Host "=" * 60 -ForegroundColor Cyan
Write-Host "Creating Distribution Package" -ForegroundColor Cyan
Write-Host "=" * 60 -ForegroundColor Cyan

# Check if executable exists
$exePath = Join-Path $distDir $exeName
if (-not (Test-Path $exePath)) {
    Write-Host "ERROR: Executable not found at $exePath" -ForegroundColor Red
    Write-Host "Please run 'python build_exe.py' first to build the executable." -ForegroundColor Yellow
    exit 1
}

# Create package directory
$packageDir = Join-Path $distDir $packageName
if (Test-Path $packageDir) {
    Write-Host "Removing existing package directory..." -ForegroundColor Yellow
    Remove-Item -Recurse -Force $packageDir
}
New-Item -ItemType Directory -Path $packageDir | Out-Null

# Get script directory
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path

# Copy executable
Write-Host "Copying executable..." -ForegroundColor Green
Copy-Item $exePath $packageDir

# Write VERSION.txt (for update checking; must match GitHub Release tag when using public releases repo)
Write-Host "Writing version file..." -ForegroundColor Green
$packageVersionFile = Join-Path $packageDir "VERSION.txt"
if ($Version) {
    Set-Content -Path $packageVersionFile -Value $Version -NoNewline
    Write-Host "  Version set to: $Version (use same tag when creating the GitHub Release)" -ForegroundColor Green
} else {
    $versionFile = Join-Path $scriptDir "VERSION.txt"
    if (Test-Path $versionFile) {
        Copy-Item $versionFile $packageDir
        Write-Host "  Copied version file: $versionFile" -ForegroundColor Green
    } else {
        Write-Host "  WARNING: VERSION.txt not found. For release updates, run with -Version 'v1.3.0'" -ForegroundColor Yellow
    }
}

# Copy data folder: all .txt bar-export files (no hardcoded names)
Write-Host "Copying data folder..." -ForegroundColor Green
$dataSourceDir = Join-Path $scriptDir "data"
$dataDestDir = Join-Path $packageDir "data"
$excludeTxt = @("readme.txt", "requirements.txt")
New-Item -ItemType Directory -Path $dataDestDir -Force | Out-Null
$toCopy = @()
if (Test-Path $dataSourceDir) {
    $toCopy = Get-ChildItem -Path $dataSourceDir -Filter "*.txt" | Where-Object { $excludeTxt -notcontains $_.Name.ToLowerInvariant() }
}
foreach ($f in $toCopy) {
    Copy-Item $f.FullName $dataDestDir
    Write-Host "  Copied: $($f.Name)" -ForegroundColor Green
}
if ($toCopy.Count -eq 0) {
    Write-Host "  WARNING: No bar-export .txt files found in data folder. App needs at least one .txt in data/ to run." -ForegroundColor Yellow
}

# Create empty folders for user data (these won't be in the executable, but will be in the package)
Write-Host "Creating empty folders..." -ForegroundColor Green
$emptyFolders = @("optimizer_templates", "saved_backtests")
foreach ($folder in $emptyFolders) {
    $folderPath = Join-Path $packageDir $folder
    New-Item -ItemType Directory -Path $folderPath -Force | Out-Null
    # Create a .gitkeep file to ensure the folder is tracked (optional)
    $gitkeepPath = Join-Path $folderPath ".gitkeep"
    Set-Content -Path $gitkeepPath -Value "# This folder is for user-generated content"
}

# Create README for users
$readmeContent = @"
BananaAlgo - Standalone Application
===============================================

INSTALLATION:
1. Extract this ZIP file to any folder
2. Run "$exeName"
3. No additional installation required!

SYSTEM REQUIREMENTS:
- Windows 10/11 (64-bit)
- 4 GB RAM minimum
- 500 MB free disk space

USAGE:
- Double-click the executable to start
- The app will open in a native window
- First launch may take 30-60 seconds (loading data)

UPDATING (when the app notifies you of a new version):
- Download the new ZIP, extract it to a temporary folder
- Copy only BananaAlgo.exe and VERSION.txt into your existing BananaAlgo folder (overwrite the old files)
- Your data/, saved_backtests/, and optimizer_templates/ folders are preserved

DATA FILES:
- Place bar-export .txt files (semicolon-separated) in the 'data' folder next to the executable
- The app loads the first available .txt in that folder (alphabetically by name)

TROUBLESHOOTING:
- If the app doesn't start, check Windows Defender isn't blocking it
- Ensure you have sufficient disk space
- Check Windows Event Viewer for error messages

SUPPORT:
For issues or questions, contact the developer.

Version: $(if ($Version) { $Version } else { Get-Content (Join-Path $scriptDir "VERSION.txt") -ErrorAction SilentlyContinue })
"@

$readmePath = Join-Path $packageDir "README.txt"
Set-Content -Path $readmePath -Value $readmeContent

# Create ZIP file (write to .tmp first so we don't fail if existing zip is locked)
Write-Host "Creating ZIP package..." -ForegroundColor Green
$zipPath = Join-Path $distDir "$packageName.zip"
$zipPathTemp = $zipPath + ".tmp"
if (Test-Path $zipPathTemp) { Remove-Item -Force $zipPathTemp -ErrorAction SilentlyContinue }

Add-Type -AssemblyName System.IO.Compression.FileSystem
[System.IO.Compression.ZipFile]::CreateFromDirectory($packageDir, $zipPathTemp)
if (Test-Path $zipPath) {
    Remove-Item -Force $zipPath -ErrorAction SilentlyContinue
}
if (Test-Path $zipPath) {
    Write-Host "  WARNING: Existing zip is in use. Output left at: $zipPathTemp" -ForegroundColor Yellow
    $zipPath = $zipPathTemp
} else {
    Move-Item -Force $zipPathTemp $zipPath
}

Write-Host ""
Write-Host "=" * 60 -ForegroundColor Green
Write-Host "Distribution package created successfully!" -ForegroundColor Green
Write-Host "=" * 60 -ForegroundColor Green
Write-Host "Package location: $zipPath" -ForegroundColor Cyan
Write-Host "Package size: $([math]::Round((Get-Item $zipPath).Length / 1MB, 2)) MB" -ForegroundColor Cyan
Write-Host ""
Write-Host "You can now distribute this ZIP file to users." -ForegroundColor Yellow
