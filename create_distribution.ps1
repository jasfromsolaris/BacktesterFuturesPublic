# Create Distribution Package Script
# Packages the built executable for distribution

$ErrorActionPreference = "Stop"

$distDir = "dist"
$packageName = "BananaAlgo_v1.0"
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

# Copy executable
Write-Host "Copying executable..." -ForegroundColor Green
Copy-Item $exePath $packageDir

# Copy data file (required for app to run)
Write-Host "Copying data file..." -ForegroundColor Green
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$dataSourceDir = Join-Path $scriptDir "data"
$dataFile = Join-Path $dataSourceDir "NT_BarExport.txt"
if (Test-Path $dataFile) {
    $dataDestDir = Join-Path $packageDir "data"
    New-Item -ItemType Directory -Path $dataDestDir -Force | Out-Null
    Copy-Item $dataFile $dataDestDir
    Write-Host "  Copied data file: $dataFile" -ForegroundColor Green
} else {
    Write-Host "  WARNING: Data file not found at $dataFile" -ForegroundColor Yellow
    Write-Host "  The app may not work without the data file!" -ForegroundColor Yellow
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

OPTIONAL (for GPU acceleration):
- NVIDIA GPU with CUDA support
- CUDA Toolkit installed

USAGE:
- Double-click the executable to start
- The app will open in a native window
- First launch may take 30-60 seconds (loading data)

DATA FILES:
- You can add your own data files to a 'data' folder next to the executable
- Supported format: NT_BarExport.txt (semicolon-separated)

TROUBLESHOOTING:
- If the app doesn't start, check Windows Defender isn't blocking it
- Ensure you have sufficient disk space
- Check Windows Event Viewer for error messages

SUPPORT:
For issues or questions, contact the developer.

Version: $(Get-Content VERSION.txt -ErrorAction SilentlyContinue)
"@

$readmePath = Join-Path $packageDir "README.txt"
Set-Content -Path $readmePath -Value $readmeContent

# Create ZIP file
Write-Host "Creating ZIP package..." -ForegroundColor Green
$zipPath = Join-Path $distDir "$packageName.zip"
if (Test-Path $zipPath) {
    Remove-Item -Force $zipPath
}

# Use .NET compression (available on Windows)
Add-Type -AssemblyName System.IO.Compression.FileSystem
[System.IO.Compression.ZipFile]::CreateFromDirectory($packageDir, $zipPath)

Write-Host ""
Write-Host "=" * 60 -ForegroundColor Green
Write-Host "Distribution package created successfully!" -ForegroundColor Green
Write-Host "=" * 60 -ForegroundColor Green
Write-Host "Package location: $zipPath" -ForegroundColor Cyan
Write-Host "Package size: $([math]::Round((Get-Item $zipPath).Length / 1MB, 2)) MB" -ForegroundColor Cyan
Write-Host ""
Write-Host "You can now distribute this ZIP file to users." -ForegroundColor Yellow
