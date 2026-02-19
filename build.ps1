# Simple Build Script for BananaAlgo
# Run this to build and package the executable

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "BananaAlgo - Build Script" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

# Check if PyInstaller is installed
try {
    python -m PyInstaller --version | Out-Null
    Write-Host "✓ PyInstaller found" -ForegroundColor Green
} catch {
    Write-Host "✗ PyInstaller not found!" -ForegroundColor Red
    Write-Host "Installing PyInstaller..." -ForegroundColor Yellow
    pip install pyinstaller
}

Write-Host ""
Write-Host "Step 1: Building executable..." -ForegroundColor Yellow
python build_exe.py

if ($LASTEXITCODE -eq 0) {
    Write-Host ""
    Write-Host "Step 2: Creating distribution package..." -ForegroundColor Yellow
    .\create_distribution.ps1
    
    Write-Host ""
    Write-Host "========================================" -ForegroundColor Green
    Write-Host "Build Complete!" -ForegroundColor Green
    Write-Host "========================================" -ForegroundColor Green
    Write-Host ""
    Write-Host "Your executable is ready:" -ForegroundColor Cyan
    Write-Host "  - Executable: dist\BananaAlgo.exe" -ForegroundColor White
    Write-Host "  - Package: dist\BananaAlgo_v1.3.0.zip" -ForegroundColor White
    Write-Host ""
    Write-Host "You can now distribute the ZIP file to users!" -ForegroundColor Yellow
} else {
    Write-Host ""
    Write-Host "Build failed! Check the error messages above." -ForegroundColor Red
    exit 1
}
