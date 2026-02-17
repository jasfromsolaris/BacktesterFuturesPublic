# Run BananaAlgo Backtester as a production application (Windows)
# Usage: .\run_production.ps1

$env:ENVIRONMENT = "production"
$env:HOST = "0.0.0.0"
$env:PORT = "8000"
$env:WORKERS = "1"

Write-Host "Starting production server on ${env:HOST}:${env:PORT}"
Write-Host "Environment: $env:ENVIRONMENT"

python app.py
