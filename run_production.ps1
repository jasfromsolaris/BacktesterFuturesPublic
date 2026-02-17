# Run BananaAlgo Backtester as a production application (Windows)
# Usage: .\run_production.ps1

$env:ENVIRONMENT = "production"
$env:HOST = "0.0.0.0"
$env:PORT = "8000"
$env:WORKERS = "1"
$env:SUPABASE_URL = "https://gvxjvbxrblhmheewweqk.supabase.co"
$env:SUPABASE_ANON_KEY = "sb_publishable_MGAChMAH7l_2zC-XsYHnuA_2lUXgBhO"

Write-Host "Starting production server on ${env:HOST}:${env:PORT}"
Write-Host "Environment: $env:ENVIRONMENT"

python app.py
