# Start the Streamlit UI. Run after start_api.ps1 is up.
$ErrorActionPreference = "Stop"

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$projectRoot = Split-Path -Parent $scriptDir
Set-Location $projectRoot

if (-not $env:MWRAG_API_URL) { $env:MWRAG_API_URL = "http://localhost:8080" }
Write-Host "[start_ui] MWRAG_API_URL = $env:MWRAG_API_URL"
Write-Host "[start_ui] starting Streamlit at http://localhost:8501 ..." -ForegroundColor Cyan
streamlit run app/ui_streamlit.py --server.port 8501 --server.headless true
