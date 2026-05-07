# Start the FastAPI /query server.
# Run this in its own PowerShell window. Ctrl+C to stop.
#
# Required: PROCESSED_DIR env var pointing to dir with chunks.jsonl etc.
# Optional: QDRANT_COLLECTION (default: microwave_rag), USE_GRAPH=1 to enable lightrag.

$ErrorActionPreference = "Stop"

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$projectRoot = Split-Path -Parent $scriptDir
Set-Location $projectRoot

if (-not $env:PROCESSED_DIR) { $env:PROCESSED_DIR = "data\processed\demo" }
if (-not $env:USE_GRAPH) { $env:USE_GRAPH = "0" }
$env:HF_HOME = "$projectRoot\.cache\hf"
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"

Write-Host "[start_api] PROCESSED_DIR = $env:PROCESSED_DIR"
Write-Host "[start_api] USE_GRAPH = $env:USE_GRAPH"
Write-Host "[start_api] starting FastAPI at http://0.0.0.0:8080 ..." -ForegroundColor Cyan
uvicorn app.api:app --host 0.0.0.0 --port 8080
