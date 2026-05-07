# Start the bge-reranker-v2-m3 service on the host GPU.
# Run this in its own PowerShell window. Ctrl+C to stop.
#
# Prerequisites: same as start_embedding.ps1.

$ErrorActionPreference = "Stop"

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$projectRoot = Split-Path -Parent $scriptDir
Set-Location $projectRoot

$env:MODEL_NAME = "BAAI/bge-reranker-v2-m3"
# CPU is enough for reranking ~50 candidates (a few hundred ms); reserve GPU
# for the LLM (deepseek-r1:14b ~9GB) on a 16GB card.
$env:DEVICE = "cpu"
$env:HF_ENDPOINT = "https://hf-mirror.com"
$env:HF_HOME = "$projectRoot\.cache\hf"
$env:HF_HUB_ENABLE_HF_TRANSFER = "0"
# Weights are already cached locally; skip the freshness HEAD request to avoid
# spurious startup hangs when hf-mirror connection is flaky.
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"

Set-Location services\reranker_server
Write-Host "[start_reranker] starting bge-reranker-v2-m3 on GPU at http://0.0.0.0:8002 ..." -ForegroundColor Cyan
Write-Host "[start_reranker] HF_HOME = $env:HF_HOME" -ForegroundColor DarkGray
uvicorn server:app --host 0.0.0.0 --port 8002
