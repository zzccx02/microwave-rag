# Start the bge-m3 embedding service on the host GPU.
# Run this in its own PowerShell window. Ctrl+C to stop.
#
# Prerequisites:
#   - torch >= 2.7 with CUDA build (verified via `python -c "import torch; print(torch.cuda.is_available())"`)
#   - FlagEmbedding installed (`pip install FlagEmbedding==1.2.10`)
#   - Model weights pre-downloaded to ./.cache/hf/ (via `hf download BAAI/bge-m3 --cache-dir .\.cache\hf`)
#
# Why host-direct instead of Docker:
#   - Docker GPU passthrough on Windows + WSL2 needs extra setup, adds latency, and forced us
#     to fight several unrelated build issues (hash mismatch, IncompleteRead, transformers
#     5.x bug). Host run uses CUDA directly with zero overhead and reuses the on-disk HF cache.

$ErrorActionPreference = "Stop"

# Find project root (this script lives at <project>/scripts/)
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$projectRoot = Split-Path -Parent $scriptDir
Set-Location $projectRoot

$env:MODEL_NAME = "BAAI/bge-m3"
# CPU keeps the full 16GB GPU available for ollama deepseek-r1:14b. Encoding
# a single short query on CPU is ~300-500ms (acceptable for demo); batched
# ingest is slower but only runs offline. Switch back to "cuda" if you have
# a 24GB+ GPU or run ollama elsewhere.
$env:DEVICE = "cpu"
$env:HF_ENDPOINT = "https://hf-mirror.com"
$env:HF_HOME = "$projectRoot\.cache\hf"
$env:HF_HUB_ENABLE_HF_TRANSFER = "0"
# Weights are already cached locally; skip the freshness HEAD request to avoid
# spurious startup hangs when hf-mirror connection is flaky.
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"

Set-Location services\embedding_server
Write-Host "[start_embedding] starting bge-m3 on GPU at http://0.0.0.0:8001 ..." -ForegroundColor Cyan
Write-Host "[start_embedding] HF_HOME = $env:HF_HOME" -ForegroundColor DarkGray
uvicorn server:app --host 0.0.0.0 --port 8001
