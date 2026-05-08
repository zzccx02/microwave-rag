# One-click launcher for the full microwave-rag demo stack.
#
# Modes (auto-detected by SSH_HOST env var):
#   Local GPU:   .\scripts\start_all.ps1
#   Remote GPU:  $env:SSH_HOST = "autodl"; .\scripts\start_all.ps1
#
# Optional env vars:
#   PROCESSED_DIR  (default: data\processed\_smoke)
#   USE_GRAPH      (default: 0)
#
# Each long-lived service runs in its own PowerShell window for visible logs.
# Browser auto-opens to the UI when everything is ready.

$ErrorActionPreference = "Stop"
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$projectRoot = Split-Path -Parent $scriptDir
Set-Location $projectRoot

if (-not $env:PROCESSED_DIR) { $env:PROCESSED_DIR = "data\processed\_smoke" }
if (-not $env:USE_GRAPH)     { $env:USE_GRAPH = "0" }

$useTunnel = -not [string]::IsNullOrEmpty($env:SSH_HOST)

function Start-DemoWindow {
    param(
        [Parameter(Mandatory)][string]$Title,
        [Parameter(Mandatory)][string]$Script,
        [hashtable]$EnvVars = @{}
    )
    $lines = @(
        "`$Host.UI.RawUI.WindowTitle = '$Title'"
        "Set-Location '$projectRoot'"
    )
    foreach ($k in $EnvVars.Keys) {
        $lines += "`$env:$k = '$($EnvVars[$k])'"
    }
    $lines += "& '$projectRoot\$Script'"
    $cmd = $lines -join "; "
    Start-Process powershell -ArgumentList "-NoExit", "-ExecutionPolicy", "Bypass", "-Command", $cmd
}

function Wait-ForPort {
    param(
        [Parameter(Mandatory)][int]$Port,
        [int]$TimeoutSec = 60,
        [string]$Label = "port $Port"
    )
    $deadline = (Get-Date).AddSeconds($TimeoutSec)
    while ((Get-Date) -lt $deadline) {
        $client = New-Object System.Net.Sockets.TcpClient
        try {
            $task = $client.ConnectAsync("127.0.0.1", $Port)
            if ($task.Wait(1000) -and $client.Connected) {
                $client.Close()
                Write-Host "  [READY] $Label" -ForegroundColor Green
                return $true
            }
        } catch { } finally { $client.Close() }
        Start-Sleep -Milliseconds 500
    }
    Write-Host "  [TIMEOUT] $Label after ${TimeoutSec}s" -ForegroundColor Red
    return $false
}

Write-Host ""
Write-Host "==== microwave-rag stack launcher ====" -ForegroundColor Cyan
Write-Host "  mode          = $(if ($useTunnel) { "remote ($env:SSH_HOST)" } else { "local GPU" })"
Write-Host "  PROCESSED_DIR = $env:PROCESSED_DIR"
Write-Host "  USE_GRAPH     = $env:USE_GRAPH"
Write-Host ""

# Pre-check: ssh reachability (remote mode only)
if ($useTunnel) {
    Write-Host "[pre-check] ssh $env:SSH_HOST ..." -NoNewline
    $null = & ssh -o ConnectTimeout=5 -o BatchMode=yes $env:SSH_HOST "echo ok" 2>&1
    if ($LASTEXITCODE -ne 0) {
        Write-Host " FAIL" -ForegroundColor Red
        Write-Host "  Cannot reach '$env:SSH_HOST'. Is the AutoDL instance running and ~/.ssh/config correct?" -ForegroundColor Red
        exit 1
    }
    Write-Host " OK" -ForegroundColor Green
}

# 1. Qdrant via docker
Write-Host "[1/6] qdrant (docker compose)..." -ForegroundColor Yellow
docker compose up -d qdrant
if ($LASTEXITCODE -ne 0) {
    Write-Host "  [FAIL] docker compose failed. Is Docker Desktop running?" -ForegroundColor Red
    exit 1
}

# 2. SSH tunnel (remote only)
if ($useTunnel) {
    Write-Host "[2/6] ssh tunnel..." -ForegroundColor Yellow
    Start-DemoWindow -Title "ollama-tunnel" -Script "scripts\start_ollama_tunnel.ps1" -EnvVars @{
        SSH_HOST = $env:SSH_HOST
    }
} else {
    Write-Host "[2/6] local GPU mode -- skipping tunnel (using local ollama on 11434)" -ForegroundColor Yellow
}

# 3-4. Embedding & reranker (both CPU, can start in parallel)
Write-Host "[3/6] embedding..." -ForegroundColor Yellow
Start-DemoWindow -Title "embedding" -Script "scripts\start_embedding.ps1"

Write-Host "[4/6] reranker..." -ForegroundColor Yellow
Start-DemoWindow -Title "reranker" -Script "scripts\start_reranker.ps1"

# Wait for prerequisite services
Write-Host ""
Write-Host "Waiting for services to come up..." -ForegroundColor Cyan
Wait-ForPort -Port 6333  -TimeoutSec 30  -Label "qdrant (6333)"           | Out-Null
Wait-ForPort -Port 11434 -TimeoutSec 30  -Label "ollama (11434)"          | Out-Null
Wait-ForPort -Port 8001  -TimeoutSec 180 -Label "embedding (8001) -- first load may take 60s" | Out-Null
Wait-ForPort -Port 8002  -TimeoutSec 180 -Label "reranker (8002) -- first load may take 60s" | Out-Null

# 5. FastAPI
Write-Host ""
Write-Host "[5/6] fastapi..." -ForegroundColor Yellow
Start-DemoWindow -Title "fastapi" -Script "scripts\start_api.ps1" -EnvVars @{
    PROCESSED_DIR = $env:PROCESSED_DIR
    USE_GRAPH     = $env:USE_GRAPH
}
Wait-ForPort -Port 8080 -TimeoutSec 60 -Label "fastapi (8080)" | Out-Null

# 6. Streamlit UI
Write-Host "[6/6] streamlit..." -ForegroundColor Yellow
Start-DemoWindow -Title "streamlit" -Script "scripts\start_ui.ps1"
Wait-ForPort -Port 8501 -TimeoutSec 60 -Label "streamlit (8501)" | Out-Null

Start-Sleep -Seconds 1
Start-Process "http://localhost:8501"

Write-Host ""
Write-Host "==== ready ====" -ForegroundColor Green
Write-Host "  UI:    http://localhost:8501"
Write-Host "  Stop:  .\scripts\stop_all.ps1"
