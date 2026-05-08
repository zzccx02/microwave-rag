# Stop everything launched by start_all.ps1.
# Closes spawned PowerShell windows (matched by title) and stops the qdrant container.

$ErrorActionPreference = "Continue"
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$projectRoot = Split-Path -Parent $scriptDir
Set-Location $projectRoot

$titles = @("ollama-tunnel", "embedding", "reranker", "fastapi", "streamlit")

Write-Host "stopping spawned service windows..." -ForegroundColor Cyan
foreach ($title in $titles) {
    $procs = Get-Process -Name powershell, pwsh -ErrorAction SilentlyContinue |
        Where-Object { $_.MainWindowTitle -eq $title }
    if ($procs) {
        foreach ($p in $procs) {
            Write-Host "  killing window: $title (PID $($p.Id))"
            Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
        }
    } else {
        Write-Host "  (not found) $title" -ForegroundColor DarkGray
    }
}

Write-Host ""
Write-Host "stopping qdrant container..." -ForegroundColor Cyan
docker compose stop qdrant

Write-Host ""
Write-Host "done. (To also stop AutoDL billing: log into AutoDL console and click 关机)" -ForegroundColor Green
