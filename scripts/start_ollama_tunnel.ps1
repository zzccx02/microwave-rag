# Maintain a persistent SSH tunnel: localhost:11434 -> remote ollama.
# Run this in its own PowerShell window. Ctrl+C to stop.
#
# Required: SSH_HOST env var (host alias from ~/.ssh/config, e.g. "gpu")
# Optional: LOCAL_PORT (default 11434), REMOTE_PORT (default 11434)
#
# After this is running, the rest of the demo (start_api.ps1 etc.) calls
# http://localhost:11434 unchanged — the tunnel maps it to the remote GPU box.

$ErrorActionPreference = "Stop"

if (-not $env:SSH_HOST) { $env:SSH_HOST = "gpu" }
if (-not $env:LOCAL_PORT) { $env:LOCAL_PORT = "11434" }
if (-not $env:REMOTE_PORT) { $env:REMOTE_PORT = "11434" }

$forward = "{0}:localhost:{1}" -f $env:LOCAL_PORT, $env:REMOTE_PORT

Write-Host "[ollama_tunnel] forwarding localhost:$($env:LOCAL_PORT) -> $($env:SSH_HOST):$($env:REMOTE_PORT)" -ForegroundColor Cyan
Write-Host "[ollama_tunnel] auto-reconnect on drop. Ctrl+C to stop." -ForegroundColor DarkGray

while ($true) {
    ssh -N -T `
        -o ExitOnForwardFailure=yes `
        -o ServerAliveInterval=30 `
        -o ServerAliveCountMax=3 `
        -L $forward `
        $env:SSH_HOST
    Write-Host "[ollama_tunnel] tunnel dropped (exit=$LASTEXITCODE), reconnecting in 5s..." -ForegroundColor Yellow
    Start-Sleep -Seconds 5
}
