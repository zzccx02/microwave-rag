# Create a desktop shortcut for one-click launching the AutoDL demo stack.
# Run once. The shortcut points at start_all.ps1 with SSH_HOST=autodl preset.

$ErrorActionPreference = "Stop"
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$projectRoot = Split-Path -Parent $scriptDir
$startAll = Join-Path $projectRoot "scripts\start_all.ps1"

if (-not (Test-Path $startAll)) {
    Write-Host "ERROR: $startAll not found" -ForegroundColor Red
    exit 1
}

$desktop = [Environment]::GetFolderPath("Desktop")
$shortcutPath = Join-Path $desktop "microwave-rag (AutoDL).lnk"

$wsh = New-Object -ComObject WScript.Shell
$sc = $wsh.CreateShortcut($shortcutPath)
$sc.TargetPath = "powershell.exe"
$sc.Arguments = "-ExecutionPolicy Bypass -NoProfile -Command `"`$env:SSH_HOST='autodl'; & '$startAll'`""
$sc.WorkingDirectory = $projectRoot
$sc.IconLocation = "powershell.exe,0"
$sc.Description = "Launch microwave-rag demo stack via AutoDL remote GPU"
$sc.Save()

Write-Host "Created: $shortcutPath" -ForegroundColor Green
Write-Host "  Target:  powershell.exe $($sc.Arguments)" -ForegroundColor DarkGray
Write-Host "  WorkDir: $projectRoot" -ForegroundColor DarkGray
Write-Host ""
Write-Host "Double-click the desktop icon to launch. Make sure your AutoDL instance is powered on first." -ForegroundColor Cyan
