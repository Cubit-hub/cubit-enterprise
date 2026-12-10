<#
.SYNOPSIS
    One-command launcher for Cubit Enterprise Local Web Pre-Check Desk ($0 instant table checks).
.DESCRIPTION
    Automatically creates `.venv` and installs pure-Python dependencies (`openpyxl`, `pypdf`)
    if missing, then starts the local-only Web Pre-Check Desk on http://127.0.0.1:8765/.
    No GEMINI_API_KEY is required for $0 structured-table pre-checks.
#>
param(
    [int]$Port = 8765,
    [switch]$NoBrowser
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $RepoRoot

$VenvPython = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $VenvPython)) {
    Write-Host "[Cubit] Creating local Python virtual environment (.venv)..." -ForegroundColor Cyan
    python -m venv .venv
    if ($LASTEXITCODE -ne 0) {
        Write-Error "Failed to create .venv. Ensure Python 3.10+ is installed and on PATH."
        exit 1
    }
}

& $VenvPython -c "import openpyxl, pypdf" 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host "[Cubit] Installing pure-Python dependencies (openpyxl, pypdf)..." -ForegroundColor Cyan
    & $VenvPython -m pip install --quiet -r (Join-Path $RepoRoot "requirements.txt")
    if ($LASTEXITCODE -ne 0) {
        Write-Error "Failed to install requirements.txt."
        exit 1
    }
}

$AppArgs = @((Join-Path $RepoRoot "app\cubit_web_app.py"), "--host", "127.0.0.1", "--port", "$Port")
if ($NoBrowser) {
    $AppArgs += "--no-browser"
}

Write-Host "[Cubit] Starting Local Pre-Check Desk on http://127.0.0.1:$Port/ (Ctrl+C to stop)..." -ForegroundColor Green
& $VenvPython @AppArgs
exit $LASTEXITCODE
