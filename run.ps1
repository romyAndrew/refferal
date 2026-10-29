# Single supported Windows PowerShell launcher for the application.
# Run from any directory:  .\run.ps1
$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$python = Join-Path $repoRoot ".venv\Scripts\python.exe"

if (-not (Test-Path -LiteralPath $python)) {
    Write-Error "Python environment not found at $python. Run: python -m venv .venv; .\.venv\Scripts\python -m pip install -e '.[dev]'"
    exit 2
}

Set-Location -LiteralPath $repoRoot
& $python -m referral_finder @args
exit $LASTEXITCODE
