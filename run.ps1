# Start the Telegram Referral Finder (Windows PowerShell).
#   .\run.ps1            -> runs until Ctrl+C; restarts itself after a crash
#   .\run.ps1 -NoRestart -> single run (old behaviour)
# A lost internet connection is handled inside the program (it reconnects with
# a growing pause). This loop only restarts the program if it crashes (exit
# code 1). Configuration errors (exit code 2) and Ctrl+C stop it.
param(
    [switch]$NoRestart
)
$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$python = Join-Path $repoRoot ".venv\Scripts\python.exe"

if (-not (Test-Path -LiteralPath $python)) {
    Write-Error "Python environment not found at $python. Run: python -m venv .venv; .\.venv\Scripts\python -m pip install -e '.[dev]'"
    exit 2
}

Set-Location -LiteralPath $repoRoot
$delays = @(10, 30, 60, 120, 300)
$attempt = 0
while ($true) {
    $started = Get-Date
    & $python -m referral_finder @args
    $code = $LASTEXITCODE
    if ($NoRestart -or $code -eq 0 -or $code -eq 2) { exit $code }
    # A run that stayed up for 10+ minutes resets the pause sequence.
    if (((Get-Date) - $started).TotalSeconds -ge 600) { $attempt = 0 }
    $delay = $delays[[Math]::Min($attempt, $delays.Length - 1)]
    $attempt++
    Write-Warning "Referral Finder stopped with exit code $code; restarting in $delay s (Ctrl+C to cancel)."
    Start-Sleep -Seconds $delay
}
