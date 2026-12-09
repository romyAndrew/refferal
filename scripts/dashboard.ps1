# Build the analytics dashboard on Windows (PowerShell).
#   .\scripts\dashboard.ps1                       -> reports\dashboard.html
#   .\scripts\dashboard.ps1 -Out D:\share\dash.html -Labels evaluation\labels.csv
# The database path comes from DB_PATH in .env (or -Db). The live database is
# only read through a temporary snapshot, so the collector can keep running.
param(
    [string]$Out = "",
    [string]$Db = "",
    [string]$Labels = ""
)
$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$python = Join-Path $repoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $python)) {
    Write-Error "Python environment not found at $python. Run: python -m venv .venv; .\.venv\Scripts\python -m pip install -e '.[dev]'"
    exit 2
}
if (-not $Out) { $Out = Join-Path $repoRoot "reports\dashboard.html" }

$arguments = @("-m", "referral_finder.analytics", "--out", $Out)
if ($Db) { $arguments += @("--db", $Db) }
if ($Labels) { $arguments += @("--labels", $Labels) }

Set-Location -LiteralPath $repoRoot
& $python @arguments
exit $LASTEXITCODE
