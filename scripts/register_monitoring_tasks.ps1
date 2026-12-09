# Register Windows Task Scheduler jobs for the health check (every 15 minutes)
# and the morning summary (09:00). Run once from PowerShell in the project folder:
#   .\scripts\register_monitoring_tasks.ps1
# Remove them with:
#   Unregister-ScheduledTask -TaskName ReferralFinderHealth, ReferralFinderSummary
$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$python = Join-Path $repoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $python)) {
    Write-Error "Python environment not found at $python"
    exit 2
}
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -DontStopIfGoingOnBatteries `
    -AllowStartIfOnBatteries -ExecutionTimeLimit (New-TimeSpan -Minutes 10)

$health = New-ScheduledTaskAction -Execute $python -Argument "-m referral_finder.health" -WorkingDirectory $repoRoot
$every15 = New-ScheduledTaskTrigger -Once -At (Get-Date).Date -RepetitionInterval (New-TimeSpan -Minutes 15)
Register-ScheduledTask -TaskName "ReferralFinderHealth" -Action $health -Trigger $every15 -Settings $settings `
    -Description "Referral Finder: report collection/AI/alert problems to the alert bot" -Force | Out-Null

$summary = New-ScheduledTaskAction -Execute $python -Argument "-m referral_finder.health --summary" -WorkingDirectory $repoRoot
$morning = New-ScheduledTaskTrigger -Daily -At "09:00"
Register-ScheduledTask -TaskName "ReferralFinderSummary" -Action $summary -Trigger $morning -Settings $settings `
    -Description "Referral Finder: yesterday's summary to the alert bot" -Force | Out-Null

Write-Host "Registered: ReferralFinderHealth (every 15 min) and ReferralFinderSummary (daily 09:00, computer's local time)."
