# Register a Windows Task Scheduler job that rebuilds the dashboard regularly.
# Run once from PowerShell (no admin rights needed for the current user):
#   .\scripts\register_dashboard_task.ps1                 # every hour
#   .\scripts\register_dashboard_task.ps1 -DailyAt 07:10  # once a day
# Remove it with:  Unregister-ScheduledTask -TaskName ReferralFinderDashboard
param(
    [string]$DailyAt = "",
    [string]$Out = "",
    [string]$TaskName = "ReferralFinderDashboard"
)
$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$script = Join-Path $repoRoot "scripts\dashboard.ps1"
$argument = "-NoProfile -ExecutionPolicy Bypass -File `"$script`""
if ($Out) { $argument += " -Out `"$Out`"" }

$action = New-ScheduledTaskAction -Execute "powershell.exe" -Argument $argument -WorkingDirectory $repoRoot
if ($DailyAt) {
    $trigger = New-ScheduledTaskTrigger -Daily -At $DailyAt
} else {
    $trigger = New-ScheduledTaskTrigger -Once -At (Get-Date).Date.AddMinutes(7) `
        -RepetitionInterval (New-TimeSpan -Hours 1)
}
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -DontStopIfGoingOnBatteries `
    -AllowStartIfOnBatteries -ExecutionTimeLimit (New-TimeSpan -Minutes 30)

Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger -Settings $settings `
    -Description "Rebuild the Telegram Referral Finder analytics dashboard" -Force | Out-Null
Write-Host "Scheduled task '$TaskName' registered. Dashboard: $(if ($Out) { $Out } else { Join-Path $repoRoot 'reports\dashboard.html' })"
