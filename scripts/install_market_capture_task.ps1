param(
    [string]$Python = (Get-Command python -CommandType Application -TotalCount 1 -ErrorAction Stop).Source
)

$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$script = Join-Path $PSScriptRoot 'capture_market_data.py'
$pythonPath = (Resolve-Path -LiteralPath $Python).Path
$pythonw = Join-Path (Split-Path -Parent $pythonPath) 'pythonw.exe'
if (Test-Path -LiteralPath $pythonw) { $pythonPath = $pythonw }
$taskName = 'Sovereign Engine - NSE Market Capture'
$action = New-ScheduledTaskAction -Execute $pythonPath -Argument ('"{0}" run-due --track-paper' -f $script) -WorkingDirectory $repo

$ist = [TimeZoneInfo]::FindSystemTimeZoneById('India Standard Time')
$dayInIndia = [TimeZoneInfo]::ConvertTime([DateTimeOffset]::UtcNow, $ist).Date
$captureTimes = @('08:00', '08:45', '09:00', '09:15', '09:17', '09:19', '09:20', '17:00', '20:00', '22:30', '23:30', '23:50')
$triggers = foreach ($at in $captureTimes) {
    $dayTime = $dayInIndia.Add([TimeSpan]::Parse($at))
    $localTime = [TimeZoneInfo]::ConvertTime([DateTimeOffset]::new($dayTime, $ist.GetUtcOffset($dayTime)), [TimeZoneInfo]::Local)
    New-ScheduledTaskTrigger -Daily -At $localTime.LocalDateTime
}
$settingsArgs = @{
    StartWhenAvailable = $true
    MultipleInstances = 'IgnoreNew'
    ExecutionTimeLimit = (New-TimeSpan -Minutes 12)
    AllowStartIfOnBatteries = $true
    DontStopIfGoingOnBatteries = $true
}
$settings = New-ScheduledTaskSettingsSet @settingsArgs
$user = [Security.Principal.WindowsIdentity]::GetCurrent().Name
$principal = New-ScheduledTaskPrincipal -UserId $user -LogonType Interactive
$existing = Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue
if ($existing -and $existing.Actions.WorkingDirectory -ne $repo) {
    throw "The existing market capture task belongs to a different workspace."
}
$taskArgs = @{
    TaskName = $taskName
    Action = $action
    Trigger = $triggers
    Settings = $settings
    Principal = $principal
    Description = 'Capture official NSE session files, check swing picks at the open, and reconcile paper outcomes.'
    Force = $true
}
Register-ScheduledTask @taskArgs
