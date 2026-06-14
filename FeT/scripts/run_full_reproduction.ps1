param(
    [string]$Phase = "all",
    [switch]$DryRun
)

$ErrorActionPreference = "Continue"
$FeTRoot = Split-Path $PSScriptRoot -Parent
Set-Location $FeTRoot

$Python = Join-Path $FeTRoot ".env\Scripts\python.exe"
& $Python scripts/generate_experiment_queue.py --phase $Phase
$queue = Get-Content "scripts\experiment_queue.json" -Raw | ConvertFrom-Json

$summary = Join-Path $FeTRoot "out\reproduction_summary.txt"
"=== phase=$Phase started $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') jobs=$($queue.Count) ===" | Out-File $summary -Encoding utf8

$i = 0
foreach ($job in $queue) {
    $i++
    $line = "[$i/$($queue.Count)] $($job.log)"
    $line | Tee-Object -FilePath $summary -Append
    if ($DryRun) { continue }
    & $Python scripts/run_job.py --log $job.log -- $job.script @($job.args)
    if ($LASTEXITCODE -ne 0) {
        "FAILED $($job.log) exit=$LASTEXITCODE" | Tee-Object -FilePath $summary -Append
        exit $LASTEXITCODE
    }
}
"=== finished $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') ===" | Add-Content $summary
