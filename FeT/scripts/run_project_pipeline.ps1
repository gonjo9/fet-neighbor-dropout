param(
    [ValidateSet("step0_b", "step0_c", "phase1", "phase2", "phase2_ablation", "phase2_mnist", "phase2_real", "phase2_complete", "phase2_supplement", "step0_bc", "all", "minimal", "complete", "supplement")]
    [string]$StartFrom = "step0_b",
    [switch]$Fast,
    [switch]$Minimal,
    [switch]$Supplement,
    [switch]$Complete,
    [switch]$DryRun
)

$ErrorActionPreference = "Continue"
$FeTRoot = Split-Path $PSScriptRoot -Parent
$PaperRoot = Split-Path $FeTRoot -Parent
Set-Location $FeTRoot

$Python = Join-Path $FeTRoot ".env\Scripts\python.exe"
$RunnerLog = Join-Path $FeTRoot "out\project_pipeline_runner.log"
$Summary = Join-Path $FeTRoot "out\project_pipeline_summary.txt"

function Write-Runner([string]$Msg) {
    $line = "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $Msg"
    $line | Tee-Object -FilePath $RunnerLog -Append
    $line | Add-Content $Summary -Encoding utf8
}

function Run-Phase([string]$Phase) {
    Write-Runner "=== PHASE $Phase START ==="
    $genArgs = @("scripts/generate_experiment_queue.py", "--phase", $Phase)
    if ($Minimal) { $genArgs += "--minimal" }
    elseif ($Supplement) { $genArgs += "--supplement" }
    elseif ($Fast) { $genArgs += "--fast" }
    & $Python @genArgs
    if ($LASTEXITCODE -ne 0) {
        Write-Runner "FAILED generate queue for $Phase exit=$LASTEXITCODE"
        throw "generate_experiment_queue failed for $Phase"
    }
    $queue = Get-Content "scripts\experiment_queue.json" -Raw | ConvertFrom-Json
    $i = 0
    foreach ($job in $queue) {
        $i++
        Write-Runner "[$Phase $i/$($queue.Count)] $($job.log)"
        if ($DryRun) { continue }
        & $Python scripts/run_job.py --log $job.log -- $job.script @($job.args)
        if ($LASTEXITCODE -ne 0) {
            Write-Runner "FAILED $($job.log) exit=$LASTEXITCODE"
            throw "Phase $Phase failed on $($job.log)"
        }
        & $Python scripts/extract_log_metrics.py $job.log -o "out\metrics\$([System.IO.Path]::GetFileNameWithoutExtension($job.log)).json"
    }
    Write-Runner "=== PHASE $Phase DONE jobs=$($queue.Count) ==="
}

function Update-ProgressMd {
    Write-Runner "Updating 專題進度統整.md metrics"
    & $Python scripts/update_progress_md.py
}

if ($Supplement -or $StartFrom -eq "supplement" -or $StartFrom -eq "phase2_supplement") {
    $phases = @("phase2_supplement")
} elseif ($Complete -or $StartFrom -eq "complete" -or $StartFrom -eq "phase2_complete") {
    $phases = @("phase2_ablation", "phase2_mnist", "phase2_real")
} elseif ($Minimal -or $StartFrom -eq "minimal") {
    $phases = @("minimal")
} else {
    $phases = @("step0_b", "step0_c", "phase1", "phase2")
    if ($StartFrom -eq "step0_bc") { $phases = @("step0_b", "step0_c") }
    elseif ($StartFrom -ne "all") { $phases = @($StartFrom) }
}

"=== pipeline started $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') from=$StartFrom ===" | Out-File $Summary -Encoding utf8
New-Item -ItemType Directory -Force -Path (Join-Path $FeTRoot "out\metrics") | Out-Null

try {
    foreach ($phase in $phases) {
        Run-Phase $phase
        Update-ProgressMd
    }
    Write-Runner "=== PIPELINE COMPLETE ==="
} catch {
    Write-Runner "PIPELINE STOPPED: $_"
    Update-ProgressMd
    exit 1
}
