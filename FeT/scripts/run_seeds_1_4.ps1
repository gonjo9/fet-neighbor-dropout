# Step 0: gisette p=10, seeds 1-4 — FeT then Solo per seed
# Python/NMSLIB 會把 AVX 提示寫到 stderr，Stop 會誤判為失敗
$ErrorActionPreference = "Continue"
$FeTRoot = Split-Path $PSScriptRoot -Parent
Set-Location $FeTRoot
$Python = Join-Path $FeTRoot ".env\Scripts\python.exe"
$OutDir = Join-Path $FeTRoot "out\baseline_step0"
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$Summary = Join-Path $OutDir "seeds_1_4_summary.txt"

"=== seeds 1-4 started $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') ===" | Out-File $Summary -Encoding utf8

foreach ($seed in 1..4) {
    foreach ($mode in @("fet", "solo")) {
        $soloFlag = if ($mode -eq "solo") { "--solo" } else { "" }
        $log = Join-Path $OutDir "gisette_${mode}_p10_s${seed}_gpu0.log"
        ">>> $mode seed=$seed $(Get-Date -Format 'HH:mm:ss')" | Tee-Object -FilePath $Summary -Append
        $sw = [System.Diagnostics.Stopwatch]::StartNew()
        if ($soloFlag) {
            & $Python scripts/run_baseline_step0.py -d gisette -p 10 -s $seed -g 0 --solo *> $log
        } else {
            & $Python scripts/run_baseline_step0.py -d gisette -p 10 -s $seed -g 0 *> $log
        }
        $code = $LASTEXITCODE
        $sw.Stop()
        if ($code -ne 0) {
            "FAILED $mode seed=$seed exit=$code" | Tee-Object -FilePath $Summary -Append
            exit $code
        }
        $elapsed = [math]::Round($sw.Elapsed.TotalSeconds, 1)
        $lastBest = Select-String -Path $log -Pattern "Best epoch:.*Test Score: ([0-9.]+)" |
            Select-Object -Last 1
        if ($lastBest) { $best = $lastBest.Matches[0].Groups[1].Value } else { $best = "N/A" }
        $line = "DONE $mode seed=$seed test_acc=$best elapsed_sec=$elapsed"
        $line | Tee-Object -FilePath $Summary -Append
        "ELAPSED_SEC=$elapsed" | Add-Content $log
    }
}

"=== seeds 1-4 finished $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') ===" | Add-Content $Summary
