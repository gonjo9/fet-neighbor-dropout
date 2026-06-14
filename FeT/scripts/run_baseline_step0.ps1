# Step 0 baseline — always use .env
param(
    [string]$Dataset = "gisette",
    [int]$Parties = 10,
    [int]$Seed = 0,
    [int]$Gpu = -1,
    [switch]$Smoke,
    [switch]$Solo
)

$ErrorActionPreference = "Stop"
$FeTRoot = Split-Path $PSScriptRoot -Parent
Set-Location $FeTRoot

$Python = Join-Path $FeTRoot ".env\Scripts\python.exe"
if (-not (Test-Path $Python)) {
    Write-Error "Create venv first: py -3.11 -m venv .env ; .\.env\Scripts\pip install -r requirements.txt"
}

$argsList = @(
    "scripts/run_baseline_step0.py",
    "-d", $Dataset,
    "-p", "$Parties",
    "-s", "$Seed",
    "-g", "$Gpu"
)
if ($Smoke) { $argsList += "--smoke" }
if ($Solo) { $argsList += "--solo" }

& $Python @argsList
