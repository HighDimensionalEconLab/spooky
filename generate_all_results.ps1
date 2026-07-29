#!/usr/bin/env pwsh
# Generate the full replication output (data + figures) end to end.
#   ./generate_all_results.ps1            # float64 -> .results/
#   ./generate_all_results.ps1 -Float32   # float32 -> .results_float32/
[CmdletBinding()]
param(
    [switch]$Float32
)

$ErrorActionPreference = 'Stop'
Set-Location -Path $PSScriptRoot

if ($Float32) {
    $useFloat64 = 'false'
    $outputDir  = '.results_float32'
} else {
    $useFloat64 = 'true'
    $outputDir  = '.results'
}

# Run python and abort the script if it exits nonzero (the moral equivalent of
# bash's `set -e`; works on both Windows PowerShell 5.1 and PowerShell 7+).
function Invoke-Py {
    & python @args
    if ($LASTEXITCODE -ne 0) {
        throw "python $args failed (exit $LASTEXITCODE)"
    }
}

# Activate the project venv and call its `python` directly.  Defaults to local .venv
# compatible with uv.  Can override the venv via the VENV environment variable.
$venv = if ($env:VENV) { $env:VENV } else { '.venv' }
$activate = Join-Path $venv 'Scripts\Activate.ps1'
if (-not (Test-Path $activate)) {
    throw "no venv at $venv (create it with 'uv sync' locally)"
}
. $activate

$start = Get-Date
Write-Host "==> start: $start"

Write-Host "==> data -> $outputDir/"
Invoke-Py -m replication.asset_pricing_sequential --use_float64 $useFloat64
Invoke-Py -m replication.growth_sequential        --use_float64 $useFloat64
Invoke-Py -m replication.growth_recursive         --use_float64 $useFloat64
Invoke-Py -m replication.mv2020_rbc_discrete          --use_float64 $useFloat64
Invoke-Py -m replication.mv2020_rbc_continuous        --use_float64 $useFloat64
Invoke-Py -m replication.mv2020_rbc_continuous_deep_parameters_robustness --use_float64 $useFloat64

Write-Host "==> figures -> $outputDir/"
Invoke-Py -m replication.asset_pricing_sequential_figures --output_dir $outputDir
Invoke-Py -m replication.growth_sequential_figures        --output_dir $outputDir
Invoke-Py -m replication.growth_recursive_figures         --output_dir $outputDir
Invoke-Py -m replication.mv2020_rbc_discrete_figures          --output_dir $outputDir
Invoke-Py -m replication.mv2020_rbc_continuous_figures        --output_dir $outputDir
Invoke-Py -m replication.mv2020_rbc_continuous_deep_parameters_robustness_figures --output_dir $outputDir

Write-Host "==> paper numbers -> $outputDir/all_results.json"
Invoke-Py -m replication.collect_json --output_dir $outputDir

$elapsed = (Get-Date) - $start
Write-Host "==> end: $(Get-Date)"
Write-Host ("==> done -> $outputDir/  (elapsed {0:N0}s = {1}m {2}s)" -f `
    $elapsed.TotalSeconds, [int]$elapsed.Minutes, [int]$elapsed.Seconds)
