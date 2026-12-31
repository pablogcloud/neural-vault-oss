# Guided setup for Windows PowerShell 5.1 and PowerShell 7.
[CmdletBinding()]
param(
    [switch]$NonInteractive,
    [switch]$Viewer,
    [switch]$Tls,
    [switch]$Core,
    [switch]$ReviewMode,
    [switch]$Seed,
    [switch]$HourlyLearning,
    [switch]$NoHourlyLearning,
    [switch]$NoStart,
    [switch]$SkipDockerCheck,
    [switch]$SkipAgents
)

$ErrorActionPreference = "Stop"
if (($Viewer -and $Tls) -or ($Core -and ($Viewer -or $Tls))) {
    throw "Choose only one of -Core, -Tls and -Viewer."
}
$python = Get-Command python -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
if (-not $python) {
    $python = Get-Command python3 -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
}
if (-not $python) {
    throw "Install Python 3.10+ for guided setup."
}
& (Join-Path $PSScriptRoot "install.ps1") -SkipDockerCheck:($NoStart -or $SkipDockerCheck)

$options = @()
if ($NonInteractive) { $options += "--non-interactive" }
if ($Viewer) { $options += "--viewer" }
if ($Tls) { $options += "--tls" }
if ($Core) { $options += "--core" }
if ($ReviewMode) { $options += "--review-mode" }
if ($Seed) { $options += "--seed" }
if ($HourlyLearning) { $options += "--hourly-learning" }
if ($NoHourlyLearning) { $options += "--no-hourly-learning" }
if ($NoStart) { $options += "--no-start" }
if ($SkipDockerCheck) { $options += "--skip-docker-check" }
if ($SkipAgents) { $options += "--skip-agents" }
& $python.Path (Join-Path $PSScriptRoot "..\scripts\setup_vault.py") @options
if ($LASTEXITCODE -ne 0) { throw "Setup did not finish (exit $LASTEXITCODE)." }
