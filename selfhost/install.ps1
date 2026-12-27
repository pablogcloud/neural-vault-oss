# Neural Vault self-host installer (Windows PowerShell 5.1 or PowerShell 7).
# Safe to run again: it never replaces a secret that you already set.
#
# Usage: powershell -ExecutionPolicy Bypass -File selfhost\install.ps1 [-DryRun] [-SkipDockerCheck]
#   -DryRun           show the actions. Change nothing. Docker not needed.
#   -SkipDockerCheck  write .env and the data folder without Docker (CI).
[CmdletBinding()]
param(
    [switch]$DryRun,
    [switch]$SkipDockerCheck
)

$ErrorActionPreference = 'Stop'

$EnvFile = Join-Path $PSScriptRoot '.env'
$ExampleFile = Join-Path $PSScriptRoot '.env.example'
$ComposeFile = Join-Path $PSScriptRoot 'docker-compose.selfhost.yml'
$Generator = Join-Path (Join-Path $PSScriptRoot 'router-bridge') 'generate-mcp-config.mjs'

if (-not (Test-Path -LiteralPath $ExampleFile)) { throw "missing $ExampleFile" }

function Test-DockerCommand {
    param([string[]]$Arguments)
    # Windows PowerShell 5.1 turns native stderr into errors when Stop is set.
    $previous = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        & docker @Arguments 2>&1 | Out-Null
        return ($LASTEXITCODE -eq 0)
    }
    finally { $ErrorActionPreference = $previous }
}

function Get-EnvValue {
    param([string]$Path, [string]$Key)
    $value = ''
    foreach ($line in [System.IO.File]::ReadAllLines($Path)) {
        if ($line.StartsWith("$Key=")) {
            $value = $line.Substring($Key.Length + 1).Trim().Trim('"')
        }
    }
    return $value
}

function New-RandomHex {
    $bytes = New-Object byte[] 32
    $generator = [System.Security.Cryptography.RandomNumberGenerator]::Create()
    try { $generator.GetBytes($bytes) } finally { $generator.Dispose() }
    return (($bytes | ForEach-Object { $_.ToString('x2') }) -join '')
}

# Give the key a random value when it is missing, empty or a placeholder.
function Set-SecretIfNeeded {
    param([string]$Key)
    $current = Get-EnvValue -Path $EnvFile -Key $Key
    if ($current -and -not $current.StartsWith('CHANGE_ME')) {
        Write-Host "keep: $Key is already set"
        return
    }
    $secret = New-RandomHex
    $found = $false
    $lines = @(foreach ($line in [System.IO.File]::ReadAllLines($EnvFile)) {
        if ($line.StartsWith("$Key=")) { $found = $true; "$Key=$secret" } else { $line }
    })
    if (-not $found) { $lines += "$Key=$secret" }
    # UTF-8 without BOM, so that Docker Compose reads the first line correctly.
    [System.IO.File]::WriteAllLines($EnvFile, [string[]]$lines)
    Write-Host "set: $Key (random value)"
}

# --- 1. Docker ---------------------------------------------------------------
if ($DryRun) {
    Write-Host 'dry-run: skip the Docker check'
}
elseif ($SkipDockerCheck) {
    Write-Host 'skip the Docker check'
}
else {
    if (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
        throw 'Docker is not installed. See https://docs.docker.com/get-docker/'
    }
    if (-not (Test-DockerCommand @('compose', 'version'))) {
        throw "Docker Compose v2 is not available ('docker compose')"
    }
    if (-not (Test-DockerCommand @('info'))) {
        throw 'Docker is installed but the daemon does not answer. Start Docker.'
    }
    Write-Host 'ok: Docker and Compose are available'
}

# --- 2. Settings and secrets -------------------------------------------------
if ($DryRun) {
    if (Test-Path -LiteralPath $EnvFile) {
        Write-Host "dry-run: keep the existing $EnvFile and fill missing secrets"
        $SourceEnv = $EnvFile
    }
    else {
        Write-Host "dry-run: copy .env.example to $EnvFile and create random secrets"
        $SourceEnv = $ExampleFile
    }
}
else {
    if (-not (Test-Path -LiteralPath $EnvFile)) {
        Copy-Item -LiteralPath $ExampleFile -Destination $EnvFile
        Write-Host "created: $EnvFile"
    }
    Set-SecretIfNeeded -Key 'NEURAL_VAULT_API_TOKEN'
    Set-SecretIfNeeded -Key 'NEURAL_VAULT_MCP_PATH_SECRET'
    $SourceEnv = $EnvFile
}

# --- 3. Data folder ----------------------------------------------------------
# The shell environment wins over .env, the same as in Docker Compose.
$DataDir = $env:NEURAL_VAULT_DATA_DIR
if (-not $DataDir) { $DataDir = Get-EnvValue -Path $SourceEnv -Key 'NEURAL_VAULT_DATA_DIR' }
if (-not $DataDir) { $DataDir = './data' }

$DataPath = $null
if ($DataDir -eq 'vault-data') {
    Write-Host 'data: Docker volume vault-data'
}
elseif ($DataDir -match '^~[\\/]') {
    $DataPath = Join-Path $HOME $DataDir.Substring(2)
}
elseif ($DataDir -match '^([A-Za-z]:|[\\/])') {
    $DataPath = $DataDir
}
elseif ($DataDir.StartsWith('.')) {
    $DataPath = Join-Path $PSScriptRoot $DataDir
}
else {
    throw "NEURAL_VAULT_DATA_DIR must be 'vault-data' or a path that starts with a drive, '/', './' or '~/'"
}
if ($DataPath) {
    if ($DryRun) {
        Write-Host "dry-run: create the data folder $DataPath"
    }
    else {
        New-Item -ItemType Directory -Force -Path $DataPath | Out-Null
        Write-Host "data: $DataPath"
    }
}

# --- 4. Next steps -----------------------------------------------------------
$ApiPort = Get-EnvValue -Path $SourceEnv -Key 'NEURAL_VAULT_API_PORT'
if (-not $ApiPort) { $ApiPort = '8100' }
$McpPort = Get-EnvValue -Path $SourceEnv -Key 'NEURAL_VAULT_MCP_PORT'
if (-not $McpPort) { $McpPort = '3334' }

Write-Host ''
Write-Host 'Next steps'
Write-Host '  1. Start the vault:'
Write-Host "     docker compose --env-file `"$EnvFile`" -f `"$ComposeFile`" up -d --build"
Write-Host '  2. Check it (the first start can take two minutes):'
Write-Host "     Invoke-RestMethod http://127.0.0.1:$ApiPort/health"
Write-Host '  3. Print the MCP client config (claude, codex, cursor, gemini, opencode or t3):'
Write-Host "     node `"$Generator`" --client claude --url http://localhost:$McpPort/ --no-token"
Write-Host ''
Write-Host 'HTTPS access from other machines'
Write-Host "  Set NEURAL_VAULT_DOMAIN in $EnvFile, then start with the tls profile:"
Write-Host "     docker compose --env-file `"$EnvFile`" -f `"$ComposeFile`" --profile tls up -d --build"
Write-Host '  Generate an MCP client entry that references the token by name:'
Write-Host "     node `"$Generator`" --client codex --url https://YOUR_DOMAIN/mcp --token-env NEURAL_VAULT_API_TOKEN"
