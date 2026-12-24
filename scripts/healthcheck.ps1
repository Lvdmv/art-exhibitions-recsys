# Проверка здоровья деплоя на Windows (Docker Desktop):
#   - контейнер PostgreSQL, pg_isready и SELECT 1;
#   - контейнеры ботов (если профиль bots запущен);
#   - Airflow webserver/scheduler (если стек Airflow запущен).
# Использование: .\scripts\healthcheck.ps1
# Код возврата: 0 — всё проверенное в порядке, 1 — есть ошибка.

$ErrorActionPreference = "SilentlyContinue"

$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

function Get-EnvValue {
    param(
        [Parameter(Mandatory = $true)][string]$Name,
        [Parameter(Mandatory = $true)][string]$Default
    )
    $path = Join-Path $Root ".env"
    if (Test-Path $path) {
        $pattern = "^\s*" + [regex]::Escape($Name) + "="
        $line = Get-Content $path -Encoding UTF8 |
            Where-Object { $_ -match $pattern } |
            Select-Object -Last 1
        if ($line) {
            $value = $line.Substring($line.IndexOf("=") + 1).Trim()
            if ($value.Length -ge 2 -and (
                ($value.StartsWith('"') -and $value.EndsWith('"')) -or
                ($value.StartsWith("'") -and $value.EndsWith("'"))
            )) {
                $value = $value.Substring(1, $value.Length - 2)
            }
            if ($value) { return $value }
        }
    }
    return $Default
}

$DbContainer = if ($env:DB_CONTAINER) { $env:DB_CONTAINER } else { "art_exhibitions_db" }
$DbUser = Get-EnvValue "POSTGRES_USER" "user"
$DbPassword = Get-EnvValue "POSTGRES_PASSWORD" "password"
$DbName = Get-EnvValue "POSTGRES_DB" "exhibitions"

$Script:Failed = $false
function Ok([string]$Message) { Write-Host "[OK]   $Message" }
function Warn([string]$Message) { Write-Host "[WARN] $Message" }
function Fail([string]$Message) { Write-Host "[FAIL] $Message"; $Script:Failed = $true }

function Get-ContainerStatus([string]$Name) {
    $status = & docker inspect --format "{{.State.Status}}" $Name 2>$null
    if ($LASTEXITCODE -ne 0) { return "" }
    return "$status".Trim()
}

function Get-ContainerHealth([string]$Name) {
    $health = & docker inspect --format "{{if .State.Health}}{{.State.Health.Status}}{{else}}none{{end}}" $Name 2>$null
    if ($LASTEXITCODE -ne 0) { return "" }
    return "$health".Trim()
}

$Running = & docker ps --format "{{.Names}}" 2>$null

# --- PostgreSQL ---
if ($Running -contains $DbContainer) {
    Ok "контейнер БД $DbContainer запущен"
    & docker exec $DbContainer pg_isready -U $DbUser -d $DbName *> $null
    if ($LASTEXITCODE -eq 0) {
        Ok "pg_isready ($DbUser/$DbName)"
    } else {
        Fail "pg_isready не прошёл"
    }
    $one = & docker exec -e "PGPASSWORD=$DbPassword" $DbContainer `
        psql -U $DbUser -d $DbName -tAc "SELECT 1" 2>$null
    if ($LASTEXITCODE -eq 0 -and ("$one".Trim() -eq "1")) {
        Ok "SELECT 1"
    } else {
        Fail "psql SELECT 1 не выполнен"
    }
} else {
    Fail "контейнер БД $DbContainer не запущен"
}

# --- Боты (профиль bots) ---
$All = & docker ps -a --format "{{.Names}}" 2>$null
foreach ($bot in @("art_exhibitions_vk_bot", "art_exhibitions_vk_recs_bot")) {
    if ($All -contains $bot) {
        $status = Get-ContainerStatus $bot
        if ($status -eq "running") {
            Ok "бот $bot запущен"
        } else {
            Fail "бот $bot в состоянии '$status' (см. docker compose --profile bots logs $bot)"
        }
    } else {
        Warn "бот $bot не создан (профиль bots не запущен) — пропуск"
    }
}

# --- Airflow ---
$AirflowSeen = $false
foreach ($svc in @("airflow-webserver", "airflow-scheduler")) {
    $name = $All | Where-Object { $_ -match "^airflow-$svc-\d+$" } | Select-Object -First 1
    if ($name) {
        $AirflowSeen = $true
        $status = Get-ContainerStatus $name
        if ($status -ne "running") {
            Fail "$svc ($name) в состоянии '$status'"
            continue
        }
        $health = Get-ContainerHealth $name
        if ($health -eq "healthy" -or $health -eq "none") {
            Ok "$svc ($name) запущен (health: $health)"
        } else {
            Fail "$svc ($name) health: $health"
        }
        if ($svc -eq "airflow-webserver") {
            & docker exec $name curl --fail --silent --max-time 10 `
                http://localhost:8080/health *> $null
            if ($LASTEXITCODE -eq 0) {
                Ok "Airflow /health отвечает"
            } else {
                Fail "Airflow /health не отвечает"
            }
        }
    }
}
if (-not $AirflowSeen) {
    Warn "стек Airflow не запущен — пропуск"
}

if ($Script:Failed) {
    Write-Host "Итог: есть ошибки."
    exit 1
}
Write-Host "Итог: всё проверенное в порядке."
exit 0
