# Импорт дампа PostgreSQL (pg_dump -Fc) в контейнер art_exhibitions_db (Windows/PowerShell).
# Перед восстановлением остановите ботов и, при необходимости, планировщик Airflow.
# Использование:
#   .\scripts\import_db.ps1 -DumpFile backups\exhibitions_YYYYmmdd_HHMMSS.dump
#   .\scripts\import_db.ps1 -DumpFile ... -NoClean
# Переменные окружения: DB_CONTAINER; POSTGRES_* читаются из .env.

param(
    [Parameter(Mandatory = $true)][string]$DumpFile,
    [switch]$NoClean
)

$ErrorActionPreference = "Stop"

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

if (-not (Test-Path $DumpFile)) {
    $candidate = Join-Path $Root $DumpFile
    if (Test-Path $candidate) {
        $DumpFile = $candidate
    } else {
        Write-Error "Файл дампа не найден: $DumpFile"
    }
}
$DumpFile = (Resolve-Path $DumpFile).Path

$running = & docker ps --format "{{.Names}}"
if ($LASTEXITCODE -ne 0 -or ($running -notcontains $DbContainer)) {
    Write-Error "Контейнер $DbContainer не запущен."
}

$Remote = "/tmp/restore_${DbName}_$PID.dump"

try {
    Write-Host "Копирование дампа $DumpFile в контейнер $DbContainer..."
    & docker cp $DumpFile "${DbContainer}:${Remote}"
    if ($LASTEXITCODE -ne 0) { throw "docker cp завершился с ошибкой" }

    & docker exec $DbContainer pg_restore --list $Remote | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "Файл не является корректным custom-форматом pg_dump" }

    $restoreArgs = @("--no-owner")
    if (-not $NoClean) {
        $restoreArgs += @("--clean", "--if-exists")
    }

    Write-Host "Восстановление $DbName из $DumpFile..."
    & docker exec -e "PGPASSWORD=$DbPassword" $DbContainer `
        pg_restore -U $DbUser -d $DbName @restoreArgs $Remote
    if ($LASTEXITCODE -ne 0) { throw "pg_restore завершился с ошибкой" }

    Write-Host "Импорт завершён. Проверьте данные: .\scripts\healthcheck.ps1"
}
finally {
    & docker exec $DbContainer rm -f $Remote 2>$null | Out-Null
}
