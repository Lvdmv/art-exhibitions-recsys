# Экспорт PostgreSQL (pg_dump -Fc) из контейнера art_exhibitions_db (Windows/PowerShell).
# Использование:
#   .\scripts\export_db.ps1
#   .\scripts\export_db.ps1 -OutFile C:\path\to\exhibitions.dump
# Переменные окружения: DB_CONTAINER, BACKUP_DIR (по умолчанию backups/).

param(
    [string]$OutFile = ""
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
$BackupDir = if ($env:BACKUP_DIR) { $env:BACKUP_DIR } else { Join-Path $Root "backups" }

$running = & docker ps --format "{{.Names}}"
if ($LASTEXITCODE -ne 0 -or ($running -notcontains $DbContainer)) {
    Write-Error "Контейнер $DbContainer не запущен."
}

$Stamp = Get-Date -Format "yyyyMMdd_HHmmss"
if ($OutFile) {
    if ([System.IO.Path]::IsPathRooted($OutFile)) {
        $Target = $OutFile
    } else {
        $Target = Join-Path $Root $OutFile
    }
} else {
    $Target = Join-Path $BackupDir "${DbName}_${Stamp}.dump"
}

$TargetDir = Split-Path -Parent $Target
if ($TargetDir) { New-Item -ItemType Directory -Force -Path $TargetDir | Out-Null }

$Remote = "/tmp/export_${DbName}_${Stamp}.dump"
$Tmp = "$Target.tmp"

try {
    Write-Host "Экспорт $DbName из $DbContainer -> $Target"
    & docker exec -e "PGPASSWORD=$DbPassword" $DbContainer `
        pg_dump -U $DbUser -d $DbName -Fc -f $Remote
    if ($LASTEXITCODE -ne 0) { throw "pg_dump завершился с ошибкой" }

    & docker cp "${DbContainer}:${Remote}" $Tmp
    if ($LASTEXITCODE -ne 0) { throw "docker cp завершился с ошибкой" }

    Move-Item -Force -Path $Tmp -Destination $Target
    $sizeMb = [math]::Round((Get-Item $Target).Length / 1MB, 2)
    Write-Host "Готово: $Target ($sizeMb МБ)"
    Write-Host "Для импорта на VPS скопируйте дамп и выполните: bash scripts/import_db.sh <dump-file>"
}
finally {
    Remove-Item -Force -ErrorAction SilentlyContinue $Tmp
    & docker exec $DbContainer rm -f $Remote 2>$null | Out-Null
}
