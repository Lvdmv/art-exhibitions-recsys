# Бэкап PostgreSQL из контейнера art_exhibitions_db (Windows/PowerShell).
# Использование: .\scripts\backup_db.ps1
# Переменные окружения: DB_CONTAINER, BACKUP_DIR, KEEP_DAYS (по умолчанию 14 дней).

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
$KeepDays = if ($env:KEEP_DAYS) { [int]$env:KEEP_DAYS } else { 14 }

$running = & docker ps --format "{{.Names}}"
if ($LASTEXITCODE -ne 0 -or ($running -notcontains $DbContainer)) {
    Write-Error "Контейнер $DbContainer не запущен."
}

New-Item -ItemType Directory -Force -Path $BackupDir | Out-Null

$Stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$Remote = "/tmp/backup_${DbName}_${Stamp}.dump"
$Target = Join-Path $BackupDir "${DbName}_${Stamp}.dump"
$Tmp = "$Target.tmp"

try {
    Write-Host "Бэкап $DbName из $DbContainer -> $Target"
    & docker exec -e "PGPASSWORD=$DbPassword" $DbContainer `
        pg_dump -U $DbUser -d $DbName -Fc -f $Remote
    if ($LASTEXITCODE -ne 0) { throw "pg_dump завершился с ошибкой" }

    & docker cp "${DbContainer}:${Remote}" $Tmp
    if ($LASTEXITCODE -ne 0) { throw "docker cp завершился с ошибкой" }

    Move-Item -Force -Path $Tmp -Destination $Target
    $sizeMb = [math]::Round((Get-Item $Target).Length / 1MB, 2)
    Write-Host "Готово: $Target ($sizeMb МБ)"
}
finally {
    Remove-Item -Force -ErrorAction SilentlyContinue $Tmp
    & docker exec $DbContainer rm -f $Remote 2>$null | Out-Null
}

$cutoff = (Get-Date).AddDays(-$KeepDays)
Get-ChildItem -Path $BackupDir -Filter "${DbName}_*.dump" -File |
    Where-Object { $_.LastWriteTime -lt $cutoff } |
    ForEach-Object {
        Write-Host "Удаляю старый бэкап: $($_.FullName)"
        Remove-Item -Force $_.FullName
    }
