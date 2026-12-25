# Локальный запуск LLM/vision-шагов (image_dates + llm_enricher) на ПК,
# с доступом к БД VPS через SSH-туннель и к локальной Ollama.
#
# Что делает скрипт:
#   1. Читает POSTGRES_USER/PASSWORD/DB из .env VPS (по SSH, не выводя пароль).
#   2. Поднимает SSH-туннель localhost:5433 -> VPS 127.0.0.1:5432.
#   3. Выставляет окружение: POSTGRES_HOST=127.0.0.1, POSTGRES_PORT=5433,
#      OLLAMA_HOST, ENABLE_LLM=true; проверяет доступность Ollama и моделей.
#   4. Показывает статистику очереди (llm_pending, no_embedding, raw_embedding, ...).
#   5. Запускает image_dates --pool-only, llm_enricher <модель>, опционально
#      generate_embeddings (флаг -WithEmbeddings).
#   6. Пишет лог в logs/llm_local_YYYYMMDD_HHMMSS.log и итог (сколько обогащено).
#
# Если SSH-туннель обрывается во время шага, скрипт перезапускает туннель и
# повторяет шаг (до 3 попыток): image_dates/llm_enricher/generate_embeddings
# идемпотентно продолжают с ещё не обработанных записей.
#
# Примеры:
#   $env:VPS_SSH_TARGET = "ubuntu@<VPS_IP>"; .\scripts\llm_local.ps1
#   .\scripts\llm_local.ps1 -SshTarget ubuntu@<VPS_IP> -CheckOnly
#   .\scripts\llm_local.ps1 -DryRun -ImageDatesLimit 1
#   .\scripts\llm_local.ps1 -WithEmbeddings
#   .\scripts\llm_local.ps1 -SshTarget ubuntu@VPS_IP -SkipImageDates
#   .\scripts\llm_local.ps1 -SshTarget ubuntu@VPS_IP -SshProxyCommand "C:/path/python.exe C:/path/ssh_proxy.py %h %p"
#
# В .env VPS при этом остаётся ENABLE_LLM=false (DAG VPS не запускает LLM).

param(
    [string]$SshTarget = $(if ($env:VPS_SSH_TARGET) { $env:VPS_SSH_TARGET } else { "ubuntu@VPS_IP" }),
    [string]$SshKey = "$env:USERPROFILE\.ssh\id_ed25519",
    [string]$SshProxyCommand = "",
    [int]$LocalPort = 5433,
    [int]$RemotePort = 5432,
    [string]$RemoteProject = "~/art-exhibitions-recsys",
    [string]$Model = "modelscope.cn/Qwen/Qwen2.5-7B-Instruct-GGUF:latest",
    [string]$VisionModel = "qwen2.5vl:7b",
    [string]$OllamaHost = "http://127.0.0.1:11434",
    [switch]$SkipImageDates,
    [switch]$SkipLlm,
    [switch]$WithEmbeddings,
    [switch]$DryRun,
    [switch]$RetryErrors,
    [int]$ImageDatesLimit = 0,
    [switch]$CheckOnly,
    [switch]$SkipTunnel,
    [switch]$SkipOllamaCheck
)

$ErrorActionPreference = "Stop"

# Чтобы русский вывод Python корректно попадал в консоль и лог (PowerShell 5.1).
try {
    $utf8 = New-Object System.Text.UTF8Encoding($false)
    $OutputEncoding = $utf8
    [Console]::OutputEncoding = $utf8
}
catch {
}
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"

$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$LocalHost = "127.0.0.1"

$LogDir = Join-Path $Root "logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$LogFile = Join-Path $LogDir ("llm_local_{0}.log" -f (Get-Date -Format "yyyyMMdd_HHmmss"))

$script:Tunnel = $null
$script:TunnelErr = $null

function Write-Log {
    param([string]$Text)
    Write-Host $Text
    Add-Content -Path $LogFile -Value $Text -Encoding UTF8
}

function Quote-ProcessArg {
    param([string]$Value)
    if ($Value -match '\s') {
        return '"' + ($Value -replace '"', '\"') + '"'
    }
    return $Value
}

function Test-TcpPort {
    param(
        [string]$HostName,
        [int]$Port,
        [int]$TimeoutMs = 500
    )
    $client = New-Object System.Net.Sockets.TcpClient
    try {
        $iar = $client.BeginConnect($HostName, $Port, $null, $null)
        if (-not $iar.AsyncWaitHandle.WaitOne($TimeoutMs, $false)) { return $false }
        $client.EndConnect($iar)
        return $true
    }
    catch {
        return $false
    }
    finally {
        $client.Close()
    }
}

$Python = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $Python)) {
    $pyCmd = Get-Command python -ErrorAction SilentlyContinue
    if (-not $pyCmd) { throw "Python не найден: нет .venv\Scripts\python.exe и python в PATH." }
    $Python = $pyCmd.Source
}

$sshArgs = @()
if (Test-Path $SshKey) {
    $sshArgs += @("-i", $SshKey)
}
else {
    Write-Warning "SSH-ключ не найден: $SshKey (использую настройки ssh по умолчанию)."
}
$sshArgs += @(
    "-o", "BatchMode=yes",
    "-o", "ConnectTimeout=20",
    "-o", "ServerAliveInterval=15",
    "-o", "ServerAliveCountMax=4"
)
if ($SshProxyCommand) {
    $sshArgs += @("-o", "ProxyCommand=$SshProxyCommand")
}

function Invoke-SshCommand {
    param(
        [string]$Command,
        [int]$Attempts = 4
    )
    $lastError = ""
    for ($attempt = 1; $attempt -le $Attempts; $attempt++) {
        $prev = $ErrorActionPreference
        $ErrorActionPreference = "Continue"
        $output = & ssh @sshArgs $SshTarget $Command 2>&1
        $exit = $LASTEXITCODE
        $ErrorActionPreference = $prev
        if ($exit -eq 0) {
            return @($output | ForEach-Object { "$_" })
        }
        $lastError = ($output | Out-String).Trim()
        Write-Host "SSH-попытка $attempt/$Attempts не удалась (код $exit)."
        if ($attempt -lt $Attempts) {
            Start-Sleep -Seconds ([Math]::Min(10, 2 * $attempt))
        }
    }
    throw "SSH не выполнил команду после $Attempts попыток: $lastError"
}

function Get-RemotePostgresEnv {
    $command = "grep -E '^POSTGRES_(USER|PASSWORD|DB)=' $RemoteProject/.env"
    $lines = Invoke-SshCommand -Command $command
    $values = @{}
    foreach ($line in $lines) {
        if ("$line" -match '^POSTGRES_(USER|PASSWORD|DB)=(.*)$') {
            $key = $Matches[1]
            $value = $Matches[2].Trim()
            if ($value.Length -ge 2 -and (
                ($value.StartsWith('"') -and $value.EndsWith('"')) -or
                ($value.StartsWith("'") -and $value.EndsWith("'"))
            )) {
                $value = $value.Substring(1, $value.Length - 2)
            }
            $values[$key] = $value
        }
    }
    foreach ($key in @("USER", "PASSWORD", "DB")) {
        if (-not $values.ContainsKey($key) -or -not $values[$key]) {
            throw "В .env VPS ($RemoteProject/.env) не найдено POSTGRES_$key."
        }
    }
    return $values
}

function Stop-SshTunnel {
    param([switch]$Silent)
    if ($script:Tunnel) {
        if (-not $script:Tunnel.HasExited) {
            Stop-Process -Id $script:Tunnel.Id -Force -ErrorAction SilentlyContinue
            Start-Sleep -Milliseconds 300
            if (-not $Silent) { Write-Host "SSH-туннель остановлен." }
        }
        $script:Tunnel = $null
    }
    if ($script:TunnelErr -and (Test-Path $script:TunnelErr)) {
        Remove-Item -Force -ErrorAction SilentlyContinue $script:TunnelErr
    }
    $script:TunnelErr = $null
}

function Test-SshTunnelAlive {
    if (-not $script:Tunnel) { return $false }
    if ($script:Tunnel.HasExited) { return $false }
    return (Test-TcpPort -HostName $LocalHost -Port $LocalPort)
}

function Start-SshTunnel {
    if ($SkipTunnel) {
        if (-not (Test-TcpPort -HostName $LocalHost -Port $LocalPort)) {
            throw "Туннель не запущен (-SkipTunnel), но порт ${LocalHost}:${LocalPort} не слушается."
        }
        Write-Log "Использую существующий туннель на ${LocalHost}:${LocalPort}."
        return
    }
    if (Test-SshTunnelAlive) { return }
    if (Test-TcpPort -HostName $LocalHost -Port $LocalPort) {
        throw "Порт ${LocalHost}:${LocalPort} уже занят. Остановите старый туннель, задайте -LocalPort или -SkipTunnel."
    }

    $tunnelArgs = @($sshArgs) + @(
        "-N",
        "-o", "ExitOnForwardFailure=yes",
        "-L", "${LocalPort}:${LocalHost}:${RemotePort}",
        $SshTarget
    )
    $tunnelArgString = ($tunnelArgs | ForEach-Object { Quote-ProcessArg $_ }) -join " "
    $lastTunnelError = ""

    for ($attempt = 1; $attempt -le 3; $attempt++) {
        $tunnelErr = [System.IO.Path]::GetTempFileName()
        $proc = Start-Process -FilePath "ssh" -ArgumentList $tunnelArgString `
            -PassThru -WindowStyle Hidden -RedirectStandardError $tunnelErr

        $deadline = (Get-Date).AddSeconds(45)
        $opened = $false
        while (-not $opened) {
            if (Test-TcpPort -HostName $LocalHost -Port $LocalPort) {
                $opened = $true
                break
            }
            if ($proc.HasExited) { break }
            if ((Get-Date) -gt $deadline) { break }
            Start-Sleep -Milliseconds 500
        }

        if ($opened) {
            $script:Tunnel = $proc
            $script:TunnelErr = $tunnelErr
            Write-Log "SSH-туннель поднят (PID $($proc.Id))."
            return
        }

        $errText = ""
        if (Test-Path $tunnelErr) { $errText = (Get-Content $tunnelErr -Raw -ErrorAction SilentlyContinue) }
        if (-not $proc.HasExited) {
            Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue
        }
        Start-Sleep -Milliseconds 300
        Remove-Item -Force -ErrorAction SilentlyContinue $tunnelErr
        $lastTunnelError = "попытка $attempt`: код $($proc.ExitCode): $($errText.Trim())"
        Write-Host "SSH-туннель: попытка $attempt/3 не удалась."
        if ($attempt -lt 3) { Start-Sleep -Seconds 2 }
    }
    throw "Не удалось поднять SSH-туннель ${LocalHost}:${LocalPort} -> ${SshTarget}:${RemotePort}. $lastTunnelError"
}

$queueCode = @'
from sqlalchemy import text
from src.database.db import engine

query = """
SELECT
    count(*) AS total,
    count(*) FILTER (WHERE embedding IS NULL) AS no_embedding,
    count(*) FILTER (WHERE embedding_source = 'raw') AS raw_embedding,
    count(*) FILTER (WHERE summary IS NOT NULL AND category IS NOT NULL) AS llm_done,
    count(*) FILTER (WHERE (summary IS NULL OR category IS NULL)
                     AND raw_text IS NOT NULL
                     AND (expert_status IS NULL OR expert_status <> 'rejected')) AS llm_pending,
    count(*) FILTER (WHERE (summary IS NULL OR category IS NULL)
                     AND raw_text IS NULL
                     AND (expert_status IS NULL OR expert_status <> 'rejected')) AS llm_no_text,
    count(*) FILTER (WHERE image_url IS NOT NULL AND image_url <> ''
                     AND source = 'vk' AND image_dates_processed_at IS NULL) AS vision_pending
FROM events
"""
with engine.connect() as conn:
    row = conn.execute(text(query)).mappings().one()
print(
    "total={total} llm_done={llm_done} llm_pending={llm_pending} "
    "llm_no_text={llm_no_text} vision_pending={vision_pending} "
    "no_embedding={no_embedding} raw_embedding={raw_embedding}".format(**row)
)
'@

function Get-QueueStats {
    $prev = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    $output = $queueCode | & $Python - 2>&1
    $exit = $LASTEXITCODE
    $ErrorActionPreference = $prev
    if ($exit -ne 0) {
        $tail = @($output | Select-Object -Last 3) -join " | "
        throw "Не удалось получить статистику очереди: $tail"
    }
    $line = ($output | Where-Object { "$_" -match '^total=' } | Select-Object -Last 1)
    if (-not $line) {
        throw "Неожиданный вывод статистики очереди: $($output | Out-String)"
    }
    $stats = @{}
    foreach ($match in [regex]::Matches("$line", '(\w+)=(\d+)')) {
        $stats[$match.Groups[1].Value] = [int]$match.Groups[2].Value
    }
    return $stats
}

function Format-Queue {
    param([hashtable]$Stats)
    return ("всего={0} llm_готово={1} llm_в_очереди={2} llm_без_текста={3} " +
        "vision_в_очереди={4} без_эмбеддинга={5} raw_эмбеддинг={6}") -f `
        $Stats['total'], $Stats['llm_done'], $Stats['llm_pending'], $Stats['llm_no_text'], `
        $Stats['vision_pending'], $Stats['no_embedding'], $Stats['raw_embedding']
}

function Test-OllamaAvailable {
    param([string[]]$NeededModels)
    try {
        $tags = Invoke-RestMethod -Uri "$OllamaHost/api/tags" -TimeoutSec 5
    }
    catch {
        throw "Ollama недоступна по $OllamaHost/api/tags: $($_.Exception.Message). Запустите Ollama или задайте -OllamaHost."
    }
    $names = @()
    if ($tags.models) {
        $names = @($tags.models | ForEach-Object { $_.name })
    }
    foreach ($modelName in $NeededModels) {
        if ($modelName -and ($names -notcontains $modelName)) {
            Write-Warning "Модель '$modelName' не найдена в Ollama (есть: $($names -join ', ')). Выполните: ollama pull $modelName"
        }
    }
    return $names
}

function Invoke-PythonStep {
    param(
        [string]$Title,
        [string[]]$Arguments,
        [int]$MaxAttempts = 3
    )
    for ($attempt = 1; $attempt -le $MaxAttempts; $attempt++) {
        Write-Log ""
        if ($attempt -eq 1) {
            Write-Log "=== $Title ==="
        }
        else {
            Write-Log "=== $Title (повтор $attempt/$MaxAttempts) ==="
        }
        $prev = $ErrorActionPreference
        $ErrorActionPreference = "Continue"
        & $Python @Arguments 2>&1 | ForEach-Object {
            $line = "$_"
            Write-Host $line
            Add-Content -Path $LogFile -Value $line -Encoding UTF8
        }
        $exit = $LASTEXITCODE
        $ErrorActionPreference = $prev
        if ($exit -eq 0) { return }

        if ((-not $SkipTunnel) -and (-not (Test-SshTunnelAlive)) -and $attempt -lt $MaxAttempts) {
            Write-Log "SSH-туннель оборвался во время шага '$Title'; перезапускаю и повторяю (попытка $($attempt + 1)/$MaxAttempts)."
            Stop-SshTunnel -Silent
            Start-SshTunnel
            continue
        }
        throw "Шаг '$Title' завершился с кодом $exit (см. лог $LogFile)."
    }
}

try {
    Write-Log "Лог: $LogFile"
    Write-Log "VPS: $SshTarget; туннель: ${LocalHost}:${LocalPort} -> VPS 127.0.0.1:${RemotePort}"
    Write-Log "Ollama: $OllamaHost; модель LLM: $Model; vision: $VisionModel"

    $remoteEnv = Get-RemotePostgresEnv

    $runImage = (-not $SkipImageDates) -and (-not $CheckOnly)
    $runLlm = (-not $SkipLlm) -and (-not $DryRun) -and (-not $CheckOnly)
    $runEmbeddings = $WithEmbeddings -and (-not $DryRun) -and (-not $CheckOnly)

    if (($runImage -or $runLlm) -and (-not $SkipOllamaCheck)) {
        $needed = @()
        if ($runImage) { $needed += $VisionModel }
        if ($runLlm) { $needed += $Model }
        $null = Test-OllamaAvailable -NeededModels $needed
        Write-Log "Ollama доступна, модели проверены."
    }

    Start-SshTunnel

    $env:POSTGRES_HOST = $LocalHost
    $env:POSTGRES_PORT = "$LocalPort"
    $env:POSTGRES_USER = $remoteEnv["USER"]
    $env:POSTGRES_PASSWORD = $remoteEnv["PASSWORD"]
    $env:POSTGRES_DB = $remoteEnv["DB"]
    $env:OLLAMA_HOST = $OllamaHost
    $env:ENABLE_LLM = "true"

    $before = Get-QueueStats
    Write-Log ("Очередь до: " + (Format-Queue $before))

    if ($CheckOnly) {
        Write-Log "CheckOnly: подключение к БД VPS работает, шаги не запускались."
    }
    else {
        if ($runImage) {
            $imgArgs = @("-m", "src.image_dates", "--pool-only", "--model", $VisionModel)
            if ($ImageDatesLimit -gt 0) { $imgArgs += @("--limit", "$ImageDatesLimit") }
            if ($RetryErrors) { $imgArgs += "--retry-errors" }
            if ($DryRun) { $imgArgs += "--dry-run" }
            Invoke-PythonStep -Title "image_dates --pool-only (vision: $VisionModel)" -Arguments $imgArgs
        }
        elseif (-not $DryRun) {
            Write-Log "image_dates пропущен (-SkipImageDates)."
        }

        if ($runLlm) {
            Invoke-PythonStep -Title "llm_enricher ($Model)" -Arguments @("-m", "src.llm_enricher", $Model)
        }
        elseif ($SkipLlm -and (-not $DryRun)) {
            Write-Log "llm_enricher пропущен (-SkipLlm)."
        }

        if ($runEmbeddings) {
            Invoke-PythonStep -Title "generate_embeddings (MiniLM)" -Arguments @("-m", "src.generate_embeddings")
        }
        elseif ($WithEmbeddings -and (-not $DryRun)) {
            Write-Log "generate_embeddings пропущен (режим -DryRun)."
        }

        try {
            if ((-not $SkipTunnel) -and (-not (Test-SshTunnelAlive))) {
                Write-Log "SSH-туннель оборвался; перезапускаю для итоговой статистики."
                Stop-SshTunnel -Silent
                Start-SshTunnel
            }
            $after = Get-QueueStats
        }
        catch {
            Write-Warning "Не удалось получить итоговую статистику очереди: $($_.Exception.Message)"
            $after = $null
        }

        if ($after) {
            Write-Log ""
            Write-Log ("Очередь после: " + (Format-Queue $after))

            if ($DryRun) {
                Write-Log "DryRun: изменения в БД не вносились."
            }
            else {
                $enriched = [Math]::Max(0, $before['llm_pending'] - $after['llm_pending'])
                $embedded = [Math]::Max(0, $before['no_embedding'] - $after['no_embedding'])
                $reembedded = [Math]::Max(0, $before['raw_embedding'] - $after['raw_embedding'])
                Write-Log ("Итог: обогащено LLM={0}, осталось llm_pending={1}, новых эмбеддингов={2}, пересчитано raw->llm={3}." -f `
                    $enriched, $after['llm_pending'], $embedded, $reembedded)
                if ($after['raw_embedding'] -gt 0 -and (-not $WithEmbeddings)) {
                    Write-Log (("Внимание: raw-эмбеддингов {0}. Запустите скрипт с -WithEmbeddings " +
                        "или дождитесь следующего DAG на VPS, чтобы пересчитать эмбеддинги после LLM.") -f $after['raw_embedding'])
                }
            }
        }
        elseif ($DryRun) {
            Write-Log "DryRun: изменения в БД не вносились."
        }
    }
}
finally {
    Stop-SshTunnel
    Write-Host "Лог сохранён: $LogFile"
}
