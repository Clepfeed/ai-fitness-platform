param(
    [switch]$NoBrowser
)

$ErrorActionPreference = 'Stop'

$root = $PSScriptRoot
$backend = Join-Path $root 'backend'
$frontend = Join-Path $root 'frontend'
$python = Join-Path $backend 'venv\Scripts\python.exe'
$siteUrl = 'http://localhost:3000'

function Test-Listening([int]$Port) {
    return [bool](Get-NetTCPConnection -State Listen -LocalPort $Port -ErrorAction SilentlyContinue)
}

function Wait-ForPort([int]$Port, [int]$TimeoutSeconds) {
    $deadline = (Get-Date).AddSeconds($TimeoutSeconds)
    while ((Get-Date) -lt $deadline) {
        if (Test-Listening $Port) { return $true }
        Start-Sleep -Milliseconds 500
    }
    return $false
}

try {
    if (-not (Test-Path $python)) {
        throw "Python venv not found: $python"
    }
    if (-not (Test-Path (Join-Path $frontend 'node_modules'))) {
        throw "Frontend dependencies not installed. Run: cd frontend; pnpm install"
    }

    if (-not (Test-Listening 8000)) {
        Write-Host 'Starting backend on http://localhost:8000 ...'
        $backendCmd = "title AI Fitness API && cd /d `"$backend`" && set PYTHONIOENCODING=utf-8 && `"$python`" -m uvicorn app.main:app --reload --port 8000"
        Start-Process -FilePath 'cmd.exe' -ArgumentList '/k', $backendCmd | Out-Null
    } else {
        Write-Host 'Backend is already running.'
    }

    if (-not (Test-Listening 3000)) {
        Write-Host 'Starting frontend on http://localhost:3000 ...'
        $frontendCmd = "title AI Fitness Web && cd /d `"$frontend`" && pnpm dev"
        Start-Process -FilePath 'cmd.exe' -ArgumentList '/k', $frontendCmd | Out-Null
    } else {
        Write-Host 'Frontend is already running.'
    }

    if (Wait-ForPort 3000 120) {
        Start-Sleep -Seconds 1
        if (-not $NoBrowser) {
            Start-Process $siteUrl
        }
        Write-Host "Site is available at $siteUrl"
    } else {
        throw 'Frontend did not start within 120 seconds. Check the "AI Fitness Web" window for errors.'
    }
} catch {
    Write-Host "ERROR: $($_.Exception.Message)" -ForegroundColor Red
    exit 1
}
