<#
.SYNOPSIS
    One-command start for mini-erudios on Windows (PowerShell).

.DESCRIPTION
    Ensures directories, copies report artifacts, initializes the database schema,
    synchronizes corpus and TF-IDF index, seeds demo users, and launches the server.
#>

$ErrorActionPreference = "Stop"

# Ensure root directory
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

Write-Host "==================================================" -ForegroundColor Cyan
Write-Host "🚀 Launching mini-erudios (Demo-Ready Mode)" -ForegroundColor Cyan
Write-Host "==================================================" -ForegroundColor Cyan

# 1. Ensure report assets exist in static directory
$StaticReportsDir = Join-Path $ProjectRoot "backend\src\erudios\web\static\reports\analytics"
if (-not (Test-Path $StaticReportsDir)) {
    New-Item -ItemType Directory -Path $StaticReportsDir -Force | Out-Null
}

if (Test-Path "$ProjectRoot\reports\analytics") {
    Copy-Item "$ProjectRoot\reports\analytics\*.png" "$StaticReportsDir" -Force -ErrorAction SilentlyContinue
}
if (Test-Path "$ProjectRoot\reports\adaptation_curve.png") {
    Copy-Item "$ProjectRoot\reports\adaptation_curve.png" "$ProjectRoot\backend\src\erudios\web\static\reports\" -Force -ErrorAction SilentlyContinue
}

# 2. Database initialization and corpus loading
Write-Host "📦 Initializing DB & Corpus..." -ForegroundColor Yellow
uv run python -c "from erudios.db import repo; repo.get_conn()"
uv run python -c "from erudios.web.routes.feed_routes import _ensure_corpus_loaded; _ensure_corpus_loaded()"

# 3. Seed demo accounts
Write-Host "🌱 Seeding demo accounts..." -ForegroundColor Yellow
uv run python "$ProjectRoot\scripts\seed_demo.py"

# 4. Banner and server start
Write-Host ""
Write-Host "==================================================" -ForegroundColor Green
Write-Host "🌐 Server starting on http://localhost:8000" -ForegroundColor Green
Write-Host "👉 Login with: demo_new    / demopass123  (Cold start, 0 interactions)" -ForegroundColor Green
Write-Host "👉 Login with: demo_active / demopass123  (Warm profile, deep reader)" -ForegroundColor Green
Write-Host "==================================================" -ForegroundColor Green
Write-Host "Press Ctrl+C to stop the server." -ForegroundColor Gray
Write-Host ""

uv run uvicorn erudios.web.app:app --host 127.0.0.1 --port 8000

