# HealthCare AI - one command to set up and run locally (Windows).
# Usage: double-click start.bat   (or run .\start.bat in a terminal)
$ErrorActionPreference = "Continue"
Set-Location $PSScriptRoot

function Refresh-Path {
    $env:Path = [Environment]::GetEnvironmentVariable("Path", "Machine") + ";" + [Environment]::GetEnvironmentVariable("Path", "User")
}

Write-Host ""
Write-Host "=== HealthCare AI: setup and start ===" -ForegroundColor Cyan

# 1. Python ---------------------------------------------------------------
$py = $null
foreach ($c in @("python", "py")) {
    if (Get-Command $c -ErrorAction SilentlyContinue) {
        & $c --version *> $null
        if ($LASTEXITCODE -eq 0) { $py = $c; break }
    }
}
if (-not $py) {
    Write-Host "Python not found - installing Python 3.12 (winget)..." -ForegroundColor Yellow
    winget install -e --id Python.Python.3.12 --accept-source-agreements --accept-package-agreements
    Refresh-Path
    $py = "python"
    & $py --version *> $null
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Python was installed. Close this window and run start.bat again." -ForegroundColor Yellow
        exit 1
    }
}
Write-Host "[1/5] Python: $(& $py --version)"

# 2. Virtual environment --------------------------------------------------
if (-not (Test-Path "venv\Scripts\python.exe")) {
    Write-Host "[2/5] Creating virtual environment..."
    & $py -m venv venv
} else {
    Write-Host "[2/5] Virtual environment found"
}
$vpy = Join-Path $PSScriptRoot "venv\Scripts\python.exe"

# 3. Packages (only reinstalled when the requirement files change) --------
$hash = (Get-FileHash "requirements.txt").Hash + (Get-FileHash "requirements-dev.txt").Hash
$stamp = "venv\.requirements-hash"
if (-not (Test-Path $stamp) -or (Get-Content $stamp -Raw).Trim() -ne $hash) {
    Write-Host "[3/5] Installing packages (first time takes a few minutes)..."
    & $vpy -m pip install --upgrade pip --quiet
    & $vpy -m pip install -r requirements-dev.txt
    if ($LASTEXITCODE -ne 0) { Write-Host "Package install failed - see the messages above." -ForegroundColor Red; exit 1 }
    Set-Content $stamp $hash -Encoding ascii
} else {
    Write-Host "[3/5] Packages up to date"
}

# 4. .env (API key) -------------------------------------------------------
if (-not (Test-Path ".env")) {
    Write-Host "[4/5] No .env file yet - let's create one." -ForegroundColor Yellow
    Write-Host "      Get a free Groq key at https://console.groq.com/keys"
    $key = Read-Host "      Paste your Groq API key (or press Enter for offline mode)"
    $key = $key.Trim()
    if ($key) {
        $lines = @("LLM_PROVIDER=groq", "GROQ_API_KEY=$key", "GROQ_MODEL=qwen/qwen3.8-27b", "EMBEDDING_BACKEND=sentence-transformers")
    } else {
        $lines = @("LLM_PROVIDER=offline", "EMBEDDING_BACKEND=tfidf")
    }
    # ASCII on purpose: Windows PowerShell's UTF8 adds a BOM that breaks the first variable name
    Set-Content ".env" $lines -Encoding ascii
} else {
    Write-Host "[4/5] .env found"
}

# Local semantic search (MiniLM) needs one extra package
$envText = Get-Content ".env" -Raw
if ($envText -match "EMBEDDING_BACKEND\s*=\s*sentence-transformers") {
    & $vpy -c "import sentence_transformers" *> $null
    if ($LASTEXITCODE -ne 0) {
        Write-Host "      Installing sentence-transformers for semantic search (one time, large download)..."
        & $vpy -m pip install sentence-transformers
    }
}

# 5. Run ------------------------------------------------------------------
Write-Host "[5/5] Starting HealthCare AI at http://127.0.0.1:8000  (press Ctrl+C to stop)" -ForegroundColor Green
Start-Process powershell -WindowStyle Hidden -ArgumentList "-NoProfile", "-Command", "Start-Sleep 8; Start-Process 'http://127.0.0.1:8000'"
& $vpy -m uvicorn app.main:app --reload
