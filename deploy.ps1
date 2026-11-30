# HealthCare AI - one command to publish your latest code to GitHub.
# Once the GitHub repository is connected to Vercel (one-time setup, see README),
# Vercel redeploys the live link automatically about a minute after every run.
# Usage: double-click deploy.bat   (or run .\deploy.bat in a terminal)
param(
    [string]$GitHubUser = "saivishwaksena",
    [string]$Repo = "healthcare-ai"
)
$ErrorActionPreference = "Continue"
Set-Location $PSScriptRoot
$repoUrl = "https://github.com/$GitHubUser/$Repo"

function Stop-With($msg) { Write-Host ""; Write-Host $msg -ForegroundColor Red; exit 1 }

Write-Host ""
Write-Host "=== HealthCare AI: publish to github.com/$GitHubUser/$Repo ===" -ForegroundColor Cyan

# 1. Git ------------------------------------------------------------------
if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
    Start-Process "https://git-scm.com/download/win"
    Stop-With "Git is not installed. Install it from the page that just opened (keep the default options), then open a NEW terminal and run deploy.bat again."
}
Write-Host "[1/4] Git: $(git --version)"

# 2. Local repository -----------------------------------------------------
if (-not (Test-Path ".git")) { git init *> $null }
if (-not (git config user.email)) {
    git config user.email "$GitHubUser@users.noreply.github.com"
    git config user.name "$GitHubUser"
}
git remote get-url origin *> $null
if ($LASTEXITCODE -eq 0) { git remote set-url origin "$repoUrl.git" } else { git remote add origin "$repoUrl.git" }
Write-Host "[2/4] Remote: $repoUrl"

# 3. Commit (your .env with the API key is never uploaded) ----------------
git add -A
if (git ls-files --cached .env) {
    git rm --cached .env *> $null
    Stop-With ".env (your API key) was about to be uploaded. It has been removed - make sure .gitignore contains .env, then run again."
}
git commit -m "HealthCare AI update $(Get-Date -Format 'yyyy-MM-dd HH:mm')" *> $null
git branch -M main
Write-Host "[3/4] Changes committed"

# 4. Push (a browser window asks you to sign in to GitHub the first time) --
Write-Host "[4/4] Uploading... if a GitHub sign-in window opens, sign in as $GitHubUser"
git push -u origin main
if ($LASTEXITCODE -ne 0) {
    Write-Host ""
    Write-Host "Upload failed. The two usual causes:" -ForegroundColor Red
    Write-Host "  1. The repository does not exist yet. Create it (opening now): name '$Repo', Public,"
    Write-Host "     and do NOT add a README. Then run deploy.bat again."
    Write-Host "  2. You signed in as a different GitHub account. Open Windows 'Credential Manager' >"
    Write-Host "     Windows Credentials, remove the 'git:https://github.com' entry, then run deploy.bat"
    Write-Host "     again and sign in as $GitHubUser (or ask $GitHubUser to add you as a collaborator)."
    Start-Process "https://github.com/new?name=$Repo"
    exit 1
}

Write-Host ""
Write-Host "Uploaded to $repoUrl" -ForegroundColor Green
$marker = ".git\vercel-setup-shown"
if (-not (Test-Path $marker)) {
    Write-Host ""
    Write-Host "FIRST TIME ONLY - connect it to Vercel (opening vercel.com/new):" -ForegroundColor Yellow
    Write-Host "  1. Continue with GitHub, then Import '$Repo'."
    Write-Host "  2. Project Name: mbu-healthcare-ai (this becomes your link)."
    Write-Host "  3. Environment Variables: LLM_PROVIDER=groq, GROQ_API_KEY=<your key>,"
    Write-Host "     GROQ_MODEL=qwen/qwen3.8-27b, EMBEDDING_BACKEND=tfidf"
    Write-Host "  4. Deploy. Your link appears when it finishes."
    Set-Content $marker "shown" -Encoding ascii
    Start-Process "https://vercel.com/new"
} else {
    Write-Host "Vercel is updating your live link now (about 1 minute)."
}
