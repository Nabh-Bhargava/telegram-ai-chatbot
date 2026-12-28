# Setup for "Local AI chat on Telegram". Run it with install.bat.
$ErrorActionPreference = "Continue"
Set-Location (Split-Path -Parent $PSScriptRoot)

function Write-Step($text) { Write-Host ""; Write-Host "== $text" -ForegroundColor Cyan }
function Write-Ok($text) { Write-Host "  OK: $text" -ForegroundColor Green }
function Stop-Setup($text) {
    Write-Host "  PROBLEM: $text" -ForegroundColor Red
    Write-Host ""
    Read-Host "Fix the problem above, then press Enter to close"
    exit 1
}

function Get-EnvValue($name) {
    $line = Get-Content ".env" | Where-Object { $_ -match "^\s*$name\s*=" } | Select-Object -First 1
    if (-not $line) { return "" }
    return ($line -split "=", 2)[1].Trim()
}

Write-Host "Local AI chat on Telegram - setup" -ForegroundColor White

# 1. Python
Write-Step "Checking Python"
$version = (& python -c "import sys; print(str(sys.version_info[0]) + '.' + str(sys.version_info[1]))" 2>$null)
if (-not $version) {
    Stop-Setup "Python is not installed. Install Python 3.10 or newer from python.org, tick 'Add python.exe to PATH', then run install.bat again."
}
if ([version]$version -lt [version]"3.10") {
    Stop-Setup "Python $version is too old. Install Python 3.10 or newer, then run install.bat again."
}
Write-Ok "Python $version"

# 2. Virtual environment and packages
Write-Step "Installing the packages (first time takes a few minutes)"
if (-not (Test-Path ".venv\Scripts\python.exe")) {
    & python -m venv .venv
    if ($LASTEXITCODE -ne 0) { Stop-Setup "Could not create the .venv folder." }
}
& .venv\Scripts\python.exe -m pip install --quiet --upgrade pip
& .venv\Scripts\python.exe -m pip install --quiet -r requirements.txt
if ($LASTEXITCODE -ne 0) { Stop-Setup "Installing the packages failed. Check your internet connection and run install.bat again." }
Write-Ok "Packages installed"

# 3. Settings file and bot token
Write-Step "Checking your settings"
if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
    Write-Ok "Created .env from .env.example"
}
$token = Get-EnvValue "TELEGRAM_BOT_TOKEN"
if (-not $token) {
    Write-Host "  Your bot token is missing. Notepad will open .env."
    Write-Host "  Paste the token after TELEGRAM_BOT_TOKEN=, save, close Notepad."
    Start-Process notepad -ArgumentList ".env" -Wait
    $token = Get-EnvValue "TELEGRAM_BOT_TOKEN"
    if (-not $token) { Stop-Setup "The bot token is still empty in .env. Get one from @BotFather and try again." }
}
Write-Ok "Bot token is set (not shown here)"

# 4. Ollama
Write-Step "Checking Ollama"
if (-not (Get-Command ollama -ErrorAction SilentlyContinue)) {
    Stop-Setup "Ollama is not installed. Download it from https://ollama.com/download, install it, open the Ollama app once, then run install.bat again."
}
$list = & ollama list 2>&1
if ($LASTEXITCODE -ne 0) {
    Stop-Setup "Ollama is installed but not running. Open the Ollama app from the Start menu, then run install.bat again."
}
Write-Ok "Ollama is running"

# 5. The default model
Write-Step "Checking the AI model"
$model = Get-EnvValue "OLLAMA_MODEL"
if (-not $model) { $model = "llama3.2:3b" }
if (($list -join "`n") -match [regex]::Escape($model)) {
    Write-Ok "$model is installed"
} else {
    Write-Host "  Downloading $model (about 2 GB, a few minutes)..."
    & ollama pull $model
    if ($LASTEXITCODE -ne 0) { Stop-Setup "Downloading $model failed. Check your internet connection and run install.bat again." }
    Write-Ok "$model downloaded"
}

# 6. Passkey verification key (comes with the project)
Write-Step "Checking the passkey key"
if (-not (Test-Path "localchat\passkey_public.pem")) {
    Stop-Setup "localchat\passkey_public.pem is missing. Download the whole project again, not just some files."
}
Write-Ok "Passkey key found"

Write-Host ""
Write-Host "Setup complete." -ForegroundColor Green
Write-Host "Next: double-click start.bat, then send /start <your passkey> to your bot in Telegram."
Write-Host ""
Read-Host "Press Enter to close"