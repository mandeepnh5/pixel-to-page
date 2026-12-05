# One-time setup on Windows. Run from the project folder:
#   powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)

function Assert-LastCommand($what) {
    if ($LASTEXITCODE -ne 0) { throw "$what failed (exit code $LASTEXITCODE)" }
}

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    throw "uv is not installed. Install it with: winget install astral-sh.uv"
}
uv sync --python 3.11
Assert-LastCommand "uv sync"
& .\.venv\Scripts\python.exe -m playwright install chromium
Assert-LastCommand "Chromium install"

if (Get-Command ollama -ErrorAction SilentlyContinue) {
    ollama create pixeltopage-small -f ollama\Modelfile
    Assert-LastCommand "ollama create"
} else {
    Write-Host "Ollama not found, so local inference is not set up. Get it from https://ollama.com/download/windows"
}
Write-Host "Setup finished."
