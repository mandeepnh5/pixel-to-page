# Start the web UI and the API at http://localhost:7860
#   powershell -ExecutionPolicy Bypass -File scripts\serve.ps1
param([int]$Port = 7860)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
Write-Host "PixelToPage: http://localhost:$Port   API docs: http://localhost:$Port/docs"
& .\.venv\Scripts\python.exe -m uvicorn pixeltopage.server.app:app --host 127.0.0.1 --port $Port
exit $LASTEXITCODE
