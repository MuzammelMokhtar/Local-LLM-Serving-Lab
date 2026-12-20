# Starts the API and the web app in two windows.
$root = Split-Path $PSScriptRoot -Parent

Start-Process powershell -ArgumentList @(
  "-NoExit", "-Command",
  "cd '$root\server'; & '$root\.venv\Scripts\python.exe' -m uvicorn app.main:app --host 127.0.0.1 --port 8001"
)

Start-Sleep -Seconds 3

Start-Process powershell -ArgumentList @(
  "-NoExit", "-Command", "cd '$root\web'; npm run dev"
)

Write-Host "API      http://127.0.0.1:8001/docs"
Write-Host "Frontend http://localhost:3001"
