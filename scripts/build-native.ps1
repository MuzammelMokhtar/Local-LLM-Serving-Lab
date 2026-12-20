# Optional: build the CUDA extension and the Rust load generator.
# The project runs fine without either — this only turns on the fast paths.
#
# Run from an "x64 Native Tools Command Prompt for VS" so cl.exe is on PATH:
#   powershell -ExecutionPolicy Bypass -File scripts\build-native.ps1

$root = Split-Path $PSScriptRoot -Parent

Write-Host "`n[1/2] CUDA extension" -ForegroundColor Cyan
if (-not (Get-Command nvcc -ErrorAction SilentlyContinue)) {
  Write-Host "  nvcc not found. Install the CUDA Toolkit 12.x to enable custom kernels." -ForegroundColor Yellow
} elseif (-not (Get-Command cl -ErrorAction SilentlyContinue)) {
  Write-Host "  cl.exe not found. Install Visual Studio Build Tools (Desktop development with C++)," -ForegroundColor Yellow
  Write-Host "  then rerun this from an x64 Native Tools Command Prompt." -ForegroundColor Yellow
} else {
  Push-Location "$root\server"
  # Compiles on first call and caches; prints the fallback reason if it fails.
  & "$root\.venv\Scripts\python.exe" -c "from app.kernels import status, verify; import json; print(json.dumps(status(), indent=2)); print(json.dumps(verify(), indent=2))"
  Pop-Location
}

Write-Host "`n[2/2] Rust load generator" -ForegroundColor Cyan
if (-not (Get-Command cargo -ErrorAction SilentlyContinue)) {
  Write-Host "  cargo not found. Install Rust from https://rustup.rs to enable it." -ForegroundColor Yellow
} else {
  Push-Location "$root\rust\saturate-bench"
  cargo build --release
  Pop-Location
  Write-Host "  Built. Run it with the API up:" -ForegroundColor Green
  Write-Host "    .\rust\saturate-bench\target\release\saturate-bench.exe --concurrency 4 --requests 20"
}
