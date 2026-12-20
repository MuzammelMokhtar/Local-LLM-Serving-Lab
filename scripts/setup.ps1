# One-time setup on Windows. Run from the repository root in PowerShell.
#   powershell -ExecutionPolicy Bypass -File scripts\setup.ps1

$ErrorActionPreference = "Stop"

Write-Host "`n[1/4] Python virtual environment" -ForegroundColor Cyan
python -m venv .venv
& .\.venv\Scripts\python.exe -m pip install --upgrade pip

Write-Host "`n[2/4] PyTorch with CUDA 12.1 (about 2.5 GB)" -ForegroundColor Cyan
& .\.venv\Scripts\pip.exe install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121

Write-Host "`n[3/4] Remaining Python packages" -ForegroundColor Cyan
& .\.venv\Scripts\pip.exe install -r server\requirements.txt

Write-Host "`n[4/4] Frontend packages" -ForegroundColor Cyan
Push-Location web; npm install; Pop-Location

Write-Host "`nChecking CUDA:" -ForegroundColor Cyan
& .\.venv\Scripts\python.exe -c "import torch; print('cuda available:', torch.cuda.is_available()); print('device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"

Write-Host "`nSetup finished." -ForegroundColor Green
Write-Host "  Start everything:  powershell -ExecutionPolicy Bypass -File scripts\run.ps1"
Write-Host "  Optional fast paths (CUDA kernels, Rust load tester):"
Write-Host "                     powershell -ExecutionPolicy Bypass -File scripts\build-native.ps1"
