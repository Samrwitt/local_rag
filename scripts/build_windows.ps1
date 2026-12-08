# Build a Windows one-click onedir app (PyInstaller). Must run on Windows.
# Usage (from repo root, in PowerShell):
#   .\scripts\build_windows.ps1

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $Root

$Minilm = Join-Path $Root "models\all-MiniLM-L6-v2\config.json"
if (-not (Test-Path $Minilm)) {
  Write-Host "MiniLM not vendored. On a machine with the HF cache, run scripts/vendor_minilm.sh first,"
  Write-Host "or copy models/all-MiniLM-L6-v2 into this repo before building."
  exit 1
}

$Py = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $Py)) {
  python -m venv (Join-Path $Root ".venv")
  $Py = Join-Path $Root ".venv\Scripts\python.exe"
}

& $Py -m pip install -q -U pip
& $Py -m pip install -q fastapi "uvicorn>=0.27" "pillow>=10" "numpy>=1.26" "watchdog>=4.0" "transformers>=4.40"
# CPU wheel keeps the stranger app smaller than a CUDA torch build.
& $Py -m pip install -q --index-url https://download.pytorch.org/whl/cpu torch
& $Py -m pip install -q pyinstaller
& $Py -c "import fastapi, uvicorn, torch, transformers, local_rag.server"
& $Py -m PyInstaller --noconfirm --clean (Join-Path $Root "packaging\Shelf.spec")

$App = Join-Path $Root "dist\Shelf"
$Exe = Join-Path $App "Shelf.exe"
if (-not (Test-Path $Exe)) {
  Write-Error "Build failed: $Exe missing"
}

New-Item -ItemType Directory -Force -Path (Join-Path $App "data") | Out-Null
"" | Set-Content -Path (Join-Path $App "data\selected_files.txt")
Remove-Item -ErrorAction SilentlyContinue (Join-Path $App "data\index.sqlite*")
Remove-Item -ErrorAction SilentlyContinue (Join-Path $App ".env")
Copy-Item -Force (Join-Path $Root ".env.example") (Join-Path $App ".env.example")
Copy-Item -Force (Join-Path $Root "START_HERE.txt") (Join-Path $App "START_HERE.txt")

# Shortcut-friendly launcher next to the exe
@"
@echo off
cd /d "%~dp0"
start "" "%~dp0Shelf.exe" --browser
"@ | Set-Content -Encoding ASCII (Join-Path $App "Run-Shelf.bat")

$Zip = Join-Path ([Environment]::GetFolderPath("Desktop")) "Shelf-windows.zip"
if (Test-Path $Zip) { Remove-Item $Zip }
Compress-Archive -Path $App -DestinationPath $Zip

Write-Host "Done."
Write-Host "  App: $App"
Write-Host "  Zip: $Zip"
Write-Host "Tell strangers: unzip → double-click Shelf.exe or Run-Shelf.bat"
