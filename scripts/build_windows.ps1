# Build a Windows one-click onedir app (PyInstaller). Must run on Windows.
# Usage (from repo root, in PowerShell):
#   .\scripts\build_windows.ps1
#   .\scripts\build_windows.ps1 -OutZip C:\temp\Shelf-windows.zip

param(
  [string]$OutZip = ""
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $Root

$Onnx = Join-Path $Root "models\all-MiniLM-L6-v2-onnx\model.onnx"
$OnnxInt8 = Join-Path $Root "models\all-MiniLM-L6-v2-onnx\model.int8.onnx"
if (-not ((Test-Path $Onnx) -or (Test-Path $OnnxInt8))) {
  Write-Host "ONNX MiniLM missing — exporting from Hugging Face snapshot…"
  & python -m pip install -q huggingface_hub onnxruntime onnx tokenizers "transformers>=4.40"
  & python -m pip install -q --index-url https://download.pytorch.org/whl/cpu torch
  $Legacy = Join-Path $Root "models\all-MiniLM-L6-v2\config.json"
  if (-not (Test-Path $Legacy)) {
    & python -c @"
from pathlib import Path
from huggingface_hub import snapshot_download
dest = Path(r'$Root') / 'models' / 'all-MiniLM-L6-v2'
dest.mkdir(parents=True, exist_ok=True)
snapshot_download('sentence-transformers/all-MiniLM-L6-v2', local_dir=str(dest), local_dir_use_symlinks=False)
assert (dest / 'config.json').is_file()
print('vendored', dest)
"@
  }
  & python (Join-Path $Root "scripts\export_minilm_onnx.py")
  if (-not ((Test-Path $Onnx) -or (Test-Path $OnnxInt8))) {
    Write-Error "Could not export ONNX MiniLM into models\all-MiniLM-L6-v2-onnx"
  }
}

$Py = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $Py)) {
  python -m venv (Join-Path $Root ".venv")
  $Py = Join-Path $Root ".venv\Scripts\python.exe"
}

& $Py -m pip install -q -U pip
& $Py -m pip install -q fastapi "uvicorn>=0.27" "pillow>=10" "numpy>=1.26" "watchdog>=4.0" `
  "onnxruntime>=1.17" "tokenizers>=0.15"
& $Py -m pip install -q pyinstaller
$env:PYTHONPATH = $Root
& $Py -c "import fastapi, uvicorn, onnxruntime, tokenizers, local_rag.server, local_rag.embedder"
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

# Bundle Ollama.exe next to the app when present (sellable one-click).
$OllamaExe = Join-Path $Root "vendor\ollama\ollama.exe"
$OllamaVendor = Join-Path $App "vendor\ollama"
if (Test-Path $OllamaExe) {
  New-Item -ItemType Directory -Force -Path $OllamaVendor | Out-Null
  Copy-Item -Force $OllamaExe (Join-Path $OllamaVendor "ollama.exe")
  Write-Host "Bundled Ollama → $OllamaVendor\ollama.exe"
} else {
  Write-Host "Warning: vendor\ollama\ollama.exe missing."
  Write-Host "  Download Ollama for Windows, then copy ollama.exe to vendor\ollama\ollama.exe and rebuild."
}

# Bundle multimodal GGUF so first-run needs no separate model download.
$AiSrc = Join-Path $Root "vendor\ai-model\model.gguf"
$AiDst = Join-Path $App "vendor\ai-model"
if (Test-Path $AiSrc) {
  New-Item -ItemType Directory -Force -Path $AiDst | Out-Null
  Copy-Item -Force $AiSrc (Join-Path $AiDst "model.gguf")
  foreach ($extra in @("mmproj.gguf", "Modelfile", "manifest.json")) {
    $p = Join-Path $Root "vendor\ai-model\$extra"
    if (Test-Path $p) { Copy-Item -Force $p (Join-Path $AiDst $extra) }
  }
  Write-Host "Bundled AI model → $AiDst"
} else {
  Write-Host "Warning: vendor\ai-model\model.gguf missing — run CI vendor step or scripts/vendor_ai_model.sh."
}

# Shortcut-friendly launcher next to the exe
@"
@echo off
cd /d "%~dp0"
start "" "%~dp0Shelf.exe" --browser
"@ | Set-Content -Encoding ASCII (Join-Path $App "Run-Shelf.bat")

if ([string]::IsNullOrWhiteSpace($OutZip)) {
  $Zip = Join-Path ([Environment]::GetFolderPath("Desktop")) "Shelf-windows.zip"
} else {
  $Zip = $OutZip
}
$zipDir = Split-Path -Parent $Zip
if ($zipDir -and -not (Test-Path $zipDir)) {
  New-Item -ItemType Directory -Force -Path $zipDir | Out-Null
}
if (Test-Path $Zip) { Remove-Item $Zip }
Compress-Archive -Path $App -DestinationPath $Zip

Write-Host "Done."
Write-Host "  App: $App"
Write-Host "  Zip: $Zip"
Write-Host "Tell strangers: unzip → double-click Shelf.exe or Run-Shelf.bat"
