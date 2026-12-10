# -*- mode: python ; coding: utf-8 -*-
# PyInstaller onedir spec for Shelf (run on the target OS — no cross-compile).
# Linux:  pyinstaller packaging/Shelf.spec
# Windows: same from PowerShell via scripts/build_windows.ps1

from pathlib import Path

from PyInstaller.utils.hooks import collect_all, collect_submodules

block_cipher = None
# SPECPATH is packaging/ when this file lives at packaging/Shelf.spec
ROOT = Path(SPECPATH).resolve().parent


def _add_dir(datas_list, src: Path, dest: str) -> None:
    if src.is_dir():
        datas_list.append((str(src), dest))


def _add_file(datas_list, src: Path, dest: str) -> None:
    if src.is_file():
        datas_list.append((str(src), dest))


datas = []
_add_dir(datas, ROOT / "static", "static")
_add_dir(datas, ROOT / "data" / "kb", "data/kb")
_add_dir(datas, ROOT / "data" / "eval", "data/eval")
_add_file(datas, ROOT / ".env.example", ".")
_add_file(datas, ROOT / "START_HERE.txt", ".")

# Prefer light ONNX MiniLM; fall back to legacy HF folder if export missing.
onnx = ROOT / "models" / "all-MiniLM-L6-v2-onnx"
legacy = ROOT / "models" / "all-MiniLM-L6-v2"
if (onnx / "model.onnx").is_file() or (onnx / "model.int8.onnx").is_file():
    datas.append((str(onnx), "models/all-MiniLM-L6-v2-onnx"))
elif (legacy / "config.json").is_file():
    datas.append((str(legacy), "models/all-MiniLM-L6-v2"))

# Bundled multimodal AI (GGUF + Modelfile) — installed offline on first run.
ai_model = ROOT / "vendor" / "ai-model"
if (ai_model / "model.gguf").is_file():
    datas.append((str(ai_model), "vendor/ai-model"))

hiddenimports = list(collect_submodules("local_rag"))
binaries = []
for pkg in ("uvicorn", "fastapi", "starlette", "onnxruntime", "tokenizers", "PIL", "numpy"):
    try:
        pkg_datas, pkg_binaries, pkg_hidden = collect_all(pkg)
    except Exception:
        pkg_datas, pkg_binaries, pkg_hidden = [], [], [pkg]
    datas += pkg_datas
    binaries += pkg_binaries
    hiddenimports += pkg_hidden

hiddenimports += [
    "uvicorn.logging",
    "uvicorn.loops",
    "uvicorn.loops.auto",
    "uvicorn.protocols",
    "uvicorn.protocols.http",
    "uvicorn.protocols.http.auto",
    "uvicorn.protocols.websockets",
    "uvicorn.protocols.websockets.auto",
    "uvicorn.lifespan",
    "uvicorn.lifespan.on",
    "anyio._backends._asyncio",
]

a = Analysis(
    [str(ROOT / "packaging" / "freeze_entry.py")],
    pathex=[str(ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=sorted(set(hiddenimports)),
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "torch",
        "torchvision",
        "torchaudio",
        "transformers",
        "tensorflow",
        "jax",
        "jaxlib",
        "onnx",  # export-only
        "onnxscript",
        "pytest",
    ],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="Shelf",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,  # show first-run / error log window
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="Shelf",
)
