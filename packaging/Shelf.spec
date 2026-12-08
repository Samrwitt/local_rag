# -*- mode: python ; coding: utf-8 -*-
# PyInstaller onedir spec for Shelf (run on the target OS — no cross-compile).
# Linux:  pyinstaller packaging/Shelf.spec
# Windows: same from PowerShell via scripts/build_windows.ps1

from pathlib import Path

from PyInstaller.utils.hooks import collect_all, collect_submodules

block_cipher = None
# SPECPATH is packaging/ when this file lives at packaging/Shelf.spec
ROOT = Path(SPECPATH).resolve().parent

datas = [
    (str(ROOT / "static"), "static"),
    (str(ROOT / "data" / "kb"), "data/kb"),
    (str(ROOT / "data" / "eval"), "data/eval"),
    (str(ROOT / ".env.example"), "."),
    (str(ROOT / "START_HERE.txt"), "."),
]
minilm = ROOT / "models" / "all-MiniLM-L6-v2"
if (minilm / "config.json").is_file():
    datas.append((str(minilm), "models/all-MiniLM-L6-v2"))

hiddenimports = list(collect_submodules("local_rag"))
binaries = []
for pkg in ("uvicorn", "fastapi", "starlette", "transformers", "torch", "PIL", "numpy"):
    try:
        pkg_datas, pkg_binaries, pkg_hidden = collect_all(pkg)
        datas += pkg_datas
        binaries += pkg_binaries
        hiddenimports += pkg_hidden
    except Exception:
        hiddenimports.append(pkg)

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
    excludes=[],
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
