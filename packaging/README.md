# Shipping Shelf to another PC

Shelf runs **on their computer** and only sees **their** files.

## Do not ship

- Your `.env` (secrets / Gemini key)
- Your `data/index.sqlite` (personal search index)
- Anything under `~/.config/shelf/` (their machine gets its own settings)

`scripts/build_share_zip.sh` and the PyInstaller builders strip these automatically.

## Easiest share: source zip (Python required once)

```bash
./scripts/vendor_minilm.sh          # once — bundles MiniLM for offline search
./scripts/build_share_zip.sh
```

Writes:

- `~/Desktop/Shelf/` — ready folder  
- `~/Desktop/Shelf-app.zip` — what to send  

First run still needs network for `pip` / torch. Search itself does **not** need Hugging Face if `models/all-MiniLM-L6-v2` is in the zip.

## One-click apps (no system Python)

PyInstaller **cannot cross-compile**. Build on each OS.

### Linux (this machine)

```bash
./scripts/vendor_minilm.sh
./scripts/build_linux.sh
```

Produces `dist/Shelf/` and `~/Desktop/Shelf-linux.zip`.
Strangers unzip → double-click `Shelf` or `Shelf.desktop`.

### Windows (must run on Windows)

```powershell
# After copying a vendored models\all-MiniLM-L6-v2 onto that machine:
.\scripts\build_windows.ps1
```

Produces `dist\Shelf\` and `Desktop\Shelf-windows.zip`.
Strangers unzip → double-click `Shelf.exe` or `Run-Shelf.bat`.

## Local AI (required for full answers)

Shelf expects **Ollama** as the built-in answer engine (not optional in the product story).

1. Put the Ollama binary in `vendor/ollama/` (`ollama` / `ollama.exe`) for one-click builds, **or** tell clients to install from https://ollama.com/download once.
2. On launch Shelf starts Ollama if needed and pulls `qwen2.5:3b` the first time.
3. Settings → **Set up / repair AI** re-runs that flow.
4. Cloud Gemini stays under Advanced only — not the default pitch.

## Release check

```bash
PYTHONPATH=. python3 -m local_rag file-eval
```

## Notes

- Trash / clear in the app wipes the search cache only — never their real files.
- Prefer the build scripts over hand-zipping the project folder.
