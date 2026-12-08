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

## Gemini for strangers

- Local answers always work.
- In the app: **Settings** → paste **their** Gemini key (stored under `~/.config/shelf/` or `%APPDATA%\Shelf`, never in the zip).
- Developers can still use `.env` / `GEMINI_API_KEY`.

## Release check

```bash
PYTHONPATH=. python3 -m local_rag file-eval
```

## Notes

- Trash / clear in the app wipes the search cache only — never their real files.
- Prefer the build scripts over hand-zipping the project folder.
