# Bundled Ollama (required for sellable one-click)

Shelf looks here first for local AI:

| OS | File |
|---|---|
| Linux | `vendor/ollama/ollama` |
| Windows | `vendor/ollama/ollama.exe` |

## Linux (this machine)

```bash
./scripts/vendor_ollama.sh
```

That copies your installed `ollama` into this folder. `build_linux.sh` and `build_share_zip.sh` ship it automatically.

## Windows

1. Install Ollama from https://ollama.com/download  
2. Copy `ollama.exe` (usually under `C:\Users\<you>\AppData\Local\Programs\Ollama\`) to:

```
vendor\ollama\ollama.exe
```

3. Run `.\scripts\build_windows.ps1`

Do not commit the binary to git (gitignored). Rebuild the share / frozen zip after vendoring.
