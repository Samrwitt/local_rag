# Bundled Ollama (commercial / one-click builds)

Place the Ollama binary here so Shelf can start local AI without a separate install:

- Linux: `vendor/ollama/ollama`
- Windows: `vendor/ollama/ollama.exe`

Shelf looks here first, then on `PATH`. On first launch it runs `ollama serve` if needed and
pulls `qwen2.5:3b` (configurable in Settings).

Download builds from https://ollama.com/download — do not commit the binary to git.
