#!/usr/bin/env python3
"""CI helper: download Qwen3.5-0.8B GGUF (+ mmproj) into vendor/ai-model for packaging."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "vendor" / "ai-model"
REPO = "unsloth/Qwen3.5-0.8B-GGUF"
# Q4_K_S is lighter for shipping; local verify used Q8 blobs — CI prefers Q4 for zip size.
FILES = {
    "Qwen3.5-0.8B-Q4_K_S.gguf": "model.gguf",
    "mmproj-F16.gguf": "mmproj.gguf",
}


def main() -> int:
    from huggingface_hub import hf_hub_download

    DEST.mkdir(parents=True, exist_ok=True)
    for remote, local in FILES.items():
        target = DEST / local
        if target.is_file() and target.stat().st_size > 1_000_000:
            print("exists", target, target.stat().st_size)
            continue
        print("downloading", remote)
        path = hf_hub_download(repo_id=REPO, filename=remote)
        shutil.copy2(path, target)
        print("saved", target, target.stat().st_size)

    mm = DEST / "mmproj.gguf"
    lines = ["FROM ./model.gguf"]
    if mm.is_file():
        lines.append("FROM ./mmproj.gguf")
    lines += [
        "PARAMETER temperature 0",
        "PARAMETER num_ctx 2048",
        "PARAMETER num_predict 384",
        "",
    ]
    (DEST / "Modelfile").write_text("\n".join(lines), encoding="utf-8")
    size = (DEST / "model.gguf").stat().st_size
    if mm.is_file():
        size += mm.stat().st_size
    meta = {
        "name": "qwen3.5:0.8b",
        "label": "Qwen3.5 0.8B (bundled)",
        "size_bytes": size,
        "quant": "Q4_K_S",
        "repo": REPO,
    }
    (DEST / "manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("ready", meta)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
