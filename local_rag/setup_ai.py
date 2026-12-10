"""First-run local AI setup: install bundled Ollama model without a network pull.

Ship weights under ``vendor/ai-model/`` (GGUF + Modelfile, or an Ollama models
tree). On launch, copy/import into a writable ``data/ollama-models`` store and
register the model. Progress is exposed for the UI so unzip → open feels alive.
"""

from __future__ import annotations

import json
import os
import shutil
import threading
import time
from pathlib import Path
from typing import Callable

from local_rag.settings import ROOT

ProgressCb = Callable[[dict], None]

# Bundled layout (preferred):
#   vendor/ai-model/model.gguf
#   vendor/ai-model/Modelfile          (FROM ./model.gguf …)
#   vendor/ai-model/manifest.json      (optional: name, size_bytes, label)
#
# Alternate (Ollama native tree snapshot):
#   vendor/ai-model/ollama/blobs/…
#   vendor/ai-model/ollama/manifests/…

DEFAULT_BUNDLED_NAME = "qwen3.5:0.8b"
_lock = threading.Lock()
_state: dict = {
    "phase": "idle",  # idle | copying | creating | ready | missing | error
    "message": "",
    "percent": 0,
    "bytes_done": 0,
    "bytes_total": 0,
    "model": DEFAULT_BUNDLED_NAME,
    "error": None,
    "updated_at": 0.0,
}


def _set(**kwargs) -> dict:
    with _lock:
        _state.update(kwargs)
        _state["updated_at"] = time.time()
        return dict(_state)


def get_setup_status() -> dict:
    with _lock:
        return dict(_state)


def bundled_model_dir() -> Path | None:
    candidates = [
        ROOT / "vendor" / "ai-model",
        ROOT / "models" / "ai-model",
    ]
    if getattr(__import__("sys"), "frozen", False):
        exe = Path(__import__("sys").executable).resolve().parent
        candidates = [
            exe / "vendor" / "ai-model",
            exe / "_internal" / "vendor" / "ai-model",
            exe / "models" / "ai-model",
        ] + candidates
    for path in candidates:
        if path.is_dir() and (
            (path / "model.gguf").is_file()
            or (path / "Modelfile").is_file()
            or (path / "ollama" / "blobs").is_dir()
        ):
            return path
    return None


def writable_models_home() -> Path:
    """User-writable Ollama models root next to Shelf data (not ~/.ollama)."""
    dest = ROOT / "data" / "ollama-models"
    if getattr(__import__("sys"), "frozen", False):
        dest = Path(__import__("sys").executable).resolve().parent / "data" / "ollama-models"
    dest.mkdir(parents=True, exist_ok=True)
    return dest


def _manifest_meta(bundle: Path) -> dict:
    meta_path = bundle / "manifest.json"
    if meta_path.is_file():
        try:
            return json.loads(meta_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass
    gguf = bundle / "model.gguf"
    size = gguf.stat().st_size if gguf.is_file() else 0
    return {
        "name": os.environ.get("SHELF_LOCAL_AI_MODEL", DEFAULT_BUNDLED_NAME),
        "label": "Local AI model",
        "size_bytes": size,
    }


def _copy_with_progress(src: Path, dst: Path, *, total_hint: int, done_base: int, on_progress: ProgressCb | None) -> int:
    dst.parent.mkdir(parents=True, exist_ok=True)
    chunk = 1024 * 1024
    copied = 0
    size = src.stat().st_size
    with src.open("rb") as inf, dst.open("wb") as out:
        while True:
            buf = inf.read(chunk)
            if not buf:
                break
            out.write(buf)
            copied += len(buf)
            if on_progress and size:
                overall = done_base + copied
                pct = int(100 * overall / max(total_hint, 1))
                _set(
                    phase="copying",
                    message=f"Installing {src.name}…",
                    percent=min(99, pct),
                    bytes_done=overall,
                    bytes_total=total_hint,
                )
                on_progress(get_setup_status())
    return copied


def import_ollama_tree(bundle: Path, dest: Path, on_progress: ProgressCb | None = None) -> None:
    src_root = bundle / "ollama"
    files: list[Path] = []
    for path in src_root.rglob("*"):
        if path.is_file():
            files.append(path)
    total = sum(p.stat().st_size for p in files) or 1
    done = 0
    for path in files:
        rel = path.relative_to(src_root)
        target = dest / rel
        done += _copy_with_progress(path, target, total_hint=total, done_base=done, on_progress=on_progress)


def create_from_gguf(
    bundle: Path,
    *,
    model_name: str,
    binary: str,
    on_progress: ProgressCb | None = None,
) -> dict:
    """Register bundled GGUF via ``ollama create`` (offline)."""
    import subprocess

    gguf = bundle / "model.gguf"
    modelfile = bundle / "Modelfile"
    if not gguf.is_file():
        return {"ok": False, "error": "bundled model.gguf missing"}
    if not modelfile.is_file():
        lines = ["FROM ./model.gguf"]
        if (bundle / "mmproj.gguf").is_file():
            lines.append("FROM ./mmproj.gguf")
        lines += [
            "PARAMETER temperature 0",
            "PARAMETER num_ctx 2048",
            "PARAMETER num_predict 384",
            "",
        ]
        modelfile.write_text("\n".join(lines), encoding="utf-8")
    _set(phase="creating", message="Registering local AI model…", percent=90)
    if on_progress:
        on_progress(get_setup_status())
    env = os.environ.copy()
    env["OLLAMA_MODELS"] = str(writable_models_home())
    host = (os.environ.get("SHELF_OLLAMA_HOST") or os.environ.get("OLLAMA_HOST") or "").strip()
    if host:
        env["OLLAMA_HOST"] = host
    try:
        proc = subprocess.run(
            [binary, "create", model_name, "-f", str(modelfile)],
            cwd=str(bundle),
            capture_output=True,
            text=True,
            timeout=3600,
            env=env,
            check=False,
        )
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": str(exc)}
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "create failed").strip().splitlines()
        return {"ok": False, "error": err[-1] if err else "create failed"}
    return {"ok": True, "model": model_name}


def ensure_bundled_model(
    *,
    pull_if_missing: bool = False,
    on_progress: ProgressCb | None = None,
) -> dict:
    """Install bundled model if present; optionally fall back to network pull.

    Default for shipped apps: ``pull_if_missing=False`` so first-run never hangs
    on a separate download when the zip already contains the weights.
    """
    from local_rag.ollama import (
        ensure_runtime,
        find_ollama_binary,
        model_present,
        probe_ollama,
        start_ollama_serve,
    )

    meta = {}
    bundle = bundled_model_dir()
    if bundle:
        meta = _manifest_meta(bundle)
    model_name = str(meta.get("name") or os.environ.get("SHELF_LOCAL_AI_MODEL") or DEFAULT_BUNDLED_NAME)
    _set(phase="idle", model=model_name, error=None, message="Checking local AI…", percent=0)

    # Point Ollama at Shelf's writable store so bundled import sticks.
    models_home = writable_models_home()
    os.environ.setdefault("OLLAMA_MODELS", str(models_home))

    binary = find_ollama_binary()
    if not binary:
        return _set(
            phase="missing",
            message="Local AI runtime is missing from this install.",
            error="ollama_not_bundled",
            percent=0,
        )

    if not probe_ollama().get("reachable"):
        _set(phase="creating", message="Starting local AI…", percent=5)
        if on_progress:
            on_progress(get_setup_status())
        start_ollama_serve(binary)

    probe = probe_ollama()
    if model_present(probe.get("models") or [], model_name):
        return _set(phase="ready", message="Local AI ready", percent=100, model_ready=True)

    if not bundle:
        if pull_if_missing:
            _set(phase="creating", message=f"Downloading {model_name} (first time)…", percent=10)
            if on_progress:
                on_progress(get_setup_status())
            result = ensure_runtime(model=model_name, pull_if_missing=True)
            ok = bool(result.get("model_ready"))
            return _set(
                phase="ready" if ok else "error",
                message=result.get("message") or ("ready" if ok else "download failed"),
                percent=100 if ok else 0,
                error=None if ok else result.get("error"),
            )
        return _set(
            phase="missing",
            message="This Shelf build has no bundled AI model.",
            error="model_not_bundled",
            percent=0,
        )

    total = int(meta.get("size_bytes") or 0)
    _set(
        phase="copying",
        message="Installing bundled AI model…",
        percent=5,
        bytes_total=total,
        bytes_done=0,
    )
    if on_progress:
        on_progress(get_setup_status())

    try:
        if (bundle / "ollama" / "blobs").is_dir():
            import_ollama_tree(bundle, models_home, on_progress=on_progress)
            # After copying native tree, tags should list the model once server sees OLLAMA_MODELS.
            # Restart serve so it rescans manifests.
            start_ollama_serve(binary)
            probe = probe_ollama()
            ok = model_present(probe.get("models") or [], model_name)
            return _set(
                phase="ready" if ok else "error",
                message="Local AI ready" if ok else "Bundled model copied but not listed",
                percent=100 if ok else 50,
                error=None if ok else "model_missing_after_import",
            )

        created = create_from_gguf(bundle, model_name=model_name, binary=binary, on_progress=on_progress)
        if not created.get("ok"):
            return _set(phase="error", message=created.get("error"), error=created.get("error"), percent=0)
        return _set(phase="ready", message="Local AI ready", percent=100, model=model_name)
    except Exception as exc:  # noqa: BLE001
        return _set(phase="error", message=str(exc), error=str(exc), percent=0)


def ensure_bundled_model_async(**kwargs) -> None:
    def run():
        try:
            ensure_bundled_model(**kwargs)
        except Exception as exc:  # noqa: BLE001
            _set(phase="error", message=str(exc), error=str(exc))

    threading.Thread(target=run, daemon=True).start()
