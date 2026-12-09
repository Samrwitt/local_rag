"""Filesystem monitoring via Watchdog — create/modify/move/delete → sync queue."""

from __future__ import annotations

import threading
import time
from pathlib import Path

_observer = None
_lock = threading.Lock()
_watched: dict[str, object] = {}
_debounce_s = 2.0
_pending_roots: set[str] = set()
_debounce_thread: threading.Thread | None = None
_on_event = None
_enabled = False


def watchdog_available() -> bool:
    try:
        import watchdog  # noqa: F401

        return True
    except ImportError:
        return False


def _flush_pending() -> None:
    global _pending_roots
    while True:
        time.sleep(_debounce_s)
        with _lock:
            roots = list(_pending_roots)
            _pending_roots.clear()
        if not roots:
            continue
        try:
            from local_rag.indexing.service import sync_roots

            def emit(msg: str) -> None:
                if _on_event:
                    _on_event(msg)

            emit(f"Watchdog sync for {len(roots)} root(s)")
            sync_roots(roots, on_event=emit, hard_delete=False)
        except Exception as exc:
            if _on_event:
                _on_event(f"Watchdog sync failed: {exc}")


def _schedule(root: str) -> None:
    with _lock:
        _pending_roots.add(root)


def start_watching(roots: list[Path | str], *, on_event=None) -> dict:
    """Start recursive watches. Soft-fails if watchdog is not installed."""
    global _observer, _on_event, _debounce_thread, _enabled
    _on_event = on_event
    if not watchdog_available():
        msg = "Watchdog not installed — install with: pip install watchdog"
        if on_event:
            on_event(msg)
        return {"ok": False, "error": msg, "watching": []}

    from watchdog.events import FileSystemEventHandler
    from watchdog.observers import Observer

    class Handler(FileSystemEventHandler):
        def __init__(self, root: str):
            self.root = root

        def on_any_event(self, event):
            if getattr(event, "is_directory", False) and event.event_type == "modified":
                return
            _schedule(self.root)

    with _lock:
        if _observer is None:
            _observer = Observer()
            _observer.daemon = True
            _observer.start()
            _enabled = True
        if _debounce_thread is None or not _debounce_thread.is_alive():
            _debounce_thread = threading.Thread(target=_flush_pending, daemon=True)
            _debounce_thread.start()

        watching = []
        for raw in roots:
            root = str(Path(raw).expanduser().resolve())
            if root in _watched:
                watching.append(root)
                continue
            if not Path(root).is_dir():
                continue
            handler = Handler(root)
            _observer.schedule(handler, root, recursive=True)
            _watched[root] = handler
            watching.append(root)
            # Reconcile changes missed while Shelf was closed.
            _schedule(root)
            if on_event:
                on_event(f"Watching {root}")
    return {"ok": True, "watching": watching}


def stop_watching(root: str | None = None) -> None:
    global _observer, _enabled
    with _lock:
        if _observer is None:
            return
        if root is None:
            _observer.stop()
            _observer.join(timeout=5)
            _observer = None
            _watched.clear()
            _enabled = False
            return
        # Observer doesn't easily unschedules by path across versions — restart without it.
        keep = [Path(r) for r in _watched if r != str(Path(root).expanduser().resolve())]
        _observer.stop()
        _observer.join(timeout=5)
        _observer = None
        _watched.clear()
        _enabled = False
    if keep:
        start_watching(keep, on_event=_on_event)


def watched_roots() -> list[str]:
    with _lock:
        return list(_watched)
