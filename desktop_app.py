#!/usr/bin/env python3
"""Shelf desktop launcher — starts the local server and opens a window.

Usage:
  python3 desktop_app.py
  python3 desktop_app.py --browser   # open system browser instead of a window
"""

from __future__ import annotations

import argparse
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if getattr(sys, "frozen", False):
    ROOT = Path(sys.executable).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
# Dev layout: package lives next to desktop_app.py
_pkg = Path(__file__).resolve().parent if not getattr(sys, "frozen", False) else ROOT
if str(_pkg) not in sys.path:
    sys.path.insert(0, str(_pkg))

from local_rag.envload import load_dotenv

load_dotenv()


def _port_free(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.4)
        return sock.connect_ex((host, port)) != 0


def _wait_ready(url: str, timeout: float = 60.0) -> bool:
    import urllib.request

    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=1.5) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(0.4)
    return False


def _start_server_frozen(host: str, port: int):
    """In-process uvicorn when running as a PyInstaller binary."""
    import uvicorn
    from local_rag.server import app

    config = uvicorn.Config(app, host=host, port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    return server, thread


def _start_server_subprocess(host: str, port: int):
    proc = subprocess.Popen(
        [sys.executable, "-m", "local_rag", "serve", "--host", host, "--port", str(port)],
        cwd=str(ROOT),
    )
    return proc


def main() -> int:
    parser = argparse.ArgumentParser(description="Launch Shelf as a desktop app")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--browser", action="store_true", help="Use the system browser")
    parser.add_argument("--no-window", action="store_true", help="Only start the server")
    args = parser.parse_args()

    host, port = args.host, args.port
    url = f"http://{host}:{port}/"
    frozen = getattr(sys, "frozen", False)

    # Local AI is a core product path — prefer bundled weights (no network pull).
    try:
        from local_rag.ollama import DEFAULT_MODEL, ensure_runtime_async, find_ollama_binary
        from local_rag.setup_ai import bundled_model_dir, ensure_bundled_model_async
        from local_rag.user_settings import get_settings

        prefs = get_settings()
        binary = find_ollama_binary()
        if binary:
            print(f"Local AI: using Ollama at {binary}")
        else:
            print("Local AI: Ollama not found yet — install from https://ollama.com/download")
        if bundled_model_dir():
            print("Local AI: installing bundled model (offline)…")
            ensure_bundled_model_async(pull_if_missing=False)
        else:
            ensure_runtime_async(
                model=prefs.get("ollama_model") or DEFAULT_MODEL,
                base_url=prefs.get("ollama_base_url"),
                pull_if_missing=True,
            )
    except Exception as exc:  # noqa: BLE001
        print(f"Local AI setup note: {exc}")

    own_server = False
    proc = None
    server = None
    if _port_free(host, port):
        own_server = True
        print(f"Starting Shelf on {url}")
        if frozen:
            server, _thread = _start_server_frozen(host, port)
        else:
            proc = _start_server_subprocess(host, port)
        if not _wait_ready(url):
            print("Server did not become ready in time.", file=sys.stderr)
            if proc:
                proc.terminate()
            return 1
    else:
        print(f"Using existing Shelf server at {url}")

    if args.no_window:
        if proc:
            try:
                proc.wait()
            except KeyboardInterrupt:
                proc.terminate()
        elif server:
            try:
                while True:
                    time.sleep(1)
            except KeyboardInterrupt:
                server.should_exit = True
        return 0

    use_browser = args.browser or frozen  # frozen default: browser (no pywebview ship)

    if use_browser:
        webbrowser.open(url)
        print("Opened in your browser. Press Ctrl+C to stop.")
        try:
            if proc:
                proc.wait()
            else:
                while True:
                    time.sleep(1)
        except KeyboardInterrupt:
            pass
        finally:
            if proc:
                proc.terminate()
            if server:
                server.should_exit = True
        return 0

    # Prefer a native window via pywebview when available.
    try:
        import webview  # type: ignore
    except ImportError:
        print("pywebview not installed — opening the system browser instead.")
        print("Optional: pip install pywebview")
        webbrowser.open(url)
        try:
            if proc:
                proc.wait()
            else:
                while True:
                    time.sleep(1)
        except KeyboardInterrupt:
            pass
        finally:
            if proc:
                proc.terminate()
            if server:
                server.should_exit = True
        return 0

    window = webview.create_window("Shelf", url, width=1100, height=780)

    def _on_closed():
        if proc and own_server:
            proc.terminate()
        if server and own_server:
            server.should_exit = True

    try:
        window.events.closed += _on_closed
    except Exception:
        pass
    webview.start()
    if proc and own_server:
        proc.terminate()
    if server and own_server:
        server.should_exit = True
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
