"""Interactive priority: pause/throttle background indexing while the user asks.

Indexing keeps running in the background but yields CPU/RAM and drops to a
single worker (or brief waits) so retrieval and answers stay responsive.
"""

from __future__ import annotations

import os
import threading
import time
from contextlib import contextmanager
from typing import Iterator

_lock = threading.RLock()
_interactive_depth = 0
_interactive_until = 0.0  # monotonic deadline after last ask
_HOLD_AFTER_S = float(os.environ.get("SHELF_INTERACTIVE_HOLD_S", "2.5"))


def begin_interactive(*, hold_s: float | None = None) -> None:
    """Mark that an interactive request (search/chat) is in flight."""
    global _interactive_depth, _interactive_until
    hold = _HOLD_AFTER_S if hold_s is None else float(hold_s)
    with _lock:
        _interactive_depth += 1
        _interactive_until = max(_interactive_until, time.monotonic() + max(0.0, hold))


def end_interactive(*, hold_s: float | None = None) -> None:
    """Release one interactive claim; keep a short hold so indexing ramps gently."""
    global _interactive_depth, _interactive_until
    hold = _HOLD_AFTER_S if hold_s is None else float(hold_s)
    with _lock:
        _interactive_depth = max(0, _interactive_depth - 1)
        _interactive_until = max(_interactive_until, time.monotonic() + max(0.0, hold))


@contextmanager
def interactive_session(*, hold_s: float | None = None) -> Iterator[None]:
    begin_interactive(hold_s=hold_s)
    try:
        yield
    finally:
        end_interactive(hold_s=hold_s)


def is_interactive() -> bool:
    with _lock:
        return _interactive_depth > 0 or time.monotonic() < _interactive_until


def wait_while_interactive(*, poll_s: float = 0.05, max_wait_s: float = 0.25) -> None:
    """Bounded yield preserves progress/cancellation during continuous chat."""
    deadline = time.monotonic() + max_wait_s
    while is_interactive() and time.monotonic() < deadline:
        time.sleep(poll_s)


def effective_process_workers(default: int) -> int:
    """Drop concurrency while the user is chatting."""
    if is_interactive():
        return 1
    return max(1, int(default))


def status() -> dict:
    with _lock:
        return {
            "interactive": is_interactive(),
            "depth": _interactive_depth,
            "hold_remaining_s": max(0.0, _interactive_until - time.monotonic()),
        }
