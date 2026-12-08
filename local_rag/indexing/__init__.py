"""Incremental indexing service, job worker, and filesystem watcher."""

from local_rag.indexing.service import plan_sync, run_job, sync_roots
from local_rag.indexing.watcher import start_watching, stop_watching, watched_roots, watchdog_available

__all__ = [
    "plan_sync",
    "run_job",
    "start_watching",
    "stop_watching",
    "sync_roots",
    "watched_roots",
    "watchdog_available",
]
