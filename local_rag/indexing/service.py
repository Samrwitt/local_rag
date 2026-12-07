"""Incremental new/modified/moved/deleted sync over watched roots."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from local_rag.crawl import discover
from local_rag.ops.limits import DEFAULT_MAX_FILE_BYTES, DEFAULT_MAX_FILES, EXTRACTOR_REV
from local_rag.pipeline import _index_one, content_hash, fingerprint
from local_rag.settings import MODEL_ID
from local_rag import store


@dataclass
class SyncPlan:
    new: list[Path] = field(default_factory=list)
    modified: list[Path] = field(default_factory=list)
    moved: list[tuple[str, Path]] = field(default_factory=list)  # (old_path, new_path)
    deleted: list[str] = field(default_factory=list)
    unchanged: int = 0


def plan_sync(
    roots: list[Path | str],
    *,
    max_files: int = DEFAULT_MAX_FILES,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
    on_event=None,
) -> SyncPlan:
    """Diff filesystem discovery against the SQLite index."""

    def emit(msg: str) -> None:
        if on_event:
            on_event(msg)

    discovered: list[Path] = []
    for root in roots:
        result = discover(
            root,
            max_files=max(0, max_files - len(discovered)),
            max_file_bytes=max_file_bytes,
            on_event=on_event,
        )
        discovered.extend(result.files)
        if len(discovered) >= max_files:
            break

    indexed: dict[str, dict] = {}
    by_hash: dict[str, list[str]] = {}
    with store.connect() as conn:
        for row in conn.execute(
            "SELECT path, fingerprint, content_hash, status FROM files"
        ).fetchall():
            indexed[row["path"]] = dict(row)
            ch = row["content_hash"]
            if ch:
                by_hash.setdefault(ch, []).append(row["path"])

    plan = SyncPlan()
    seen_paths: set[str] = set()
    claimed_old: set[str] = set()

    for path in discovered:
        key = str(path)
        seen_paths.add(key)
        try:
            fp = fingerprint(path)
            ch = content_hash(path)
        except OSError as exc:
            emit(f"Unreadable {path.name}: {exc}")
            continue
        existing = indexed.get(key)
        if existing and existing.get("fingerprint") == fp:
            plan.unchanged += 1
            continue
        # Moved: same content hash, new path not yet indexed, old path missing on disk.
        if not existing and ch:
            moved_from = None
            for old in by_hash.get(ch, []):
                if old in seen_paths or old in claimed_old:
                    continue
                if not Path(old).exists():
                    moved_from = old
                    break
            if moved_from:
                plan.moved.append((moved_from, path))
                claimed_old.add(moved_from)
                continue
        if existing:
            plan.modified.append(path)
        else:
            plan.new.append(path)

    root_prefixes = []
    for root in roots:
        try:
            root_prefixes.append(str(Path(root).expanduser().resolve()) + "/")
        except OSError:
            continue
    for path, meta in indexed.items():
        if path in seen_paths or path in claimed_old:
            continue
        if meta.get("status") == "missing":
            continue
        if any(path.startswith(prefix) for prefix in root_prefixes):
            plan.deleted.append(path)

    emit(
        f"Sync plan: new={len(plan.new)} modified={len(plan.modified)} "
        f"moved={len(plan.moved)} deleted={len(plan.deleted)} unchanged={plan.unchanged}"
    )
    return plan


def apply_plan(plan: SyncPlan, *, on_event=None, should_cancel=None, hard_delete: bool = False) -> dict:
    def emit(msg: str) -> None:
        if on_event:
            on_event(msg)

    def cancelled() -> bool:
        return bool(should_cancel and should_cancel())

    indexed = failed = moved_n = deleted_n = 0

    for old, new_path in plan.moved:
        if cancelled():
            break
        try:
            if store.move_file_path(old, str(new_path), name=new_path.name):
                fp = fingerprint(new_path)
                st = new_path.stat()
                with store.connect() as conn:
                    conn.execute(
                        "UPDATE files SET fingerprint = ?, size = ?, mtime_ns = ?, status = 'active' WHERE path = ?",
                        (fp, st.st_size, st.st_mtime_ns, str(new_path)),
                    )
                    conn.commit()
                moved_n += 1
                emit(f"Moved index entry → {new_path.name}")
            else:
                plan.new.append(new_path)
        except Exception as exc:
            failed += 1
            emit(f"Move failed {new_path.name}: {exc}")

    for path in [*plan.new, *plan.modified]:
        if cancelled():
            break
        emit(f"Reading {path.name}")
        try:
            _index_one(path, fingerprint(path))
            indexed += 1
        except Exception as exc:
            failed += 1
            emit(f"Failed {path.name}: {exc}")

    for path in plan.deleted:
        if cancelled():
            break
        if hard_delete:
            with store.connect() as conn:
                conn.execute("DELETE FROM chunks WHERE path = ?", (path,))
                conn.execute("DELETE FROM files WHERE path = ?", (path,))
                conn.execute("DELETE FROM chunks_fts WHERE path = ?", (path,))
                conn.commit()
        else:
            store.mark_file_status(path, "missing")
        deleted_n += 1

    if indexed or failed or moved_n or (hard_delete and deleted_n):
        from local_rag.vector_index import invalidate

        invalidate()

    return {
        "mode": "sync",
        "indexed": indexed,
        "moved": moved_n,
        "deleted": deleted_n,
        "unchanged": plan.unchanged,
        "failed": failed,
        "cancelled": cancelled(),
        "extractor_rev": EXTRACTOR_REV,
        "model": MODEL_ID,
    }


def sync_roots(
    roots: list[Path | str],
    *,
    max_files: int = DEFAULT_MAX_FILES,
    on_event=None,
    should_cancel=None,
    enqueue: bool = False,
    hard_delete: bool = True,
) -> dict:
    """Plan + apply incremental sync. Optionally persist a jobs row."""
    if enqueue:
        job_id = store.enqueue_job("sync_roots", {"roots": [str(r) for r in roots], "max_files": max_files})
        if on_event:
            on_event(f"Enqueued sync job #{job_id}")
    plan = plan_sync(roots, max_files=max_files, on_event=on_event)
    return apply_plan(plan, on_event=on_event, should_cancel=should_cancel, hard_delete=hard_delete)


def run_job(job_id: int | None = None, *, on_event=None, should_cancel=None) -> dict:
    """Pull one jobs-table row and execute it."""
    if job_id is not None:
        jobs = [j for j in store.list_jobs(200) if j["id"] == job_id]
        job = jobs[0] if jobs else None
    else:
        job = store.next_job()
    if not job:
        return {"ok": False, "error": "no pending job"}
    store.update_job(job["id"], state="running", bump_attempts=True)
    try:
        payload = job.get("payload") or {}
        if job["type"] in {"sync_roots", "index_folder"}:
            roots = payload.get("roots") or ([payload["root"]] if payload.get("root") else [])
            stats = sync_roots(
                roots,
                max_files=int(payload.get("max_files") or DEFAULT_MAX_FILES),
                on_event=on_event,
                should_cancel=should_cancel,
                hard_delete=bool(payload.get("purge_missing", True)),
            )
        elif job["type"] == "index_paths":
            from local_rag.pipeline import index_paths

            stats = index_paths(payload.get("paths") or [], on_event=on_event, should_cancel=should_cancel)
        else:
            raise ValueError(f"Unknown job type: {job['type']}")
        state = "cancelled" if stats.get("cancelled") else "done"
        store.update_job(job["id"], state=state, error="")
        return {"ok": True, "job_id": job["id"], "stats": stats}
    except Exception as exc:
        store.update_job(job["id"], state="error", error=str(exc))
        return {"ok": False, "job_id": job["id"], "error": str(exc)}
