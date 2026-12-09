"""Incremental new/modified/moved/deleted sync over watched roots."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from local_rag.crawl import discover
from local_rag.hashing import confirm_duplicate, sample_content_hash
from local_rag.indexing.absence import confirm_path_absent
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
    incomplete: bool = False
    errors: list[str] = field(default_factory=list)
    # Paths that looked missing but could not be confirmed (permissions, etc.).
    unverified_absent: list[tuple[str, str]] = field(default_factory=list)


def plan_sync(
    roots: list[Path | str],
    *,
    max_files: int | None = DEFAULT_MAX_FILES,
    max_file_bytes: int | None = DEFAULT_MAX_FILE_BYTES,
    on_event=None,
    should_cancel=None,
) -> SyncPlan:
    """Diff filesystem discovery against the SQLite index.

    Incomplete scans never produce deletion candidates.
    """
    _ = max_file_bytes  # discovery is not size-gated

    def emit(msg: str) -> None:
        if on_event:
            on_event(msg)

    discovered: list[Path] = []
    incomplete = False
    errors: list[str] = []
    remaining = max_files
    for root in roots:
        kwargs = {
            "include_unsupported": True,
            "on_event": on_event,
            "should_cancel": should_cancel,
        }
        if remaining is not None:
            kwargs["max_files"] = remaining
        result = discover(root, **kwargs)
        errors.extend(result.errors)
        if result.incomplete or result.truncated:
            incomplete = True
        for item in result.files:
            if item.error:
                errors.append(f"{item.path}: {item.error}")
                continue
            discovered.append(item.path)
        if remaining is not None:
            remaining = max(0, remaining - len(result.files))
            if remaining <= 0:
                incomplete = True
                break

    indexed: dict[str, dict] = {}
    by_hash: dict[str, list[str]] = {}
    with store.connect() as conn:
        for row in conn.execute(
            "SELECT path, fingerprint, content_hash, status, size, mtime_ns, inode FROM files"
        ).fetchall():
            indexed[row["path"]] = dict(row)
            ch = row["content_hash"]
            if ch:
                by_hash.setdefault(ch, []).append(row["path"])

    plan = SyncPlan(incomplete=incomplete, errors=errors)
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
        # Moved / renamed: same sample hash, old path gone, confirm with full hash when possible.
        if not existing and ch:
            moved_from = None
            for old in by_hash.get(ch, []):
                if old in seen_paths or old in claimed_old:
                    continue
                old_path = Path(old)
                if old_path.exists():
                    continue
                # Candidate — verify when the missing path's hash is only a sample match
                # by checking size continuity; full confirm uses a live duplicate if any.
                siblings = [p for p in by_hash.get(ch, []) if Path(p).exists() and p != key]
                if siblings:
                    try:
                        if not confirm_duplicate(path, Path(siblings[0])):
                            continue
                    except OSError:
                        continue
                moved_from = old
                break
            if moved_from:
                plan.moved.append((moved_from, path))
                claimed_old.add(moved_from)
                continue
            # Also try inode+size match for renames on same volume.
            try:
                st = path.stat()
                inode = int(getattr(st, "st_ino", 0) or 0)
            except OSError:
                inode = 0
            if inode:
                for old, meta in indexed.items():
                    if old in seen_paths or old in claimed_old:
                        continue
                    if meta.get("inode") == inode and meta.get("size") == st.st_size:
                        if not Path(old).exists():
                            plan.moved.append((old, path))
                            claimed_old.add(old)
                            moved_from = old
                            break
                if moved_from:
                    continue
        if existing:
            plan.modified.append(path)
        else:
            plan.new.append(path)

    # Never treat incomplete scans as deletions (disconnected drives, permission gaps).
    if not incomplete:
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
            if not any(path.startswith(prefix) for prefix in root_prefixes):
                continue
            check = confirm_path_absent(path)
            if check.absent:
                plan.deleted.append(path)
            elif check.reason != "exists":
                # Permission / inaccessible — keep the row; mark coverage incomplete.
                plan.unverified_absent.append((path, check.reason))
                plan.incomplete = True
                plan.errors.append(f"Cannot confirm absence of {path}: {check.reason}")
    else:
        emit("Discovery incomplete — deletion candidates skipped")

    if plan.unverified_absent:
        emit(
            f"Kept {len(plan.unverified_absent)} index row(s) — path not confirmed absent "
            f"(permissions or inaccessible volume)"
        )

    emit(
        f"Sync plan: new={len(plan.new)} modified={len(plan.modified)} "
        f"moved={len(plan.moved)} deleted={len(plan.deleted)} unchanged={plan.unchanged}"
        + (" (incomplete — deletions skipped or unverified)" if plan.incomplete else "")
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
                try:
                    ch = sample_content_hash(new_path)
                except OSError:
                    ch = None
                with store.connect() as conn:
                    conn.execute(
                        """
                        UPDATE files SET fingerprint = ?, size = ?, mtime_ns = ?,
                            content_hash = COALESCE(?, content_hash), status = 'active'
                        WHERE path = ?
                        """,
                        (fp, st.st_size, st.st_mtime_ns, ch, str(new_path)),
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
            from local_rag.pipeline import _register_stub

            _register_stub(path)
            _index_one(path, fingerprint(path))
            indexed += 1
        except Exception as exc:
            failed += 1
            store.record_file_error(str(path), str(exc))
            emit(f"Failed {path.name}: {exc}")

    if plan.incomplete and not plan.deleted:
        emit("Skipping deletions — discovery was incomplete")
    else:
        for path in plan.deleted:
            if cancelled():
                break
            # Re-confirm immediately before mutating the index.
            check = confirm_path_absent(path)
            if not check.absent:
                emit(f"Skip delete {Path(path).name}: {check.reason}")
                if check.reason != "exists":
                    plan.incomplete = True
                continue
            if hard_delete:
                with store.connect() as conn:
                    conn.execute("DELETE FROM chunks WHERE path = ?", (path,))
                    conn.execute("DELETE FROM files WHERE path = ?", (path,))
                    conn.execute("DELETE FROM chunks_fts WHERE path = ?", (path,))
                    conn.commit()
            else:
                store.soft_delete_file(
                    path,
                    reason=f"confirmed absent ({check.reason})",
                )
            deleted_n += 1
            emit(f"Soft-marked missing: {Path(path).name}")

    if indexed or failed or moved_n or (hard_delete and deleted_n):
        try:
            from local_rag.vector_index import invalidate

            invalidate()
        except Exception:
            pass

    return {
        "mode": "sync",
        "indexed": indexed,
        "moved": moved_n,
        "deleted": deleted_n,
        "unchanged": plan.unchanged,
        "failed": failed,
        "incomplete": plan.incomplete,
        "cancelled": cancelled(),
        "extractor_rev": EXTRACTOR_REV,
        "model": MODEL_ID,
    }


def sync_roots(
    roots: list[Path | str],
    *,
    max_files: int | None = DEFAULT_MAX_FILES,
    on_event=None,
    should_cancel=None,
    enqueue: bool = False,
    hard_delete: bool = False,
) -> dict:
    """Plan + apply incremental sync. Soft-delete by default (never purge on incomplete)."""
    if enqueue:
        job_id = store.enqueue_job(
            "sync_roots",
            {"roots": [str(r) for r in roots], "max_files": max_files},
        )
        if on_event:
            on_event(f"Enqueued sync job #{job_id}")
    plan = plan_sync(roots, max_files=max_files, on_event=on_event, should_cancel=should_cancel)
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
        checkpoint = job.get("checkpoint") or {}
        if job["type"] == "sync_roots":
            roots = payload.get("roots") or ([payload["root"]] if payload.get("root") else [])
            max_files = payload.get("max_files")
            if max_files is not None:
                max_files = int(max_files) if int(max_files) > 0 else None
            stats = sync_roots(
                roots,
                max_files=max_files,
                on_event=on_event,
                should_cancel=should_cancel,
                hard_delete=bool(payload.get("purge_missing", False)),
            )
        elif job["type"] == "index_folder":
            from local_rag.pipeline import index_folder

            root = payload.get("root")
            if not root:
                roots = payload.get("roots") or []
                root = roots[0] if roots else None
            if not root:
                raise ValueError("index_folder job missing root")
            max_files = payload.get("max_files")
            if max_files is not None:
                max_files = int(max_files) if int(max_files) > 0 else None
            resume_after = (
                payload.get("resume_after")
                or checkpoint.get("resume_after")
                or checkpoint.get("last_path")
            )
            stats = index_folder(
                root,
                max_files=max_files,
                on_event=on_event,
                purge_missing=bool(payload.get("purge_missing", False)),
                should_cancel=should_cancel,
                resume_after=resume_after,
            )
        elif job["type"] == "index_paths":
            from local_rag.pipeline import index_paths

            stats = index_paths(payload.get("paths") or [], on_event=on_event, should_cancel=should_cancel)
        else:
            raise ValueError(f"Unknown job type: {job['type']}")
        state = "cancelled" if stats.get("cancelled") else "done"
        finish_ck = {"phase": "finished", "stats": stats}
        if stats.get("last_path"):
            finish_ck["last_path"] = stats["last_path"]
        if stats.get("truncated"):
            finish_ck["phase"] = "truncated"
            finish_ck["resume_after"] = stats.get("last_path")
        store.update_job(job["id"], state=state, error="", checkpoint=finish_ck, progress=stats if isinstance(stats, dict) else None)
        return {"ok": True, "job_id": job["id"], "stats": stats}
    except Exception as exc:
        store.update_job(job["id"], state="error", error=str(exc))
        return {"ok": False, "job_id": job["id"], "error": str(exc)}
