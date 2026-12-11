"""Discover → register metadata → process content in bounded batches."""

from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeout
from pathlib import Path

import numpy as np

from local_rag.chunking import chunk_text, metadata_card, normalize
from local_rag.crawl import discover as crawl_discover
from local_rag.crawl import should_skip as should_skip_index
from local_rag.crawl.discover import DiscoveredFile
from local_rag.extract import kind_for
from local_rag.hashing import (
    full_content_hash,
    perceptual_image_hash,
    sample_content_hash,
)
from local_rag.ops.limits import (
    CHUNK_BATCH_SIZE,
    CONTENT_MAX_FILE_BYTES,
    DEFAULT_MAX_FILE_BYTES,
    EMBED_BATCH_SIZE,
    EXTRACTOR_REV,
    MAX_CHUNKS,
    PROCESS_BATCH_SIZE,
    PROCESS_TIMEOUT_S,
    PROCESS_WORKERS,
)
from local_rag.processing import process as process_file
from local_rag.settings import MODEL_ID
from local_rag import store

# Backward-compatible aliases.
MAX_FILE_BYTES = DEFAULT_MAX_FILE_BYTES
SKIP_DIRS = {
    ".git",
    "node_modules",
    "__pycache__",
    ".venv",
    "venv",
    ".cache",
    "local_rag",
    "Shelf-app",
    "Shelf",
}


def content_hash(path: Path, sample_bytes: int | None = None) -> str:
    """Sampled SHA-256 for duplicate candidates (full verify separately)."""
    if sample_bytes is None:
        return sample_content_hash(path)
    return sample_content_hash(path, sample_bytes=sample_bytes)


def fingerprint(path: Path) -> str:
    """Incremental skip key: size + mtime + model + extractor + content sample hash."""
    stat = path.stat()
    try:
        ch = sample_content_hash(path)
    except OSError:
        ch = "unreadable"
    from local_rag.ops.limits import extraction_revision
    return f"{stat.st_size}:{stat.st_mtime_ns}:{MODEL_ID}:{extraction_revision(path)}:{ch[:16]}"


def crawl(root: Path, max_files: int | None = None) -> list[Path]:
    """Auto-crawl under an authorized root (soft-fail permissions)."""
    result = crawl_discover(root, max_files=max_files, include_unsupported=True)
    return [item.path for item in result.files if not item.error]


def _empty_counters() -> dict:
    return {
        "discovered": 0,
        "registered": 0,
        "processed": 0,
        "pending": 0,
        "failed": 0,
        "unchanged": 0,
        "skipped": 0,
        "incomplete": 0,
        "coverage_gaps": 0,
        "searchable": 0,  # files with committed content available to search
        "stage": "idle",
        "started_at": None,
        "files_per_min": None,
        "eta_seconds": None,
        "chat_ready": False,
        "reasons": {},  # reason -> count for skipped/failed
    }


def _refresh_throughput(counters: dict) -> None:
    """Update speed / ETA from counters (best-effort; None when unreliable)."""
    import time as _time

    started = counters.get("started_at")
    if not started:
        counters["started_at"] = _time.time()
        started = counters["started_at"]
    elapsed = max(0.001, _time.time() - float(started))
    done = int(counters.get("processed") or 0) + int(counters.get("unchanged") or 0)
    pending = int(counters.get("pending") or 0)
    if done < 3 or elapsed < 2.0:
        counters["files_per_min"] = None
        counters["eta_seconds"] = None
        return
    rate = done / elapsed * 60.0
    counters["files_per_min"] = round(rate, 1)
    if pending > 0 and rate > 0.05:
        counters["eta_seconds"] = int(pending / (rate / 60.0))
    else:
        counters["eta_seconds"] = None
    searchable = int(counters.get("searchable") or 0)
    counters["chat_ready"] = bool(
        searchable >= 5
        or (searchable >= 1 and int(counters.get("discovered") or 0) <= 5)
    )


CHAT_READY_SEARCHABLE = 5


def _bump_reason(counters: dict, reason: str) -> None:
    reasons = counters.setdefault("reasons", {})
    reasons[reason] = int(reasons.get(reason) or 0) + 1


def _register_stub(item: DiscoveredFile | Path, *, error: str | None = None) -> None:
    """Persist basic filesystem metadata before extraction / OCR / vectors."""
    if isinstance(item, DiscoveredFile):
        path = item.path
        kind = item.kind
        size = item.size
        mtime_ns = item.mtime_ns
        inode = item.inode
        err = error or item.error
    else:
        path = Path(item)
        kind = kind_for(path) or "other"
        try:
            st = path.stat()
            size = int(st.st_size)
            mtime_ns = int(st.st_mtime_ns)
            inode = int(getattr(st, "st_ino", 0) or 0) or None
        except OSError as exc:
            size, mtime_ns, inode, err = 0, 0, None, str(exc)
        else:
            err = error
    status = "error" if err else "discovered"
    warning = err or ""
    store.register_stub(
        {
            "path": str(path),
            "name": path.name,
            "kind": kind,
            "fingerprint": None,
            "size": size,
            "mtime_ns": mtime_ns,
            "inode": inode,
            "status": status,
            "warning": warning,
            "preview": f"{kind} · {size} bytes" if not err else warning[:280],
            "category": _category_for(kind),
        }
    )


def _category_for(kind: str | None) -> str:
    if kind in {"pdf", "docx", "pptx", "xlsx", "text"}:
        return "document"
    if kind == "image":
        return "image"
    if kind in {"video", "audio"}:
        return "media"
    return "other"


def _resolve_selection(paths: list[Path | str], emit) -> list[DiscoveredFile]:
    resolved: list[DiscoveredFile] = []
    for raw in paths:
        path = Path(raw).expanduser()
        if not path.is_absolute():
            path = (Path.cwd() / path).absolute()
        if path.is_dir():
            emit(f"Skipping directory in file list: {path}")
            continue
        if not path.exists():
            emit(f"Missing: {path}")
            stub = DiscoveredFile(path=path, kind="other", size=0, mtime_ns=0, inode=None, error="missing")
            _register_stub(stub)
            continue
        if should_skip_index(path, explicit=True):
            emit(f"Skipped project/meta file: {path.name}")
            continue
        kind = kind_for(path) or "other"
        try:
            st = path.stat()
        except OSError as exc:
            emit(f"Unreadable {path.name}: {exc}")
            stub = DiscoveredFile(path=path, kind=kind, size=0, mtime_ns=0, inode=None, error=str(exc))
            _register_stub(stub)
            continue
        if st.st_size == 0:
            # Register empty files by metadata; do not extract content.
            stub = DiscoveredFile(
                path=path,
                kind=kind,
                size=0,
                mtime_ns=int(st.st_mtime_ns),
                inode=int(getattr(st, "st_ino", 0) or 0) or None,
            )
            _register_stub(stub)
            with store.connect() as conn:
                conn.execute(
                    "UPDATE files SET status = 'metadata_only', preview = ? WHERE path = ?",
                    (f"{kind} · empty file", str(path)),
                )
                conn.commit()
            emit(f"Registered empty (metadata only): {path.name}")
            continue
        resolved.append(
            DiscoveredFile(
                path=path,
                kind=kind,
                size=int(st.st_size),
                mtime_ns=int(st.st_mtime_ns),
                inode=int(getattr(st, "st_ino", 0) or 0) or None,
            )
        )
    return resolved


def index_paths(paths: list[Path | str], on_event=None, should_cancel=None, on_progress=None) -> dict:
    """Index an explicit selection. Additive: other indexed files stay."""

    def emit(message: str):
        if on_event:
            on_event(message)

    def progress(counters: dict):
        if on_progress:
            on_progress(dict(counters))

    def cancelled() -> bool:
        return bool(should_cancel and should_cancel())

    items = _resolve_selection(paths, emit)
    emit(f"Selected {len(items)} files to index")
    counters = _empty_counters()
    counters["discovered"] = len(items)
    counters["pending"] = len(items)
    progress(counters)

    for item in items:
        if cancelled():
            break
        _register_stub(item)
        counters["registered"] += 1
    progress(counters)

    stats = _process_batches(items, counters, emit=emit, progress=progress, cancelled=cancelled)
    return {
        "mode": "selected",
        "found": counters["discovered"],
        "indexed": stats["indexed"],
        "unchanged": counters["unchanged"],
        "skipped": counters["skipped"],
        "failed": counters["failed"],
        "registered": counters["registered"],
        "cancelled": cancelled(),
    }


def index_folder(
    root: Path | str,
    max_files: int | None = None,
    on_event=None,
    purge_missing: bool = False,
    should_cancel=None,
    on_progress=None,
    resume_after: str | Path | None = None,
) -> dict:
    """Discover all files under a folder, register stubs, then process in batches.

    Never hard-deletes index rows after an incomplete scan (permissions, cancel, caps).
    Pass resume_after (from a prior job checkpoint last_path) to continue a truncated walk.
    """
    root = Path(root).expanduser().resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"Not a folder: {root}")

    def emit(message: str):
        if on_event:
            on_event(message)

    def progress(counters: dict):
        if on_progress:
            on_progress(dict(counters))

    def cancelled() -> bool:
        return bool(should_cancel and should_cancel())

    result = crawl_discover(
        root,
        max_files=max_files,
        include_unsupported=True,
        on_event=on_event,
        should_cancel=should_cancel,
        resume_after=resume_after,
    )
    items = list(result.files)
    emit(f"Discovered {len(items)} files under {root}")
    if resume_after:
        emit(f"Resumed after cursor {Path(str(resume_after)).name}")
    if result.truncated:
        emit("Discovery hit a soft batch limit — more files may remain; index rows were not purged.")
    if result.incomplete:
        emit("Discovery incomplete (permissions, cancel, or errors) — skipping deletion sync.")
    for err in result.errors[:20]:
        emit(err)

    counters = _empty_counters()
    counters["discovered"] = len(items)
    counters["pending"] = len(items)
    if result.last_path:
        counters["last_path"] = result.last_path
    progress(counters)

    for item in items:
        if cancelled():
            result.incomplete = True
            break
        _register_stub(item)
        counters["registered"] += 1
        try:
            counters["last_path"] = str(item.path.resolve(strict=False))
        except OSError:
            counters["last_path"] = str(item.path)
        if counters["registered"] % 50 == 0:
            progress(counters)
    progress(counters)

    # Safe deletion: only soft-mark when scan completed cleanly AND path
    # is confirmed absent (never purge on permission gaps).
    if purge_missing and not result.incomplete and not cancelled():
        from local_rag.indexing.absence import confirm_path_absent

        kept = {str(item.path) for item in items}
        removed = 0
        skipped_unverified = 0
        with store.connect() as conn:
            rows = conn.execute(
                "SELECT path FROM files WHERE path LIKE ? AND COALESCE(status, 'active') != 'missing'",
                (str(root) + os.sep + "%",),
            ).fetchall()
        for row in rows:
            path = row["path"]
            if path in kept:
                continue
            check = confirm_path_absent(path)
            if check.absent:
                store.soft_delete_file(path, reason=f"confirmed absent after folder scan")
                removed += 1
            else:
                skipped_unverified += 1
                emit(f"Kept index row (not confirmed absent): {Path(path).name} ({check.reason})")
        if removed:
            emit(f"Marked {removed} files missing under {root} (soft delete)")
        if skipped_unverified:
            emit(f"Left {skipped_unverified} row(s) active — absence not confirmed")

    if result.incomplete:
        counters["incomplete"] = 1
        counters["coverage_gaps"] = len(result.errors) + len(result.skipped_dirs)
        progress(counters)

    stats = _process_batches(items, counters, emit=emit, progress=progress, cancelled=cancelled)
    last_path = counters.get("last_path") or result.last_path
    return {
        "mode": "folder",
        "found": counters["discovered"],
        "indexed": stats["indexed"],
        "unchanged": counters["unchanged"],
        "skipped": counters["skipped"],
        "failed": counters["failed"],
        "registered": counters["registered"],
        "root": str(root),
        "incomplete": result.incomplete,
        "truncated": result.truncated,
        "last_path": last_path,
        "coverage_gaps": counters.get("coverage_gaps", 0),
        "cancelled": cancelled(),
        "resume_after": str(resume_after) if resume_after else None,
    }


def _process_batches(items: list[DiscoveredFile], counters: dict, *, emit, progress, cancelled) -> dict:
    from local_rag.ops.interactive import wait_while_interactive

    indexed = 0
    batch: list[DiscoveredFile] = []
    counters["stage"] = "processing"
    _refresh_throughput(counters)
    progress(counters)
    for item in items:
        if cancelled():
            emit(
                f"Stopped early. Indexed {indexed}, unchanged {counters['unchanged']}, "
                f"failed {counters['failed']}."
            )
            break
        # Yield to interactive chat before taking the next file.
        wait_while_interactive()
        if item.error:
            counters["failed"] += 1
            counters["pending"] = max(0, counters["discovered"] - counters["processed"] - counters["unchanged"] - counters["failed"] - counters["skipped"])
            _refresh_throughput(counters)
            progress(counters)
            continue
        batch.append(item)
        if len(batch) >= PROCESS_BATCH_SIZE:
            indexed += _process_batch(batch, counters, emit=emit, progress=progress, cancelled=cancelled)
            batch = []
            if cancelled():
                break
    if batch and not cancelled():
        indexed += _process_batch(batch, counters, emit=emit, progress=progress, cancelled=cancelled)
    counters["stage"] = "idle" if not cancelled() else "cancelled"
    _refresh_throughput(counters)
    progress(counters)
    if not cancelled():
        emit(
            f"Done. Indexed {indexed}, unchanged {counters['unchanged']}, "
            f"failed {counters['failed']}, skipped {counters['skipped']}."
        )
    if indexed or counters["failed"]:
        try:
            from local_rag.vector_index import invalidate

            invalidate()
        except Exception:
            pass
    return {"indexed": indexed}


def _process_batch(batch: list[DiscoveredFile], counters: dict, *, emit, progress, cancelled) -> int:
    from local_rag.ops.interactive import effective_process_workers, wait_while_interactive

    indexed = 0
    workers = max(1, min(effective_process_workers(PROCESS_WORKERS), len(batch)))

    def work(item: DiscoveredFile) -> tuple[str, str | None]:
        if cancelled():return ('cancelled',None)
        wait_while_interactive()
        path = item.path
        try:
            fp = fingerprint(path)
        except OSError as exc:
            return ("failed", str(exc))
        if store.indexed_fingerprint(str(path)) == fp:
            return ("unchanged", None)
        # Empty files: registry only — no content extraction.
        if item.size == 0:
            store.mark_file_status(str(path), "metadata_only")
            with store.connect() as conn:
                conn.execute(
                    "UPDATE files SET warning = ?, preview = ?, size = 0 WHERE path = ?",
                    ("empty file — metadata only", f"{item.kind} · empty file", str(path)),
                )
                conn.commit()
            return ("skipped", "empty_file")
        # Oversized for content: keep stub metadata only.
        if item.size > CONTENT_MAX_FILE_BYTES and item.kind not in {"video", "audio", "other"}:
            store.mark_file_status(str(path), "metadata_only")
            with store.connect() as conn:
                conn.execute(
                    "UPDATE files SET warning = ?, preview = ? WHERE path = ?",
                    (
                        f"content skipped — file larger than {CONTENT_MAX_FILE_BYTES} bytes",
                        f"{item.kind} · {item.size} bytes (metadata only)",
                        str(path),
                    ),
                )
                conn.commit()
            return ("skipped", "oversized_content")
        try:
            counters["stage"] = "extracting"
            _index_one(path, fp)
            # Incremental search: drop cached vectors so new chunks are visible now.
            try:
                from local_rag.vector_index import invalidate

                invalidate()
            except Exception:
                pass
            return ("indexed", None)
        except Exception as exc:
            store.record_file_error(str(path), str(exc))
            return ("failed", str(exc))

    # Sequential when single worker; small pool otherwise with a soft timeout notice.
    if workers == 1:
        outcomes = []
        for item in batch:
            if cancelled():
                break
            wait_while_interactive()
            emit(f"Reading {item.path.name}")
            counters["stage"] = "processing"
            counters["last_path"] = str(item.path)
            outcomes.append((item, work(item)))
    else:
        outcomes = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(work, item): item for item in batch}
            for fut, item in list(futures.items()):
                if cancelled():
                    for pending in futures:pending.cancel()
                if fut.cancelled():continue
                emit(f"Reading {item.path.name}")
                try:
                    outcomes.append((item, fut.result(timeout=PROCESS_TIMEOUT_S)))
                except FuturesTimeout:
                    # Threads cannot be killed safely. Drain the current operation and
                    # report its actual result before declaring the job stopped.
                    emit(f"Still finishing {item.path.name} after the soft {PROCESS_TIMEOUT_S}s threshold")
                    try:outcomes.append((item,fut.result()))
                    except Exception as exc:outcomes.append((item,('failed',str(exc))))
                except Exception as exc:
                    outcomes.append((item, ("failed", str(exc))))
                    store.record_file_error(str(item.path), str(exc))

    for item, (status, err) in outcomes:
        if status=='cancelled':continue
        if status == "indexed":
            indexed += 1
            counters["processed"] += 1
            counters["searchable"] = int(counters.get("searchable") or 0) + 1
        elif status == "unchanged":
            counters["unchanged"] += 1
            counters["searchable"] = int(counters.get("searchable") or 0) + 1
        elif status == "skipped":
            counters["skipped"] += 1
            _bump_reason(counters, err or "skipped")
        else:
            counters["failed"] += 1
            _bump_reason(counters, err or "failed")
            if err:
                emit(f"Failed {item.path.name}: {err}")
        done = counters["processed"] + counters["unchanged"] + counters["failed"] + counters["skipped"]
        counters["pending"] = max(0, counters["discovered"] - done)
        progress(counters)
    return indexed


def _index_one(path: Path, fp: str) -> None:
    record = process_file(path)
    try:
        ch = sample_content_hash(path)
    except OSError:
        ch = None
    # Confirm duplicates with full hash when cheap enough.
    full_ch = None
    try:
        if path.stat().st_size <= 64 * 1024 * 1024:
            full_ch = full_content_hash(path)
    except OSError:
        pass
    record.content_hash = full_ch or ch
    record.fingerprint = fp
    pieces: list[str] = []
    card = metadata_card(
        path.name,
        record.kind,
        record.captured_at,
        record.time_source,
        record.country,
        record.city,
        record.language,
        record.roles,
        record.venues,
        record.lat,
        record.lon,
        record.interpreted,
    )
    pieces.append(card)
    if record.interpreted and record.interpreted not in record.text:
        pieces.append("Interpreted metadata\n" + record.interpreted)
    body = normalize(record.text)
    content_chunks = chunk_text(body) if body else []
    # Soft advisory only — never discard remaining content unless MAX_CHUNKS is set.
    truncated = False
    if MAX_CHUNKS is not None and len(content_chunks) > max(0, MAX_CHUNKS - 2):
        content_chunks = content_chunks[: max(0, MAX_CHUNKS - 2)]
        truncated = True
    pieces.extend(content_chunks)

    vectors = None
    embed_failed = False
    try:
        from local_rag.embedding import embed_texts

        # Batch embeddings so large documents stay within memory.
        batches = []
        for start in range(0, len(pieces), CHUNK_BATCH_SIZE):
            part = pieces[start : start + CHUNK_BATCH_SIZE]
            batches.append(embed_texts(part, batch_size=EMBED_BATCH_SIZE))
        if batches:
            vectors = np.vstack(batches)
        else:
            vectors = np.zeros((0, 384), dtype=np.float32)
    except Exception as exc:
        embed_failed = True
        record.warnings.append(f"embedding unavailable: {exc}")
        vectors = None

    roles = ",".join(record.roles)
    chunk_rows = []
    for ordinal, text in enumerate(pieces):
        vector_blob = None
        if vectors is not None and ordinal < len(vectors):
            vector_blob = np.asarray(vectors[ordinal], dtype=np.float32).tobytes()
        chunk_rows.append(
            {
                "path": str(path),
                "ordinal": ordinal,
                "text": text,
                "kind": record.kind,
                "captured_at": record.captured_at,
                "country": record.country,
                "city": record.city,
                "roles": roles,
                "vector": vector_blob,
            }
        )
    warnings = list(record.warnings)
    if truncated:
        warnings.append(f"kept the first {MAX_CHUNKS} chunks (SHELF_MAX_CHUNKS)")
    if embed_failed:
        warnings.append("indexed without vectors — keyword/metadata search still works")
    if full_ch:
        dupes = [p for p in store.files_by_content_hash(full_ch) if p != str(path)]
        confirmed = []
        for other in dupes[:5]:
            try:
                if Path(other).exists() and full_content_hash(Path(other)) == full_ch:
                    confirmed.append(other)
            except OSError:
                continue
        if confirmed:
            warnings.append(f"exact duplicate also at {Path(confirmed[0]).name}")
    preview_source = record.interpreted or body or card
    clip_blob = None
    phash = None
    try:
        st = path.stat()
        size = int(st.st_size)
        mtime_ns = int(st.st_mtime_ns)
        inode = int(getattr(st, "st_ino", 0) or 0) or None
    except OSError:
        size = getattr(record, "size", None)
        mtime_ns = getattr(record, "mtime_ns", None)
        inode = getattr(record, "inode", None)
    if record.kind == "image":
        phash = perceptual_image_hash(path)
        if phash:
            similar = store.files_by_phash(phash, exclude_path=str(path))
            if similar:
                warnings.append(
                    f"similar image also at {Path(similar[0]).name} (kept as separate file)"
                )
            enrichment = dict(record.enrichment or {})
            enrichment.setdefault("hashes", {})
            enrichment["hashes"]["phash"] = phash
            enrichment["hashes"]["phash_algo"] = "ahash8"
            record.enrichment = enrichment
        try:
            from local_rag.vision import clip_image_embedding

            clip_vec = clip_image_embedding(path)
            if clip_vec is not None:
                clip_blob = np.asarray(clip_vec, dtype=np.float32).tobytes()
        except Exception as exc:
            warnings.append(f"CLIP embed skipped: {exc}")
    store.upsert(
        {
            "path": str(path),
            "name": path.name,
            "kind": record.kind,
            "fingerprint": fp,
            "captured_at": record.captured_at,
            "time_source": record.time_source,
            "country": record.country,
            "city": record.city,
            "language": record.language,
            "roles": roles,
            "place_source": record.place_source,
            "lat": record.lat,
            "lon": record.lon,
            "chars": len(body),
            "ocr_used": 1 if record.ocr_used else 0,
            "warning": "; ".join(warnings),
            "preview": preview_source[:280],
            "content_hash": record.content_hash,
            "enrichment_json": json.dumps(record.enrichment or {}, ensure_ascii=False),
            "device": record.device,
            "duration": record.duration,
            "clip_vector": clip_blob,
            "size": size,
            "mtime_ns": mtime_ns,
            "inode": inode,
            "status": "active" if not embed_failed else "active_no_vectors",
            "category": getattr(record, "category", None) or _category_for(record.kind),
            "phash": phash,
        },
        chunk_rows,
    )
