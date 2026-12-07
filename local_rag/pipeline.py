"""Index selected files now; folder crawl is ready for later auto-scale."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np

from local_rag.chunking import chunk_text, metadata_card, normalize
from local_rag.crawl import discover as crawl_discover
from local_rag.crawl import should_skip as should_skip_index
from local_rag.extract import kind_for
from local_rag.ops.limits import DEFAULT_MAX_FILE_BYTES, EXTRACTOR_REV, MAX_CHUNKS
from local_rag.processing import process as process_file
from local_rag.settings import MODEL_ID
from local_rag import store

# Backward-compatible aliases for older imports / tests.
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


def crawl(root: Path, max_files: int = 400) -> list[Path]:
    """Auto-crawl supported files under an authorized root (soft-fail permissions)."""
    result = crawl_discover(root, max_files=max_files, max_file_bytes=MAX_FILE_BYTES)
    return list(result.files)


def content_hash(path: Path, sample_bytes: int = 2_000_000) -> str:
    """SHA-256 over head+tail samples — detects duplicates without full read of huge files."""
    digest = hashlib.sha256()
    size = path.stat().st_size
    digest.update(str(size).encode("ascii"))
    with path.open("rb") as handle:
        head = handle.read(sample_bytes)
        digest.update(head)
        if size > sample_bytes * 2:
            handle.seek(max(0, size - sample_bytes))
            digest.update(handle.read(sample_bytes))
        elif size > sample_bytes:
            digest.update(handle.read())
    return digest.hexdigest()


def fingerprint(path: Path) -> str:
    """Incremental skip key: size + mtime + model + extractor + content sample hash."""
    stat = path.stat()
    try:
        ch = content_hash(path)
    except OSError:
        ch = "unreadable"
    return f"{stat.st_size}:{stat.st_mtime_ns}:{MODEL_ID}:{EXTRACTOR_REV}:{ch[:16]}"


def index_paths(paths: list[Path | str], on_event=None, should_cancel=None, on_progress=None) -> dict:
    """Index an explicit selection of files. Additive: other indexed files stay."""

    def emit(message: str):
        if on_event:
            on_event(message)

    def progress(**kwargs):
        if on_progress:
            on_progress(kwargs)

    def cancelled() -> bool:
        return bool(should_cancel and should_cancel())

    resolved = []
    for raw in paths:
        # Keep the selected path as given so names like Italy_2019_rome.mp4
        # survive even when they are symlinks to a generic file.
        path = Path(raw).expanduser()
        if not path.is_absolute():
            path = (Path.cwd() / path).absolute()
        if path.is_dir():
            emit(f"Skipping directory in file list: {path}")
            continue
        if not path.exists():
            emit(f"Missing: {path}")
            continue
        if should_skip_index(path, explicit=True):
            emit(f"Skipped project/meta file: {path.name}")
            continue
        if kind_for(path) is None:
            emit(f"Unsupported type: {path.name}")
            continue
        try:
            size = path.stat().st_size
        except OSError as exc:
            emit(f"Unreadable {path.name}: {exc}")
            continue
        if size == 0 or size > MAX_FILE_BYTES:
            emit(f"Skipped by size: {path.name}")
            continue
        resolved.append(path)

    emit(f"Selected {len(resolved)} files to index")
    progress(discovered=len(resolved), processed=0, pending=len(resolved), failed=0, unchanged=0)
    indexed = skipped = failed = 0
    for path in resolved:
        if cancelled():
            emit(f"Stopped early. Indexed {indexed}, unchanged {skipped}, failed {failed}.")
            break
        fp = fingerprint(path)
        if store.indexed_fingerprint(str(path)) == fp:
            skipped += 1
            progress(
                discovered=len(resolved),
                processed=indexed + skipped + failed,
                pending=max(0, len(resolved) - indexed - skipped - failed),
                failed=failed,
                unchanged=skipped,
            )
            continue
        emit(f"Reading {path.name}")
        try:
            _index_one(path, fp)
            indexed += 1
        except Exception as exc:
            failed += 1
            emit(f"Failed {path.name}: {exc}")
        progress(
            discovered=len(resolved),
            processed=indexed + skipped + failed,
            pending=max(0, len(resolved) - indexed - skipped - failed),
            failed=failed,
            unchanged=skipped,
        )
    else:
        emit(f"Done. Indexed {indexed}, unchanged {skipped}, failed {failed}.")
    if indexed or failed:
        from local_rag.vector_index import invalidate

        invalidate()
    return {
        "mode": "selected",
        "found": len(resolved),
        "indexed": indexed,
        "unchanged": skipped,
        "failed": failed,
        "cancelled": cancelled(),
    }


def index_folder(
    root: Path | str,
    max_files: int = 400,
    on_event=None,
    purge_missing: bool = False,
    should_cancel=None,
    on_progress=None,
) -> dict:
    """Crawl a folder. Access is treated as allowed for the running user.

    Later this becomes the auto-crawl of all authorized files. Today it is
    the batch path next to selected-file indexing.
    """
    root = Path(root).expanduser().resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"Not a folder: {root}")

    def emit(message: str):
        if on_event:
            on_event(message)

    def progress(**kwargs):
        if on_progress:
            on_progress(kwargs)

    def cancelled() -> bool:
        return bool(should_cancel and should_cancel())

    files = crawl(root, max_files=max_files)
    emit(f"Found {len(files)} supported files under {root}")
    if len(files) >= max_files:
        emit(f"Stopped at {max_files} files. Raise the limit to crawl more.")
    progress(discovered=len(files), processed=0, pending=len(files), failed=0, unchanged=0)

    if purge_missing:
        kept = {str(path) for path in files}
        removed = 0
        with store.connect() as conn:
            rows = conn.execute("SELECT path FROM files").fetchall()
            for row in rows:
                path = row["path"]
                if path.startswith(str(root) + os.sep) and path not in kept:
                    conn.execute("DELETE FROM chunks WHERE path = ?", (path,))
                    conn.execute("DELETE FROM files WHERE path = ?", (path,))
                    conn.execute("DELETE FROM chunks_fts WHERE path = ?", (path,))
                    removed += 1
            if removed:
                conn.commit()
        if removed:
            emit(f"Removed {removed} files no longer under {root}")

    indexed = skipped = failed = 0
    for path in files:
        if cancelled():
            emit(f"Stopped early. Indexed {indexed}, unchanged {skipped}, failed {failed}.")
            break
        fp = fingerprint(path)
        if store.indexed_fingerprint(str(path)) == fp:
            skipped += 1
            progress(
                discovered=len(files),
                processed=indexed + skipped + failed,
                pending=max(0, len(files) - indexed - skipped - failed),
                failed=failed,
                unchanged=skipped,
            )
            continue
        emit(f"Reading {path.name}")
        try:
            _index_one(path, fp)
            indexed += 1
        except Exception as exc:
            failed += 1
            emit(f"Failed {path.name}: {exc}")
        progress(
            discovered=len(files),
            processed=indexed + skipped + failed,
            pending=max(0, len(files) - indexed - skipped - failed),
            failed=failed,
            unchanged=skipped,
        )
    else:
        emit(f"Done. Indexed {indexed}, unchanged {skipped}, failed {failed}.")
    if indexed or failed:
        from local_rag.vector_index import invalidate

        invalidate()
    return {
        "mode": "folder",
        "found": len(files),
        "indexed": indexed,
        "unchanged": skipped,
        "failed": failed,
        "root": str(root),
        "cancelled": cancelled(),
    }


def _index_one(path: Path, fp: str) -> None:
    record = process_file(path)
    try:
        ch = content_hash(path)
    except OSError:
        ch = None
    record.content_hash = ch
    record.fingerprint = fp
    pieces = []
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
    truncated = False
    if len(content_chunks) > MAX_CHUNKS - 2:
        content_chunks = content_chunks[: MAX_CHUNKS - 2]
        truncated = True
    pieces.extend(content_chunks)
    from local_rag.embedding import embed_texts

    vectors = embed_texts(pieces)
    roles = ",".join(record.roles)
    chunk_rows = []
    for ordinal, (text, vector) in enumerate(zip(pieces, vectors)):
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
                "vector": np.asarray(vector, dtype=np.float32).tobytes(),
            }
        )
    warnings = list(record.warnings)
    if truncated:
        warnings.append(f"kept the first {MAX_CHUNKS} chunks")
    if ch:
        dupes = [p for p in store.files_by_content_hash(ch) if p != str(path)]
        if dupes:
            warnings.append(f"duplicate content also at {Path(dupes[0]).name}")
    preview_source = record.interpreted or body or card
    clip_blob = None
    if record.kind == "image":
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
            "content_hash": ch,
            "enrichment_json": json.dumps(record.enrichment or {}, ensure_ascii=False),
            "device": record.device,
            "duration": record.duration,
            "clip_vector": clip_blob,
            "size": record.size,
            "mtime_ns": record.mtime_ns,
            "inode": record.inode,
            "status": "active",
            "category": record.category,
        },
        chunk_rows,
    )
