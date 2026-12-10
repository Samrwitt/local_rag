"""Canonical authorization shared by preview and file operations."""

from pathlib import Path
from fastapi import HTTPException
from local_rag import store


def authorized_local_path(path: str) -> Path:
    """Resolve a preview/reveal path; reject arbitrary filesystem access.

    Allowed when the path is registered in the local index, or under a
    non-empty crawl authorized_roots list. Empty authorized_roots must not
    open the whole machine via the local API. Symlinks are resolved first.
    """
    from local_rag.crawl.config import load_crawl_config
    from local_rag.crawl.discover import path_allowed

    raw = Path(path).expanduser()
    if not raw.is_absolute():
        raise HTTPException(status_code=400, detail="Absolute path required")
    try:
        target = raw.resolve(strict=False)
    except OSError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid path: {exc}") from exc

    # Only the resolved path may authorize access — prevents symlink escape
    # from an indexed link to an unindexed target outside authorized roots.
    indexed = False
    with store.connect() as conn:
        row = conn.execute(
            "SELECT path FROM files WHERE path = ?",
            (str(target),),
        ).fetchone()
        if row is not None:
            indexed = True

    cfg = load_crawl_config()
    under_auth_root = bool(cfg.authorized_roots) and path_allowed(target, cfg)
    if not indexed and not under_auth_root:
        raise HTTPException(
            status_code=403,
            detail="File is not in Shelf’s index and is outside authorized folders.",
        )
    return target

