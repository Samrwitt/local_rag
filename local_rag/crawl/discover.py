"""Intelligent recursive file discovery with soft permission failures."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from local_rag.crawl.config import CrawlConfig, load_crawl_config
from local_rag.extract import kind_for


@dataclass
class DiscoveredFile:
    path: Path
    kind: str
    size: int
    mtime_ns: int
    inode: int | None
    error: str | None = None


@dataclass
class DiscoverResult:
    files: list[DiscoveredFile] = field(default_factory=list)
    skipped_dirs: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    incomplete: bool = False  # True if walk could not finish cleanly
    truncated: bool = False
    last_path: str | None = None  # cursor for resume_after on next batch


def _is_shelf_tree(path: Path) -> bool:
    try:
        parts = {p.lower() for p in path.resolve().parts}
    except OSError:
        parts = {p.lower() for p in path.parts}
    if "local_rag" in parts:
        return True
    for parent in [path.parent, *path.parents]:
        try:
            if (parent / "desktop_app.py").exists() and (
                (parent / "local_rag").is_dir()
                or (parent / "Run-Shelf").exists()
                or (parent / "Run-Shelf.sh").exists()
            ):
                return True
        except OSError:
            continue
    return False


def path_allowed(path: Path, config: CrawlConfig | None = None) -> bool:
    """True if path is under an authorized root (when configured)."""
    cfg = config or load_crawl_config()
    if not cfg.authorized_roots:
        return True
    try:
        resolved = path.expanduser().resolve()
    except OSError:
        return False
    for root in cfg.authorized_roots:
        try:
            root_p = Path(root).expanduser().resolve()
        except OSError:
            continue
        try:
            resolved.relative_to(root_p)
            return True
        except ValueError:
            if resolved == root_p:
                return True
    return False


def should_skip(
    path: Path,
    *,
    config: CrawlConfig | None = None,
    explicit: bool = False,
) -> bool:
    """Skip Shelf install clutter. User README/docs outside Shelf are kept."""
    cfg = config or load_crawl_config()
    name = path.name.lower()
    if path.suffix.lower() in cfg.exclude_suffixes:
        return True
    if name in cfg.exclude_filenames or any(name.startswith(p) for p in cfg.exclude_name_prefixes):
        return True
    in_shelf = _is_shelf_tree(path)
    if in_shelf:
        if name in cfg.shelf_only_exclude_filenames:
            return True
        if name.endswith(".py"):
            return True
        if not explicit:
            return True
        try:
            resolved = path.resolve()
            if any(part == "local_rag" for part in resolved.parts):
                return True
        except OSError:
            return True
    return False


def discover(
    root: Path | str,
    *,
    max_files: int | None = None,
    max_file_bytes: int | None = None,  # unused for discovery; kept for API compat
    config: CrawlConfig | None = None,
    on_event=None,
    should_cancel=None,
    include_unsupported: bool = True,
    resume_after: str | Path | None = None,
) -> DiscoverResult:
    """Recursively discover files. Registers all types; never modifies originals.

    Large and empty files are included (metadata registration; content
    extraction may be deferred). Permission errors soft-fail. Incomplete
    walks set incomplete=True so callers must NOT purge missing index rows.

    When resume_after is set, walk in the same order and skip files until the
    cursor path has been seen, then collect the next batch (walk-order resume).
    """
    _ = max_file_bytes  # discovery is not size-gated
    cfg = config or load_crawl_config()
    root = Path(root).expanduser()
    try:
        root = root.resolve(strict=False)
    except OSError as exc:
        return DiscoverResult(errors=[f"Cannot resolve {root}: {exc}"], incomplete=True)

    if not path_allowed(root, cfg):
        return DiscoverResult(errors=[f"Folder not authorized: {root}"], incomplete=True)

    if not root.is_dir():
        return DiscoverResult(errors=[f"Not a folder: {root}"], incomplete=True)

    cursor = None
    if resume_after:
        try:
            cursor = str(Path(resume_after).expanduser().resolve(strict=False))
        except OSError:
            cursor = str(resume_after)

    def emit(message: str) -> None:
        if on_event:
            on_event(message)

    def cancelled() -> bool:
        return bool(should_cancel and should_cancel())

    out = DiscoverResult()
    root_depth = len(root.parts)
    # Until the resume cursor is observed in walk order, skip file collection.
    past_cursor = cursor is None
    if cursor:
        emit(f"Resuming discovery after {Path(cursor).name}")

    try:
        walker = os.walk(root, followlinks=cfg.follow_symlinks)
    except OSError as exc:
        out.errors.append(f"Cannot walk {root}: {exc}")
        out.incomplete = True
        return out

    try:
        for dirpath, dirnames, filenames in walker:
            if cancelled():
                out.incomplete = True
                emit("Discovery cancelled")
                break
            depth = len(Path(dirpath).parts) - root_depth
            if cfg.max_depth is not None and depth > cfg.max_depth:
                dirnames[:] = []
                continue

            kept_dirs = []
            for name in sorted(dirnames):
                if name.startswith(".") or name.lower() in cfg.exclude_dirs:
                    continue
                child = Path(dirpath) / name
                # Do not follow suspicious symlink escapes when follow_symlinks is off.
                try:
                    if child.is_symlink() and not cfg.follow_symlinks:
                        continue
                    if not child.is_dir():
                        continue
                    if not path_allowed(child, cfg):
                        continue
                    next(child.iterdir(), None)
                except PermissionError:
                    out.skipped_dirs.append(str(child))
                    out.incomplete = True
                    emit(f"Skipped (no permission): {child}")
                    continue
                except OSError as exc:
                    out.errors.append(f"{child}: {exc}")
                    out.incomplete = True
                    continue
                kept_dirs.append(name)
            dirnames[:] = kept_dirs

            for name in sorted(filenames):
                if cancelled():
                    out.incomplete = True
                    break
                if name.startswith("."):
                    continue
                path = Path(dirpath) / name
                if should_skip(path, config=cfg, explicit=False):
                    continue
                try:
                    path_key = str(path.resolve(strict=False))
                except OSError:
                    path_key = str(path)
                if not past_cursor:
                    if path_key == cursor or str(path) == str(resume_after):
                        past_cursor = True
                    continue
                kind = kind_for(path)
                if kind is None:
                    if not include_unsupported:
                        continue
                    kind = "other"
                try:
                    if path.is_symlink() and not cfg.follow_symlinks:
                        # Still register symlink metadata via lstat if target is a file.
                        st = path.lstat()
                    else:
                        st = path.stat()
                except PermissionError:
                    out.errors.append(f"No permission: {path}")
                    out.files.append(
                        DiscoveredFile(path=path, kind=kind, size=0, mtime_ns=0, inode=None, error="permission_denied")
                    )
                    out.last_path = path_key
                    continue
                except OSError as exc:
                    out.errors.append(f"{path}: {exc}")
                    out.files.append(
                        DiscoveredFile(path=path, kind=kind, size=0, mtime_ns=0, inode=None, error=str(exc))
                    )
                    out.last_path = path_key
                    continue
                # Empty files stay in the registry (metadata-only); processing skips content.
                out.files.append(
                    DiscoveredFile(
                        path=path,
                        kind=kind,
                        size=int(st.st_size),
                        mtime_ns=int(st.st_mtime_ns),
                        inode=int(getattr(st, "st_ino", 0) or 0) or None,
                    )
                )
                out.last_path = path_key
                if max_files is not None and len(out.files) >= max_files:
                    out.truncated = True
                    out.incomplete = True
                    emit(f"Discovery batch paused at {max_files} files (more may remain)")
                    return out
    except OSError as exc:
        out.errors.append(f"Walk interrupted: {exc}")
        out.incomplete = True

    if cursor and not past_cursor:
        # Cursor vanished (moved/deleted) — restart from beginning rather than empty.
        emit("Resume cursor not found — rediscovering from start")
        return discover(
            root,
            max_files=max_files,
            max_file_bytes=max_file_bytes,
            config=cfg,
            on_event=on_event,
            should_cancel=should_cancel,
            include_unsupported=include_unsupported,
            resume_after=None,
        )

    return out


def discover_paths(root: Path | str, **kwargs) -> list[Path]:
    """Back-compat: return Path list from discover()."""
    return [item.path for item in discover(root, **kwargs).files]
