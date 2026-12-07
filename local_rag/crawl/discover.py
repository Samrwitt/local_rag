"""Intelligent recursive file discovery with soft permission failures."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from local_rag.crawl.config import CrawlConfig, load_crawl_config
from local_rag.extract import kind_for
from local_rag.ops.limits import DEFAULT_MAX_FILE_BYTES, DEFAULT_MAX_FILES


@dataclass
class DiscoverResult:
    files: list[Path] = field(default_factory=list)
    skipped_dirs: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    truncated: bool = False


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
                (parent / "local_rag").is_dir() or (parent / "Run-Shelf").exists() or (parent / "Run-Shelf.sh").exists()
            ):
                return True
        except OSError:
            continue
    return False


def should_skip(
    path: Path,
    *,
    config: CrawlConfig | None = None,
    explicit: bool = False,
) -> bool:
    """Skip project/meta files so they never become fake trip evidence."""
    cfg = config or load_crawl_config()
    name = path.name.lower()
    if name in cfg.exclude_filenames or any(name.startswith(p) for p in cfg.exclude_name_prefixes):
        return True
    if path.suffix.lower() in cfg.exclude_suffixes:
        return True
    if name.endswith(".py") and _is_shelf_tree(path):
        return True
    if _is_shelf_tree(path):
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
    max_files: int = DEFAULT_MAX_FILES,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
    config: CrawlConfig | None = None,
    on_event=None,
) -> DiscoverResult:
    """Recursively find supported files. Never modifies originals."""
    cfg = config or load_crawl_config()
    root = Path(root).expanduser()
    try:
        root = root.resolve()
    except OSError as exc:
        return DiscoverResult(errors=[f"Cannot resolve {root}: {exc}"])

    if not root.is_dir():
        return DiscoverResult(errors=[f"Not a folder: {root}"])

    def emit(message: str) -> None:
        if on_event:
            on_event(message)

    out = DiscoverResult()
    root_depth = len(root.parts)

    try:
        walker = os.walk(root, followlinks=cfg.follow_symlinks)
    except OSError as exc:
        out.errors.append(f"Cannot walk {root}: {exc}")
        return out

    for dirpath, dirnames, filenames in walker:
        depth = len(Path(dirpath).parts) - root_depth
        if cfg.max_depth is not None and depth > cfg.max_depth:
            dirnames[:] = []
            continue

        kept_dirs = []
        for name in list(dirnames):
            if name.startswith(".") or name.lower() in cfg.exclude_dirs:
                continue
            child = Path(dirpath) / name
            try:
                if not child.is_dir():
                    continue
                # Probe readability without failing the whole walk.
                next(child.iterdir(), None)
            except PermissionError:
                out.skipped_dirs.append(str(child))
                emit(f"Skipped (no permission): {child}")
                continue
            except OSError as exc:
                out.errors.append(f"{child}: {exc}")
                continue
            kept_dirs.append(name)
        dirnames[:] = kept_dirs

        for name in sorted(filenames):
            if name.startswith("."):
                continue
            path = Path(dirpath) / name
            if should_skip(path, config=cfg, explicit=False):
                continue
            if kind_for(path) is None:
                continue
            try:
                st = path.stat()
            except PermissionError:
                out.errors.append(f"No permission: {path}")
                continue
            except OSError as exc:
                out.errors.append(f"{path}: {exc}")
                continue
            if st.st_size == 0 or st.st_size > max_file_bytes:
                continue
            out.files.append(path)
            if len(out.files) >= max_files:
                out.truncated = True
                return out
    return out
