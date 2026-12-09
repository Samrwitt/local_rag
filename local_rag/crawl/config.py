"""Load crawl exclusion config (local JSON; no network)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from local_rag.settings import DATA_DIR

DEFAULT_CONFIG_PATH = DATA_DIR / "config" / "crawl.json"

_FALLBACK = {
    "exclude_dirs": [
        ".git",
        "node_modules",
        "__pycache__",
        ".venv",
        "venv",
        ".cache",
        ".npm",
        ".local",
        ".config",
        ".thumbnails",
        "Trash",
        ".Trash",
        ".Trash-1000",
        "Cache",
        "Caches",
        "CachedData",
        "Code Cache",
        "GPUCache",
        "Proc",
        "sys",
        "dev",
        "lost+found",
        "AppData",
        "Application Data",
        "System Volume Information",
        "$Recycle.Bin",
        "Windows",
        "Program Files",
        "Program Files (x86)",
        "ProgramData",
        ".steam",
        ".wine",
        "site-packages",
        ".tox",
        ".mypy_cache",
        ".pytest_cache",
        ".gradle",
        "DerivedData",
    ],
    "exclude_filenames": [
        "desktop_app.py",
        "run-shelf",
        "shelf-start",
        ".env",
        ".env.local",
        "credentials.json",
        "secrets.json",
        "id_rsa",
        "id_ed25519",
        "id_rsa.pub",
        "id_ed25519.pub",
        "thumbs.db",
        "desktop.ini",
        ".ds_store",
    ],
    "exclude_name_prefixes": ["~$", ".~"],
    "exclude_suffixes": [
        ".pyc",
        ".pyo",
        ".log",
        ".egg-info",
        ".tmp",
        ".swp",
        ".swo",
        ".pem",
        ".key",
        ".p12",
        ".pfx",
        ".crt",
        ".cer",
        ".sqlite-journal",
        ".sqlite-wal",
        ".sqlite-shm",
    ],
    "shelf_only_exclude_filenames": [
        "readme",
        "readme.md",
        "requirements.txt",
        "desktop_app.py",
    ],
    "max_depth": None,
    "follow_symlinks": False,
    "authorized_roots": [],
}


@dataclass
class CrawlConfig:
    exclude_dirs: set[str] = field(default_factory=set)
    exclude_filenames: set[str] = field(default_factory=set)
    exclude_name_prefixes: tuple[str, ...] = ()
    exclude_suffixes: set[str] = field(default_factory=set)
    shelf_only_exclude_filenames: set[str] = field(default_factory=set)
    max_depth: int | None = None
    follow_symlinks: bool = False
    authorized_roots: list[str] = field(default_factory=list)


def load_crawl_config(path: Path | None = None) -> CrawlConfig:
    cfg_path = path or DEFAULT_CONFIG_PATH
    raw = dict(_FALLBACK)
    if cfg_path.is_file():
        try:
            raw.update(json.loads(cfg_path.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError):
            pass
    return CrawlConfig(
        exclude_dirs={str(x).lower() for x in (raw.get("exclude_dirs") or [])},
        exclude_filenames={str(x).lower() for x in (raw.get("exclude_filenames") or [])},
        exclude_name_prefixes=tuple(str(x).lower() for x in (raw.get("exclude_name_prefixes") or [])),
        exclude_suffixes={str(x).lower() for x in (raw.get("exclude_suffixes") or [])},
        shelf_only_exclude_filenames={
            str(x).lower() for x in (raw.get("shelf_only_exclude_filenames") or [])
        },
        max_depth=raw.get("max_depth"),
        follow_symlinks=bool(raw.get("follow_symlinks")),
        authorized_roots=[str(x) for x in (raw.get("authorized_roots") or [])],
    )
