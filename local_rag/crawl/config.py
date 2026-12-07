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
        "local_rag",
        "Shelf-app",
        "Shelf",
    ],
    "exclude_filenames": [
        "readme",
        "readme.md",
        "requirements.txt",
        "desktop_app.py",
    ],
    "exclude_name_prefixes": ["readme"],
    "exclude_suffixes": [".pyc", ".log", ".egg-info"],
    "max_depth": None,
    "follow_symlinks": False,
}


@dataclass
class CrawlConfig:
    exclude_dirs: set[str] = field(default_factory=set)
    exclude_filenames: set[str] = field(default_factory=set)
    exclude_name_prefixes: tuple[str, ...] = ()
    exclude_suffixes: set[str] = field(default_factory=set)
    max_depth: int | None = None
    follow_symlinks: bool = False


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
        max_depth=raw.get("max_depth"),
        follow_symlinks=bool(raw.get("follow_symlinks")),
    )
