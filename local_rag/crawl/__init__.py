"""File crawling / discovery (local disk only)."""

from local_rag.crawl.config import CrawlConfig, load_crawl_config
from local_rag.crawl.discover import (
    DiscoverResult,
    DiscoveredFile,
    discover,
    discover_paths,
    path_allowed,
    should_skip,
)

__all__ = [
    "CrawlConfig",
    "DiscoverResult",
    "DiscoveredFile",
    "discover",
    "discover_paths",
    "load_crawl_config",
    "path_allowed",
    "should_skip",
]
