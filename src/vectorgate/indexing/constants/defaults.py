from re import Pattern
from re import compile as re_compile
from typing import Final

from vectorgate.config import load_config
from vectorgate.config.models.indexer_config import IndexerConfig

DEFAULT_INDEXER_CONFIG: Final[IndexerConfig] = load_config().indexer
COLLECTION_PREFIX: Final[str] = DEFAULT_INDEXER_CONFIG.collection_prefix
VERSION_PATTERN: Final[Pattern[str]] = re_compile(
    DEFAULT_INDEXER_CONFIG.version_pattern
)
