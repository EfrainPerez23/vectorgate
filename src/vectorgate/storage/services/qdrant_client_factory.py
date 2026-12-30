from typing import Final

from qdrant_client import QdrantClient

from vectorgate.config import VectorGateConfig


def create_qdrant_client(config: VectorGateConfig) -> QdrantClient:
    api_key: Final[str | None] = (
        config.qdrant.api_key.get_secret_value()
        if config.qdrant.api_key is not None
        else None
    )
    return QdrantClient(
        url=config.qdrant.url,
        api_key=api_key,
        timeout=config.qdrant.timeout,
    )
