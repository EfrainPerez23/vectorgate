from collections.abc import Callable
from typing import Final, TypeAlias

from vectorgate.config.models.config import VectorGateConfig
from vectorgate.vectorstores.protocols.vector_store import VectorStoreProvider
from vectorgate.vectorstores.providers.chroma import ChromaVectorStore
from vectorgate.vectorstores.providers.milvus import MilvusVectorStore
from vectorgate.vectorstores.providers.opensearch import OpenSearchVectorStore
from vectorgate.vectorstores.providers.pgvector import PgVectorStore
from vectorgate.vectorstores.providers.pinecone import PineconeVectorStore
from vectorgate.vectorstores.providers.qdrant import QdrantVectorStore

VectorStoreBuilder: TypeAlias = Callable[[VectorGateConfig], VectorStoreProvider]

DEFAULT_VECTOR_STORES: Final[dict[str, VectorStoreBuilder]] = {
    "qdrant": lambda cfg: QdrantVectorStore(config=cfg),
    "pgvector": lambda cfg: PgVectorStore(config=cfg.vector_store.pgvector),
    "milvus": lambda cfg: MilvusVectorStore(config=cfg.vector_store.milvus),
    "opensearch": lambda cfg: OpenSearchVectorStore(config=cfg.vector_store.opensearch),
    "chroma": lambda cfg: ChromaVectorStore(config=cfg.vector_store.chroma),
    "pinecone": lambda cfg: PineconeVectorStore(config=cfg.vector_store.pinecone),
}
