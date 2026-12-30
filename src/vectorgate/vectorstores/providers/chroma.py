from collections.abc import Sequence
from typing import Any, Final

from vectorgate.config.models.chroma_config import ChromaConfig
from vectorgate.config.models.config import VectorGateConfig
from vectorgate.vectorstores.models.collection_info import CollectionInfo
from vectorgate.vectorstores.models.vector_point import VectorPoint
from vectorgate.vectorstores.models.vector_search_hit import VectorSearchHit
from vectorgate.vectorstores.models.vector_store_capabilities import (
    VectorStoreCapabilities,
)

CHROMA_CAPABILITIES: Final[VectorStoreCapabilities] = VectorStoreCapabilities(
    native_aliases=False,
    cross_dimension_aliases=True,
    named_vectors=False,
    editable_metadata=True,
)
CHROMA_ALIAS_ERROR: Final[str] = (
    "ChromaDB does not support native aliases; "
    "use control-plane alias state in DeploymentService."
)
CHROMA_DIMENSION_META_KEY: Final[str] = "vectorgate_dimension"


def _create_chroma_client(config: ChromaConfig) -> Any:
    try:
        from chromadb import EphemeralClient, HttpClient, PersistentClient
    except ImportError as exc:
        raise RuntimeError(
            "ChromaDB vector store requires the 'chromadb' package. "
            "Install it with: pip install 'vectorgate[chroma]'"
        ) from exc

    mode = config.mode.strip().lower()
    if mode == "ephemeral":
        return EphemeralClient()
    if mode == "persistent":
        path = config.persist_directory or ".vectorgate/chroma"
        return PersistentClient(path=path)
    if mode == "http":
        headers: dict[str, str] | None = None
        if config.auth_token is not None:
            headers = {
                "Authorization": f"Bearer {config.auth_token.get_secret_value()}"
            }
        return HttpClient(
            host=config.host,
            port=config.port,
            ssl=config.ssl,
            headers=headers,
            tenant=config.tenant,
            database=config.database,
        )
    raise ValueError(
        f"Unsupported ChromaDB mode '{config.mode}'. Expected 'ephemeral', 'persistent', or 'http'."
    )


class ChromaVectorStore:
    def __init__(
        self,
        client: Any | None = None,
        config: VectorGateConfig | ChromaConfig | None = None,
    ) -> None:
        if isinstance(config, VectorGateConfig):
            resolved_config = config.chroma
        elif isinstance(config, ChromaConfig):
            resolved_config = config
        else:
            resolved_config = ChromaConfig()

        self._config: ChromaConfig = resolved_config
        self._client: Any = (
            client if client is not None else _create_chroma_client(resolved_config)
        )

    @property
    def client(self) -> Any:
        return self._client

    @property
    def provider_name(self) -> str:
        return "chroma"

    @property
    def capabilities(self) -> VectorStoreCapabilities:
        return CHROMA_CAPABILITIES

    def collection_exists(self, collection_name: str) -> bool:
        return collection_name in self.list_collections()

    def list_collections(self) -> list[str]:
        raw_collections = self._client.list_collections()
        return [
            item if isinstance(item, str) else str(item.name)
            for item in raw_collections
        ]

    def create_collection(
        self,
        collection_name: str,
        vector_size: int,
        named_vectors: dict[str, int] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        if named_vectors:
            raise ValueError(
                "ChromaDB does not support named vectors (multimodal collections). "
                "Use a vector store with named_vectors=True such as Qdrant or OpenSearch."
            )
        col_metadata: dict[str, Any] = {
            "hnsw:space": "cosine",
            CHROMA_DIMENSION_META_KEY: vector_size,
        }
        if metadata:
            col_metadata.update(metadata)
        self._client.create_collection(name=collection_name, metadata=col_metadata)

    def delete_collection(self, collection_name: str) -> None:
        self._client.delete_collection(name=collection_name)

    def get_collection_info(self, collection_name: str) -> CollectionInfo:
        col = self._client.get_collection(name=collection_name)
        meta = dict(getattr(col, "metadata", None) or {})
        raw_dim = meta.get(CHROMA_DIMENSION_META_KEY)
        dimension = int(raw_dim) if isinstance(raw_dim, int) else None
        return CollectionInfo(
            name=collection_name,
            dimension=dimension,
            metadata=meta or None,
        )

    def upsert_points(
        self,
        collection_name: str,
        points: Sequence[VectorPoint],
    ) -> None:
        if not points:
            return
        col = self._client.get_collection(name=collection_name)
        ids: list[str] = []
        embeddings: list[list[float]] = []
        metadatas: list[dict[str, Any]] = []
        documents: list[str] = []
        for pt in points:
            if isinstance(pt.vector, dict):
                raise ValueError(
                    "ChromaDB does not support named vectors on points. "
                    "Provide a single dense vector per point."
                )
            ids.append(pt.id)
            embeddings.append(list(pt.vector))
            metadatas.append(dict(pt.payload))
            documents.append(str(pt.payload.get("text", "")))
        col.upsert(
            ids=ids,
            embeddings=embeddings,
            metadatas=metadatas,
            documents=documents,
        )

    def search(
        self,
        collection_name: str,
        query_vector: Sequence[float],
        limit: int,
        vector_name: str | None = None,
    ) -> list[VectorSearchHit]:
        if vector_name is not None:
            raise ValueError(
                "ChromaDB does not support named vector search (vector_name must be None)."
            )
        col = self._client.get_collection(name=collection_name)
        result = col.query(
            query_embeddings=[list(query_vector)],
            n_results=limit,
            include=["metadatas", "distances", "documents"],
        )
        ids_batch = result.get("ids") or [[]]
        distances_batch = result.get("distances") or [[]]
        metadatas_batch = result.get("metadatas") or [[]]

        ids = ids_batch[0] if ids_batch else []
        distances = distances_batch[0] if distances_batch else []
        metadatas = metadatas_batch[0] if metadatas_batch else []

        hits: list[VectorSearchHit] = []
        for idx, pt_id in enumerate(ids):
            dist = float(distances[idx]) if idx < len(distances) else 0.0
            meta = metadatas[idx] if idx < len(metadatas) and metadatas[idx] else {}
            hits.append(
                VectorSearchHit(
                    id=str(pt_id),
                    score=1.0 - dist,
                    payload=dict(meta),
                )
            )
        return hits

    def resolve_alias(self, alias_name: str) -> str | None:
        return None

    def swap_alias(
        self,
        alias_name: str,
        target_collection: str,
        current_collection: str | None = None,
    ) -> None:
        raise NotImplementedError(CHROMA_ALIAS_ERROR)

    def delete_alias(self, alias_name: str) -> None:
        raise NotImplementedError(CHROMA_ALIAS_ERROR)

    def list_aliases(self) -> dict[str, str]:
        return {}
