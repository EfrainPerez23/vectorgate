from collections.abc import Sequence
from typing import Any, Final

from qdrant_client import QdrantClient
from qdrant_client.models import (
    CreateAlias,
    CreateAliasOperation,
    DeleteAlias,
    DeleteAliasOperation,
    Distance,
    PointStruct,
    VectorParams,
)

from vectorgate.config.models.config import VectorGateConfig
from vectorgate.config.models.qdrant_config import QdrantConfig
from vectorgate.storage.services.qdrant_client_factory import create_qdrant_client
from vectorgate.vectorstores.models.collection_info import CollectionInfo
from vectorgate.vectorstores.models.vector_point import VectorPoint
from vectorgate.vectorstores.models.vector_search_hit import VectorSearchHit
from vectorgate.vectorstores.models.vector_store_capabilities import (
    VectorStoreCapabilities,
)

QDRANT_CAPABILITIES: Final[VectorStoreCapabilities] = VectorStoreCapabilities(
    native_aliases=True,
    cross_dimension_aliases=True,
    named_vectors=True,
    editable_metadata=True,
)


class QdrantVectorStore:
    def __init__(
        self,
        client: QdrantClient | None = None,
        config: VectorGateConfig | QdrantConfig | None = None,
    ) -> None:
        if client is not None:
            self._client: QdrantClient = client
        elif isinstance(config, VectorGateConfig):
            self._client = create_qdrant_client(config)
        elif isinstance(config, QdrantConfig):
            api_key = (
                config.api_key.get_secret_value()
                if config.api_key is not None
                else None
            )
            self._client = QdrantClient(
                url=config.url, api_key=api_key, timeout=config.timeout
            )
        else:
            self._client = create_qdrant_client()

    @property
    def client(self) -> QdrantClient:
        return self._client

    @property
    def provider_name(self) -> str:
        return "qdrant"

    @property
    def capabilities(self) -> VectorStoreCapabilities:
        return QDRANT_CAPABILITIES

    def collection_exists(self, collection_name: str) -> bool:
        return bool(self._client.collection_exists(collection_name))

    def list_collections(self) -> list[str]:
        response = self._client.get_collections()
        return [item.name for item in response.collections]

    def create_collection(
        self,
        collection_name: str,
        vector_size: int,
        named_vectors: dict[str, int] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        if named_vectors:
            vectors_config: VectorParams | dict[str, VectorParams] = {
                name: VectorParams(size=dim, distance=Distance.COSINE)
                for name, dim in named_vectors.items()
            }
        else:
            vectors_config = VectorParams(size=vector_size, distance=Distance.COSINE)
        self._client.create_collection(
            collection_name=collection_name,
            vectors_config=vectors_config,
        )

    def delete_collection(self, collection_name: str) -> None:
        self._client.delete_collection(collection_name=collection_name)

    def get_collection_info(self, collection_name: str) -> CollectionInfo:
        info = self._client.get_collection(collection_name=collection_name)
        vectors = getattr(
            getattr(getattr(info, "config", None), "params", None), "vectors", None
        )
        if isinstance(vectors, dict):
            named = {
                str(k): int(v.size) for k, v in vectors.items() if hasattr(v, "size")
            }
            return CollectionInfo(name=collection_name, named_vectors=named)
        dim = (
            int(vectors.size)
            if vectors is not None and hasattr(vectors, "size")
            else None
        )
        return CollectionInfo(name=collection_name, dimension=dim)

    def upsert_points(
        self,
        collection_name: str,
        points: Sequence[VectorPoint],
    ) -> None:
        qdrant_points = [
            PointStruct(
                id=int(pt.id) if pt.id.isdigit() else pt.id,
                vector=pt.vector,
                payload=dict(pt.payload),
            )
            for pt in points
        ]
        self._client.upsert(collection_name=collection_name, points=qdrant_points)

    def search(
        self,
        collection_name: str,
        query_vector: Sequence[float],
        limit: int,
        vector_name: str | None = None,
    ) -> list[VectorSearchHit]:
        kwargs: dict[str, Any] = {
            "collection_name": collection_name,
            "query": list(query_vector),
            "limit": limit,
        }
        if vector_name is not None:
            kwargs["using"] = vector_name
        response = self._client.query_points(**kwargs)
        hits: list[VectorSearchHit] = []
        for point in response.points:
            hits.append(
                VectorSearchHit(
                    id=str(getattr(point, "id", "")),
                    score=float(getattr(point, "score", 0.0) or 0.0),
                    payload=dict(point.payload or {}),
                )
            )
        return hits

    def resolve_alias(self, alias_name: str) -> str | None:
        aliases = self.list_aliases()
        return aliases.get(alias_name)

    def swap_alias(
        self,
        alias_name: str,
        target_collection: str,
        current_collection: str | None = None,
    ) -> None:
        operations: list[DeleteAliasOperation | CreateAliasOperation] = []
        if current_collection is not None:
            operations.append(
                DeleteAliasOperation(delete_alias=DeleteAlias(alias_name=alias_name))
            )
        operations.append(
            CreateAliasOperation(
                create_alias=CreateAlias(
                    collection_name=target_collection,
                    alias_name=alias_name,
                )
            )
        )
        self._client.update_collection_aliases(change_aliases_operations=operations)

    def delete_alias(self, alias_name: str) -> None:
        self._client.update_collection_aliases(
            change_aliases_operations=[
                DeleteAliasOperation(delete_alias=DeleteAlias(alias_name=alias_name))
            ]
        )

    def list_aliases(self) -> dict[str, str]:
        response = self._client.get_aliases()
        return {entry.alias_name: entry.collection_name for entry in response.aliases}
