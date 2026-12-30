from collections.abc import Sequence
from typing import Any, Final

from vectorgate.config.models.milvus_config import MilvusConfig
from vectorgate.vectorstores.models.collection_info import CollectionInfo
from vectorgate.vectorstores.models.vector_point import VectorPoint
from vectorgate.vectorstores.models.vector_search_hit import VectorSearchHit
from vectorgate.vectorstores.models.vector_store_capabilities import (
    VectorStoreCapabilities,
)

MILVUS_PROVIDER_NAME: Final[str] = "milvus"
MILVUS_CAPABILITIES: Final[VectorStoreCapabilities] = VectorStoreCapabilities(
    native_aliases=True,
    cross_dimension_aliases=True,
    named_vectors=False,
    editable_metadata=True,
)
_MILVUS_RESERVED_FIELDS: Final[frozenset[str]] = frozenset({"id", "vector"})


class MilvusVectorStore:
    def __init__(
        self,
        client: Any | None = None,
        config: MilvusConfig | None = None,
    ) -> None:
        self._config: MilvusConfig = config or MilvusConfig()
        if client is not None:
            self._client: Any = client
        else:
            self._client = self._create_client(self._config)

    @staticmethod
    def _create_client(config: MilvusConfig) -> Any:
        if not config.uri or not config.uri.strip():
            raise ValueError(
                "MilvusVectorStore requires a Milvus URI. "
                "Set VECTORGATE_MILVUS_URI or MILVUS_URI, or pass MilvusConfig(uri=...)."
            )
        try:
            from pymilvus import MilvusClient
        except ImportError as exc:
            raise RuntimeError(
                "Milvus support requires the 'milvus' optional extra. "
                "Install it with: pip install 'vectorgate[milvus]'"
            ) from exc

        kwargs: dict[str, Any] = {
            "uri": config.uri,
            "db_name": config.db_name,
            "timeout": config.timeout,
        }
        if config.token is not None and config.token.get_secret_value().strip():
            kwargs["token"] = config.token.get_secret_value()

        try:
            return MilvusClient(**kwargs)
        except Exception as exc:
            raise RuntimeError(
                "Failed to initialize MilvusClient. "
                "Verify VECTORGATE_MILVUS_URI, VECTORGATE_MILVUS_TOKEN, and server availability."
            ) from type(exc)("Milvus connection error")

    @property
    def provider_name(self) -> str:
        return MILVUS_PROVIDER_NAME

    @property
    def capabilities(self) -> VectorStoreCapabilities:
        return MILVUS_CAPABILITIES

    def collection_exists(self, collection_name: str) -> bool:
        return bool(self._client.has_collection(collection_name=collection_name))

    def list_collections(self) -> list[str]:
        return [str(name) for name in self._client.list_collections()]

    def create_collection(
        self,
        collection_name: str,
        vector_size: int,
        named_vectors: dict[str, int] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        if named_vectors:
            raise ValueError(
                "MilvusVectorStore does not support named_vectors "
                "(capabilities.named_vectors is False)."
            )
        if vector_size <= 0:
            raise ValueError(
                f"vector_size must be a positive integer, got {vector_size}."
            )
        self._client.create_collection(
            collection_name=collection_name,
            dimension=vector_size,
            id_type="string",
            max_length=512,
            metric_type="COSINE",
            auto_id=False,
        )

    def delete_collection(self, collection_name: str) -> None:
        self._client.drop_collection(collection_name=collection_name)

    def get_collection_info(self, collection_name: str) -> CollectionInfo:
        desc = self._client.describe_collection(collection_name=collection_name)
        dimension: int | None = None
        if isinstance(desc, dict):
            if "dimension" in desc and desc["dimension"] is not None:
                dimension = int(desc["dimension"])
            else:
                for field in desc.get("fields", []):
                    if isinstance(field, dict):
                        params = field.get("params", {})
                        if isinstance(params, dict) and "dim" in params:
                            dimension = int(params["dim"])
                            break
        return CollectionInfo(name=collection_name, dimension=dimension)

    def upsert_points(
        self,
        collection_name: str,
        points: Sequence[VectorPoint],
    ) -> None:
        if not points:
            return
        rows: list[dict[str, Any]] = []
        for point in points:
            if isinstance(point.vector, dict):
                raise ValueError(
                    "MilvusVectorStore does not support named vectors on points "
                    "(capabilities.named_vectors is False)."
                )
            row: dict[str, Any] = {
                "id": point.id,
                "vector": list(point.vector),
            }
            for key, value in point.payload.items():
                if key not in _MILVUS_RESERVED_FIELDS:
                    row[key] = value
            rows.append(row)
        self._client.upsert(collection_name=collection_name, data=rows)

    def search(
        self,
        collection_name: str,
        query_vector: Sequence[float],
        limit: int,
        vector_name: str | None = None,
    ) -> list[VectorSearchHit]:
        if vector_name is not None:
            raise ValueError(
                "MilvusVectorStore does not support named_vectors search "
                "(vector_name must be None)."
            )
        results = self._client.search(
            collection_name=collection_name,
            data=[list(query_vector)],
            limit=limit,
            output_fields=["*"],
        )
        raw_hits = results[0] if results else []
        hits: list[VectorSearchHit] = []
        for item in raw_hits:
            if not isinstance(item, dict):
                continue
            raw_entity = item.get("entity", {})
            payload = (
                {
                    str(k): v
                    for k, v in raw_entity.items()
                    if k not in _MILVUS_RESERVED_FIELDS
                }
                if isinstance(raw_entity, dict)
                else {}
            )
            score_val = item.get("distance", item.get("score", 0.0))
            hits.append(
                VectorSearchHit(
                    id=str(item.get("id", "")),
                    score=float(score_val),
                    payload=payload,
                )
            )
        return hits

    def resolve_alias(self, alias_name: str) -> str | None:
        try:
            desc = self._client.describe_alias(alias=alias_name)
        except Exception:
            return None
        if isinstance(desc, dict) and desc.get("collection_name"):
            return str(desc["collection_name"])
        return None

    def swap_alias(
        self,
        alias_name: str,
        target_collection: str,
        current_collection: str | None = None,
    ) -> None:
        existing = current_collection or self.resolve_alias(alias_name)
        if existing is not None:
            self._client.alter_alias(
                collection_name=target_collection,
                alias=alias_name,
            )
        else:
            self._client.create_alias(
                collection_name=target_collection,
                alias=alias_name,
            )

    def delete_alias(self, alias_name: str) -> None:
        self._client.drop_alias(alias=alias_name)

    def list_aliases(self) -> dict[str, str]:
        aliases: dict[str, str] = {}
        for collection_name in self.list_collections():
            resp = self._client.list_aliases(collection_name=collection_name)
            if isinstance(resp, dict):
                raw_aliases = resp.get("aliases", [])
            elif isinstance(resp, list):
                raw_aliases = resp
            else:
                raw_aliases = []
            for alias_name in raw_aliases:
                aliases[str(alias_name)] = collection_name
        return aliases
