from collections.abc import Sequence
from typing import Any, Final

from vectorgate.config.models.config import VectorGateConfig
from vectorgate.config.models.pinecone_config import PineconeConfig
from vectorgate.vectorstores.models.collection_info import CollectionInfo
from vectorgate.vectorstores.models.vector_point import VectorPoint
from vectorgate.vectorstores.models.vector_search_hit import VectorSearchHit
from vectorgate.vectorstores.models.vector_store_capabilities import (
    VectorStoreCapabilities,
)

PINECONE_CAPABILITIES: Final[VectorStoreCapabilities] = VectorStoreCapabilities(
    native_aliases=True,
    cross_dimension_aliases=False,
    named_vectors=False,
    editable_metadata=False,
)
ALIAS_NAMESPACE: Final[str] = "__vectorgate_aliases__"
ALIAS_ID_PREFIX: Final[str] = "alias:"


def _create_pinecone_client(config: PineconeConfig) -> Any:
    if config.api_key is None or not config.api_key.get_secret_value().strip():
        raise ValueError(
            "Pinecone API key is required to connect to Pinecone. "
            "Set PINECONE_API_KEY or VECTORGATE_PINECONE_API_KEY."
        )
    try:
        from pinecone import Pinecone
    except ImportError as exc:
        raise RuntimeError(
            "Pinecone vector store requires the 'pinecone' package. "
            "Install it with: pip install 'vectorgate[pinecone]'"
        ) from exc

    return Pinecone(api_key=config.api_key.get_secret_value())


class PineconeVectorStore:
    def __init__(
        self,
        index: Any | None = None,
        client: Any | None = None,
        config: VectorGateConfig | PineconeConfig | None = None,
    ) -> None:
        if isinstance(config, VectorGateConfig):
            resolved_config = config.pinecone
        elif isinstance(config, PineconeConfig):
            resolved_config = config
        else:
            resolved_config = PineconeConfig()

        self._config: PineconeConfig = resolved_config
        self._client: Any | None = client
        self._collection_dimensions: dict[str, int] = {}
        self._aliases: dict[str, str] = {}

        if index is not None:
            self._index: Any = index
        else:
            if self._client is None:
                self._client = _create_pinecone_client(resolved_config)
            if resolved_config.host:
                self._index = self._client.Index(host=resolved_config.host)
            else:
                self._index = self._client.Index(resolved_config.index_name)

    @property
    def index(self) -> Any:
        return self._index

    @property
    def client(self) -> Any | None:
        return self._client

    @property
    def provider_name(self) -> str:
        return "pinecone"

    @property
    def capabilities(self) -> VectorStoreCapabilities:
        return PINECONE_CAPABILITIES

    def _get_index_stats(self) -> Any:
        return self._index.describe_index_stats()

    def _get_index_dimension(self) -> int | None:
        stats = self._get_index_stats()
        dim = (
            stats.get("dimension")
            if isinstance(stats, dict)
            else getattr(stats, "dimension", None)
        )
        return int(dim) if isinstance(dim, int) else None

    def _get_namespaces(self) -> dict[str, Any]:
        stats = self._get_index_stats()
        namespaces = (
            stats.get("namespaces", {})
            if isinstance(stats, dict)
            else getattr(stats, "namespaces", None) or {}
        )
        return dict(namespaces) if isinstance(namespaces, dict) else {}

    def collection_exists(self, collection_name: str) -> bool:
        return collection_name in self.list_collections()

    def list_collections(self) -> list[str]:
        namespaces = set(self._get_namespaces().keys()) | set(
            self._collection_dimensions.keys()
        )
        namespaces.discard(ALIAS_NAMESPACE)
        namespaces.discard("")
        return sorted(str(name) for name in namespaces)

    def create_collection(
        self,
        collection_name: str,
        vector_size: int,
        named_vectors: dict[str, int] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        if named_vectors:
            raise ValueError(
                "Pinecone does not support named vectors (multimodal collections). "
                "Use a vector store with named_vectors=True such as Qdrant or OpenSearch."
            )
        index_dim = self._get_index_dimension()
        if index_dim is not None and index_dim != vector_size:
            raise ValueError(
                f"Pinecone index '{self._config.index_name}' has fixed dimension {index_dim}, "
                f"which conflicts with requested vector_size {vector_size}. "
                "All namespaces in a Pinecone index must share the same dimension."
            )
        self._collection_dimensions[collection_name] = vector_size

    def delete_collection(self, collection_name: str) -> None:
        self._index.delete(delete_all=True, namespace=collection_name)
        self._collection_dimensions.pop(collection_name, None)

    def get_collection_info(self, collection_name: str) -> CollectionInfo:
        dim = (
            self._collection_dimensions.get(collection_name)
            or self._get_index_dimension()
        )
        return CollectionInfo(name=collection_name, dimension=dim)

    def upsert_points(
        self,
        collection_name: str,
        points: Sequence[VectorPoint],
    ) -> None:
        if not points:
            return
        vectors: list[dict[str, Any]] = []
        for pt in points:
            if isinstance(pt.vector, dict):
                raise ValueError(
                    "Pinecone does not support named vectors on points. "
                    "Provide a single dense vector per point."
                )
            vectors.append(
                {
                    "id": pt.id,
                    "values": list(pt.vector),
                    "metadata": dict(pt.payload),
                }
            )
        self._index.upsert(vectors=vectors, namespace=collection_name)

    def search(
        self,
        collection_name: str,
        query_vector: Sequence[float],
        limit: int,
        vector_name: str | None = None,
    ) -> list[VectorSearchHit]:
        if vector_name is not None:
            raise ValueError(
                "Pinecone does not support named vector search (vector_name must be None)."
            )
        response = self._index.query(
            vector=list(query_vector),
            top_k=limit,
            include_metadata=True,
            namespace=collection_name,
        )
        raw_matches = (
            response.get("matches", [])
            if isinstance(response, dict)
            else getattr(response, "matches", None) or []
        )
        hits: list[VectorSearchHit] = []
        for match in raw_matches:
            if isinstance(match, dict):
                match_id = str(match.get("id", ""))
                score = float(match.get("score", 0.0))
                payload = dict(match.get("metadata") or {})
            else:
                match_id = str(getattr(match, "id", ""))
                score = float(getattr(match, "score", 0.0))
                payload = dict(getattr(match, "metadata", None) or {})
            hits.append(VectorSearchHit(id=match_id, score=score, payload=payload))
        return hits

    def resolve_alias(self, alias_name: str) -> str | None:
        return self._aliases.get(alias_name)

    def swap_alias(
        self,
        alias_name: str,
        target_collection: str,
        current_collection: str | None = None,
    ) -> None:
        index_dim = self._get_index_dimension()
        target_dim = self._collection_dimensions.get(target_collection)
        current_dim = (
            self._collection_dimensions.get(current_collection)
            if current_collection is not None
            else None
        )
        if (
            current_dim is not None
            and target_dim is not None
            and current_dim != target_dim
        ):
            raise ValueError(
                "Pinecone does not support cross-dimension alias swaps: "
                f"'{current_collection}' (dim={current_dim}) -> "
                f"'{target_collection}' (dim={target_dim})."
            )
        if index_dim is not None and target_dim is not None and target_dim != index_dim:
            raise ValueError(
                f"Cannot swap alias '{alias_name}' to '{target_collection}' (dim={target_dim}): "
                f"conflicts with Pinecone index dimension {index_dim}."
            )

        pointer_dim = index_dim if index_dim is not None and index_dim > 0 else 1
        pointer_vector = [1.0] + [0.0] * (pointer_dim - 1)
        self._index.upsert(
            vectors=[
                {
                    "id": f"{ALIAS_ID_PREFIX}{alias_name}",
                    "values": pointer_vector,
                    "metadata": {
                        "alias": alias_name,
                        "target": target_collection,
                    },
                }
            ],
            namespace=ALIAS_NAMESPACE,
        )
        self._aliases[alias_name] = target_collection

    def delete_alias(self, alias_name: str) -> None:
        self._index.delete(
            ids=[f"{ALIAS_ID_PREFIX}{alias_name}"], namespace=ALIAS_NAMESPACE
        )
        self._aliases.pop(alias_name, None)

    def list_aliases(self) -> dict[str, str]:
        return dict(self._aliases)
