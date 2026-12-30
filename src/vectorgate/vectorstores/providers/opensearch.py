from collections.abc import Sequence
from typing import Any, Final

from vectorgate.config.models.config import VectorGateConfig
from vectorgate.config.models.opensearch_config import OpenSearchConfig
from vectorgate.vectorstores.models.collection_info import CollectionInfo
from vectorgate.vectorstores.models.vector_point import VectorPoint
from vectorgate.vectorstores.models.vector_search_hit import VectorSearchHit
from vectorgate.vectorstores.models.vector_store_capabilities import (
    VectorStoreCapabilities,
)

OPENSEARCH_CAPABILITIES: Final[VectorStoreCapabilities] = VectorStoreCapabilities(
    native_aliases=True,
    cross_dimension_aliases=True,
    named_vectors=True,
    editable_metadata=True,
)
DEFAULT_VECTOR_FIELD: Final[str] = "vector"
META_FIELD: Final[str] = "_meta"


def _create_opensearch_client(config: OpenSearchConfig) -> Any:
    try:
        from opensearchpy import OpenSearch
    except ImportError as exc:
        raise RuntimeError(
            "OpenSearch vector store requires the 'opensearch-py' package. "
            "Install it with: pip install 'vectorgate[opensearch]'"
        ) from exc

    kwargs: dict[str, Any] = {
        "hosts": list(config.hosts),
        "verify_certs": config.verify_certs,
        "timeout": config.timeout,
    }
    if config.api_key is not None:
        kwargs["headers"] = {
            "Authorization": f"ApiKey {config.api_key.get_secret_value()}"
        }
    elif config.username is not None or config.password is not None:
        if config.username is None or config.password is None:
            raise ValueError(
                "Both OpenSearch username and password must be configured for basic authentication."
            )
        kwargs["http_auth"] = (config.username, config.password.get_secret_value())

    return OpenSearch(**kwargs)


class OpenSearchVectorStore:
    def __init__(
        self,
        client: Any | None = None,
        config: VectorGateConfig | OpenSearchConfig | None = None,
    ) -> None:
        if isinstance(config, VectorGateConfig):
            resolved_config = config.opensearch
        elif isinstance(config, OpenSearchConfig):
            resolved_config = config
        else:
            resolved_config = OpenSearchConfig()

        self._config: OpenSearchConfig = resolved_config
        self._client: Any = (
            client if client is not None else _create_opensearch_client(resolved_config)
        )

    @property
    def client(self) -> Any:
        return self._client

    @property
    def provider_name(self) -> str:
        return "opensearch"

    @property
    def capabilities(self) -> VectorStoreCapabilities:
        return OPENSEARCH_CAPABILITIES

    def collection_exists(self, collection_name: str) -> bool:
        return bool(self._client.indices.exists(index=collection_name))

    def list_collections(self) -> list[str]:
        indices = self._client.indices.get(index="*")
        if not isinstance(indices, dict):
            return []
        return sorted(str(name) for name in indices if not str(name).startswith("."))

    def create_collection(
        self,
        collection_name: str,
        vector_size: int,
        named_vectors: dict[str, int] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        properties: dict[str, Any] = {}
        if named_vectors:
            for name, dim in named_vectors.items():
                properties[name] = {
                    "type": "knn_vector",
                    "dimension": dim,
                    "method": {
                        "name": "hnsw",
                        "space_type": "cosinesimil",
                        "engine": "nmslib",
                    },
                }
        else:
            properties[DEFAULT_VECTOR_FIELD] = {
                "type": "knn_vector",
                "dimension": vector_size,
                "method": {
                    "name": "hnsw",
                    "space_type": "cosinesimil",
                    "engine": "nmslib",
                },
            }

        mappings: dict[str, Any] = {"properties": properties}
        if metadata:
            mappings[META_FIELD] = dict(metadata)

        body: dict[str, Any] = {
            "settings": {"index": {"knn": True}},
            "mappings": mappings,
        }
        self._client.indices.create(index=collection_name, body=body)

    def delete_collection(self, collection_name: str) -> None:
        self._client.indices.delete(index=collection_name)

    def get_collection_info(self, collection_name: str) -> CollectionInfo:
        response = self._client.indices.get(index=collection_name)
        entry = response.get(collection_name, {}) if isinstance(response, dict) else {}
        mappings = entry.get("mappings", {}) if isinstance(entry, dict) else {}
        properties = (
            mappings.get("properties", {}) if isinstance(mappings, dict) else {}
        )
        raw_meta = mappings.get(META_FIELD) if isinstance(mappings, dict) else None
        meta = dict(raw_meta) if isinstance(raw_meta, dict) else None

        knn_fields: dict[str, int] = {}
        if isinstance(properties, dict):
            for field_name, field_def in properties.items():
                if (
                    isinstance(field_def, dict)
                    and field_def.get("type") == "knn_vector"
                ):
                    dim = field_def.get("dimension")
                    if isinstance(dim, int):
                        knn_fields[str(field_name)] = dim

        if list(knn_fields.keys()) == [DEFAULT_VECTOR_FIELD]:
            return CollectionInfo(
                name=collection_name,
                dimension=knn_fields[DEFAULT_VECTOR_FIELD],
                metadata=meta,
            )
        if knn_fields:
            return CollectionInfo(
                name=collection_name,
                named_vectors=knn_fields,
                metadata=meta,
            )
        return CollectionInfo(name=collection_name, metadata=meta)

    def upsert_points(
        self,
        collection_name: str,
        points: Sequence[VectorPoint],
    ) -> None:
        for pt in points:
            doc: dict[str, Any] = dict(pt.payload)
            if isinstance(pt.vector, dict):
                for vec_name, vec_values in pt.vector.items():
                    doc[vec_name] = list(vec_values)
            else:
                doc[DEFAULT_VECTOR_FIELD] = list(pt.vector)
            self._client.index(index=collection_name, id=pt.id, body=doc, refresh=True)

    def search(
        self,
        collection_name: str,
        query_vector: Sequence[float],
        limit: int,
        vector_name: str | None = None,
    ) -> list[VectorSearchHit]:
        field = vector_name or DEFAULT_VECTOR_FIELD
        body: dict[str, Any] = {
            "size": limit,
            "query": {
                "knn": {
                    field: {
                        "vector": list(query_vector),
                        "k": limit,
                    }
                }
            },
        }
        response = self._client.search(index=collection_name, body=body)
        raw_hits = (
            response.get("hits", {}).get("hits", [])
            if isinstance(response, dict)
            else []
        )
        hits: list[VectorSearchHit] = []
        for hit in raw_hits:
            source = dict(hit.get("_source") or {})
            source.pop(field, None)
            source.pop(DEFAULT_VECTOR_FIELD, None)
            hits.append(
                VectorSearchHit(
                    id=str(hit.get("_id", "")),
                    score=float(hit.get("_score", 0.0)),
                    payload=source,
                )
            )
        return hits

    def resolve_alias(self, alias_name: str) -> str | None:
        return self.list_aliases().get(alias_name)

    def swap_alias(
        self,
        alias_name: str,
        target_collection: str,
        current_collection: str | None = None,
    ) -> None:
        actions: list[dict[str, Any]] = []
        if current_collection is not None:
            actions.append(
                {"remove": {"index": current_collection, "alias": alias_name}}
            )
        actions.append({"add": {"index": target_collection, "alias": alias_name}})
        self._client.indices.update_aliases(body={"actions": actions})

    def delete_alias(self, alias_name: str) -> None:
        current = self.resolve_alias(alias_name)
        if current is None:
            return
        self._client.indices.update_aliases(
            body={"actions": [{"remove": {"index": current, "alias": alias_name}}]}
        )

    def list_aliases(self) -> dict[str, str]:
        response = self._client.indices.get_alias(name="*")
        if not isinstance(response, dict):
            return {}
        aliases: dict[str, str] = {}
        for index_name, index_data in response.items():
            if not isinstance(index_data, dict):
                continue
            index_aliases = index_data.get("aliases", {})
            if isinstance(index_aliases, dict):
                for alias_name in index_aliases:
                    aliases[str(alias_name)] = str(index_name)
        return aliases
