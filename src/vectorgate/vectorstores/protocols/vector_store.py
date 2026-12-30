from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

from vectorgate.vectorstores.models.collection_info import CollectionInfo
from vectorgate.vectorstores.models.vector_point import VectorPoint
from vectorgate.vectorstores.models.vector_search_hit import VectorSearchHit
from vectorgate.vectorstores.models.vector_store_capabilities import (
    VectorStoreCapabilities,
)


@runtime_checkable
class VectorStoreProvider(Protocol):
    @property
    def provider_name(self) -> str: ...

    @property
    def capabilities(self) -> VectorStoreCapabilities: ...

    def collection_exists(self, collection_name: str) -> bool: ...

    def list_collections(self) -> list[str]: ...

    def create_collection(
        self,
        collection_name: str,
        vector_size: int,
        named_vectors: dict[str, int] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None: ...

    def delete_collection(self, collection_name: str) -> None: ...

    def get_collection_info(self, collection_name: str) -> CollectionInfo: ...

    def upsert_points(
        self,
        collection_name: str,
        points: Sequence[VectorPoint],
    ) -> None: ...

    def search(
        self,
        collection_name: str,
        query_vector: Sequence[float],
        limit: int,
        vector_name: str | None = None,
    ) -> list[VectorSearchHit]: ...

    def resolve_alias(self, alias_name: str) -> str | None: ...

    def swap_alias(
        self,
        alias_name: str,
        target_collection: str,
        current_collection: str | None = None,
    ) -> None: ...

    def delete_alias(self, alias_name: str) -> None: ...

    def list_aliases(self) -> dict[str, str]: ...
