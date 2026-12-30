from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Final
from unittest import TestCase
from unittest.mock import MagicMock

from vectorgate.indexing import IndexingService
from vectorgate.vectorstores import (
    CollectionInfo,
    VectorPoint,
    VectorSearchHit,
    VectorStoreCapabilities,
)


class _FakeEmbeddingProvider:
    @property
    def dimension(self) -> int:
        return 4

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [[0.1, 0.2, 0.3, 0.4] for _ in texts]

    def embed_queries(self, texts: Sequence[str]) -> list[list[float]]:
        return [[0.1, 0.2, 0.3, 0.4] for _ in texts]


class _InMemoryVectorStore:
    def __init__(
        self,
        provider_name: str = "in-memory",
        named_vectors: bool = False,
    ) -> None:
        self._provider_name: Final[str] = provider_name
        self._capabilities: Final[VectorStoreCapabilities] = VectorStoreCapabilities(
            native_aliases=True,
            cross_dimension_aliases=True,
            named_vectors=named_vectors,
            editable_metadata=False,
        )
        self.collections: dict[str, list[VectorPoint]] = {}
        self.aliases: dict[str, str] = {}

    @property
    def provider_name(self) -> str:
        return self._provider_name

    @property
    def capabilities(self) -> VectorStoreCapabilities:
        return self._capabilities

    def collection_exists(self, collection_name: str) -> bool:
        return collection_name in self.collections

    def list_collections(self) -> list[str]:
        return sorted(self.collections.keys())

    def create_collection(
        self,
        collection_name: str,
        vector_size: int,
        named_vectors: dict[str, int] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.collections[collection_name] = []

    def delete_collection(self, collection_name: str) -> None:
        self.collections.pop(collection_name, None)

    def get_collection_info(self, collection_name: str) -> CollectionInfo:
        return CollectionInfo(name=collection_name, dimension=4)

    def upsert_points(
        self,
        collection_name: str,
        points: Sequence[VectorPoint],
    ) -> None:
        self.collections[collection_name].extend(points)

    def search(
        self,
        collection_name: str,
        query_vector: Sequence[float],
        limit: int,
        vector_name: str | None = None,
    ) -> list[VectorSearchHit]:
        return []

    def resolve_alias(self, alias_name: str) -> str | None:
        return self.aliases.get(alias_name)

    def swap_alias(
        self,
        alias_name: str,
        target_collection: str,
        current_collection: str | None = None,
    ) -> None:
        self.aliases[alias_name] = target_collection

    def delete_alias(self, alias_name: str) -> None:
        self.aliases.pop(alias_name, None)

    def list_aliases(self) -> dict[str, str]:
        return dict(self.aliases)


class TestIndexingServiceVectorStore(TestCase):
    def test_build_operates_via_custom_vector_store_provider(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            docs_dir = Path(tmp_dir)
            (docs_dir / "runbook.md").write_text(
                "Zero downtime swap.", encoding="utf-8"
            )

            store = _InMemoryVectorStore(
                provider_name="custom-mem", named_vectors=False
            )
            service: Final[IndexingService] = IndexingService(
                vector_store=store,
                embedding_provider=_FakeEmbeddingProvider(),
            )

            summary = service.build(docs_dir=docs_dir, version="v1")

            self.assertEqual(summary.collection_name, "docs_v1")
            self.assertEqual(summary.documents_processed, 1)
            self.assertEqual(summary.total_chunks, 1)
            self.assertIn("docs_v1", store.collections)
            self.assertEqual(len(store.collections["docs_v1"]), 1)
            point = store.collections["docs_v1"][0]
            self.assertEqual(point.payload["doc_id"], "runbook")
            self.assertEqual(point.payload["source"], "runbook.md")

    def test_build_backward_compatible_qdrant_client_injection(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            docs_dir = Path(tmp_dir)
            (docs_dir / "guide.md").write_text(
                "Backward compatibility check.", encoding="utf-8"
            )

            mock_client = MagicMock()
            mock_client.collection_exists.return_value = False
            service: Final[IndexingService] = IndexingService(
                client=mock_client,
                embedding_provider=_FakeEmbeddingProvider(),
            )

            summary = service.build(docs_dir=docs_dir, version="v1-compat")

            self.assertEqual(summary.collection_name, "docs_v1-compat")
            self.assertEqual(summary.total_chunks, 1)
            mock_client.create_collection.assert_called_once()
            mock_client.upsert.assert_called_once()

    def test_build_multimodal_fails_fast_when_provider_lacks_named_vectors(
        self,
    ) -> None:
        with TemporaryDirectory() as tmp_dir:
            docs_dir = Path(tmp_dir)
            (docs_dir / "guide.md").write_text("Multimodal test.", encoding="utf-8")

            store = _InMemoryVectorStore(
                provider_name="chroma-lite", named_vectors=False
            )
            service: Final[IndexingService] = IndexingService(
                vector_store=store,
                embedding_provider=_FakeEmbeddingProvider(),
            )

            with self.assertRaises(ValueError) as ctx:
                service.build(docs_dir=docs_dir, version="v1-mm", multimodal=True)

            self.assertIn("chroma-lite", str(ctx.exception))
            self.assertIn("named multimodal vectors", str(ctx.exception))
            self.assertEqual(store.collections, {})
