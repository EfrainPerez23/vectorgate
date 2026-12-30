from collections.abc import Sequence
from json import dumps
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Any, Final
from unittest import TestCase
from unittest.mock import MagicMock

from vectorgate.evaluation import EvaluationService
from vectorgate.storage import JsonStateStore
from vectorgate.vectorstores import (
    CollectionInfo,
    VectorPoint,
    VectorSearchHit,
    VectorStoreCapabilities,
)


class _FakeEmbeddingProvider:
    @property
    def dimension(self) -> int:
        return 2

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts]

    def embed_queries(self, texts: Sequence[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts]


class _FakeVectorStore:
    def __init__(self, collections: set[str], hits: list[VectorSearchHit]) -> None:
        self._collections: Final[set[str]] = collections
        self._hits: Final[list[VectorSearchHit]] = hits
        self.search_calls: list[dict[str, Any]] = []

    @property
    def provider_name(self) -> str:
        return "fake-store"

    @property
    def capabilities(self) -> VectorStoreCapabilities:
        return VectorStoreCapabilities(
            native_aliases=False,
            cross_dimension_aliases=True,
            named_vectors=False,
            editable_metadata=False,
        )

    def collection_exists(self, collection_name: str) -> bool:
        return collection_name in self._collections

    def list_collections(self) -> list[str]:
        return sorted(self._collections)

    def create_collection(
        self,
        collection_name: str,
        vector_size: int,
        named_vectors: dict[str, int] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self._collections.add(collection_name)

    def delete_collection(self, collection_name: str) -> None:
        self._collections.discard(collection_name)

    def get_collection_info(self, collection_name: str) -> CollectionInfo:
        return CollectionInfo(name=collection_name, dimension=2)

    def upsert_points(
        self,
        collection_name: str,
        points: Sequence[VectorPoint],
    ) -> None:
        return None

    def search(
        self,
        collection_name: str,
        query_vector: Sequence[float],
        limit: int,
        vector_name: str | None = None,
    ) -> list[VectorSearchHit]:
        self.search_calls.append(
            {
                "collection_name": collection_name,
                "query_vector": list(query_vector),
                "limit": limit,
                "vector_name": vector_name,
            }
        )
        return list(self._hits[:limit])

    def resolve_alias(self, alias_name: str) -> str | None:
        return None

    def swap_alias(
        self,
        alias_name: str,
        target_collection: str,
        current_collection: str | None = None,
    ) -> None:
        return None

    def delete_alias(self, alias_name: str) -> None:
        return None

    def list_aliases(self) -> dict[str, str]:
        return {}


class TestEvaluationServiceVectorStore(TestCase):
    def test_evaluate_and_gate_operate_via_custom_vector_store_provider(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            dataset_path = Path(tmp_dir) / "golden.json"
            dataset_path.write_text(
                dumps([{"query": "How to rotate DB?", "expected_doc_ids": ["doc-db"]}]),
                encoding="utf-8",
            )
            state_store = JsonStateStore(Path(tmp_dir) / "state.json")
            store = _FakeVectorStore(
                collections={"docs_v1"},
                hits=[
                    VectorSearchHit(id="0", score=0.95, payload={"doc_id": "doc-db"})
                ],
            )

            service: Final[EvaluationService] = EvaluationService(
                vector_store=store,
                embedding_provider=_FakeEmbeddingProvider(),
                state_store=state_store,
            )
            report, record = service.run_eval_gate(
                collection_name="docs_v1",
                dataset_path=dataset_path,
                k=3,
                min_recall=0.80,
            )

            self.assertEqual(report.recall_at_k, 1.0)
            self.assertEqual(report.mrr, 1.0)
            self.assertTrue(record.passed)
            self.assertEqual(len(store.search_calls), 1)
            self.assertEqual(store.search_calls[0]["collection_name"], "docs_v1")
            self.assertEqual(store.search_calls[0]["limit"], 3)

    def test_evaluate_backward_compatible_qdrant_client_injection(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            dataset_path = Path(tmp_dir) / "golden.json"
            dataset_path.write_text(
                dumps([{"query": "How to rotate DB?", "expected_doc_ids": ["doc-db"]}]),
                encoding="utf-8",
            )
            state_store = JsonStateStore(Path(tmp_dir) / "state.json")

            mock_client = MagicMock()
            mock_client.collection_exists.return_value = True
            mock_client.query_points.return_value = SimpleNamespace(
                points=[SimpleNamespace(id=0, score=0.9, payload={"doc_id": "doc-db"})]
            )

            service: Final[EvaluationService] = EvaluationService(
                client=mock_client,
                embedding_provider=_FakeEmbeddingProvider(),
                state_store=state_store,
            )
            report = service.evaluate_collection(
                collection_name="docs_v1",
                dataset_path=dataset_path,
                k=3,
            )

            self.assertEqual(report.recall_at_k, 1.0)
            self.assertEqual(report.mrr, 1.0)
            mock_client.collection_exists.assert_called_once_with("docs_v1")
            mock_client.query_points.assert_called_once()
