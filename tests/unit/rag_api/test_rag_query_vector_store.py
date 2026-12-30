from unittest import TestCase
from unittest.mock import MagicMock

from examples.rag_api.models import QueryResponse
from examples.rag_api.services.rag_query_service import (
    RagNotFoundError,
    RagQueryService,
)
from vectorgate.deployment import ClusterStatus, DriftSyncResult
from vectorgate.vectorstores import VectorSearchHit, VectorStoreCapabilities


class TestRagQueryServiceVectorStore(TestCase):
    def _build_mock_vector_store(self) -> MagicMock:
        store = MagicMock()
        store.provider_name = "mock-store"
        store.capabilities = VectorStoreCapabilities(
            native_aliases=True,
            cross_dimension_aliases=True,
            named_vectors=False,
            editable_metadata=True,
        )
        store.collection_exists.return_value = True
        store.search.return_value = [
            VectorSearchHit(
                id="chunk-1",
                score=0.92,
                payload={
                    "doc_id": "runbook-db-rotation",
                    "source": "docs/runbook-db-rotation.md",
                    "chunk_index": 0,
                    "text": "Rotate credentials with zero downtime.",
                },
            )
        ]
        return store

    def test_query_alias_uses_vector_store_without_qdrant_client(self) -> None:
        mock_store = self._build_mock_vector_store()
        mock_provider = MagicMock()
        mock_provider.embed_queries.return_value = [[0.1, 0.2, 0.3]]

        mock_deployment = MagicMock()
        mock_deployment.sync_from_qdrant.return_value = DriftSyncResult(
            alias_name="prod_rag",
            drift_detected=False,
            drift_type="none",
            reconciled_active_collection="docs_v1",
        )
        mock_deployment.get_status.return_value = ClusterStatus(
            alias_name="prod_rag",
            active_collection="docs_v1",
            rollback_collection=None,
            traffic_weights={},
            collections=(),
        )

        service = RagQueryService(
            vector_store=mock_store,
            embedding_provider=mock_provider,
            deployment_service=mock_deployment,
        )

        response = service.query_alias(
            alias="prod_rag",
            query="How do I rotate DB credentials?",
            top_k=3,
        )

        self.assertIsInstance(response, QueryResponse)
        self.assertEqual(response.alias, "prod_rag")
        self.assertEqual(response.collection, "docs_v1")
        self.assertEqual(len(response.results), 1)
        self.assertEqual(response.results[0].doc_id, "runbook-db-rotation")
        self.assertAlmostEqual(response.results[0].score, 0.92)
        mock_store.collection_exists.assert_called_once_with("docs_v1")
        mock_store.search.assert_called_once_with(
            collection_name="docs_v1",
            query_vector=[0.1, 0.2, 0.3],
            limit=3,
        )

    def test_query_alias_raises_not_found_when_collection_missing_in_vector_store(
        self,
    ) -> None:
        mock_store = self._build_mock_vector_store()
        mock_store.collection_exists.return_value = False
        mock_provider = MagicMock()
        mock_provider.embed_queries.return_value = [[0.1, 0.2, 0.3]]

        mock_deployment = MagicMock()
        mock_deployment.sync_from_qdrant.return_value = DriftSyncResult(
            alias_name="prod_rag",
            drift_detected=False,
            drift_type="none",
            reconciled_active_collection="docs_missing",
        )
        mock_deployment.get_status.return_value = ClusterStatus(
            alias_name="prod_rag",
            active_collection="docs_missing",
            rollback_collection=None,
            traffic_weights={},
            collections=(),
        )

        service = RagQueryService(
            vector_store=mock_store,
            embedding_provider=mock_provider,
            deployment_service=mock_deployment,
        )

        with self.assertRaises(RagNotFoundError):
            service.query_alias(alias="prod_rag", query="test", top_k=2)

    def test_compare_collections_uses_vector_store_search(self) -> None:
        mock_store = self._build_mock_vector_store()
        mock_store.search.side_effect = [
            [
                VectorSearchHit(
                    id="left-1",
                    score=0.95,
                    payload={
                        "doc_id": "doc-a",
                        "source": "a.md",
                        "chunk_index": 0,
                        "text": "A",
                    },
                )
            ],
            [
                VectorSearchHit(
                    id="right-1",
                    score=0.88,
                    payload={
                        "doc_id": "doc-b",
                        "source": "b.md",
                        "chunk_index": 0,
                        "text": "B",
                    },
                )
            ],
        ]
        mock_provider = MagicMock()
        mock_provider.embed_queries.return_value = [[0.5, 0.5]]

        service = RagQueryService(
            vector_store=mock_store,
            embedding_provider=mock_provider,
        )

        response = service.compare_collections(
            query="compare query",
            left_collection="docs_v1",
            right_collection="docs_v2",
            top_k=1,
        )

        self.assertTrue(response.diff.top1_changed)
        self.assertEqual(response.diff.left_only_doc_ids, ["doc-a"])
        self.assertEqual(response.diff.right_only_doc_ids, ["doc-b"])
        self.assertEqual(mock_store.search.call_count, 2)
