from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import MagicMock

from examples.rag_api.services.rag_query_service import RagQueryService
from vectorgate.deployment import ClusterStatus, DriftSyncResult


class TestRagQueryServiceDriftTTL(TestCase):
    def test_query_alias_throttles_drift_sync_within_ttl_and_refreshes_after_ttl_expires(
        self,
    ) -> None:
        now = [100.0]
        mock_client = MagicMock()
        mock_client.collection_exists.return_value = True
        mock_client.query_points.return_value = SimpleNamespace(points=[])

        mock_provider = MagicMock()
        mock_provider.embed_queries.return_value = [[0.1, 0.2]]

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
            client=mock_client,
            embedding_provider=mock_provider,
            deployment_service=mock_deployment,
            drift_refresh_ttl_seconds=5.0,
            clock=lambda: now[0],
        )

        service.query_alias(alias="prod_rag", query="hello", top_k=2)
        self.assertEqual(mock_deployment.sync_from_qdrant.call_count, 1)

        # Within TTL (t=102.0 < 105.0) -> throttled, no additional sync
        now[0] = 102.0
        service.query_alias(alias="prod_rag", query="hello again", top_k=2)
        self.assertEqual(mock_deployment.sync_from_qdrant.call_count, 1)

        # After TTL expires (t=106.0 >= 105.0) -> refreshes again
        now[0] = 106.0
        service.query_alias(alias="prod_rag", query="hello after ttl", top_k=2)
        self.assertEqual(mock_deployment.sync_from_qdrant.call_count, 2)
