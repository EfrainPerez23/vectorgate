from unittest import TestCase
from unittest.mock import MagicMock

from fastapi.testclient import TestClient

from examples.rag_api.app import create_app
from examples.rag_api.services.rag_query_service import RagQueryService
from vectorgate.deployment import (
    ClusterStatus,
    DriftSyncResult,
    PromotionResult,
    RollbackResult,
    TrafficUpdateResult,
)


def _make_test_client(mock_deployment: MagicMock) -> TestClient:
    service = RagQueryService(
        client=MagicMock(),
        embedding_provider=MagicMock(),
        deployment_service=mock_deployment,
    )
    app = create_app(rag_service=service, default_alias="prod_rag")
    return TestClient(app)


class TestRagApiControlPlane(TestCase):
    def test_control_plane_sync_endpoint_reconciles_and_updates_status(self) -> None:
        mock_deployment = MagicMock()
        mock_deployment.sync_from_qdrant.return_value = DriftSyncResult(
            alias_name="prod_rag",
            drift_detected=True,
            drift_type="alias_drift",
            previous_active_collection="docs_v1",
            reconciled_active_collection="docs_v2",
            reconciled_rollback_collection="docs_v1",
            message="Alias drift reconciled.",
        )
        mock_deployment.get_status.return_value = ClusterStatus(
            alias_name="prod_rag",
            active_collection="docs_v2",
            rollback_collection="docs_v1",
            traffic_weights={},
            collections=(),
        )
        client = _make_test_client(mock_deployment)

        resp = client.post("/control/sync", json={"alias": "prod_rag"})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertTrue(body["drift_detected"])
        self.assertEqual(body["drift_type"], "alias_drift")
        self.assertEqual(body["reconciled_active_collection"], "docs_v2")

        status_resp = client.get("/status?alias=prod_rag")
        self.assertEqual(status_resp.status_code, 200)
        self.assertEqual(
            status_resp.json()["last_drift_sync"]["drift_type"], "alias_drift"
        )

    def test_control_plane_promote_enforces_eval_gate_and_allows_force(self) -> None:
        mock_deployment = MagicMock()
        mock_deployment.promote.side_effect = [
            ValueError("Collection 'docs_v2' has not passed eval."),
            PromotionResult(
                alias_name="prod_rag",
                target_collection="docs_v2",
                previous_collection="docs_v1",
                forced=True,
                swap_duration_ms=50.0,
            ),
        ]
        client = _make_test_client(mock_deployment)

        blocked = client.post(
            "/control/promote",
            json={"alias": "prod_rag", "target_collection": "docs_v2", "force": False},
        )
        self.assertEqual(blocked.status_code, 400)
        self.assertIn("not passed eval", blocked.json()["detail"])

        forced = client.post(
            "/control/promote",
            json={"alias": "prod_rag", "target_collection": "docs_v2", "force": True},
        )
        self.assertEqual(forced.status_code, 200)
        self.assertTrue(forced.json()["forced"])
        self.assertEqual(forced.json()["target_collection"], "docs_v2")

    def test_control_plane_rollback_reverts_alias_or_returns_400_without_previous(
        self,
    ) -> None:
        mock_deployment = MagicMock()
        mock_deployment.rollback.side_effect = [
            RollbackResult(
                alias_name="prod_rag",
                restored_collection="docs_v1",
                rolled_back_from="docs_v2",
                swap_duration_ms=30.0,
            ),
            ValueError("No previous collection recorded for rollback."),
        ]
        client = _make_test_client(mock_deployment)

        ok = client.post("/control/rollback", json={"alias": "prod_rag"})
        self.assertEqual(ok.status_code, 200)
        self.assertEqual(ok.json()["restored_collection"], "docs_v1")

        fail = client.post("/control/rollback", json={"alias": "prod_rag"})
        self.assertEqual(fail.status_code, 400)
        self.assertIn("No previous collection", fail.json()["detail"])

    def test_control_plane_traffic_set_and_clear_updates_routing_without_restart(
        self,
    ) -> None:
        mock_deployment = MagicMock()
        mock_deployment.set_traffic.return_value = TrafficUpdateResult(
            alias_name="prod_rag",
            traffic_weights={"docs_v1": 80, "docs_v2": 20},
            cleared=False,
            forced=False,
        )
        mock_deployment.clear_traffic.return_value = TrafficUpdateResult(
            alias_name="prod_rag",
            traffic_weights={},
            cleared=True,
            forced=False,
        )
        client = _make_test_client(mock_deployment)

        set_resp = client.post(
            "/control/traffic",
            json={
                "alias": "prod_rag",
                "weights": {"docs_v1": 80, "docs_v2": 20},
                "force": False,
            },
        )
        self.assertEqual(set_resp.status_code, 200)
        self.assertEqual(
            set_resp.json()["traffic_weights"], {"docs_v1": 80, "docs_v2": 20}
        )

        clear_resp = client.delete("/control/traffic?alias=prod_rag")
        self.assertEqual(clear_resp.status_code, 200)
        self.assertTrue(clear_resp.json()["cleared"])
