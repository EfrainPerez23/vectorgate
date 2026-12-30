from unittest import TestCase
from unittest.mock import MagicMock, patch

from typer.testing import CliRunner

from vectorgate.cli.app import app
from vectorgate.deployment import DriftSyncResult


class TestSyncCommand(TestCase):
    def test_cli_sync_exits_0_and_renders_before_after_summary_on_clean_or_reconciled_sync(
        self,
    ) -> None:
        runner = CliRunner()
        mock_result = DriftSyncResult(
            alias_name="prod_rag",
            drift_detected=True,
            drift_type="alias_drift",
            previous_active_collection="docs_v1",
            reconciled_active_collection="docs_v2",
            previous_rollback_collection="docs_v0",
            reconciled_rollback_collection="docs_v1",
            previous_traffic_weights={"docs_v1": 80, "docs_v2": 20},
            reconciled_traffic_weights={},
            message="Alias drift detected and reconciled.",
        )

        with patch(
            "vectorgate.cli.commands.sync.DeploymentService"
        ) as mock_service_cls:
            mock_service = MagicMock()
            mock_service.sync_from_qdrant.return_value = mock_result
            mock_service_cls.return_value = mock_service

            result = runner.invoke(app, ["sync", "--alias", "prod_rag"])

        self.assertEqual(result.exit_code, 0)
        self.assertIn("docs_v1", result.output)
        self.assertIn("docs_v2", result.output)
        self.assertIn("alias_drift", result.output)

    def test_cli_sync_exits_1_on_reconciliation_or_connection_failure(self) -> None:
        runner = CliRunner()
        with patch(
            "vectorgate.cli.commands.sync.DeploymentService"
        ) as mock_service_cls:
            mock_service = MagicMock()
            mock_service.sync_from_qdrant.side_effect = ValueError(
                "Alias 'prod_rag' not found in Qdrant."
            )
            mock_service_cls.return_value = mock_service

            result = runner.invoke(app, ["sync", "--alias", "prod_rag"])

        self.assertEqual(result.exit_code, 1)
        self.assertIn("not found in Qdrant", result.output)
