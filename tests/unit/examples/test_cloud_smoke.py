from io import StringIO
from pathlib import Path
from typing import Final
from unittest import TestCase
from unittest.mock import MagicMock, patch

from pydantic import SecretStr
from rich.console import Console

from examples.cloud_smoke.run_cloud_smoke import (
    CloudSmokeConfigError,
    CloudSmokeRunner,
    validate_cloud_target,
)
from vectorgate.config import load_config
from vectorgate.config.models import QdrantConfig
from vectorgate.deployment.services.deployment_service import DeploymentService
from vectorgate.evaluation.services.evaluation_service import EvaluationService
from vectorgate.indexing.services.indexing_service import IndexingService


class TestCloudSmokeRunner(TestCase):
    def test_fails_fast_when_qdrant_api_key_is_missing(self) -> None:
        cfg: Final = load_config().model_copy(
            update={
                "qdrant": QdrantConfig(
                    url="https://cluster.example.cloud.qdrant.io",
                    api_key=None,
                    timeout=30,
                ),
            }
        )
        with self.assertRaises(CloudSmokeConfigError) as ctx:
            validate_cloud_target(cfg)

        self.assertIn("QDRANT_API_KEY", str(ctx.exception))

        buffer: Final[StringIO] = StringIO()
        runner: Final[CloudSmokeRunner] = CloudSmokeRunner(
            config=cfg,
            console=Console(file=buffer, force_terminal=False),
        )
        with patch(
            "examples.cloud_smoke.run_cloud_smoke.create_qdrant_client"
        ) as client_factory:
            self.assertEqual(runner.run(), 1)
        client_factory.assert_not_called()

    def test_fails_fast_when_qdrant_url_is_not_https_or_is_local(self) -> None:
        invalid_urls: Final[tuple[str, ...]] = (
            "http://cluster.example.cloud.qdrant.io",
            "https://localhost:6333",
            "https://127.0.0.1:6333",
            "http://localhost:6333",
            "https://0.0.0.0:6333",
        )
        for bad_url in invalid_urls:
            cfg = load_config().model_copy(
                update={
                    "qdrant": QdrantConfig(
                        url=bad_url,
                        api_key=SecretStr("secret-token-123"),
                        timeout=30,
                    ),
                }
            )
            with self.assertRaises(CloudSmokeConfigError):
                validate_cloud_target(cfg)

            runner = CloudSmokeRunner(
                config=cfg,
                console=Console(file=StringIO(), force_terminal=False),
            )
            with patch(
                "examples.cloud_smoke.run_cloud_smoke.create_qdrant_client"
            ) as client_factory:
                self.assertEqual(runner.run(), 1)
            client_factory.assert_not_called()

    def test_error_messages_never_expose_api_key(self) -> None:
        secret: Final[str] = "super-secret-qdrant-api-key-999"
        cfg: Final = load_config().model_copy(
            update={
                "qdrant": QdrantConfig(
                    url="https://cluster.example.cloud.qdrant.io",
                    api_key=SecretStr(secret),
                    timeout=30,
                ),
            }
        )
        fake_client: Final[MagicMock] = MagicMock()
        fake_client.get_collections.side_effect = RuntimeError(
            f"Unauthorized request with key {secret}"
        )
        buffer: Final[StringIO] = StringIO()
        console: Final[Console] = Console(file=buffer, force_terminal=False)
        runner: Final[CloudSmokeRunner] = CloudSmokeRunner(
            config=cfg,
            client=fake_client,
            console=console,
        )

        exit_code: Final[int] = runner.run()

        self.assertEqual(exit_code, 1)
        output: Final[str] = buffer.getvalue()
        self.assertNotIn(secret, output)
        self.assertIn("[REDACTED]", output)

    def test_runs_full_six_step_wap_lifecycle_and_cleans_up(self) -> None:
        cfg: Final = load_config().model_copy(
            update={
                "qdrant": QdrantConfig(
                    url="https://cluster.example.cloud.qdrant.io",
                    api_key=SecretStr("secret-token-123"),
                    timeout=30,
                ),
            }
        )
        fake_client: Final[MagicMock] = MagicMock()
        fake_client.collection_exists.return_value = True
        fake_indexing: Final[MagicMock] = MagicMock(spec=IndexingService)
        fake_eval: Final[MagicMock] = MagicMock(spec=EvaluationService)
        fake_eval.run_eval_gate.return_value = (
            MagicMock(recall_at_k=1.0, mrr=1.0),
            MagicMock(passed=True, recall=1.0, mrr=1.0),
        )
        fake_deployment: Final[MagicMock] = MagicMock(spec=DeploymentService)
        fake_deployment.get_status.return_value = MagicMock(
            active_collection="docs_smoke"
        )
        fake_deployment.prune.return_value = MagicMock(deleted_collections=[])

        buffer: Final[StringIO] = StringIO()
        console: Final[Console] = Console(file=buffer, force_terminal=False)
        runner: Final[CloudSmokeRunner] = CloudSmokeRunner(
            config=cfg,
            client=fake_client,
            embedding_provider=MagicMock(),
            console=console,
            docs_dir=Path("docs"),
            dataset_path=Path("evals/golden_dataset.json"),
        )

        with (
            patch(
                "examples.cloud_smoke.run_cloud_smoke.IndexingService",
                return_value=fake_indexing,
            ),
            patch(
                "examples.cloud_smoke.run_cloud_smoke.EvaluationService",
                return_value=fake_eval,
            ),
            patch(
                "examples.cloud_smoke.run_cloud_smoke.DeploymentService",
                return_value=fake_deployment,
            ),
        ):
            exit_code = runner.run()

        self.assertEqual(exit_code, 0)
        self.assertEqual(fake_indexing.build.call_count, 2)
        self.assertEqual(fake_eval.run_eval_gate.call_count, 2)
        self.assertEqual(fake_deployment.promote.call_count, 2)
        fake_deployment.get_status.assert_called_once()
        fake_deployment.rollback.assert_called_once()
        fake_deployment.prune.assert_called_once()
        fake_client.update_collection_aliases.assert_called_once()
        self.assertEqual(fake_client.delete_collection.call_count, 2)

    def test_cleans_up_smoke_collections_and_alias_on_mid_run_failure(self) -> None:
        cfg: Final = load_config().model_copy(
            update={
                "qdrant": QdrantConfig(
                    url="https://cluster.example.cloud.qdrant.io",
                    api_key=SecretStr("secret-token-123"),
                    timeout=30,
                ),
            }
        )
        fake_client: Final[MagicMock] = MagicMock()
        fake_client.collection_exists.return_value = True
        fake_indexing: Final[MagicMock] = MagicMock()
        fake_eval: Final[MagicMock] = MagicMock()
        fake_eval.run_eval_gate.side_effect = RuntimeError("simulated eval failure")
        fake_deployment: Final[MagicMock] = MagicMock()

        buffer: Final[StringIO] = StringIO()
        console: Final[Console] = Console(file=buffer, force_terminal=False)
        runner: Final[CloudSmokeRunner] = CloudSmokeRunner(
            config=cfg,
            client=fake_client,
            embedding_provider=MagicMock(),
            console=console,
            docs_dir=Path("docs"),
            dataset_path=Path("evals/golden_dataset.json"),
        )

        with (
            patch(
                "examples.cloud_smoke.run_cloud_smoke.IndexingService",
                return_value=fake_indexing,
            ),
            patch(
                "examples.cloud_smoke.run_cloud_smoke.EvaluationService",
                return_value=fake_eval,
            ),
            patch(
                "examples.cloud_smoke.run_cloud_smoke.DeploymentService",
                return_value=fake_deployment,
            ),
        ):
            exit_code = runner.run()

        self.assertEqual(exit_code, 1)
        fake_client.update_collection_aliases.assert_called_once()
        self.assertEqual(fake_client.delete_collection.call_count, 2)
