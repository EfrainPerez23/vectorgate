from json import dumps
from types import SimpleNamespace
from typing import Final
from unittest import TestCase
from unittest.mock import MagicMock, patch

from typer.testing import CliRunner

from vectorgate.cli import app
from vectorgate.config import VectorGateConfig
from vectorgate.evaluation import EvaluationService
from vectorgate.storage import JsonStateStore, StorageBackendFactory


class _InMemoryRemoteBackend:
    def __init__(self, initial: dict[str, str] | None = None) -> None:
        self.data: dict[str, str] = dict(initial or {})

    def read_text(self, location: str, encoding: str = "utf-8") -> str:
        if location not in self.data:
            raise FileNotFoundError(location)
        return self.data[location]

    def write_text(self, location: str, content: str, encoding: str = "utf-8") -> None:
        self.data[location] = content

    def exists(self, location: str) -> bool:
        return location in self.data


class _StubEmbeddingProvider:
    model_name = "stub-model"

    def embed_queries(self, queries: list[str]) -> list[list[float]]:
        return [[0.1, 0.2, 0.3] for _ in queries]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[0.1, 0.2, 0.3] for _ in texts]


class TestRemoteStorageEval(TestCase):
    def test_evaluation_service_loads_golden_dataset_and_persists_state_via_remote_uri(
        self,
    ) -> None:
        dataset_uri: Final[str] = "s3://eval-bucket/golden.json"
        state_uri: Final[str] = "s3://eval-bucket/state.json"
        remote = _InMemoryRemoteBackend(
            {
                dataset_uri: dumps(
                    [
                        {
                            "query": "How do I rotate DB credentials?",
                            "expected_doc_ids": ["runbook-db"],
                        }
                    ]
                )
            }
        )
        factory = StorageBackendFactory()
        factory.register("s3", lambda _cfg: remote, schemes=("s3",))

        mock_client = MagicMock()
        mock_client.collection_exists.return_value = True
        mock_client.query_points.return_value = SimpleNamespace(
            points=[SimpleNamespace(payload={"doc_id": "runbook-db"})]
        )

        cfg = VectorGateConfig().model_copy(
            update={
                "state_path": state_uri,
                "reports": VectorGateConfig().reports.model_copy(
                    update={"enabled": False}
                ),
            }
        )
        service = EvaluationService(
            client=mock_client,
            embedding_provider=_StubEmbeddingProvider(),
            state_store=JsonStateStore(state_uri, backend=remote),
            config=cfg,
            storage_factory=factory,
        )

        report, record = service.run_eval_gate(
            collection_name="docs_v1",
            dataset_path=dataset_uri,
            k=3,
            min_recall=0.8,
        )

        self.assertTrue(record.passed)
        self.assertEqual(report.recall_at_k, 1.0)
        self.assertIn(state_uri, remote.data)

    def test_eval_cli_accepts_remote_dataset_uri_and_preserves_exit_codes(self) -> None:
        runner = CliRunner()
        captured: dict[str, object] = {}

        def _fake_run_eval_gate(
            self: EvaluationService,
            *,
            collection_name: str,
            dataset_path: object,
            k: int,
            min_recall: float,
            multimodal: bool | None = None,
        ) -> tuple[object, object]:
            captured["dataset_path"] = dataset_path
            report = SimpleNamespace(
                collection_name=collection_name,
                k=k,
                total_queries=1,
                hits=1,
                recall_at_k=1.0,
                mrr=1.0,
                results=[],
            )
            record = SimpleNamespace(passed=True, recall=1.0, mrr=1.0)
            return report, record

        with (
            patch.object(EvaluationService, "run_eval_gate", _fake_run_eval_gate),
            patch("vectorgate.cli.commands.eval.CliPresenter.render_eval_result"),
        ):
            result = runner.invoke(
                app,
                [
                    "eval",
                    "--collection",
                    "docs_v1",
                    "--dataset",
                    "s3://eval-bucket/golden.json",
                ],
            )

        self.assertEqual(result.exit_code, 0)
        self.assertEqual(captured["dataset_path"], "s3://eval-bucket/golden.json")
