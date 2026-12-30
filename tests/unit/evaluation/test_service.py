from collections.abc import Sequence
from json import dumps
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Final
from unittest import TestCase
from unittest.mock import MagicMock

from vectorgate.evaluation import EvaluationService, GoldenDatasetItem
from vectorgate.storage import JsonStateStore


class _FakeProvider:
    @property
    def dimension(self) -> int:
        return 2

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts]

    def embed_queries(self, texts: Sequence[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts]


class TestEvaluationService(TestCase):
    def test_evaluation_service_computes_recall_mrr_and_persists_via_json_store(
        self,
    ) -> None:
        with TemporaryDirectory() as tmp_dir:
            dataset_path = Path(tmp_dir) / "golden.json"
            dataset_path.write_text(
                dumps([{"query": "How to rotate DB?", "expected_doc_ids": ["doc-db"]}]),
                encoding="utf-8",
            )
            state_store = JsonStateStore(Path(tmp_dir) / "state.json")

            client = MagicMock()
            client.collection_exists.return_value = True
            client.query_points.return_value = SimpleNamespace(
                points=[SimpleNamespace(payload={"doc_id": "doc-db"})]
            )

            service: Final[EvaluationService] = EvaluationService(
                client=client,
                embedding_provider=_FakeProvider(),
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
            persisted = state_store.load()
            self.assertIn("evaluations", persisted)
            self.assertIn("docs_v1", persisted["evaluations"])

    def test_compute_retrieval_metrics_handles_multi_query_ranks_and_deduplication(
        self,
    ) -> None:
        items: Final[list[GoldenDatasetItem]] = [
            GoldenDatasetItem(query="q1", expected_doc_ids=("doc-a",)),
            GoldenDatasetItem(query="q2", expected_doc_ids=("doc-b",)),
            GoldenDatasetItem(query="q3", expected_doc_ids=("doc-c",)),
        ]
        retrieved: Final[list[list[str]]] = [
            ["doc-a", "doc-a", "doc-x"],
            ["doc-x", "doc-b", "doc-y"],
            ["doc-x", "doc-y", "doc-z"],
        ]

        report = EvaluationService.compute_retrieval_metrics(
            collection_name="docs_v1",
            k=3,
            items=items,
            retrieved_doc_ids_per_query=retrieved,
        )

        self.assertAlmostEqual(report.recall_at_k, 2.0 / 3.0)
        self.assertAlmostEqual(report.mrr, (1.0 + 0.5 + 0.0) / 3.0)
        self.assertEqual(report.results[0].retrieved_doc_ids, ("doc-a", "doc-x"))
        self.assertTrue(report.results[0].hit)
        self.assertTrue(report.results[1].hit)
        self.assertFalse(report.results[2].hit)

    def test_eval_writes_execution_report_with_timings_and_metrics(self) -> None:
        from json import loads

        from vectorgate.config import load_config

        with TemporaryDirectory() as tmp_dir:
            dataset_path = Path(tmp_dir) / "golden.json"
            dataset_path.write_text(
                dumps([{"query": "How to rotate DB?", "expected_doc_ids": ["doc-db"]}]),
                encoding="utf-8",
            )
            state_store = JsonStateStore(Path(tmp_dir) / "state.json")
            reports_dir = Path(tmp_dir) / "reports"

            base_cfg = load_config()
            cfg = base_cfg.model_copy(
                update={
                    "reports": base_cfg.reports.model_copy(
                        update={"enabled": True, "output_dir": reports_dir}
                    )
                }
            )
            client = MagicMock()
            client.collection_exists.return_value = True
            client.query_points.return_value = SimpleNamespace(
                points=[SimpleNamespace(payload={"doc_id": "doc-db"})]
            )

            service: Final[EvaluationService] = EvaluationService(
                client=client,
                embedding_provider=_FakeProvider(),
                state_store=state_store,
                config=cfg,
            )
            report, record = service.run_eval_gate(
                collection_name="docs_v1",
                dataset_path=dataset_path,
                k=3,
                min_recall=0.80,
            )

            self.assertTrue(record.passed)
            self.assertIsNotNone(report.report_path)
            assert report.report_path is not None
            self.assertTrue(report.report_path.is_file())
            self.assertEqual(report.report_path.parent, reports_dir / "cpu")

            payload = loads(report.report_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["command"], "eval")
            self.assertEqual(payload["metrics"]["collection"], "docs_v1")
            self.assertEqual(payload["metrics"]["k"], 3)
            self.assertEqual(payload["metrics"]["recall_at_k"], 1.0)
            self.assertEqual(payload["metrics"]["mrr"], 1.0)
            self.assertTrue(payload["metrics"]["passed"])
            self.assertIn("embedding", payload["timings"]["phases"])
            self.assertIn("search", payload["timings"]["phases"])

    def test_eval_writes_report_even_on_gate_failure_and_skips_when_disabled(
        self,
    ) -> None:
        from json import loads

        from vectorgate.config import load_config

        with TemporaryDirectory() as tmp_dir:
            dataset_path = Path(tmp_dir) / "golden.json"
            dataset_path.write_text(
                dumps([{"query": "How to rotate DB?", "expected_doc_ids": ["doc-db"]}]),
                encoding="utf-8",
            )
            state_store = JsonStateStore(Path(tmp_dir) / "state.json")
            reports_dir_enabled = Path(tmp_dir) / "reports_enabled"
            reports_dir_disabled = Path(tmp_dir) / "reports_disabled"

            client = MagicMock()
            client.collection_exists.return_value = True
            client.query_points.return_value = SimpleNamespace(
                points=[SimpleNamespace(payload={"doc_id": "wrong-doc"})]
            )

            base_cfg = load_config()
            enabled_cfg = base_cfg.model_copy(
                update={
                    "reports": base_cfg.reports.model_copy(
                        update={"enabled": True, "output_dir": reports_dir_enabled}
                    )
                }
            )
            report_fail, record_fail = EvaluationService(
                client=client,
                embedding_provider=_FakeProvider(),
                state_store=state_store,
                config=enabled_cfg,
            ).run_eval_gate(
                collection_name="docs_v1",
                dataset_path=dataset_path,
                k=3,
                min_recall=0.80,
            )

            self.assertFalse(record_fail.passed)
            self.assertIsNotNone(report_fail.report_path)
            assert report_fail.report_path is not None
            payload = loads(report_fail.report_path.read_text(encoding="utf-8"))
            self.assertFalse(payload["metrics"]["passed"])

            disabled_cfg = base_cfg.model_copy(
                update={
                    "reports": base_cfg.reports.model_copy(
                        update={"enabled": False, "output_dir": reports_dir_disabled}
                    )
                }
            )
            report_disabled, _ = EvaluationService(
                client=client,
                embedding_provider=_FakeProvider(),
                state_store=state_store,
                config=disabled_cfg,
            ).run_eval_gate(
                collection_name="docs_v1",
                dataset_path=dataset_path,
                k=3,
                min_recall=0.80,
            )

            self.assertIsNone(report_disabled.report_path)
            self.assertFalse(reports_dir_disabled.exists())

    def test_eval_multimodal_retrieves_across_text_and_image_named_vectors(
        self,
    ) -> None:
        class _FakeMultimodalProvider:
            @property
            def image_dimension(self) -> int:
                return 4

            @property
            def text_dimension(self) -> int:
                return 4

            def embed_images(self, image_paths: list[Path]) -> list[list[float]]:
                return [[0.5, 0.5, 0.5, 0.5] for _ in image_paths]

            def embed_text_queries(self, queries: list[str]) -> list[list[float]]:
                return [[0.2, 0.8, 0.1, 0.0] for _ in queries]

        with TemporaryDirectory() as tmp_dir:
            dataset_path = Path(tmp_dir) / "golden.json"
            dataset_path.write_text(
                dumps(
                    [
                        {
                            "query": "system architecture diagram",
                            "expected_doc_ids": ["arch-photo"],
                        },
                        {
                            "query": "rotate database credentials",
                            "expected_doc_ids": ["runbook-db"],
                        },
                    ]
                ),
                encoding="utf-8",
            )
            client = MagicMock()
            client.collection_exists.return_value = True

            def _query_points(
                collection_name: str,
                query: list[float],
                using: str | None = None,
                limit: int = 3,
            ) -> SimpleNamespace:
                if using == "image":
                    return SimpleNamespace(
                        points=[
                            SimpleNamespace(
                                payload={"doc_id": "arch-photo"}, score=0.95
                            )
                        ]
                    )
                return SimpleNamespace(
                    points=[
                        SimpleNamespace(payload={"doc_id": "runbook-db"}, score=0.90)
                    ]
                )

            client.query_points.side_effect = _query_points

            service = EvaluationService(
                client=client,
                embedding_provider=_FakeProvider(),
                multimodal_provider=_FakeMultimodalProvider(),
                state_store=JsonStateStore(Path(tmp_dir) / "state.json"),
            )
            report = service.evaluate_collection(
                collection_name="docs_v1-mm",
                dataset_path=dataset_path,
                k=2,
                multimodal=True,
            )

        self.assertEqual(report.recall_at_k, 1.0)
        self.assertEqual(report.mrr, 0.75)
        using_calls = [
            call.kwargs.get("using") for call in client.query_points.call_args_list
        ]
        self.assertIn("text", using_calls)
        self.assertIn("image", using_calls)

    def test_eval_multimodal_uses_rrf_so_lower_clip_scores_are_not_drowned_by_text(
        self,
    ) -> None:
        class _FakeMultimodalProvider:
            @property
            def image_dimension(self) -> int:
                return 4

            @property
            def text_dimension(self) -> int:
                return 4

            def embed_images(self, image_paths: list[Path]) -> list[list[float]]:
                return [[0.5, 0.5, 0.5, 0.5] for _ in image_paths]

            def embed_text_queries(self, queries: list[str]) -> list[list[float]]:
                return [[0.2, 0.8, 0.1, 0.0] for _ in queries]

        with TemporaryDirectory() as tmp_dir:
            dataset_path = Path(tmp_dir) / "golden.json"
            dataset_path.write_text(
                dumps(
                    [
                        {
                            "query": "yellow circle on blue background",
                            "expected_doc_ids": ["visual-only"],
                        }
                    ]
                ),
                encoding="utf-8",
            )
            client = MagicMock()
            client.collection_exists.return_value = True

            def _query_points(
                collection_name: str,
                query: list[float],
                using: str | None = None,
                limit: int = 2,
            ) -> SimpleNamespace:
                if using == "image":
                    # CLIP rank-1 score is typically lower (0.28) than BGE text scores (0.75/0.70)
                    return SimpleNamespace(
                        points=[
                            SimpleNamespace(
                                payload={"doc_id": "visual-only"}, score=0.28
                            )
                        ]
                    )
                return SimpleNamespace(
                    points=[
                        SimpleNamespace(payload={"doc_id": "text-doc-1"}, score=0.75),
                        SimpleNamespace(payload={"doc_id": "text-doc-2"}, score=0.70),
                    ]
                )

            client.query_points.side_effect = _query_points

            service = EvaluationService(
                client=client,
                embedding_provider=_FakeProvider(),
                multimodal_provider=_FakeMultimodalProvider(),
                state_store=JsonStateStore(Path(tmp_dir) / "state.json"),
            )
            report = service.evaluate_collection(
                collection_name="docs_v1-mm",
                dataset_path=dataset_path,
                k=2,
                multimodal=True,
            )

        self.assertEqual(report.recall_at_k, 1.0)
        self.assertIn("visual-only", report.results[0].retrieved_doc_ids)
