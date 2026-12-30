from json import dumps, loads
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Final
from unittest import TestCase
from uuid import uuid4

from qdrant_client import QdrantClient
from typer.testing import CliRunner

from vectorgate.cli import app
from vectorgate.config import load_config
from vectorgate.indexing import IndexingService


class TestEvalIntegration(TestCase):
    def test_eval_cli_end_to_end_against_local_qdrant(self) -> None:
        config = load_config()
        client: Final[QdrantClient] = QdrantClient(url=config.qdrant.url, timeout=3)
        try:
            client.get_collections()
        except Exception as exc:
            self.skipTest(
                f"Local Qdrant is not reachable at {config.qdrant.url}: {exc}"
            )

        good_version: Final[str] = f"it_eval_good_{uuid4().hex[:8]}"
        bad_version: Final[str] = f"it_eval_bad_{uuid4().hex[:8]}"
        good_collection: Final[str] = f"docs_{good_version}"
        bad_collection: Final[str] = f"docs_{bad_version}"

        try:
            with TemporaryDirectory() as tmp_dir:
                tmp_path: Final[Path] = Path(tmp_dir)
                good_docs_dir: Final[Path] = tmp_path / "docs_good"
                good_docs_dir.mkdir()
                (good_docs_dir / "runbook-db.md").write_text(
                    (
                        "Rotate database credentials using the Vault CLI and verify active "
                        "PostgreSQL connections."
                    ),
                    encoding="utf-8",
                )
                (good_docs_dir / "runbook-cache.txt").write_text(
                    (
                        "Flush the Redis Sentinel cache after schema migrations and confirm "
                        "replica sync."
                    ),
                    encoding="utf-8",
                )

                bad_docs_dir: Final[Path] = tmp_path / "docs_bad"
                bad_docs_dir.mkdir()
                (bad_docs_dir / "unrelated-notes.md").write_text(
                    "Spring gardening checklist for watering tomatoes and pruning basil plants.",
                    encoding="utf-8",
                )

                indexing_service = IndexingService(client=client, config=config)
                indexing_service.build(
                    docs_dir=good_docs_dir,
                    version=good_version,
                    chunk_size=500,
                    overlap=50,
                )
                indexing_service.build(
                    docs_dir=bad_docs_dir,
                    version=bad_version,
                    chunk_size=500,
                    overlap=50,
                )

                dataset_path: Final[Path] = tmp_path / "golden_dataset.json"
                dataset_payload: Final[list[dict[str, object]]] = [
                    {
                        "query": "How do I rotate database credentials with Vault?",
                        "expected_doc_ids": ["runbook-db"],
                    },
                    {
                        "query": "How do I flush the Redis Sentinel cache after migrations?",
                        "expected_doc_ids": ["runbook-cache"],
                    },
                ]
                dataset_path.write_text(dumps(dataset_payload), encoding="utf-8")

                state_path: Final[Path] = tmp_path / ".vectorgate" / "state.json"
                runner: Final[CliRunner] = CliRunner()
                env: Final[dict[str, str]] = {
                    "COLUMNS": "140",
                    "VECTORGATE_STATE_PATH": str(state_path),
                    "QDRANT_URL": config.qdrant.url,
                }

                pass_result = runner.invoke(
                    app,
                    [
                        "eval",
                        "--collection",
                        good_collection,
                        "--dataset",
                        str(dataset_path),
                        "--k",
                        "3",
                        "--min-recall",
                        "0.80",
                    ],
                    env=env,
                )
                self.assertEqual(pass_result.exit_code, 0, msg=pass_result.output)
                self.assertIn("Eval Gate: PASS", pass_result.output)
                self.assertIn("Recall@3", pass_result.output)
                self.assertIn("MRR", pass_result.output)

                fail_result = runner.invoke(
                    app,
                    [
                        "eval",
                        "--collection",
                        bad_collection,
                        "--dataset",
                        str(dataset_path),
                        "--k",
                        "3",
                        "--min-recall",
                        "0.80",
                    ],
                    env=env,
                )
                self.assertEqual(fail_result.exit_code, 1, msg=fail_result.output)
                self.assertIn("Eval Gate: FAIL", fail_result.output)

                persisted: Final[dict[str, object]] = loads(
                    state_path.read_text(encoding="utf-8")
                )
                evaluations = persisted["evaluations"]
                assert isinstance(evaluations, dict)

                good_entry = evaluations[good_collection]
                assert isinstance(good_entry, dict)
                self.assertIs(good_entry["passed"], True)
                self.assertIn("recall", good_entry)
                self.assertIn("mrr", good_entry)
                self.assertIn("timestamp", good_entry)

                bad_entry = evaluations[bad_collection]
                assert isinstance(bad_entry, dict)
                self.assertIs(bad_entry["passed"], False)
                self.assertIn("recall", bad_entry)
                self.assertIn("mrr", bad_entry)
                self.assertIn("timestamp", bad_entry)
        finally:
            for collection_name in (good_collection, bad_collection):
                if client.collection_exists(collection_name=collection_name):
                    client.delete_collection(collection_name=collection_name)
