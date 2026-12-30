from collections.abc import Sequence
from json import dumps
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Final
from unittest import TestCase

from qdrant_client import QdrantClient

from vectorgate.config import load_config
from vectorgate.deployment import DeploymentService
from vectorgate.evaluation import EvaluationService
from vectorgate.indexing import IndexingService
from vectorgate.storage import JsonStateStore


class _FixedDimEmbeddingProvider:
    def __init__(self, dim: int) -> None:
        self._dim: Final[int] = dim

    @property
    def dimension(self) -> int:
        return self._dim

    def _encode_one(self, text: str) -> list[float]:
        lower = text.lower()
        vec = [0.0] * self._dim
        if "database" in lower or "rotate" in lower:
            vec[0] = 1.0
        else:
            vec[1] = 1.0
        return vec

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._encode_one(text) for text in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._encode_one(query)

    def embed_queries(self, queries: Sequence[str]) -> list[list[float]]:
        return [self._encode_one(query) for query in queries]


class TestCrossDimensionBlueGreenRollout(TestCase):
    def test_cross_provider_cross_dimension_blue_green_rollout(self) -> None:
        with TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            docs_dir = root / "docs"
            docs_dir.mkdir()
            (docs_dir / "runbook-db-rotation.md").write_text(
                "# Database Rotation\nRotate database credentials safely.\n",
                encoding="utf-8",
            )
            (docs_dir / "runbook-deploy.md").write_text(
                "# Deployment\nStandard blue green release steps.\n",
                encoding="utf-8",
            )

            dataset_path = root / "golden.json"
            dataset_path.write_text(
                dumps(
                    [
                        {
                            "query": "How do I rotate database credentials?",
                            "expected_doc_ids": ["runbook-db-rotation"],
                        }
                    ]
                ),
                encoding="utf-8",
            )

            qdrant = QdrantClient(location=":memory:")
            state_store = JsonStateStore(root / "state.json")
            config = load_config()
            deployment = DeploymentService(
                client=qdrant, state_store=state_store, config=config
            )

            # Blue: 4-dim provider (e.g. FastEmbed)
            blue_provider = _FixedDimEmbeddingProvider(dim=4)
            blue_indexer = IndexingService(
                client=qdrant,
                embedding_provider=blue_provider,
                config=config,
            )
            blue_eval = EvaluationService(
                client=qdrant,
                embedding_provider=blue_provider,
                state_store=state_store,
                config=config,
            )

            blue_build = blue_indexer.build(docs_dir=docs_dir, version="v1-blue-4d")
            self.assertEqual(blue_build.collection_name, "docs_v1-blue-4d")
            _, blue_eval_record = blue_eval.run_eval_gate(
                collection_name=blue_build.collection_name,
                dataset_path=dataset_path,
                k=3,
                min_recall=0.8,
            )
            self.assertTrue(blue_eval_record.passed)
            deployment.promote(
                alias_name="prod_rag",
                target_collection=blue_build.collection_name,
            )

            # Green: 16-dim provider (e.g. OpenAI / Google / Voyage / Ollama)
            green_provider = _FixedDimEmbeddingProvider(dim=16)
            green_indexer = IndexingService(
                client=qdrant,
                embedding_provider=green_provider,
                config=config,
            )
            green_eval = EvaluationService(
                client=qdrant,
                embedding_provider=green_provider,
                state_store=state_store,
                config=config,
            )

            green_build = green_indexer.build(docs_dir=docs_dir, version="v2-green-16d")
            self.assertEqual(green_build.collection_name, "docs_v2-green-16d")
            _, green_eval_record = green_eval.run_eval_gate(
                collection_name=green_build.collection_name,
                dataset_path=dataset_path,
                k=3,
                min_recall=0.8,
            )
            self.assertTrue(green_eval_record.passed)

            promote_res = deployment.promote(
                alias_name="prod_rag",
                target_collection=green_build.collection_name,
            )
            self.assertEqual(promote_res.target_collection, "docs_v2-green-16d")
            self.assertEqual(promote_res.previous_collection, "docs_v1-blue-4d")

            # Rollback back to 4-dim Blue collection cleanly
            rollback_res = deployment.rollback(alias_name="prod_rag")
            self.assertEqual(rollback_res.restored_collection, "docs_v1-blue-4d")
