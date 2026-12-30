from collections.abc import Sequence
from importlib.util import find_spec
from json import dumps
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

from vectorgate.deployment import DeploymentService
from vectorgate.evaluation import EvaluationService
from vectorgate.indexing import IndexingService
from vectorgate.storage import JsonStateStore
from vectorgate.vectorstores.providers.chroma import ChromaVectorStore


class _DeterministicStubEmbeddingProvider:
    """Deterministic 4-D embedding provider for offline ChromaDB E2E WAP tests."""

    def __init__(self) -> None:
        self._dim = 4

    @property
    def model_name(self) -> str:
        return "stub-deterministic-4d"

    @property
    def dimension(self) -> int:
        return self._dim

    @property
    def vector_size(self) -> int:
        return self._dim

    def _encode(self, text: str) -> list[float]:
        lowered = text.lower()
        return [
            1.0 if "database" in lowered or "rotation" in lowered else 0.1,
            1.0 if "rollback" in lowered or "deploy" in lowered else 0.1,
            1.0 if "incident" in lowered or "pager" in lowered else 0.1,
            0.5,
        ]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._encode(text) for text in texts]

    def embed_queries(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._encode(text) for text in texts]


@skipUnless(find_spec("chromadb") is not None, "chromadb extra is not installed")
class TestChromaE2EWAP(TestCase):
    def test_end_to_end_wap_lifecycle_with_ephemeral_chroma(self) -> None:
        from chromadb import EphemeralClient

        with TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            docs_dir = root / "docs"
            docs_dir.mkdir(parents=True, exist_ok=True)
            (docs_dir / "runbook-db-rotation.md").write_text(
                "# Database Rotation\nHow to rotate database credentials safely.\n",
                encoding="utf-8",
            )
            (docs_dir / "runbook-deploy-rollback.md").write_text(
                "# Deploy Rollback\nHow to rollback a bad deploy in seconds.\n",
                encoding="utf-8",
            )

            dataset_path = root / "golden_dataset.json"
            dataset_path.write_text(
                dumps(
                    [
                        {
                            "query": "How do I rotate database credentials?",
                            "expected_doc_ids": ["runbook-db-rotation"],
                        },
                        {
                            "query": "How do I rollback a deploy?",
                            "expected_doc_ids": ["runbook-deploy-rollback"],
                        },
                    ]
                ),
                encoding="utf-8",
            )

            state_store = JsonStateStore(root / "state.json")
            vector_store = ChromaVectorStore(client=EphemeralClient())
            provider = _DeterministicStubEmbeddingProvider()

            indexing = IndexingService(
                vector_store=vector_store, embedding_provider=provider
            )
            evaluation = EvaluationService(
                vector_store=vector_store,
                embedding_provider=provider,
                state_store=state_store,
            )
            deployment = DeploymentService(
                vector_store=vector_store,
                state_store=state_store,
            )

            # 1. Build v1, v2, v3
            v1_summary = indexing.build(docs_dir=docs_dir, version="v1")
            v2_summary = indexing.build(docs_dir=docs_dir, version="v2")
            v3_summary = indexing.build(docs_dir=docs_dir, version="v3")
            self.assertEqual(v1_summary.collection_name, "docs_v1")
            self.assertEqual(v2_summary.collection_name, "docs_v2")
            self.assertEqual(v3_summary.collection_name, "docs_v3")

            # 2. Eval v1 and v2 (both pass)
            v1_report, v1_record = evaluation.run_eval_gate(
                collection_name="docs_v1",
                dataset_path=dataset_path,
                k=2,
                min_recall=0.8,
            )
            v2_report, v2_record = evaluation.run_eval_gate(
                collection_name="docs_v2",
                dataset_path=dataset_path,
                k=2,
                min_recall=0.8,
            )
            self.assertTrue(v1_record.passed)
            self.assertTrue(v2_record.passed)
            self.assertEqual(v1_report.recall_at_k, 1.0)
            self.assertEqual(v2_report.recall_at_k, 1.0)

            # 3. Promote v1 -> v2 (control-plane alias swap)
            promo_v1 = deployment.promote(
                alias_name="prod_rag", target_collection="docs_v1"
            )
            self.assertEqual(promo_v1.target_collection, "docs_v1")

            promo_v2 = deployment.promote(
                alias_name="prod_rag", target_collection="docs_v2"
            )
            self.assertEqual(promo_v2.previous_collection, "docs_v1")
            self.assertEqual(promo_v2.target_collection, "docs_v2")

            # 4. Rollback v2 -> v1
            rollback = deployment.rollback(alias_name="prod_rag")
            self.assertEqual(rollback.previous_active_collection, "docs_v2")
            self.assertEqual(rollback.restored_collection, "docs_v1")

            # 5. Prune keeping 2 (protects active docs_v1 and rollback target docs_v2)
            prune_result = deployment.prune(alias_name="prod_rag", keep=2)
            self.assertIn("docs_v3", prune_result.deleted_collections)
            self.assertNotIn("docs_v1", prune_result.deleted_collections)
            self.assertNotIn("docs_v2", prune_result.deleted_collections)
