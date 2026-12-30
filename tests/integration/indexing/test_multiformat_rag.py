from json import dumps
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Final
from unittest import TestCase
from uuid import uuid4

from qdrant_client import QdrantClient

from examples.rag_api.multiformat_dataset import (
    MULTIFORMAT_EXTENSIONS,
    _write_document_in_format,
)
from vectorgate.config import load_config
from vectorgate.deployment import DeploymentService
from vectorgate.evaluation import EvaluationService
from vectorgate.indexing import IndexingService
from vectorgate.storage import create_qdrant_client

_ENTERPRISE_DOCS: Final[list[tuple[str, str, str, str]]] = [
    (
        "doc_md",
        "Database Rotation",
        "Rotate PostgreSQL master credentials every 90 days via Vault.",
        "How often should PostgreSQL master credentials be rotated?",
    ),
    (
        "doc_txt",
        "On-Call Escalation",
        "Page the primary SRE on PagerDuty within 5 minutes of SEV-1.",
        "How quickly must the primary SRE be paged for SEV-1?",
    ),
    (
        "doc_pdf",
        "Zero Downtime Swaps",
        "VectorGate uses atomic Qdrant alias swaps for zero downtime.",
        "How does VectorGate achieve zero downtime during deployments?",
    ),
    (
        "doc_docx",
        "Incident SLA",
        "Critical SEV-1 customer incidents require a 15 minute response SLA.",
        "What is the response SLA for critical SEV-1 customer incidents?",
    ),
    (
        "doc_html",
        "Qdrant Snapshots",
        "Automated Qdrant collection snapshots run daily at 02:00 UTC.",
        "When do automated Qdrant collection snapshots run?",
    ),
    (
        "doc_htm",
        "Legacy Wiki Policy",
        "Archive deprecated legacy HTML runbooks after 180 days.",
        "After how many days are deprecated legacy HTML runbooks archived?",
    ),
    (
        "doc_csv",
        "Service Ports",
        "The authentication microservice listens on TCP port 8443.",
        "Which TCP port does the authentication microservice listen on?",
    ),
    (
        "doc_json",
        "Payment Region",
        "Production payment processing runs exclusively in us-east-1.",
        "Which AWS region runs production payment processing?",
    ),
    (
        "doc_jsonl",
        "Audit Events",
        "Every Green promotion emits a promote_green audit event to Kafka.",
        "Which audit event is emitted to Kafka on Green promotion?",
    ),
    (
        "doc_xlsx",
        "FinOps Budget",
        "Monthly Qdrant ECS Fargate infrastructure budget is 420 USD.",
        "What is the monthly Qdrant ECS Fargate infrastructure budget?",
    ),
    (
        "doc_pptx",
        "Q4 Roadmap",
        "The Q4 roadmap delivers multi-format document ingestion for RAG.",
        "What does the Q4 roadmap deliver for RAG?",
    ),
]


class TestMultiformatRagIntegration(TestCase):
    def setUp(self) -> None:
        self._cfg = load_config()
        self._client: QdrantClient = create_qdrant_client(self._cfg)
        self._created_collections: list[str] = []
        self._created_aliases: list[str] = []

    def tearDown(self) -> None:
        for alias in self._created_aliases:
            try:
                from qdrant_client.models import DeleteAlias, DeleteAliasOperation

                self._client.update_collection_aliases(
                    change_aliases_operations=[
                        DeleteAliasOperation(delete_alias=DeleteAlias(alias_name=alias))
                    ]
                )
            except Exception:
                pass
        for name in self._created_collections:
            try:
                self._client.delete_collection(collection_name=name)
            except Exception:
                pass

    def test_single_format_build_and_eval_retrieves_facts_per_format(self) -> None:
        run_id: Final[str] = uuid4().hex[:8]
        sample_formats: Final[tuple[str, ...]] = (".pdf", ".docx", ".xlsx", ".pptx")
        with TemporaryDirectory() as tmp:
            root: Final[Path] = Path(tmp)
            state_path: Final[Path] = root / "state.json"
            cfg = self._cfg.model_copy(
                update={
                    "state_path": state_path,
                    "reports": self._cfg.reports.model_copy(update={"enabled": False}),
                }
            )
            golden_path: Final[Path] = root / "golden.json"
            golden_path.write_text(
                dumps(
                    [
                        {"query": query, "expected_doc_ids": [doc_id]}
                        for doc_id, _, _, query in _ENTERPRISE_DOCS[:3]
                    ]
                ),
                encoding="utf-8",
            )
            indexer = IndexingService(client=self._client, config=cfg)
            evaluator = EvaluationService(client=self._client, config=cfg)

            for ext in sample_formats:
                fmt_dir = root / ext.lstrip(".")
                fmt_dir.mkdir()
                for doc_id, title, body, _ in _ENTERPRISE_DOCS[:3]:
                    _write_document_in_format(fmt_dir, doc_id, title, body, ext)

                version = f"it_sf_{ext.lstrip('.')}_{run_id}"
                summary = indexer.build(
                    docs_dir=fmt_dir, version=version, overwrite=True
                )
                self._created_collections.append(summary.collection_name)

                eval_summary, eval_record = evaluator.run_eval_gate(
                    collection_name=summary.collection_name,
                    dataset_path=golden_path,
                    k=3,
                    min_recall=0.99,
                )
                self.assertTrue(
                    eval_record.passed, f"Eval failed for format {ext}: {eval_summary}"
                )
                self.assertGreaterEqual(eval_summary.recall_at_k, 1.0)

    def test_combined_multiformat_build_eval_and_promote_retrieves_from_every_format(
        self,
    ) -> None:
        run_id: Final[str] = uuid4().hex[:8]
        with TemporaryDirectory() as tmp:
            root: Final[Path] = Path(tmp)
            docs_dir: Final[Path] = root / "combined"
            docs_dir.mkdir()
            state_path: Final[Path] = root / "state.json"
            cfg = self._cfg.model_copy(
                update={
                    "state_path": state_path,
                    "reports": self._cfg.reports.model_copy(update={"enabled": False}),
                }
            )

            golden_items: list[dict[str, object]] = []
            for (doc_id, title, body, query), ext in zip(
                _ENTERPRISE_DOCS, MULTIFORMAT_EXTENSIONS, strict=True
            ):
                _write_document_in_format(docs_dir, doc_id, title, body, ext)
                golden_items.append({"query": query, "expected_doc_ids": [doc_id]})

            golden_path: Final[Path] = root / "golden_combined.json"
            golden_path.write_text(dumps(golden_items), encoding="utf-8")

            indexer = IndexingService(client=self._client, config=cfg)
            evaluator = EvaluationService(client=self._client, config=cfg)
            deployer = DeploymentService(client=self._client, config=cfg)

            version = f"it_combined_{run_id}"
            summary = indexer.build(docs_dir=docs_dir, version=version, overwrite=True)
            self._created_collections.append(summary.collection_name)
            self.assertEqual(summary.documents_processed, len(MULTIFORMAT_EXTENSIONS))

            eval_summary, eval_record = evaluator.run_eval_gate(
                collection_name=summary.collection_name,
                dataset_path=golden_path,
                k=3,
                min_recall=0.9,
            )
            self.assertTrue(eval_record.passed)
            self.assertGreaterEqual(eval_summary.recall_at_k, 0.9)

            alias_name = f"it_multiformat_alias_{run_id}"
            self._created_aliases.append(alias_name)
            promote_result = deployer.promote(
                alias_name=alias_name, target_collection=summary.collection_name
            )
            self.assertEqual(promote_result.target_collection, summary.collection_name)
