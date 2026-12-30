from json import dumps
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Final
from unittest import TestCase
from uuid import uuid4

from qdrant_client import QdrantClient

from vectorgate.config import load_config
from vectorgate.evaluation import EvaluationService
from vectorgate.indexing import IndexingService
from vectorgate.parsers import DocumentParserFactory, ImageOcrParser
from vectorgate.storage import JsonStateStore


class _DeterministicTextProvider:
    @property
    def dimension(self) -> int:
        return 4

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._encode(text) for text in texts]

    def embed_queries(self, queries: list[str]) -> list[list[float]]:
        return [self._encode(query) for query in queries]

    @staticmethod
    def _encode(text: str) -> list[float]:
        lowered = text.lower()
        if "database" in lowered or "vault" in lowered:
            return [1.0, 0.0, 0.0, 0.0]
        return [0.0, 1.0, 0.0, 0.0]


class _DeterministicClipProvider:
    @property
    def image_dimension(self) -> int:
        return 4

    @property
    def text_dimension(self) -> int:
        return 4

    def embed_images(self, image_paths: list[Path]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for path in image_paths:
            if "architecture" in path.stem:
                vectors.append([0.0, 0.0, 1.0, 0.0])
            else:
                vectors.append([0.0, 0.0, 0.0, 1.0])
        return vectors

    def embed_text_queries(self, queries: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for query in queries:
            if "architecture" in query.lower():
                vectors.append([0.0, 0.0, 1.0, 0.0])
            else:
                vectors.append([0.0, 0.0, 0.0, 1.0])
        return vectors


class TestMultimodalIntegration(TestCase):
    def test_multimodal_named_vector_build_and_eval_against_qdrant(self) -> None:
        config = load_config()
        client: Final[QdrantClient] = QdrantClient(url=config.qdrant.url, timeout=3)
        try:
            client.get_collections()
        except Exception as exc:
            self.skipTest(
                f"Local Qdrant is not reachable at {config.qdrant.url}: {exc}"
            )

        version: Final[str] = f"it_mm_{uuid4().hex[:8]}"
        collection_name: Final[str] = f"docs_{version}"

        factory = DocumentParserFactory.create_default()
        empty_ocr = ImageOcrParser(ocr_engine=lambda _path: (None, None))
        empty_ocr._validate_image = lambda _path: None  # type: ignore[method-assign]
        factory.register(".png", empty_ocr)

        text_provider = _DeterministicTextProvider()
        clip_provider = _DeterministicClipProvider()

        try:
            with TemporaryDirectory() as tmp_dir:
                root = Path(tmp_dir)
                docs_dir = root / "docs"
                docs_dir.mkdir()
                (docs_dir / "runbook-db.md").write_text(
                    "Rotate database credentials using the vault CLI.",
                    encoding="utf-8",
                )
                (docs_dir / "system-architecture.png").write_bytes(
                    b"purely-visual-diagram"
                )

                summary = IndexingService(
                    client=client,
                    embedding_provider=text_provider,
                    multimodal_provider=clip_provider,
                    parser_factory=factory,
                    config=config,
                ).build(
                    docs_dir=docs_dir,
                    version=version,
                    multimodal=True,
                )

                self.assertEqual(summary.collection_name, collection_name)
                self.assertEqual(summary.documents_processed, 2)
                self.assertEqual(summary.total_chunks, 2)

                dataset_path = root / "golden.json"
                dataset_path.write_text(
                    dumps(
                        [
                            {
                                "query": "How do I rotate database credentials?",
                                "expected_doc_ids": ["runbook-db"],
                            },
                            {
                                "query": "Show me the system architecture diagram",
                                "expected_doc_ids": ["system-architecture"],
                            },
                        ]
                    ),
                    encoding="utf-8",
                )

                report, record = EvaluationService(
                    client=client,
                    embedding_provider=text_provider,
                    multimodal_provider=clip_provider,
                    state_store=JsonStateStore(root / "state.json"),
                    config=config,
                ).run_eval_gate(
                    collection_name=collection_name,
                    dataset_path=dataset_path,
                    k=2,
                    min_recall=1.0,
                    multimodal=True,
                )

                self.assertTrue(record.passed)
                self.assertEqual(report.recall_at_k, 1.0)
                self.assertGreaterEqual(report.mrr, 0.5)
        finally:
            if client.collection_exists(collection_name=collection_name):
                client.delete_collection(collection_name=collection_name)
