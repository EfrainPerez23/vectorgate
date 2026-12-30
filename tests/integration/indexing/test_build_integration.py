from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Final
from unittest import TestCase
from uuid import uuid4

from qdrant_client import QdrantClient

from vectorgate.config import load_config
from vectorgate.indexing import IndexingService


class TestBuildIntegration(TestCase):
    def test_build_collection_end_to_end_against_local_qdrant(self) -> None:
        config = load_config()
        client: Final[QdrantClient] = QdrantClient(url=config.qdrant.url, timeout=3)
        try:
            client.get_collections()
        except Exception as exc:
            self.skipTest(
                f"Local Qdrant is not reachable at {config.qdrant.url}: {exc}"
            )

        version: Final[str] = f"it_{uuid4().hex[:8]}"
        collection_name: Final[str] = f"docs_{version}"

        try:
            with TemporaryDirectory() as tmp_dir:
                docs_dir: Final[Path] = Path(tmp_dir)
                (docs_dir / "runbook-db.md").write_text(
                    "Rotate database credentials using the vault CLI.",
                    encoding="utf-8",
                )
                (docs_dir / "runbook-cache.txt").write_text(
                    "Flush the Redis cache after schema migrations.",
                    encoding="utf-8",
                )

                summary = IndexingService(client=client, config=config).build(
                    docs_dir=docs_dir,
                    version=version,
                    chunk_size=500,
                    overlap=50,
                )

            self.assertEqual(summary.collection_name, collection_name)
            self.assertEqual(summary.documents_processed, 2)
            self.assertEqual(summary.total_chunks, 2)
            self.assertGreaterEqual(summary.duration_seconds, 0.0)
            self.assertTrue(client.collection_exists(collection_name=collection_name))

            points, _ = client.scroll(collection_name=collection_name, limit=10)
            self.assertEqual(len(points), 2)
            payloads = [point.payload for point in points if point.payload is not None]
            self.assertEqual(len(payloads), 2)
            for payload in payloads:
                self.assertIn("doc_id", payload)
                self.assertIn("source", payload)
                self.assertIn("chunk_index", payload)
                self.assertIn("text", payload)
        finally:
            if client.collection_exists(collection_name=collection_name):
                client.delete_collection(collection_name=collection_name)
