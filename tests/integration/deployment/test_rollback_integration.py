from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Final
from unittest import TestCase
from uuid import uuid4

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

from vectorgate.config import VectorGateConfig
from vectorgate.config.models import QdrantConfig
from vectorgate.deployment import DeploymentService, RollbackResult

QDRANT_URL: Final[str] = "http://localhost:6333"


class TestRollbackIntegration(TestCase):
    def test_promote_then_rollback_restores_previous_collection_live(self) -> None:
        client: Final[QdrantClient] = QdrantClient(url=QDRANT_URL)
        try:
            client.get_collections()
        except Exception as exc:
            self.skipTest(f"Local Qdrant is not reachable at {QDRANT_URL}: {exc}")

        suffix: Final[str] = uuid4().hex[:8]
        col_v1: Final[str] = f"docs_rb_v1_{suffix}"
        col_v2: Final[str] = f"docs_rb_v2_{suffix}"
        alias_name: Final[str] = f"prod_rb_{suffix}"

        with TemporaryDirectory() as tmp_dir:
            state_path: Final[Path] = Path(tmp_dir) / "state.json"
            config: Final[VectorGateConfig] = VectorGateConfig(
                qdrant=QdrantConfig(url=QDRANT_URL, timeout=30),
                state_path=state_path,
            )

            try:
                vector_params: Final[VectorParams] = VectorParams(
                    size=4, distance=Distance.COSINE
                )
                client.create_collection(
                    collection_name=col_v1, vectors_config=vector_params
                )
                client.create_collection(
                    collection_name=col_v2, vectors_config=vector_params
                )

                deployment_service = DeploymentService(client=client, config=config)
                deployment_service.promote(
                    alias_name=alias_name,
                    target_collection=col_v1,
                    force=True,
                )
                deployment_service.promote(
                    alias_name=alias_name,
                    target_collection=col_v2,
                    force=True,
                )

                result: Final[RollbackResult] = deployment_service.rollback(
                    alias_name=alias_name,
                )

                self.assertEqual(result.alias_name, alias_name)
                self.assertEqual(result.restored_collection, col_v1)
                self.assertEqual(result.previous_active_collection, col_v2)
                self.assertGreaterEqual(result.swap_duration_ms, 0.0)

                live_aliases = {
                    a.alias_name: a.collection_name
                    for a in client.get_aliases().aliases
                }
                self.assertEqual(live_aliases.get(alias_name), col_v1)
                self.assertTrue(client.collection_exists(collection_name=col_v1))
                self.assertTrue(client.collection_exists(collection_name=col_v2))
            finally:
                for col in (col_v1, col_v2):
                    if client.collection_exists(collection_name=col):
                        client.delete_collection(collection_name=col)
