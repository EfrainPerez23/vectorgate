from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Final
from unittest import TestCase
from uuid import uuid4

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

from vectorgate.config import VectorGateConfig
from vectorgate.config.models import QdrantConfig
from vectorgate.deployment import DeploymentService

QDRANT_URL: Final[str] = "http://localhost:6333"


class TestStatusPruneIntegration(TestCase):
    def test_status_and_prune_end_to_end_against_local_qdrant(self) -> None:
        client: Final[QdrantClient] = QdrantClient(url=QDRANT_URL)
        try:
            existing = client.get_collections().collections
        except Exception as exc:
            self.skipTest(f"Local Qdrant is not reachable at {QDRANT_URL}: {exc}")

        if existing:
            self.skipTest(
                "Skipping prune integration test: local Qdrant has pre-existing collections "
                "that would be affected by keep=0."
            )

        suffix: Final[str] = uuid4().hex[:8]
        col_v1: Final[str] = f"docs_sp_v1_{suffix}"
        col_v2: Final[str] = f"docs_sp_v2_{suffix}"
        col_v3: Final[str] = f"docs_sp_v3_{suffix}"
        alias_name: Final[str] = f"prod_sp_{suffix}"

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
                for col in (col_v1, col_v2, col_v3):
                    client.create_collection(
                        collection_name=col, vectors_config=vector_params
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

                status = deployment_service.get_status(alias_name=alias_name)
                self.assertEqual(status.active_collection, col_v2)
                self.assertEqual(status.rollback_collection, col_v1)

                prune_result = deployment_service.prune(
                    alias_name=alias_name,
                    keep=0,
                )
                self.assertIn(col_v3, prune_result.deleted_collections)
                self.assertEqual(
                    set(prune_result.protected_collections), {col_v1, col_v2}
                )
                self.assertTrue(client.collection_exists(collection_name=col_v1))
                self.assertTrue(client.collection_exists(collection_name=col_v2))
                self.assertFalse(client.collection_exists(collection_name=col_v3))
            finally:
                for col in (col_v1, col_v2, col_v3):
                    if client.collection_exists(collection_name=col):
                        client.delete_collection(collection_name=col)
