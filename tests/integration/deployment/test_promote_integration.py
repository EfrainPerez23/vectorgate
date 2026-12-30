from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Final
from unittest import TestCase
from uuid import uuid4

from qdrant_client import QdrantClient
from qdrant_client.models import (
    DeleteAlias,
    DeleteAliasOperation,
    Distance,
    VectorParams,
)

from vectorgate.config import VectorGateConfig, load_config
from vectorgate.deployment import DeploymentService
from vectorgate.evaluation import EvaluationService
from vectorgate.shared.models import EvalRecord


class TestPromoteIntegration(TestCase):
    def test_promote_live_blue_to_green_atomic_switch(self) -> None:
        base_config: Final[VectorGateConfig] = load_config()
        client: Final[QdrantClient] = QdrantClient(url=base_config.qdrant.url)
        try:
            client.get_collections()
        except Exception as exc:
            self.skipTest(
                f"Local Qdrant is not reachable at {base_config.qdrant.url}: {exc}"
            )

        suffix: Final[str] = uuid4().hex[:8]
        blue_collection: Final[str] = f"test_blue_{suffix}"
        green_collection: Final[str] = f"test_green_{suffix}"
        alias_name: Final[str] = f"test_prod_{suffix}"

        try:
            client.create_collection(
                collection_name=blue_collection,
                vectors_config=VectorParams(size=4, distance=Distance.COSINE),
            )
            client.create_collection(
                collection_name=green_collection,
                vectors_config=VectorParams(size=4, distance=Distance.COSINE),
            )

            with TemporaryDirectory() as temp_dir:
                state_path: Final[Path] = Path(temp_dir) / "state.json"
                config: Final[VectorGateConfig] = base_config.model_copy(
                    update={
                        "state_path": state_path,
                        "storage": base_config.storage.model_copy(
                            update={"backend": "local", "local_path": state_path}
                        ),
                    }
                )
                eval_service = EvaluationService(client=client, config=config)
                eval_service.save_eval_record(
                    collection_name=blue_collection,
                    record=EvalRecord(passed=True, recall=0.90, mrr=0.85),
                )
                eval_service.save_eval_record(
                    collection_name=green_collection,
                    record=EvalRecord(passed=True, recall=0.98, mrr=0.95),
                )

                deployment_service = DeploymentService(client=client, config=config)
                blue_result = deployment_service.promote(
                    alias_name=alias_name,
                    target_collection=blue_collection,
                )
                self.assertIsNone(blue_result.previous_collection)
                self.assertGreaterEqual(blue_result.swap_duration_ms, 0.0)

                green_result = deployment_service.promote(
                    alias_name=alias_name,
                    target_collection=green_collection,
                )
                self.assertEqual(green_result.target_collection, green_collection)
                self.assertEqual(green_result.previous_collection, blue_collection)
                self.assertGreaterEqual(green_result.swap_duration_ms, 0.0)

                aliases = {
                    item.alias_name: item.collection_name
                    for item in client.get_aliases().aliases
                }
                self.assertEqual(aliases.get(alias_name), green_collection)
                self.assertTrue(
                    client.collection_exists(collection_name=blue_collection)
                )

                saved_state = deployment_service._state_store.load()
                self.assertEqual(
                    saved_state["aliases"][alias_name]["active_collection"],
                    green_collection,
                )
                self.assertEqual(
                    saved_state["aliases"][alias_name]["previous_collection"],
                    blue_collection,
                )
                self.assertIn(blue_collection, saved_state["evaluations"])
                self.assertIn(green_collection, saved_state["evaluations"])
        finally:
            try:
                client.update_collection_aliases(
                    change_aliases_operations=[
                        DeleteAliasOperation(
                            delete_alias=DeleteAlias(alias_name=alias_name)
                        )
                    ]
                )
            except Exception:
                pass
            for name in (blue_collection, green_collection):
                if client.collection_exists(collection_name=name):
                    client.delete_collection(collection_name=name)
