from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Final
from unittest import TestCase, skipUnless
from uuid import uuid4

from qdrant_client import QdrantClient
from qdrant_client.models import (
    CreateAlias,
    CreateAliasOperation,
    DeleteAlias,
    DeleteAliasOperation,
    Distance,
    VectorParams,
)

from vectorgate.deployment import DeploymentService
from vectorgate.storage import JsonStateStore

LOCAL_QDRANT_URL: Final[str] = "http://localhost:6333"


def _qdrant_reachable() -> bool:
    try:
        client = QdrantClient(url=LOCAL_QDRANT_URL, timeout=2)
        client.get_collections()
        return True
    except Exception:
        return False


@skipUnless(
    _qdrant_reachable(), "Local Qdrant instance is not reachable at localhost:6333"
)
class TestDriftReconciliationIntegration(TestCase):
    def test_round_trip_reconciliation_from_simulated_qdrant_dashboard_alias_and_metadata_edits(
        self,
    ) -> None:
        client: Final[QdrantClient] = QdrantClient(url=LOCAL_QDRANT_URL)
        suffix: Final[str] = uuid4().hex[:8]
        col_blue: Final[str] = f"docs_drift_blue_{suffix}"
        col_green: Final[str] = f"docs_drift_green_{suffix}"
        alias_name: Final[str] = f"prod_drift_{suffix}"

        try:
            for col_name in (col_blue, col_green):
                client.create_collection(
                    collection_name=col_name,
                    vectors_config=VectorParams(size=4, distance=Distance.COSINE),
                )

            with TemporaryDirectory() as tmpdir:
                store = JsonStateStore(Path(tmpdir) / "state.json")
                service = DeploymentService(client=client, state_store=store)

                # Initial promotion to Blue
                service.promote(
                    alias_name=alias_name, target_collection=col_blue, force=True
                )

                # 1) Simulate Qdrant Dashboard metadata edit on a single collection (Blue)
                client.update_collection(
                    collection_name=col_blue,
                    metadata={
                        "vectorgate": {
                            "alias": alias_name,
                            "configured_weights": {col_blue: 75, col_green: 25},
                        }
                    },
                )
                weights_sync = service.sync_from_qdrant(alias_name=alias_name)
                self.assertTrue(weights_sync.drift_detected)
                self.assertEqual(weights_sync.drift_type, "weights_drift")
                self.assertEqual(
                    weights_sync.reconciled_traffic_weights,
                    {col_blue: 75, col_green: 25},
                )
                self.assertEqual(
                    set(weights_sync.metadata_propagated_collections),
                    {col_blue, col_green},
                )

                # 2) Simulate out-of-band Qdrant Dashboard alias swap (Blue -> Green)
                client.update_collection_aliases(
                    change_aliases_operations=[
                        DeleteAliasOperation(
                            delete_alias=DeleteAlias(alias_name=alias_name)
                        ),
                        CreateAliasOperation(
                            create_alias=CreateAlias(
                                collection_name=col_green,
                                alias_name=alias_name,
                            )
                        ),
                    ]
                )
                alias_sync = service.sync_from_qdrant(alias_name=alias_name)
                self.assertTrue(alias_sync.drift_detected)
                self.assertEqual(alias_sync.drift_type, "alias_drift")
                self.assertEqual(alias_sync.reconciled_active_collection, col_green)
                self.assertEqual(alias_sync.reconciled_rollback_collection, col_blue)
                self.assertEqual(alias_sync.reconciled_traffic_weights, {})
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
            for col_name in (col_blue, col_green):
                try:
                    client.delete_collection(collection_name=col_name)
                except Exception:
                    pass
