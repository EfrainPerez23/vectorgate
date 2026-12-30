from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Final
from unittest import TestCase
from unittest.mock import MagicMock

from vectorgate.deployment import DeploymentService
from vectorgate.storage import JsonStateStore


class TestDeploymentService(TestCase):
    def test_deployment_service_enforces_eval_gate_and_swaps_alias_atomically(
        self,
    ) -> None:
        with TemporaryDirectory() as tmp_dir:
            state_store = JsonStateStore(Path(tmp_dir) / "state.json")
            client = MagicMock()
            client.collection_exists.return_value = True
            client.get_aliases.return_value = SimpleNamespace(
                aliases=[
                    SimpleNamespace(alias_name="prod_rag", collection_name="docs_v1")
                ]
            )

            service: Final[DeploymentService] = DeploymentService(
                client=client,
                state_store=state_store,
            )

            with self.assertRaises(ValueError):
                service.promote(
                    alias_name="prod_rag", target_collection="docs_v2", force=False
                )

            state_store.save(
                {
                    "evaluations": {
                        "docs_v2": {"passed": True, "recall": 1.0, "mrr": 1.0},
                    }
                }
            )
            result = service.promote(alias_name="prod_rag", target_collection="docs_v2")

            self.assertEqual(result.target_collection, "docs_v2")
            self.assertEqual(result.previous_collection, "docs_v1")
            client.update_collection_aliases.assert_called_once()

    def test_deployment_service_rolls_back_and_prunes_protecting_active_and_previous(
        self,
    ) -> None:
        with TemporaryDirectory() as tmp_dir:
            state_store = JsonStateStore(Path(tmp_dir) / "state.json")
            state_store.save(
                {
                    "aliases": {
                        "prod_rag": {
                            "active_collection": "docs_v2",
                            "previous_collection": "docs_v1",
                        }
                    }
                }
            )
            client = MagicMock()
            client.collection_exists.return_value = True
            client.get_aliases.return_value = SimpleNamespace(
                aliases=[
                    SimpleNamespace(alias_name="prod_rag", collection_name="docs_v2")
                ]
            )
            client.get_collections.return_value = SimpleNamespace(
                collections=[
                    SimpleNamespace(name="docs_v0"),
                    SimpleNamespace(name="docs_v1"),
                    SimpleNamespace(name="docs_v2"),
                ]
            )

            service: Final[DeploymentService] = DeploymentService(
                client=client,
                state_store=state_store,
            )

            prune_result = service.prune(alias_name="prod_rag", keep=2)
            self.assertEqual(prune_result.deleted_collections, ("docs_v0",))
            self.assertEqual(prune_result.protected_collections, ("docs_v1", "docs_v2"))

            rollback_result = service.rollback(alias_name="prod_rag")
            self.assertEqual(rollback_result.restored_collection, "docs_v1")
            self.assertEqual(rollback_result.previous_active_collection, "docs_v2")

    def test_promote_force_bypasses_eval_gate_and_rollback_fails_without_previous(
        self,
    ) -> None:
        with TemporaryDirectory() as tmp_dir:
            state_store = JsonStateStore(Path(tmp_dir) / "state.json")
            client = MagicMock()
            client.collection_exists.return_value = True
            client.get_aliases.return_value = SimpleNamespace(aliases=[])

            service: Final[DeploymentService] = DeploymentService(
                client=client,
                state_store=state_store,
            )

            forced = service.promote(
                alias_name="prod_rag",
                target_collection="docs_v1",
                force=True,
            )
            self.assertTrue(forced.forced)
            self.assertEqual(forced.target_collection, "docs_v1")

            with self.assertRaises(ValueError):
                service.rollback(alias_name="prod_rag")
