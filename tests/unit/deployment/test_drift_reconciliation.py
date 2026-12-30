from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import MagicMock

from vectorgate.config import load_config
from vectorgate.deployment import DeploymentService
from vectorgate.deployment.constants import DEFAULT_DRIFT_REFRESH_TTL_SECONDS
from vectorgate.storage import JsonStateStore


def _make_collection_info(metadata: dict | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        config=SimpleNamespace(metadata=metadata or {}),
    )


def _make_mock_qdrant(
    aliases: dict[str, str],
    collections: dict[str, dict | None],
) -> MagicMock:
    client = MagicMock()
    client.get_aliases.return_value = SimpleNamespace(
        aliases=[
            SimpleNamespace(alias_name=alias, collection_name=col)
            for alias, col in aliases.items()
        ]
    )
    client.get_collections.return_value = SimpleNamespace(
        collections=[SimpleNamespace(name=name) for name in collections]
    )
    client.collection_exists.side_effect = (
        lambda collection_name: collection_name in collections
    )
    client.get_collection.side_effect = lambda collection_name: _make_collection_info(
        collections.get(collection_name)
    )
    return client


class TestDriftReconciliation(TestCase):
    def test_deployment_config_exposes_default_drift_refresh_ttl_seconds(self) -> None:
        config = load_config()
        self.assertEqual(config.deployment.drift_refresh_ttl_seconds, 5.0)
        self.assertEqual(DEFAULT_DRIFT_REFRESH_TTL_SECONDS, 5.0)

    def test_sync_returns_clean_when_qdrant_matches_local_state(self) -> None:
        with TemporaryDirectory() as tmpdir:
            store = JsonStateStore(Path(tmpdir) / "state.json")
            store.save(
                {
                    "aliases": {
                        "prod_rag": {
                            "active_collection": "docs_v1",
                            "previous_collection": "docs_v0",
                            "traffic_weights": {},
                        }
                    }
                }
            )
            client = _make_mock_qdrant(
                aliases={"prod_rag": "docs_v1"},
                collections={"docs_v1": {}, "docs_v0": {}},
            )
            service = DeploymentService(client=client, state_store=store)

            result = service.sync_from_qdrant(alias_name="prod_rag")

            self.assertFalse(result.drift_detected)
            self.assertEqual(result.drift_type, "none")
            self.assertEqual(result.reconciled_active_collection, "docs_v1")
            self.assertEqual(result.reconciled_rollback_collection, "docs_v0")
            self.assertEqual(result.reconciled_traffic_weights, {})

    def test_sync_reconciles_alias_swap_invalidating_weights_and_preserving_rollback(
        self,
    ) -> None:
        with TemporaryDirectory() as tmpdir:
            store = JsonStateStore(Path(tmpdir) / "state.json")
            store.save(
                {
                    "aliases": {
                        "prod_rag": {
                            "active_collection": "docs_v1",
                            "previous_collection": "docs_v0",
                            "traffic_weights": {"docs_v1": 80, "docs_v2": 20},
                        }
                    }
                }
            )
            client = _make_mock_qdrant(
                aliases={"prod_rag": "docs_v2"},
                collections={"docs_v1": {}, "docs_v2": {}, "docs_v0": {}},
            )
            service = DeploymentService(client=client, state_store=store)

            result = service.sync_from_qdrant(alias_name="prod_rag")

            self.assertTrue(result.drift_detected)
            self.assertEqual(result.drift_type, "alias_drift")
            self.assertEqual(result.previous_active_collection, "docs_v1")
            self.assertEqual(result.reconciled_active_collection, "docs_v2")
            self.assertEqual(result.reconciled_rollback_collection, "docs_v1")
            self.assertEqual(result.reconciled_traffic_weights, {})

            persisted = store.load()["aliases"]["prod_rag"]
            self.assertEqual(persisted["active_collection"], "docs_v2")
            self.assertEqual(persisted["previous_collection"], "docs_v1")
            self.assertEqual(persisted["traffic_weights"], {})

    def test_sync_applies_valid_external_weights_and_propagates_metadata(
        self,
    ) -> None:
        with TemporaryDirectory() as tmpdir:
            store = JsonStateStore(Path(tmpdir) / "state.json")
            store.save(
                {
                    "aliases": {
                        "prod_rag": {
                            "active_collection": "docs_v1",
                            "previous_collection": None,
                            "traffic_weights": {},
                        }
                    }
                }
            )
            client = _make_mock_qdrant(
                aliases={"prod_rag": "docs_v1"},
                collections={
                    "docs_v1": {
                        "vectorgate": {
                            "alias": "prod_rag",
                            "configured_weights": {"docs_v1": 70, "docs_v2": 30},
                        }
                    },
                    "docs_v2": {},
                },
            )
            service = DeploymentService(client=client, state_store=store)

            result = service.sync_from_qdrant(alias_name="prod_rag")

            self.assertTrue(result.drift_detected)
            self.assertEqual(result.drift_type, "weights_drift")
            self.assertEqual(
                result.reconciled_traffic_weights, {"docs_v1": 70, "docs_v2": 30}
            )
            self.assertEqual(
                set(result.metadata_propagated_collections), {"docs_v1", "docs_v2"}
            )
            self.assertEqual(client.update_collection.call_count, 2)

            persisted = store.load()["aliases"]["prod_rag"]
            self.assertEqual(
                persisted["traffic_weights"], {"docs_v1": 70, "docs_v2": 30}
            )

    def test_sync_falls_back_to_live_alias_and_logs_error_on_invalid_external_weights(
        self,
    ) -> None:
        with TemporaryDirectory() as tmpdir:
            store = JsonStateStore(Path(tmpdir) / "state.json")
            store.save(
                {
                    "aliases": {
                        "prod_rag": {
                            "active_collection": "docs_v1",
                            "previous_collection": None,
                            "traffic_weights": {"docs_v1": 80, "docs_v2": 20},
                        }
                    }
                }
            )
            client = _make_mock_qdrant(
                aliases={"prod_rag": "docs_v1"},
                collections={
                    "docs_v1": {
                        "vectorgate": {
                            "alias": "prod_rag",
                            "configured_weights": {"docs_v1": 60, "docs_v2": 20},
                        }
                    },
                    "docs_v2": {},
                },
            )
            service = DeploymentService(client=client, state_store=store)

            with self.assertLogs("vectorgate.deployment.drift", level="ERROR") as logs:
                result = service.sync_from_qdrant(alias_name="prod_rag")

            self.assertTrue(result.drift_detected)
            self.assertEqual(result.drift_type, "invalid_metadata_fallback")
            self.assertEqual(result.reconciled_traffic_weights, {})
            self.assertTrue(any("100" in line for line in logs.output))

    def test_sync_falls_back_to_live_alias_and_logs_error_on_conflicting_external_metadata(
        self,
    ) -> None:
        with TemporaryDirectory() as tmpdir:
            store = JsonStateStore(Path(tmpdir) / "state.json")
            store.save(
                {
                    "aliases": {
                        "prod_rag": {
                            "active_collection": "docs_v1",
                            "previous_collection": None,
                            "traffic_weights": {},
                        }
                    }
                }
            )
            client = _make_mock_qdrant(
                aliases={"prod_rag": "docs_v1"},
                collections={
                    "docs_v1": {
                        "vectorgate": {
                            "alias": "prod_rag",
                            "configured_weights": {"docs_v1": 80, "docs_v2": 20},
                        }
                    },
                    "docs_v2": {
                        "vectorgate": {
                            "alias": "prod_rag",
                            "configured_weights": {"docs_v1": 50, "docs_v2": 50},
                        }
                    },
                },
            )
            service = DeploymentService(client=client, state_store=store)

            with self.assertLogs("vectorgate.deployment.drift", level="ERROR") as logs:
                result = service.sync_from_qdrant(alias_name="prod_rag")

            self.assertTrue(result.drift_detected)
            self.assertEqual(result.drift_type, "conflicting_metadata_fallback")
            self.assertEqual(result.reconciled_traffic_weights, {})
            self.assertTrue(any("conflict" in line.lower() for line in logs.output))

    def test_sync_breaks_tie_using_prev_weights_when_single_collection_edited_during_active_canary(
        self,
    ) -> None:
        with TemporaryDirectory() as tmpdir:
            store = JsonStateStore(Path(tmpdir) / "state.json")
            store.save(
                {
                    "aliases": {
                        "prod_rag": {
                            "active_collection": "docs_v1",
                            "previous_collection": None,
                            "traffic_weights": {"docs_v1": 80, "docs_v2": 20},
                        }
                    }
                }
            )
            client = _make_mock_qdrant(
                aliases={"prod_rag": "docs_v1"},
                collections={
                    "docs_v1": {
                        "vectorgate": {
                            "alias": "prod_rag",
                            "configured_weights": {"docs_v1": 50, "docs_v2": 50},
                        }
                    },
                    "docs_v2": {
                        "vectorgate": {
                            "alias": "prod_rag",
                            "configured_weights": {"docs_v1": 80, "docs_v2": 20},
                        }
                    },
                },
            )
            service = DeploymentService(client=client, state_store=store)

            result = service.sync_from_qdrant(alias_name="prod_rag")

            self.assertTrue(result.drift_detected)
            self.assertEqual(result.drift_type, "weights_drift")
            self.assertEqual(
                result.reconciled_traffic_weights, {"docs_v1": 50, "docs_v2": 50}
            )
            self.assertEqual(
                set(result.metadata_propagated_collections), {"docs_v1", "docs_v2"}
            )
            self.assertEqual(client.update_collection.call_count, 2)

    def test_sync_raises_clear_error_when_alias_missing_in_qdrant_and_local_state(
        self,
    ) -> None:
        with TemporaryDirectory() as tmpdir:
            store = JsonStateStore(Path(tmpdir) / "state.json")
            client = _make_mock_qdrant(aliases={}, collections={})
            service = DeploymentService(client=client, state_store=store)

            with self.assertRaisesRegex(ValueError, "not found in Qdrant"):
                service.sync_from_qdrant(alias_name="prod_rag")
