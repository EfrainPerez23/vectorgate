from json import loads
from logging import INFO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Final
from unittest import TestCase
from unittest.mock import MagicMock

from vectorgate.deployment import DeploymentService, TrafficRouter
from vectorgate.storage import JsonStateStore


def _make_client(
    collections: list[str],
    active_collection: str | None = "docs_v1",
    alias_name: str = "prod_rag",
) -> MagicMock:
    client = MagicMock()
    col_set = set(collections)
    client.collection_exists.side_effect = (
        lambda collection_name: collection_name in col_set
    )
    client.get_collections.return_value = SimpleNamespace(
        collections=[SimpleNamespace(name=name) for name in collections]
    )
    aliases = (
        [SimpleNamespace(alias_name=alias_name, collection_name=active_collection)]
        if active_collection is not None
        else []
    )
    client.get_aliases.return_value = SimpleNamespace(aliases=aliases)
    return client


class TestDeploymentTraffic(TestCase):
    def test_set_traffic_persists_valid_weights_in_release_state(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            state_store = JsonStateStore(Path(tmp_dir) / "state.json")
            state_store.save(
                {
                    "evaluations": {
                        "docs_v1": {"passed": True, "recall": 0.9, "mrr": 0.9},
                        "docs_v2": {"passed": True, "recall": 0.95, "mrr": 0.92},
                    }
                }
            )
            client = _make_client(["docs_v1", "docs_v2"], active_collection="docs_v1")
            service: Final[DeploymentService] = DeploymentService(
                client=client, state_store=state_store
            )

            result = service.set_traffic(
                alias_name="prod_rag",
                weights={"docs_v1": 80, "docs_v2": 20},
            )

            self.assertEqual(result.alias_name, "prod_rag")
            self.assertEqual(result.traffic_weights, {"docs_v1": 80, "docs_v2": 20})
            self.assertFalse(result.cleared)
            self.assertFalse(result.forced)
            saved = state_store.load()
            self.assertEqual(
                saved["aliases"]["prod_rag"]["traffic_weights"],
                {"docs_v1": 80, "docs_v2": 20},
            )
            self.assertEqual(client.update_collection.call_count, 2)
            meta_by_col = {
                call.kwargs["collection_name"]: call.kwargs["metadata"]["vectorgate"]
                for call in client.update_collection.call_args_list
            }
            self.assertEqual(meta_by_col["docs_v1"]["alias"], "prod_rag")
            self.assertEqual(meta_by_col["docs_v1"]["weight"], 80)
            self.assertEqual(meta_by_col["docs_v1"]["role"], "primary")
            self.assertTrue(meta_by_col["docs_v1"]["eval_passed"])
            self.assertEqual(meta_by_col["docs_v1"]["eval_recall"], 0.9)
            self.assertEqual(meta_by_col["docs_v2"]["weight"], 20)
            self.assertEqual(meta_by_col["docs_v2"]["role"], "canary")
            self.assertEqual(
                meta_by_col["docs_v2"]["configured_weights"],
                {"docs_v1": 80, "docs_v2": 20},
            )

    def test_set_traffic_blocks_unverified_collection_without_force(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            state_store = JsonStateStore(Path(tmp_dir) / "state.json")
            state_store.save(
                {
                    "evaluations": {
                        "docs_v1": {"passed": True, "recall": 0.9, "mrr": 0.9},
                        "docs_v2": {"passed": False, "recall": 0.4, "mrr": 0.4},
                    }
                }
            )
            client = _make_client(["docs_v1", "docs_v2"])
            service: Final[DeploymentService] = DeploymentService(
                client=client, state_store=state_store
            )

            with self.assertRaises(ValueError):
                service.set_traffic(
                    alias_name="prod_rag",
                    weights={"docs_v1": 80, "docs_v2": 20},
                )

            self.assertNotIn("aliases", state_store.load())

    def test_set_traffic_allows_unverified_collection_with_force(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            state_store = JsonStateStore(Path(tmp_dir) / "state.json")
            client = _make_client(["docs_v1", "docs_v2"])
            service: Final[DeploymentService] = DeploymentService(
                client=client, state_store=state_store
            )

            result = service.set_traffic(
                alias_name="prod_rag",
                weights={"docs_v1": 80, "docs_v2": 20},
                force=True,
            )

            self.assertTrue(result.forced)
            self.assertEqual(result.traffic_weights, {"docs_v1": 80, "docs_v2": 20})

    def test_set_traffic_rejects_invalid_weights_without_mutating_state(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            state_store = JsonStateStore(Path(tmp_dir) / "state.json")
            initial_state = {
                "evaluations": {
                    "docs_v1": {"passed": True, "recall": 0.9, "mrr": 0.9},
                    "docs_v2": {"passed": True, "recall": 0.95, "mrr": 0.92},
                }
            }
            state_store.save(initial_state)
            client = _make_client(["docs_v1", "docs_v2"])
            service: Final[DeploymentService] = DeploymentService(
                client=client, state_store=state_store
            )

            invalid_cases: list[dict[str, int]] = [
                {},
                {"docs_v1": 70, "docs_v2": 20},
                {"docs_v1": 110, "docs_v2": -10},
                {"docs_v1": 80, "docs_missing": 20},
            ]
            for weights in invalid_cases:
                with self.assertRaises(ValueError):
                    service.set_traffic(alias_name="prod_rag", weights=weights)

            self.assertEqual(state_store.load(), initial_state)

    def test_clear_traffic_resets_weights_to_pure_alias_routing(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            state_store = JsonStateStore(Path(tmp_dir) / "state.json")
            state_store.save(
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
            client = _make_client(["docs_v1", "docs_v2"])
            service: Final[DeploymentService] = DeploymentService(
                client=client, state_store=state_store
            )

            result = service.clear_traffic(alias_name="prod_rag")

            self.assertTrue(result.cleared)
            self.assertEqual(result.traffic_weights, {})
            self.assertEqual(
                state_store.load()["aliases"]["prod_rag"]["traffic_weights"], {}
            )

    def test_status_exposes_active_traffic_weights(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            state_store = JsonStateStore(Path(tmp_dir) / "state.json")
            state_store.save(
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
            client = _make_client(["docs_v1", "docs_v2"])
            service: Final[DeploymentService] = DeploymentService(
                client=client, state_store=state_store
            )

            status = service.get_status(alias_name="prod_rag")

            self.assertEqual(status.traffic_weights, {"docs_v1": 80, "docs_v2": 20})

    def test_prune_protects_collections_with_nonzero_canary_traffic(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            state_store = JsonStateStore(Path(tmp_dir) / "state.json")
            state_store.save(
                {
                    "aliases": {
                        "prod_rag": {
                            "active_collection": "docs_v2",
                            "previous_collection": "docs_v1",
                            "traffic_weights": {
                                "docs_v2": 80,
                                "docs_v3_canary": 20,
                                "docs_v0_zero": 0,
                            },
                        }
                    }
                }
            )
            client = _make_client(
                ["docs_v0_zero", "docs_v1", "docs_v2", "docs_v3_canary"],
                active_collection="docs_v2",
            )
            service: Final[DeploymentService] = DeploymentService(
                client=client, state_store=state_store
            )

            result = service.prune(alias_name="prod_rag", keep=2)

            self.assertEqual(
                result.protected_collections,
                ("docs_v1", "docs_v2", "docs_v3_canary"),
            )
            self.assertEqual(result.deleted_collections, ("docs_v0_zero",))

    def test_promote_and_rollback_clear_active_traffic_weights(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            state_store = JsonStateStore(Path(tmp_dir) / "state.json")
            state_store.save(
                {
                    "evaluations": {
                        "docs_v2": {"passed": True, "recall": 0.95, "mrr": 0.95},
                    },
                    "aliases": {
                        "prod_rag": {
                            "active_collection": "docs_v1",
                            "previous_collection": None,
                            "traffic_weights": {"docs_v1": 80, "docs_v2": 20},
                        }
                    },
                }
            )
            client = _make_client(["docs_v1", "docs_v2"], active_collection="docs_v1")
            service: Final[DeploymentService] = DeploymentService(
                client=client, state_store=state_store
            )

            service.promote(alias_name="prod_rag", target_collection="docs_v2")
            self.assertEqual(
                state_store.load()["aliases"]["prod_rag"]["traffic_weights"], {}
            )

            # Re-set weights, then rollback and verify cleared
            state = state_store.load()
            state["aliases"]["prod_rag"]["traffic_weights"] = {
                "docs_v2": 80,
                "docs_v1": 20,
            }
            state_store.save(state)

            service.rollback(alias_name="prod_rag")
            self.assertEqual(
                state_store.load()["aliases"]["prod_rag"]["traffic_weights"], {}
            )


class TestTrafficRouter(TestCase):
    def test_router_defaults_to_pure_alias_when_no_weights_configured(self) -> None:
        router: Final[TrafficRouter] = TrafficRouter()
        decision = router.select_collection(
            alias_name="prod_rag",
            active_collection="docs_v1",
            traffic_weights={},
        )

        self.assertEqual(decision.selected_collection, "docs_v1")
        self.assertEqual(decision.routing_mode, "alias")
        self.assertEqual(decision.configured_weights, {"docs_v1": 100})

    def test_router_distributes_proportionally_and_tracks_observed_metrics(
        self,
    ) -> None:
        router: Final[TrafficRouter] = TrafficRouter()
        weights: Final[dict[str, int]] = {"docs_v1": 80, "docs_v2": 20}
        for i in range(500):
            router.select_collection(
                alias_name="prod_rag",
                active_collection="docs_v1",
                traffic_weights=weights,
                routing_key=f"user-{i}",
            )

        metrics = router.get_metrics(alias_name="prod_rag", configured_weights=weights)
        self.assertEqual(metrics.total_requests, 500)
        v1_pct = metrics.observed_percentages["docs_v1"]
        v2_pct = metrics.observed_percentages["docs_v2"]
        self.assertGreaterEqual(v1_pct, 70.0)
        self.assertLessEqual(v1_pct, 90.0)
        self.assertGreaterEqual(v2_pct, 10.0)
        self.assertLessEqual(v2_pct, 30.0)

    def test_router_weighted_mode_without_routing_key(self) -> None:
        router: Final[TrafficRouter] = TrafficRouter()
        weights: Final[dict[str, int]] = {"docs_v1": 80, "docs_v2": 20}
        decision = router.select_collection(
            alias_name="prod_rag",
            active_collection="docs_v1",
            traffic_weights=weights,
        )

        self.assertEqual(decision.routing_mode, "weighted")
        self.assertIsNone(decision.routing_key)
        self.assertIn(decision.selected_collection, {"docs_v1", "docs_v2"})
        self.assertGreaterEqual(decision.bucket, 0)
        self.assertLess(decision.bucket, 100)

    def test_router_sticky_routing_key_is_deterministic(self) -> None:
        router: Final[TrafficRouter] = TrafficRouter()
        weights: Final[dict[str, int]] = {"docs_v1": 50, "docs_v2": 50}
        first = router.select_collection(
            alias_name="prod_rag",
            active_collection="docs_v1",
            traffic_weights=weights,
            routing_key="tenant-alpha",
        )
        for _ in range(10):
            again = router.select_collection(
                alias_name="prod_rag",
                active_collection="docs_v1",
                traffic_weights=weights,
                routing_key="tenant-alpha",
            )
            self.assertEqual(again.selected_collection, first.selected_collection)
            self.assertEqual(again.bucket, first.bucket)
            self.assertEqual(again.routing_mode, "sticky")

    def test_router_emits_structured_log_event_on_every_decision(self) -> None:
        router: Final[TrafficRouter] = TrafficRouter()
        with self.assertLogs("vectorgate.deployment.traffic", level=INFO) as captured:
            decision = router.select_collection(
                alias_name="prod_rag",
                active_collection="docs_v1",
                traffic_weights={"docs_v1": 80, "docs_v2": 20},
                routing_key="user-42",
            )

        self.assertEqual(len(captured.records), 1)
        payload = loads(captured.records[0].getMessage())
        self.assertEqual(payload["event"], "traffic_route")
        self.assertEqual(payload["alias_name"], "prod_rag")
        self.assertEqual(payload["selected_collection"], decision.selected_collection)
        self.assertEqual(payload["routing_mode"], "sticky")
        self.assertEqual(payload["bucket"], decision.bucket)
        self.assertEqual(payload["configured_weights"], {"docs_v1": 80, "docs_v2": 20})
