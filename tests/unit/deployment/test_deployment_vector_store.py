from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Final
from unittest import TestCase
from unittest.mock import MagicMock

from vectorgate.deployment.services.deployment_service import DeploymentService
from vectorgate.evaluation import EVALUATIONS_STATE_KEY
from vectorgate.shared.constants import DEFAULT_TIMEZONE
from vectorgate.shared.models.eval_record import EvalRecord
from vectorgate.storage import JsonStateStore
from vectorgate.vectorstores.models.vector_store_capabilities import (
    VectorStoreCapabilities,
)


def _build_mock_vector_store(
    *,
    collections: set[str],
    native_aliases: bool,
    provider_name: str = "mock",
) -> MagicMock:
    aliases: dict[str, str] = {}
    store: Final[MagicMock] = MagicMock()
    store.provider_name = provider_name
    store.capabilities = VectorStoreCapabilities(
        native_aliases=native_aliases,
        cross_dimension_aliases=native_aliases,
        named_vectors=False,
        editable_metadata=False,
    )
    store.collection_exists.side_effect = lambda name: name in collections
    store.list_collections.side_effect = lambda: sorted(collections)
    store.delete_collection.side_effect = lambda name: collections.discard(name)
    store.resolve_alias.side_effect = lambda alias: aliases.get(alias)

    def _swap(
        alias_name: str,
        target_collection: str,
        current_collection: str | None = None,
    ) -> None:
        aliases[alias_name] = target_collection

    store.swap_alias.side_effect = _swap
    return store


def _seed_eval_records(
    state_store: JsonStateStore,
    collection_names: list[str],
) -> None:
    base_time: Final[datetime] = datetime(2026, 1, 1, 12, 0, tzinfo=DEFAULT_TIMEZONE)
    evaluations: dict[str, object] = {}
    for idx, col_name in enumerate(collection_names):
        record = EvalRecord(
            collection_name=col_name,
            passed=True,
            recall=1.0,
            mrr=1.0,
            k=3,
            min_recall=0.8,
            timestamp=base_time + timedelta(hours=idx),
        )
        evaluations[col_name] = record.model_dump(mode="json")
    state_store.save({EVALUATIONS_STATE_KEY: evaluations})


class TestDeploymentVectorStore(TestCase):
    def test_deployment_service_promote_rollback_canary_sync_and_prune_via_vector_store(
        self,
    ) -> None:
        with TemporaryDirectory() as tmp_dir:
            state_store: Final[JsonStateStore] = JsonStateStore(
                Path(tmp_dir) / "state.json"
            )
            collections: Final[set[str]] = {"docs_v1", "docs_v2", "docs_v3", "docs_v0"}
            _seed_eval_records(
                state_store, ["docs_v0", "docs_v1", "docs_v2", "docs_v3"]
            )
            store: Final[MagicMock] = _build_mock_vector_store(
                collections=collections,
                native_aliases=True,
                provider_name="milvus",
            )
            service: Final[DeploymentService] = DeploymentService(
                state_store=state_store,
                vector_store=store,
            )

            promo1 = service.promote(alias_name="prod_rag", target_collection="docs_v1")
            self.assertEqual(promo1.target_collection, "docs_v1")
            self.assertIsNone(promo1.previous_collection)
            store.swap_alias.assert_called_with(
                alias_name="prod_rag",
                target_collection="docs_v1",
                current_collection=None,
            )

            promo2 = service.promote(alias_name="prod_rag", target_collection="docs_v2")
            self.assertEqual(promo2.target_collection, "docs_v2")
            self.assertEqual(promo2.previous_collection, "docs_v1")
            store.swap_alias.assert_called_with(
                alias_name="prod_rag",
                target_collection="docs_v2",
                current_collection="docs_v1",
            )

            traffic = service.set_traffic(
                alias_name="prod_rag",
                weights={"docs_v2": 80, "docs_v3": 20},
            )
            self.assertEqual(traffic.traffic_weights, {"docs_v2": 80, "docs_v3": 20})

            status = service.get_status(alias_name="prod_rag")
            self.assertEqual(status.active_collection, "docs_v2")
            self.assertEqual(status.rollback_collection, "docs_v1")
            self.assertEqual(status.traffic_weights, {"docs_v2": 80, "docs_v3": 20})

            sync_res = service.sync_from_qdrant(alias_name="prod_rag")
            self.assertFalse(sync_res.drift_detected)
            self.assertEqual(sync_res.reconciled_active_collection, "docs_v2")

            prune_res = service.prune(alias_name="prod_rag", keep=2)
            self.assertEqual(prune_res.deleted_collections, ("docs_v0",))
            self.assertNotIn("docs_v0", collections)
            self.assertEqual(
                prune_res.protected_collections,
                ("docs_v1", "docs_v2", "docs_v3"),
            )

            rollback_res = service.rollback(alias_name="prod_rag")
            self.assertEqual(rollback_res.restored_collection, "docs_v1")
            self.assertEqual(rollback_res.previous_active_collection, "docs_v2")
            self.assertEqual(
                service.get_status("prod_rag").active_collection, "docs_v1"
            )

    def test_deployment_service_uses_control_plane_alias_fallback_for_non_native_alias_providers(
        self,
    ) -> None:
        with TemporaryDirectory() as tmp_dir:
            state_store: Final[JsonStateStore] = JsonStateStore(
                Path(tmp_dir) / "state.json"
            )
            collections: Final[set[str]] = {"docs_v1", "docs_v2"}
            _seed_eval_records(state_store, ["docs_v1", "docs_v2"])
            store: Final[MagicMock] = _build_mock_vector_store(
                collections=collections,
                native_aliases=False,
                provider_name="chroma",
            )
            service: Final[DeploymentService] = DeploymentService(
                state_store=state_store,
                vector_store=store,
            )

            promo1 = service.promote(alias_name="prod_rag", target_collection="docs_v1")
            self.assertEqual(promo1.target_collection, "docs_v1")
            self.assertIsNone(promo1.previous_collection)

            promo2 = service.promote(alias_name="prod_rag", target_collection="docs_v2")
            self.assertEqual(promo2.target_collection, "docs_v2")
            self.assertEqual(promo2.previous_collection, "docs_v1")

            status = service.get_status(alias_name="prod_rag")
            self.assertEqual(status.active_collection, "docs_v2")
            self.assertEqual(status.rollback_collection, "docs_v1")

            rollback_res = service.rollback(alias_name="prod_rag")
            self.assertEqual(rollback_res.restored_collection, "docs_v1")
            self.assertEqual(rollback_res.previous_active_collection, "docs_v2")

            status_after = service.get_status(alias_name="prod_rag")
            self.assertEqual(status_after.active_collection, "docs_v1")
            self.assertIsNone(status_after.rollback_collection)

            store.swap_alias.assert_not_called()
            store.resolve_alias.assert_not_called()
