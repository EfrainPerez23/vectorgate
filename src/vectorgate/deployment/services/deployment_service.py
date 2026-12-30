from datetime import datetime
from logging import getLogger
from time import perf_counter
from typing import Any, Final, Literal

from pydantic import ValidationError
from qdrant_client import QdrantClient

from vectorgate.config import VectorGateConfig, load_config
from vectorgate.deployment.constants import ALIASES_STATE_KEY, DEFAULT_PRUNE_KEEP
from vectorgate.deployment.models.alias_release_state import AliasReleaseState
from vectorgate.deployment.models.cluster_status import ClusterStatus
from vectorgate.deployment.models.collection_status_entry import CollectionStatusEntry
from vectorgate.deployment.models.drift_sync_result import DriftSyncResult
from vectorgate.deployment.models.promotion_result import PromotionResult
from vectorgate.deployment.models.prune_result import PruneResult
from vectorgate.deployment.models.rollback_result import RollbackResult
from vectorgate.deployment.models.traffic_update_result import TrafficUpdateResult
from vectorgate.evaluation import EVALUATIONS_STATE_KEY
from vectorgate.shared.constants import DEFAULT_TIMEZONE
from vectorgate.shared.models.eval_record import EvalRecord
from vectorgate.storage import JsonStateStore, create_qdrant_client
from vectorgate.vectorstores import VectorStoreFactory, VectorStoreProvider
from vectorgate.vectorstores.providers import QdrantVectorStore

DRIFT_LOGGER_NAME: Final[str] = "vectorgate.deployment.drift"
_DRIFT_LOGGER: Final = getLogger(DRIFT_LOGGER_NAME)


class DeploymentService:
    def __init__(
        self,
        client: QdrantClient | None = None,
        state_store: JsonStateStore | None = None,
        config: VectorGateConfig | None = None,
        vector_store: VectorStoreProvider | None = None,
    ) -> None:
        self._config: Final[VectorGateConfig] = (
            config if config is not None else load_config()
        )
        self._client: QdrantClient | None = client
        self._vector_store: VectorStoreProvider | None = vector_store
        self._state_store: Final[JsonStateStore] = (
            state_store
            if state_store is not None
            else JsonStateStore(
                self._config.state_path,
                storage_config=self._config,
            )
        )

    def _get_client(self) -> QdrantClient:
        if self._client is None:
            self._client = create_qdrant_client(self._config)
        return self._client

    def _get_vector_store(self) -> VectorStoreProvider:
        if self._vector_store is not None:
            return self._vector_store
        if self._client is not None:
            self._vector_store = QdrantVectorStore(client=self._client)
            return self._vector_store
        self._vector_store = VectorStoreFactory(config=self._config).create()
        return self._vector_store

    @staticmethod
    def _validate_alias_name(alias_name: str) -> None:
        if not alias_name.strip() or alias_name != alias_name.strip():
            raise ValueError(
                "alias_name must be a non-empty string without leading/trailing spaces."
            )

    @classmethod
    def _resolve_active_collection(
        cls,
        vector_store: VectorStoreProvider,
        alias_name: str,
        state: dict[str, Any],
    ) -> str | None:
        if vector_store.capabilities.native_aliases:
            return vector_store.resolve_alias(alias_name)
        alias_state: Final[AliasReleaseState | None] = cls._get_recorded_alias_state(
            state, alias_name
        )
        return alias_state.active_collection if alias_state is not None else None

    @staticmethod
    def _sync_qdrant_traffic_metadata(
        vector_store: VectorStoreProvider,
        alias_name: str,
        new_weights: dict[str, int],
        previous_weights: dict[str, int],
        *,
        active_collection: str | None = None,
        eval_records: dict[str, EvalRecord] | None = None,
        forced: bool = False,
    ) -> None:
        if (
            not isinstance(vector_store, QdrantVectorStore)
            or not vector_store.capabilities.editable_metadata
        ):
            return
        qdrant_client: Final[QdrantClient] = vector_store.client
        affected_collections: Final[set[str]] = set(new_weights) | set(previous_weights)
        updated_at: Final[str] = datetime.now(DEFAULT_TIMEZONE).isoformat()
        records: Final[dict[str, EvalRecord]] = eval_records or {}
        for col_name in sorted(affected_collections):
            if not qdrant_client.collection_exists(collection_name=col_name):
                continue
            weight: Final[int | None] = new_weights.get(col_name)
            record: EvalRecord | None = records.get(col_name)
            if weight is None:
                metadata: dict[str, Any] = {
                    "vectorgate": {
                        "alias": None,
                        "slot": "inactive",
                        "role": "inactive",
                        "weight": 0,
                        "configured_weights": {},
                        "forced": False,
                        "eval_passed": record.passed if record is not None else None,
                        "eval_recall": record.recall if record is not None else None,
                        "eval_mrr": record.mrr if record is not None else None,
                        "updated_at": updated_at,
                    }
                }
            else:
                role: str = (
                    "primary"
                    if col_name == active_collection
                    else ("canary" if weight > 0 else "inactive")
                )
                slot: str = (
                    "blue"
                    if col_name == active_collection
                    else ("green" if weight > 0 else "inactive")
                )
                metadata = {
                    "vectorgate": {
                        "alias": alias_name,
                        "slot": slot,
                        "role": role,
                        "weight": weight,
                        "configured_weights": dict(new_weights),
                        "forced": forced,
                        "eval_passed": record.passed if record is not None else None,
                        "eval_recall": record.recall if record is not None else None,
                        "eval_mrr": record.mrr if record is not None else None,
                        "updated_at": updated_at,
                    }
                }
            qdrant_client.update_collection(collection_name=col_name, metadata=metadata)

    @staticmethod
    def _get_recorded_alias_state(
        state: dict[str, Any],
        alias_name: str,
    ) -> AliasReleaseState | None:
        raw_aliases: Final[object] = state.get(ALIASES_STATE_KEY)
        if raw_aliases is None:
            return None
        if not isinstance(raw_aliases, dict):
            raise ValueError("State file contains invalid 'aliases' section.")
        raw_alias_state: Final[object] = raw_aliases.get(alias_name)
        if raw_alias_state is None:
            return None
        try:
            return AliasReleaseState.model_validate(raw_alias_state)
        except ValidationError as exc:
            raise ValueError(
                f"Invalid release state for alias '{alias_name}'."
            ) from exc

    @classmethod
    def _get_recorded_rollback_target(
        cls,
        state: dict[str, Any],
        alias_name: str,
    ) -> str | None:
        alias_state: Final[AliasReleaseState | None] = cls._get_recorded_alias_state(
            state, alias_name
        )
        return alias_state.previous_collection if alias_state is not None else None

    @classmethod
    def _get_recorded_traffic_weights(
        cls,
        state: dict[str, Any],
        alias_name: str,
    ) -> dict[str, int]:
        alias_state: Final[AliasReleaseState | None] = cls._get_recorded_alias_state(
            state, alias_name
        )
        return dict(alias_state.traffic_weights) if alias_state is not None else {}

    @staticmethod
    def _parse_eval_records(state: dict[str, Any]) -> dict[str, EvalRecord]:
        raw_evaluations: Final[object] = state.get(EVALUATIONS_STATE_KEY)
        if raw_evaluations is None:
            return {}
        if not isinstance(raw_evaluations, dict):
            raise ValueError("State file contains invalid 'evaluations' section.")
        records: dict[str, EvalRecord] = {}
        for col_name, raw_record in raw_evaluations.items():
            try:
                records[str(col_name)] = EvalRecord.model_validate(raw_record)
            except ValidationError as exc:
                raise ValueError(
                    f"Invalid evaluation record for '{col_name}'."
                ) from exc
        return records

    @classmethod
    def _swap_alias(
        cls,
        vector_store: VectorStoreProvider,
        alias_name: str,
        target_collection: str,
        state: dict[str, Any],
    ) -> tuple[str | None, float]:
        current_collection: Final[str | None] = cls._resolve_active_collection(
            vector_store, alias_name, state
        )

        start_time: Final[float] = perf_counter()
        if vector_store.capabilities.native_aliases:
            vector_store.swap_alias(
                alias_name=alias_name,
                target_collection=target_collection,
                current_collection=current_collection,
            )
        swap_duration_ms: Final[float] = (perf_counter() - start_time) * 1000.0
        return current_collection, swap_duration_ms

    def promote(
        self,
        alias_name: str,
        target_collection: str,
        force: bool = False,
    ) -> PromotionResult:
        self._validate_alias_name(alias_name)
        if (
            not target_collection.strip()
            or target_collection != target_collection.strip()
        ):
            raise ValueError(
                "target_collection must be a non-empty string without leading/trailing spaces."
            )

        vector_store: Final[VectorStoreProvider] = self._get_vector_store()
        if not vector_store.collection_exists(target_collection):
            raise ValueError(f"Collection '{target_collection}' does not exist.")

        state: Final[dict[str, Any]] = self._state_store.load()

        if not force:
            raw_evaluations: Final[object] = state.get(EVALUATIONS_STATE_KEY)
            evaluations: dict[str, object] = (
                dict(raw_evaluations) if isinstance(raw_evaluations, dict) else {}
            )
            raw_record: Final[object] = evaluations.get(target_collection)
            if raw_record is None:
                raise ValueError(
                    f"Promotion blocked: collection '{target_collection}' "
                    "has no persisted evaluation record."
                )
            try:
                eval_record: Final[EvalRecord] = EvalRecord.model_validate(raw_record)
            except ValidationError as exc:
                raise ValueError(
                    f"Promotion blocked: invalid evaluation record for '{target_collection}'."
                ) from exc
            if not eval_record.passed:
                raise ValueError(
                    f"Promotion blocked: collection '{target_collection}' failed evaluation "
                    f"(recall={eval_record.recall:.4f}, mrr={eval_record.mrr:.4f})."
                )

        current_collection, swap_duration_ms = self._swap_alias(
            vector_store=vector_store,
            alias_name=alias_name,
            target_collection=target_collection,
            state=state,
        )

        raw_aliases: Final[object] = state.get(ALIASES_STATE_KEY)
        aliases: dict[str, object] = (
            dict(raw_aliases) if isinstance(raw_aliases, dict) else {}
        )

        previous_collection: str | None = current_collection
        if current_collection == target_collection:
            existing_alias_state = aliases.get(alias_name)
            if isinstance(existing_alias_state, dict):
                existing_prev = existing_alias_state.get("previous_collection")
                previous_collection = (
                    existing_prev if isinstance(existing_prev, str) else None
                )
            else:
                previous_collection = None

        release_state: Final[AliasReleaseState] = AliasReleaseState(
            active_collection=target_collection,
            previous_collection=previous_collection,
        )
        previous_weights: Final[dict[str, int]] = self._get_recorded_traffic_weights(
            state, alias_name
        )
        aliases[alias_name] = release_state.model_dump(mode="json")
        state[ALIASES_STATE_KEY] = aliases
        self._state_store.save(state)
        stale_weights: dict[str, int] = dict(previous_weights)
        if previous_collection is not None:
            stale_weights.setdefault(previous_collection, 0)
        self._sync_qdrant_traffic_metadata(
            vector_store=vector_store,
            alias_name=alias_name,
            new_weights={target_collection: 100},
            previous_weights=stale_weights,
            active_collection=target_collection,
            eval_records=self._parse_eval_records(state),
            forced=force,
        )

        return PromotionResult(
            alias_name=alias_name,
            target_collection=target_collection,
            previous_collection=previous_collection,
            swap_duration_ms=swap_duration_ms,
            forced=force,
        )

    def rollback(self, alias_name: str) -> RollbackResult:
        self._validate_alias_name(alias_name)
        state: Final[dict[str, Any]] = self._state_store.load()

        raw_aliases: Final[object] = state.get(ALIASES_STATE_KEY)
        aliases: dict[str, object] = (
            dict(raw_aliases) if isinstance(raw_aliases, dict) else {}
        )
        raw_alias_state: Final[object] = aliases.get(alias_name)
        if raw_alias_state is None:
            raise ValueError(
                f"Rollback blocked: no release state found for alias '{alias_name}'."
            )

        try:
            alias_state: Final[AliasReleaseState] = AliasReleaseState.model_validate(
                raw_alias_state
            )
        except ValidationError as exc:
            raise ValueError(
                f"Rollback blocked: invalid release state for alias '{alias_name}'."
            ) from exc

        restored_collection: Final[str | None] = alias_state.previous_collection
        if not restored_collection:
            raise ValueError(
                f"Rollback blocked: no previous collection recorded for alias '{alias_name}'."
            )

        vector_store: Final[VectorStoreProvider] = self._get_vector_store()
        if not vector_store.collection_exists(restored_collection):
            raise ValueError(
                f"Rollback blocked: previous collection '{restored_collection}' "
                "does not exist in Qdrant."
            )

        previous_active_collection, swap_duration_ms = self._swap_alias(
            vector_store=vector_store,
            alias_name=alias_name,
            target_collection=restored_collection,
            state=state,
        )

        updated_release_state: Final[AliasReleaseState] = AliasReleaseState(
            active_collection=restored_collection,
            previous_collection=None,
        )
        previous_weights: Final[dict[str, int]] = dict(alias_state.traffic_weights)
        aliases[alias_name] = updated_release_state.model_dump(mode="json")
        state[ALIASES_STATE_KEY] = aliases
        self._state_store.save(state)
        stale_rollback_weights: dict[str, int] = dict(previous_weights)
        if previous_active_collection is not None:
            stale_rollback_weights.setdefault(previous_active_collection, 0)
        self._sync_qdrant_traffic_metadata(
            vector_store=vector_store,
            alias_name=alias_name,
            new_weights={restored_collection: 100},
            previous_weights=stale_rollback_weights,
            active_collection=restored_collection,
            eval_records=self._parse_eval_records(state),
        )

        return RollbackResult(
            alias_name=alias_name,
            restored_collection=restored_collection,
            previous_active_collection=previous_active_collection,
            swap_duration_ms=swap_duration_ms,
        )

    def get_status(self, alias_name: str) -> ClusterStatus:
        self._validate_alias_name(alias_name)
        state: Final[dict[str, Any]] = self._state_store.load()
        rollback_collection: Final[str | None] = self._get_recorded_rollback_target(
            state, alias_name
        )
        traffic_weights: Final[dict[str, int]] = self._get_recorded_traffic_weights(
            state, alias_name
        )
        eval_records: Final[dict[str, EvalRecord]] = self._parse_eval_records(state)

        vector_store: Final[VectorStoreProvider] = self._get_vector_store()
        active_collection: Final[str | None] = self._resolve_active_collection(
            vector_store, alias_name, state
        )
        live_names: Final[list[str]] = sorted(vector_store.list_collections())

        entries: list[CollectionStatusEntry] = []
        for name in live_names:
            record = eval_records.get(name)
            if record is None:
                entries.append(
                    CollectionStatusEntry(name=name, eval_status="UNEVALUATED")
                )
            else:
                status_label: Literal["PASS", "FAIL"] = (
                    "PASS" if record.passed else "FAIL"
                )
                entries.append(
                    CollectionStatusEntry(
                        name=name,
                        eval_status=status_label,
                        recall=record.recall,
                        mrr=record.mrr,
                        evaluated_at=record.timestamp,
                    )
                )

        return ClusterStatus(
            alias_name=alias_name,
            active_collection=active_collection,
            rollback_collection=rollback_collection,
            traffic_weights=traffic_weights,
            collections=tuple(entries),
        )

    def set_traffic(
        self,
        alias_name: str,
        weights: dict[str, int],
        force: bool = False,
    ) -> TrafficUpdateResult:
        self._validate_alias_name(alias_name)
        if not weights:
            raise ValueError("Traffic weights must specify at least one collection.")

        normalized_weights: dict[str, int] = {}
        total_weight: int = 0
        for col_name, weight in weights.items():
            if not col_name.strip() or col_name != col_name.strip():
                raise ValueError(
                    "Collection names in traffic weights must be non-empty without "
                    "leading/trailing spaces."
                )
            if isinstance(weight, bool) or not isinstance(weight, int):
                raise ValueError(
                    f"Traffic weight for '{col_name}' must be an integer between 0 and 100."
                )
            if weight < 0 or weight > 100:
                raise ValueError(
                    f"Traffic weight for '{col_name}' ({weight}) must be between 0 and 100."
                )
            normalized_weights[col_name] = weight
            total_weight += weight

        if total_weight != 100:
            raise ValueError(f"Traffic weights must sum to 100, got {total_weight}.")

        vector_store: Final[VectorStoreProvider] = self._get_vector_store()
        for col_name in normalized_weights:
            if not vector_store.collection_exists(col_name):
                raise ValueError(f"Collection '{col_name}' does not exist in Qdrant.")

        state: Final[dict[str, Any]] = self._state_store.load()
        if not force:
            eval_records: Final[dict[str, EvalRecord]] = self._parse_eval_records(state)
            for col_name, weight in normalized_weights.items():
                if weight <= 0:
                    continue
                record = eval_records.get(col_name)
                if record is None:
                    raise ValueError(
                        f"Traffic split blocked: collection '{col_name}' "
                        "has no persisted evaluation record."
                    )
                if not record.passed:
                    raise ValueError(
                        f"Traffic split blocked: collection '{col_name}' failed evaluation "
                        f"(recall={record.recall:.4f}, mrr={record.mrr:.4f})."
                    )

        existing_alias_state: Final[AliasReleaseState | None] = (
            self._get_recorded_alias_state(state, alias_name)
        )
        live_active: Final[str | None] = self._resolve_active_collection(
            vector_store, alias_name, state
        )
        active_collection: Final[str] = (
            live_active
            if live_active is not None
            else (
                existing_alias_state.active_collection
                if existing_alias_state is not None
                else max(normalized_weights.items(), key=lambda item: item[1])[0]
            )
        )
        previous_collection: Final[str | None] = (
            existing_alias_state.previous_collection
            if existing_alias_state is not None
            else None
        )

        raw_aliases: Final[object] = state.get(ALIASES_STATE_KEY)
        aliases: dict[str, object] = (
            dict(raw_aliases) if isinstance(raw_aliases, dict) else {}
        )
        release_state: Final[AliasReleaseState] = AliasReleaseState(
            active_collection=active_collection,
            previous_collection=previous_collection,
            traffic_weights=normalized_weights,
        )
        previous_weights: Final[dict[str, int]] = (
            dict(existing_alias_state.traffic_weights)
            if existing_alias_state is not None
            else {}
        )
        aliases[alias_name] = release_state.model_dump(mode="json")
        state[ALIASES_STATE_KEY] = aliases
        self._state_store.save(state)
        self._sync_qdrant_traffic_metadata(
            vector_store,
            alias_name,
            normalized_weights,
            previous_weights,
            active_collection=active_collection,
            eval_records=self._parse_eval_records(state),
            forced=force,
        )

        return TrafficUpdateResult(
            alias_name=alias_name,
            traffic_weights=normalized_weights,
            cleared=False,
            forced=force,
        )

    def clear_traffic(self, alias_name: str) -> TrafficUpdateResult:
        self._validate_alias_name(alias_name)
        state: Final[dict[str, Any]] = self._state_store.load()
        existing_alias_state: Final[AliasReleaseState | None] = (
            self._get_recorded_alias_state(state, alias_name)
        )
        if existing_alias_state is not None:
            raw_aliases: Final[object] = state.get(ALIASES_STATE_KEY)
            aliases: dict[str, object] = (
                dict(raw_aliases) if isinstance(raw_aliases, dict) else {}
            )
            cleared_state: Final[AliasReleaseState] = AliasReleaseState(
                active_collection=existing_alias_state.active_collection,
                previous_collection=existing_alias_state.previous_collection,
                traffic_weights={},
            )
            previous_weights: Final[dict[str, int]] = dict(
                existing_alias_state.traffic_weights
            )
            aliases[alias_name] = cleared_state.model_dump(mode="json")
            state[ALIASES_STATE_KEY] = aliases
            self._state_store.save(state)
            if previous_weights:
                self._sync_qdrant_traffic_metadata(
                    self._get_vector_store(),
                    alias_name,
                    {},
                    previous_weights,
                )

        return TrafficUpdateResult(
            alias_name=alias_name,
            traffic_weights={},
            cleared=True,
            forced=False,
        )

    def prune(self, alias_name: str, keep: int = DEFAULT_PRUNE_KEEP) -> PruneResult:
        self._validate_alias_name(alias_name)
        if keep < 0:
            raise ValueError("keep must be a non-negative integer.")

        state: Final[dict[str, Any]] = self._state_store.load()
        rollback_collection: Final[str | None] = self._get_recorded_rollback_target(
            state, alias_name
        )
        traffic_weights: Final[dict[str, int]] = self._get_recorded_traffic_weights(
            state, alias_name
        )
        eval_records: Final[dict[str, EvalRecord]] = self._parse_eval_records(state)

        vector_store: Final[VectorStoreProvider] = self._get_vector_store()
        active_collection: Final[str | None] = self._resolve_active_collection(
            vector_store, alias_name, state
        )
        live_names: Final[list[str]] = vector_store.list_collections()
        live_name_set: Final[set[str]] = set(live_names)

        canary_protected: Final[set[str]] = {
            col
            for col, weight in traffic_weights.items()
            if weight > 0 and col in live_name_set
        }
        protected_set: Final[set[str]] = {
            col
            for col in (active_collection, rollback_collection)
            if col is not None and col in live_name_set
        } | canary_protected
        protected_sorted: Final[list[str]] = sorted(protected_set)

        unprotected: Final[list[str]] = [
            name for name in live_names if name not in protected_set
        ]

        def _sort_key(name: str) -> tuple[bool, float, str]:
            record = eval_records.get(name)
            if record is None:
                return (False, 0.0, name)
            ts = record.timestamp
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=DEFAULT_TIMEZONE)
            return (True, ts.timestamp(), name)

        unprotected_newest_first: Final[list[str]] = sorted(
            unprotected,
            key=_sort_key,
            reverse=True,
        )
        unprotected_keep_slots: Final[int] = max(0, keep - len(protected_set))
        kept_unprotected: Final[list[str]] = unprotected_newest_first[
            :unprotected_keep_slots
        ]
        to_delete: Final[list[str]] = unprotected_newest_first[unprotected_keep_slots:]

        for col_name in to_delete:
            vector_store.delete_collection(col_name)

        return PruneResult(
            alias_name=alias_name,
            keep=keep,
            deleted_collections=tuple(to_delete),
            protected_collections=tuple(protected_sorted),
            kept_collections=tuple(protected_sorted + kept_unprotected),
        )

    @staticmethod
    def _validate_external_weights(
        raw_weights: object,
        live_collections: set[str],
    ) -> tuple[dict[str, int] | None, str | None]:
        if not isinstance(raw_weights, dict) or not raw_weights:
            return None, "External configured_weights must be a non-empty mapping."
        parsed: dict[str, int] = {}
        for col_name, weight in raw_weights.items():
            if not isinstance(col_name, str) or not col_name.strip():
                return (
                    None,
                    "External configured_weights contains an invalid collection name.",
                )
            if isinstance(weight, bool) or not isinstance(weight, int):
                return None, f"Weight for '{col_name}' must be an integer."
            if weight < 0 or weight > 100:
                return None, f"Weight for '{col_name}' must be between 0 and 100."
            if col_name not in live_collections:
                return None, f"Target collection '{col_name}' does not exist in Qdrant."
            parsed[col_name] = weight
        total: Final[int] = sum(parsed.values())
        if total != 100:
            return None, f"External configured_weights must sum to 100 (got {total})."
        return parsed, None

    def _persist_alias_state(
        self,
        state: dict[str, Any],
        alias_name: str,
        active_collection: str,
        previous_collection: str | None,
        traffic_weights: dict[str, int],
    ) -> None:
        raw_aliases = state.get(ALIASES_STATE_KEY)
        aliases_map: dict[str, Any] = (
            dict(raw_aliases) if isinstance(raw_aliases, dict) else {}
        )
        release_state: Final[AliasReleaseState] = AliasReleaseState(
            active_collection=active_collection,
            previous_collection=previous_collection,
            traffic_weights=dict(traffic_weights),
        )
        aliases_map[alias_name] = release_state.model_dump(mode="json")
        state[ALIASES_STATE_KEY] = aliases_map
        self._state_store.save(state)

    def sync_from_qdrant(self, alias_name: str) -> DriftSyncResult:
        self._validate_alias_name(alias_name)
        vector_store: Final[VectorStoreProvider] = self._get_vector_store()
        state: Final[dict[str, Any]] = self._state_store.load()
        live_active: Final[str | None] = self._resolve_active_collection(
            vector_store, alias_name, state
        )
        if live_active is None:
            raise ValueError(
                f"Alias '{alias_name}' not found in Qdrant. "
                "Promote a collection first before syncing."
            )

        recorded: Final[AliasReleaseState | None] = self._get_recorded_alias_state(
            state, alias_name
        )
        prev_active: Final[str | None] = (
            recorded.active_collection if recorded else None
        )
        prev_rollback: Final[str | None] = (
            recorded.previous_collection if recorded else None
        )
        prev_weights: Final[dict[str, int]] = (
            dict(recorded.traffic_weights) if recorded else {}
        )
        eval_records: Final[dict[str, EvalRecord]] = self._parse_eval_records(state)

        if prev_active != live_active:
            reconciled_rollback: Final[str | None] = (
                prev_active if prev_active is not None else prev_rollback
            )
            if prev_weights:
                self._sync_qdrant_traffic_metadata(
                    vector_store=vector_store,
                    alias_name=alias_name,
                    new_weights={},
                    previous_weights=prev_weights,
                    active_collection=live_active,
                    eval_records=eval_records,
                )
            self._persist_alias_state(
                state=state,
                alias_name=alias_name,
                active_collection=live_active,
                previous_collection=reconciled_rollback,
                traffic_weights={},
            )
            msg: Final[str] = (
                f"Alias drift detected for '{alias_name}': "
                f"{prev_active} -> {live_active}. Stale weights cleared; "
                f"rollback target set to {reconciled_rollback}."
            )
            _DRIFT_LOGGER.warning(msg)
            return DriftSyncResult(
                alias_name=alias_name,
                drift_detected=True,
                drift_type="alias_drift",
                previous_active_collection=prev_active,
                reconciled_active_collection=live_active,
                previous_rollback_collection=prev_rollback,
                reconciled_rollback_collection=reconciled_rollback,
                previous_traffic_weights=prev_weights,
                reconciled_traffic_weights={},
                message=msg,
            )

        live_collections: Final[set[str]] = set(vector_store.list_collections())
        discovered_configs: list[tuple[str, object]] = []
        if (
            isinstance(vector_store, QdrantVectorStore)
            and vector_store.capabilities.editable_metadata
        ):
            qdrant_client: Final[QdrantClient] = vector_store.client
            for col_name in sorted(live_collections):
                info = qdrant_client.get_collection(collection_name=col_name)
                raw_meta = (
                    getattr(getattr(info, "config", None), "metadata", None) or {}
                )
                vg_meta = (
                    raw_meta.get("vectorgate") if isinstance(raw_meta, dict) else None
                )
                if (
                    isinstance(vg_meta, dict)
                    and vg_meta.get("alias") == alias_name
                    and "configured_weights" in vg_meta
                ):
                    discovered_configs.append(
                        (col_name, vg_meta.get("configured_weights"))
                    )

        if discovered_configs:
            distinct_configs: list[object] = []
            for _, cfg in discovered_configs:
                if cfg not in distinct_configs:
                    distinct_configs.append(cfg)

            if len(distinct_configs) > 1:
                changed_configs: Final[list[object]] = (
                    [cfg for cfg in distinct_configs if cfg != prev_weights]
                    if prev_weights
                    else distinct_configs
                )
                if len(changed_configs) == 1:
                    distinct_configs = changed_configs
                else:
                    conflict_msg: Final[str] = (
                        f"Conflicting external traffic metadata detected for alias '{alias_name}' "
                        "across collections. Falling back to 100% live alias routing."
                    )
                    _DRIFT_LOGGER.error(conflict_msg)
                    self._persist_alias_state(
                        state=state,
                        alias_name=alias_name,
                        active_collection=live_active,
                        previous_collection=prev_rollback,
                        traffic_weights={},
                    )
                    return DriftSyncResult(
                        alias_name=alias_name,
                        drift_detected=True,
                        drift_type="conflicting_metadata_fallback",
                        previous_active_collection=prev_active,
                        reconciled_active_collection=live_active,
                        previous_rollback_collection=prev_rollback,
                        reconciled_rollback_collection=prev_rollback,
                        previous_traffic_weights=prev_weights,
                        reconciled_traffic_weights={},
                        message=conflict_msg,
                    )

            valid_weights, error_reason = self._validate_external_weights(
                distinct_configs[0], live_collections
            )
            if valid_weights is None:
                invalid_msg: Final[str] = (
                    f"Invalid external traffic metadata for alias '{alias_name}': "
                    f"{error_reason} Falling back to 100% live alias routing."
                )
                _DRIFT_LOGGER.error(invalid_msg)
                self._persist_alias_state(
                    state=state,
                    alias_name=alias_name,
                    active_collection=live_active,
                    previous_collection=prev_rollback,
                    traffic_weights={},
                )
                return DriftSyncResult(
                    alias_name=alias_name,
                    drift_detected=True,
                    drift_type="invalid_metadata_fallback",
                    previous_active_collection=prev_active,
                    reconciled_active_collection=live_active,
                    previous_rollback_collection=prev_rollback,
                    reconciled_rollback_collection=prev_rollback,
                    previous_traffic_weights=prev_weights,
                    reconciled_traffic_weights={},
                    message=invalid_msg,
                )

            normalized_weights: Final[dict[str, int]] = (
                {} if valid_weights == {live_active: 100} else valid_weights
            )
            if normalized_weights != prev_weights:
                affected: Final[tuple[str, ...]] = tuple(
                    sorted(set(normalized_weights) | set(prev_weights))
                )
                self._sync_qdrant_traffic_metadata(
                    vector_store=vector_store,
                    alias_name=alias_name,
                    new_weights=normalized_weights or {live_active: 100},
                    previous_weights=prev_weights,
                    active_collection=live_active,
                    eval_records=eval_records,
                )
                self._persist_alias_state(
                    state=state,
                    alias_name=alias_name,
                    active_collection=live_active,
                    previous_collection=prev_rollback,
                    traffic_weights=normalized_weights,
                )
                weights_msg: Final[str] = (
                    f"Traffic weights drift reconciled for '{alias_name}': "
                    f"{prev_weights} -> {normalized_weights}."
                )
                _DRIFT_LOGGER.info(weights_msg)
                return DriftSyncResult(
                    alias_name=alias_name,
                    drift_detected=True,
                    drift_type="weights_drift",
                    previous_active_collection=prev_active,
                    reconciled_active_collection=live_active,
                    previous_rollback_collection=prev_rollback,
                    reconciled_rollback_collection=prev_rollback,
                    previous_traffic_weights=prev_weights,
                    reconciled_traffic_weights=normalized_weights,
                    metadata_propagated_collections=affected,
                    message=weights_msg,
                )

        return DriftSyncResult(
            alias_name=alias_name,
            drift_detected=False,
            drift_type="none",
            previous_active_collection=prev_active,
            reconciled_active_collection=live_active,
            previous_rollback_collection=prev_rollback,
            reconciled_rollback_collection=prev_rollback,
            previous_traffic_weights=prev_weights,
            reconciled_traffic_weights=prev_weights,
            message=f"Alias '{alias_name}' is in sync with Qdrant.",
        )
