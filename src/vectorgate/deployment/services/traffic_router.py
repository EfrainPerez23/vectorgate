from collections import Counter, deque
from hashlib import sha256
from json import dumps
from logging import Logger, getLogger
from random import randint
from threading import Lock
from typing import Final, Literal

from vectorgate.deployment.models.routing_decision import RoutingDecision
from vectorgate.deployment.models.traffic_metrics import TrafficMetrics

TRAFFIC_LOGGER_NAME: Final[str] = "vectorgate.deployment.traffic"
DEFAULT_RECENT_DECISIONS_LIMIT: Final[int] = 50
_TOTAL_WEIGHT: Final[int] = 100


class TrafficRouter:
    def __init__(
        self,
        max_recent_decisions: int = DEFAULT_RECENT_DECISIONS_LIMIT,
        logger: Logger | None = None,
    ) -> None:
        self._logger: Final[Logger] = (
            logger if logger is not None else getLogger(TRAFFIC_LOGGER_NAME)
        )
        self._max_recent_decisions: Final[int] = max_recent_decisions
        self._lock: Final[Lock] = Lock()
        self._counts_by_alias: dict[str, Counter[str]] = {}
        self._recent_by_alias: dict[str, deque[RoutingDecision]] = {}

    @staticmethod
    def _compute_bucket(routing_key: str | None) -> int:
        if routing_key is None:
            return randint(0, _TOTAL_WEIGHT - 1)
        digest: Final[bytes] = sha256(routing_key.encode("utf-8")).digest()
        return int.from_bytes(digest[:4], byteorder="big") % _TOTAL_WEIGHT

    def select_collection(
        self,
        alias_name: str,
        active_collection: str | None,
        traffic_weights: dict[str, int] | None = None,
        routing_key: str | None = None,
    ) -> RoutingDecision:
        positive_weights: Final[dict[str, int]] = {
            col: weight for col, weight in (traffic_weights or {}).items() if weight > 0
        }

        if not positive_weights:
            if active_collection is None:
                raise ValueError(
                    f"Alias '{alias_name}' has no active collection and no traffic weights."
                )
            selected_collection: str = active_collection
            routing_mode: Literal["alias", "weighted", "sticky"] = "alias"
            bucket: int = 0
            configured_weights: dict[str, int] = {active_collection: _TOTAL_WEIGHT}
        else:
            bucket = self._compute_bucket(routing_key)
            routing_mode = "sticky" if routing_key is not None else "weighted"
            configured_weights = dict(traffic_weights or {})
            cumulative = 0
            selected_collection = next(iter(positive_weights))
            for col_name, weight in sorted(positive_weights.items()):
                cumulative += weight
                if bucket < cumulative:
                    selected_collection = col_name
                    break

        decision: Final[RoutingDecision] = RoutingDecision(
            alias_name=alias_name,
            selected_collection=selected_collection,
            routing_mode=routing_mode,
            bucket=bucket,
            configured_weights=configured_weights,
            routing_key=routing_key,
        )

        with self._lock:
            counter = self._counts_by_alias.setdefault(alias_name, Counter())
            counter[selected_collection] += 1
            recent = self._recent_by_alias.setdefault(
                alias_name,
                deque(maxlen=self._max_recent_decisions),
            )
            recent.append(decision)

        log_payload: Final[dict[str, object]] = {
            "event": "traffic_route",
            "alias_name": decision.alias_name,
            "selected_collection": decision.selected_collection,
            "routing_mode": decision.routing_mode,
            "bucket": decision.bucket,
            "configured_weights": decision.configured_weights,
            "routing_key": decision.routing_key,
            "timestamp": decision.timestamp.isoformat(),
        }
        self._logger.info(dumps(log_payload, sort_keys=True), extra=log_payload)
        return decision

    def get_metrics(
        self,
        alias_name: str,
        configured_weights: dict[str, int] | None = None,
    ) -> TrafficMetrics:
        with self._lock:
            counts: Final[dict[str, int]] = dict(
                self._counts_by_alias.get(alias_name, Counter())
            )
        total: Final[int] = sum(counts.values())
        percentages: Final[dict[str, float]] = {
            col: round((count / total) * 100.0, 2) if total > 0 else 0.0
            for col, count in sorted(counts.items())
        }
        return TrafficMetrics(
            alias_name=alias_name,
            total_requests=total,
            configured_weights=dict(configured_weights or {}),
            observed_counts=dict(sorted(counts.items())),
            observed_percentages=percentages,
        )

    def get_recent_decisions(
        self,
        alias_name: str,
        limit: int = 20,
    ) -> list[RoutingDecision]:
        with self._lock:
            recent = list(self._recent_by_alias.get(alias_name, ()))
        if limit <= 0:
            return []
        return list(reversed(recent[-limit:]))
