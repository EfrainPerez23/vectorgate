from pydantic import BaseModel, ConfigDict, Field

from vectorgate.deployment.models.collection_status_entry import CollectionStatusEntry
from vectorgate.deployment.models.drift_sync_result import DriftSyncResult
from vectorgate.deployment.models.routing_decision import RoutingDecision
from vectorgate.deployment.models.traffic_metrics import TrafficMetrics


class RagStatusResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    alias_name: str
    active_collection: str | None = None
    rollback_collection: str | None = None
    traffic_weights: dict[str, int] = Field(default_factory=dict)
    collections: tuple[CollectionStatusEntry, ...] = ()
    traffic_metrics: TrafficMetrics
    recent_routing_decisions: list[RoutingDecision] = Field(default_factory=list)
    last_drift_sync: DriftSyncResult | None = None
