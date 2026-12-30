from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from vectorgate.shared.constants import DEFAULT_TIMEZONE

DriftType = Literal[
    "none",
    "alias_drift",
    "weights_drift",
    "invalid_metadata_fallback",
    "conflicting_metadata_fallback",
]


class DriftSyncResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    alias_name: str
    drift_detected: bool
    drift_type: DriftType = "none"
    previous_active_collection: str | None = None
    reconciled_active_collection: str | None = None
    previous_rollback_collection: str | None = None
    reconciled_rollback_collection: str | None = None
    previous_traffic_weights: dict[str, int] = Field(default_factory=dict)
    reconciled_traffic_weights: dict[str, int] = Field(default_factory=dict)
    metadata_propagated_collections: tuple[str, ...] = ()
    message: str = ""
    synced_at: datetime = Field(default_factory=lambda: datetime.now(DEFAULT_TIMEZONE))
