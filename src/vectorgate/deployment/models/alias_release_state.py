from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

from vectorgate.shared.constants import DEFAULT_TIMEZONE


class AliasReleaseState(BaseModel):
    model_config = ConfigDict(frozen=True)

    active_collection: str
    previous_collection: str | None = None
    traffic_weights: dict[str, int] = Field(default_factory=dict)
    updated_at: datetime = Field(default_factory=lambda: datetime.now(DEFAULT_TIMEZONE))
