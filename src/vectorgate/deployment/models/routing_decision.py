from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from vectorgate.shared.constants import DEFAULT_TIMEZONE


class RoutingDecision(BaseModel):
    model_config = ConfigDict(frozen=True)

    alias_name: str
    selected_collection: str
    routing_mode: Literal["alias", "weighted", "sticky"]
    bucket: int
    configured_weights: dict[str, int] = Field(default_factory=dict)
    routing_key: str | None = None
    timestamp: datetime = Field(default_factory=lambda: datetime.now(DEFAULT_TIMEZONE))
