from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

from vectorgate.shared.constants import DEFAULT_TIMEZONE


class RollbackResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    alias_name: str
    restored_collection: str
    previous_active_collection: str | None = None
    swap_duration_ms: float
    rolled_back_at: datetime = Field(
        default_factory=lambda: datetime.now(DEFAULT_TIMEZONE)
    )
