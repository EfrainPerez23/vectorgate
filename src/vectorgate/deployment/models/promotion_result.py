from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

from vectorgate.shared.constants import DEFAULT_TIMEZONE


class PromotionResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    alias_name: str
    target_collection: str
    previous_collection: str | None = None
    swap_duration_ms: float
    forced: bool = False
    promoted_at: datetime = Field(
        default_factory=lambda: datetime.now(DEFAULT_TIMEZONE)
    )
