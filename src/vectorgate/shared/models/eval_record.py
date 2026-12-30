from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

from vectorgate.shared.constants import DEFAULT_TIMEZONE


class EvalRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    passed: bool
    recall: float
    mrr: float
    timestamp: datetime = Field(default_factory=lambda: datetime.now(DEFAULT_TIMEZONE))
