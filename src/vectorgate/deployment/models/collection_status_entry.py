from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict


class CollectionStatusEntry(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    eval_status: Literal["PASS", "FAIL", "UNEVALUATED"]
    recall: float | None = None
    mrr: float | None = None
    evaluated_at: datetime | None = None
