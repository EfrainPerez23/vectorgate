from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class VectorSearchHit(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str = Field(description="Matched point identifier.")
    score: float = Field(description="Similarity score (higher is more similar).")
    payload: dict[str, Any] = Field(
        default_factory=dict,
        description="Matched point metadata payload.",
    )
