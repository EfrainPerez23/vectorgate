from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class VectorPoint(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str = Field(min_length=1, description="Unique point identifier.")
    vector: list[float] | dict[str, list[float]] = Field(
        description="Dense embedding vector or named-vector mapping."
    )
    payload: dict[str, Any] = Field(
        default_factory=dict,
        description="Document metadata payload (doc_id, source, chunk_index, text, etc.).",
    )
