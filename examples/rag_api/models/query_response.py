from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from examples.rag_api.models.retrieved_chunk import RetrievedChunk


class QueryResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    alias: str
    collection: str
    query: str
    top_k: int
    routing_mode: Literal["alias", "weighted", "sticky"] = "alias"
    bucket: int = 0
    configured_weights: dict[str, int] = Field(default_factory=dict)
    results: list[RetrievedChunk]
