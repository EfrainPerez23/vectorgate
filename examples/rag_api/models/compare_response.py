from pydantic import BaseModel, ConfigDict

from examples.rag_api.models.compare_diff import CompareDiff
from examples.rag_api.models.retrieved_chunk import RetrievedChunk


class CompareResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    query: str
    top_k: int
    left_collection: str
    right_collection: str
    left_results: list[RetrievedChunk]
    right_results: list[RetrievedChunk]
    diff: CompareDiff
