from pydantic import BaseModel, ConfigDict


class QueryEvalResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    query: str
    expected_doc_ids: tuple[str, ...]
    retrieved_doc_ids: tuple[str, ...]
    hit: bool
    reciprocal_rank: float
