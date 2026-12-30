from pydantic import BaseModel, ConfigDict


class RetrievedChunk(BaseModel):
    model_config = ConfigDict(frozen=True)

    doc_id: str
    source: str
    chunk_index: int
    score: float
    text: str
