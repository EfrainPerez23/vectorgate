from pydantic import BaseModel, ConfigDict


class DocumentChunk(BaseModel):
    model_config = ConfigDict(frozen=True)

    doc_id: str
    source: str
    chunk_index: int
    text: str
