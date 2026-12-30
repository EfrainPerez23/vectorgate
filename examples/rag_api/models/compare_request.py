from pydantic import BaseModel, ConfigDict, Field


class CompareRequest(BaseModel):
    model_config = ConfigDict(frozen=True)

    query: str = Field(min_length=1)
    left_collection: str = Field(min_length=1)
    right_collection: str = Field(min_length=1)
    top_k: int = Field(default=3, gt=0, le=50)
