from pydantic import BaseModel, ConfigDict, Field


class ControlPromoteRequest(BaseModel):
    model_config = ConfigDict(frozen=True)

    alias: str | None = Field(default=None, min_length=1)
    target_collection: str = Field(..., min_length=1)
    force: bool = False
