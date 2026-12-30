from pydantic import BaseModel, ConfigDict, Field


class ControlTrafficRequest(BaseModel):
    model_config = ConfigDict(frozen=True)

    alias: str | None = Field(default=None, min_length=1)
    weights: dict[str, int] = Field(..., min_length=1)
    force: bool = False
