from pydantic import BaseModel, ConfigDict, Field


class ControlRollbackRequest(BaseModel):
    model_config = ConfigDict(frozen=True)

    alias: str | None = Field(default=None, min_length=1)
