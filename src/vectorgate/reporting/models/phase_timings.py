from pydantic import BaseModel, ConfigDict, Field


class PhaseTimings(BaseModel):
    model_config = ConfigDict(frozen=True)

    total_seconds: float = Field(ge=0.0)
    phases: dict[str, float] = Field(default_factory=dict)
