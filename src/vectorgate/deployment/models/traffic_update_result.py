from pydantic import BaseModel, ConfigDict, Field


class TrafficUpdateResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    alias_name: str
    traffic_weights: dict[str, int] = Field(default_factory=dict)
    cleared: bool = False
    forced: bool = False
