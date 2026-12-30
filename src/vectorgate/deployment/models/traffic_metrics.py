from pydantic import BaseModel, ConfigDict, Field


class TrafficMetrics(BaseModel):
    model_config = ConfigDict(frozen=True)

    alias_name: str
    total_requests: int = 0
    configured_weights: dict[str, int] = Field(default_factory=dict)
    observed_counts: dict[str, int] = Field(default_factory=dict)
    observed_percentages: dict[str, float] = Field(default_factory=dict)
