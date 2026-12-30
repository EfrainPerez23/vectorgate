from pydantic import BaseModel, ConfigDict, Field


class DeploymentConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    prune_keep: int = Field(
        default=2,
        ge=0,
        description="Total number of collections to retain during `vectorgate prune`.",
    )
    state_key: str = Field(
        default="aliases",
        min_length=1,
        description="Top-level JSON state key storing alias release and rollback metadata.",
    )
    drift_refresh_ttl_seconds: float = Field(
        default=5.0,
        ge=0.0,
        description="Short TTL in seconds for lazy Qdrant drift reconciliation on live queries.",
    )
