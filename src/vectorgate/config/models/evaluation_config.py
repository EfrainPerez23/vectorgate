from pydantic import BaseModel, ConfigDict, Field


class EvaluationConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    top_k: int = Field(
        default=3,
        gt=0,
        description="Number of top retrieved chunks evaluated per query (Recall@K).",
    )
    min_recall: float = Field(
        default=0.80,
        ge=0.0,
        le=1.0,
        description="Minimum Recall@K threshold (0.0 to 1.0) required to pass the eval gate.",
    )
    state_key: str = Field(
        default="evaluations",
        min_length=1,
        description="Top-level JSON state key storing per-collection evaluation records.",
    )
