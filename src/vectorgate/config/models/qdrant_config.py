from pydantic import BaseModel, ConfigDict, Field, SecretStr


class QdrantConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    url: str = Field(
        min_length=1,
        description="Base URL of the Qdrant vector database server (override via QDRANT_URL).",
    )
    api_key: SecretStr | None = Field(
        default=None,
        description=(
            "Optional API key for Qdrant Cloud or authenticated Qdrant servers "
            "(override via QDRANT_API_KEY; never commit secrets to defaults.yaml)."
        ),
    )
    timeout: int = Field(
        gt=0,
        description=(
            "Network timeout in seconds for Qdrant client requests "
            "(override via QDRANT_TIMEOUT; must be positive)."
        ),
    )
