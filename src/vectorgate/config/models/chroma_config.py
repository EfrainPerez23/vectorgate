from pydantic import BaseModel, ConfigDict, Field, SecretStr


class ChromaConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    mode: str = Field(
        default="ephemeral",
        min_length=1,
        description=(
            "ChromaDB client mode: 'ephemeral', 'persistent', or 'http' "
            "(override via VECTORGATE_CHROMA_MODE)."
        ),
    )
    persist_directory: str | None = Field(
        default=".vectorgate/chroma",
        description=(
            "Local persistence directory when mode='persistent' "
            "(override via VECTORGATE_CHROMA_PERSIST_DIRECTORY)."
        ),
    )
    host: str = Field(
        default="localhost",
        min_length=1,
        description=(
            "ChromaDB HTTP server host when mode='http' (override via VECTORGATE_CHROMA_HOST)."
        ),
    )
    port: int = Field(
        default=8000,
        gt=0,
        description=(
            "ChromaDB HTTP server port when mode='http' (override via VECTORGATE_CHROMA_PORT)."
        ),
    )
    ssl: bool = Field(
        default=False,
        description="Use HTTPS for ChromaDB HTTP client (override via VECTORGATE_CHROMA_SSL).",
    )
    auth_token: SecretStr | None = Field(
        default=None,
        description=(
            "Optional bearer/API auth token for remote ChromaDB "
            "(override via VECTORGATE_CHROMA_AUTH_TOKEN)."
        ),
    )
    tenant: str = Field(
        default="default_tenant",
        min_length=1,
        description="ChromaDB tenant name.",
    )
    database: str = Field(
        default="default_database",
        min_length=1,
        description="ChromaDB database name.",
    )
