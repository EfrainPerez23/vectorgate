from pydantic import BaseModel, ConfigDict, Field, SecretStr


class MilvusConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    uri: str = Field(
        default="http://localhost:19530",
        min_length=1,
        description=(
            "Milvus / Zilliz Cloud connection URI "
            "(override via VECTORGATE_MILVUS_URI or MILVUS_URI)."
        ),
    )
    token: SecretStr | None = Field(
        default=None,
        description=(
            "Optional authentication token or 'user:password' for Milvus / Zilliz Cloud "
            "(override via VECTORGATE_MILVUS_TOKEN or MILVUS_TOKEN)."
        ),
    )
    db_name: str = Field(
        default="default",
        min_length=1,
        description="Milvus database name (override via VECTORGATE_MILVUS_DB_NAME).",
    )
    timeout: int = Field(
        default=30,
        gt=0,
        description="Network timeout in seconds for Milvus client requests.",
    )
