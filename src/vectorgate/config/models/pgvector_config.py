from pydantic import BaseModel, ConfigDict, Field, SecretStr


class PgVectorConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    dsn: SecretStr | None = Field(
        default=None,
        description=(
            "PostgreSQL connection DSN with pgvector extension enabled "
            "(override via VECTORGATE_PGVECTOR_DSN or PGVECTOR_DSN)."
        ),
    )
    schema_name: str = Field(
        default="public",
        min_length=1,
        description=(
            "PostgreSQL schema where vector tables and alias views are created "
            "(override via VECTORGATE_PGVECTOR_SCHEMA)."
        ),
    )
    table_prefix: str = Field(
        default="vg_",
        description=(
            "Optional prefix for managed PostgreSQL vector tables and views "
            "(override via VECTORGATE_PGVECTOR_TABLE_PREFIX)."
        ),
    )
    timeout: int = Field(
        default=30,
        gt=0,
        description="Connection timeout in seconds for PostgreSQL requests.",
    )
