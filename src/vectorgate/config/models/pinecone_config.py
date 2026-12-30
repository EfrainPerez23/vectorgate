from pydantic import BaseModel, ConfigDict, Field, SecretStr


class PineconeConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    api_key: SecretStr | None = Field(
        default=None,
        description=(
            "Pinecone API key (override via PINECONE_API_KEY or VECTORGATE_PINECONE_API_KEY)."
        ),
    )
    index_name: str = Field(
        default="vectorgate",
        min_length=1,
        description=(
            "Pinecone index name hosting versioned namespaces "
            "(override via VECTORGATE_PINECONE_INDEX_NAME)."
        ),
    )
    host: str | None = Field(
        default=None,
        description=(
            "Optional explicit Pinecone index host URL "
            "(override via VECTORGATE_PINECONE_HOST)."
        ),
    )
    cloud: str = Field(
        default="aws",
        min_length=1,
        description="Pinecone serverless cloud provider when creating indexes.",
    )
    region: str = Field(
        default="us-east-1",
        min_length=1,
        description="Pinecone serverless region when creating indexes.",
    )
    timeout: int = Field(
        default=30,
        gt=0,
        description="Network timeout in seconds for Pinecone requests.",
    )
