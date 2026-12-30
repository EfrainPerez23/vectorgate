from pydantic import BaseModel, ConfigDict, Field, SecretStr


class OpenSearchConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    hosts: list[str] = Field(
        default_factory=lambda: ["http://localhost:9200"],
        min_length=1,
        description=(
            "List of OpenSearch/Elasticsearch node URLs "
            "(override via VECTORGATE_OPENSEARCH_HOSTS)."
        ),
    )
    username: str | None = Field(
        default=None,
        description=(
            "Optional HTTP basic auth username "
            "(override via VECTORGATE_OPENSEARCH_USERNAME)."
        ),
    )
    password: SecretStr | None = Field(
        default=None,
        description=(
            "Optional HTTP basic auth password "
            "(override via VECTORGATE_OPENSEARCH_PASSWORD)."
        ),
    )
    api_key: SecretStr | None = Field(
        default=None,
        description=(
            "Optional API key for OpenSearch/Elasticsearch "
            "(override via VECTORGATE_OPENSEARCH_API_KEY)."
        ),
    )
    verify_certs: bool = Field(
        default=True,
        description=(
            "Whether to verify TLS certificates when connecting to OpenSearch "
            "(override via VECTORGATE_OPENSEARCH_VERIFY_CERTS)."
        ),
    )
    timeout: int = Field(
        default=30,
        gt=0,
        description="Network timeout in seconds for OpenSearch requests.",
    )
