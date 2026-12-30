from pydantic import BaseModel, ConfigDict, Field, SecretStr


class AzureStorageConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    account_url: str | None = Field(
        default=None,
        description=(
            "Optional Azure Blob Storage account URL for DefaultAzureCredential auth "
            "(override via VECTORGATE_STORAGE_AZURE_ACCOUNT_URL)."
        ),
    )
    connection_string: SecretStr | None = Field(
        default=None,
        description=(
            "Optional Azure Storage connection string (override via "
            "VECTORGATE_STORAGE_AZURE_CONNECTION_STRING or AZURE_STORAGE_CONNECTION_STRING)."
        ),
    )
