from pydantic import BaseModel, ConfigDict, Field


class S3StorageConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    endpoint_url: str | None = Field(
        default=None,
        description=(
            "Optional custom S3-compatible endpoint URL, e.g. MinIO or Cloudflare R2 "
            "(override via VECTORGATE_STORAGE_S3_ENDPOINT_URL)."
        ),
    )
    region: str | None = Field(
        default=None,
        description=(
            "Optional AWS region for S3 requests (override via VECTORGATE_STORAGE_S3_REGION)."
        ),
    )
