from pydantic import BaseModel, ConfigDict, Field


class GcpStorageConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    project: str | None = Field(
        default=None,
        description=(
            "Optional GCP project ID for Cloud Storage requests "
            "(override via VECTORGATE_STORAGE_GCP_PROJECT)."
        ),
    )
