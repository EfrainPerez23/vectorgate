from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, field_validator

from vectorgate.config.models.azure_storage_config import AzureStorageConfig
from vectorgate.config.models.gcp_storage_config import GcpStorageConfig
from vectorgate.config.models.s3_storage_config import S3StorageConfig
from vectorgate.config.models.sftp_storage_config import SftpStorageConfig


class StorageConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    backend: str = Field(
        default="local",
        min_length=1,
        description=(
            "Default storage backend identifier for release state and datasets "
            "(override via VECTORGATE_STORAGE_BACKEND)."
        ),
    )
    state_path: str | Path = Field(
        default=Path(".vectorgate/state.json"),
        description=(
            "Path or remote URI (local, s3://, gs://, az://, sftp://) to the JSON state "
            "storing eval records and alias release state "
            "(override via VECTORGATE_STATE_PATH or VECTORGATE_STORAGE_STATE_PATH)."
        ),
    )
    s3: S3StorageConfig = Field(
        default_factory=S3StorageConfig,
        description="AWS S3 and S3-compatible (MinIO, Cloudflare R2) storage settings.",
    )
    gcp: GcpStorageConfig = Field(
        default_factory=GcpStorageConfig,
        description="Google Cloud Storage (GCP) settings.",
    )
    azure: AzureStorageConfig = Field(
        default_factory=AzureStorageConfig,
        description="Azure Blob Storage settings.",
    )
    sftp: SftpStorageConfig = Field(
        default_factory=SftpStorageConfig,
        description="SSH/SFTP remote storage settings.",
    )

    @field_validator("state_path", mode="after")
    @classmethod
    def _normalize_state_path(cls, value: str | Path) -> str | Path:
        if isinstance(value, str) and "://" not in value:
            return Path(value)
        return value
