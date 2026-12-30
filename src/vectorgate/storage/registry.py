from collections.abc import Callable
from typing import Final, TypeAlias

from vectorgate.config.models.storage_config import StorageConfig
from vectorgate.storage.protocols.storage_backend import StorageBackend
from vectorgate.storage.providers.azure import AzureStorageBackend
from vectorgate.storage.providers.gcs import GcsStorageBackend
from vectorgate.storage.providers.local import LocalStorageBackend
from vectorgate.storage.providers.s3 import S3StorageBackend
from vectorgate.storage.providers.sftp import SftpStorageBackend

StorageBackendBuilder: TypeAlias = Callable[[StorageConfig], StorageBackend]

DEFAULT_STORAGE_BACKENDS: Final[dict[str, StorageBackendBuilder]] = {
    "local": lambda _cfg: LocalStorageBackend(),
    "s3": lambda cfg: S3StorageBackend(config=cfg),
    "gcp": lambda cfg: GcsStorageBackend(config=cfg),
    "gcs": lambda cfg: GcsStorageBackend(config=cfg),
    "azure": lambda cfg: AzureStorageBackend(config=cfg),
    "sftp": lambda cfg: SftpStorageBackend(config=cfg),
}

DEFAULT_SCHEME_TO_BACKEND: Final[dict[str, str]] = {
    "s3": "s3",
    "gs": "gcp",
    "az": "azure",
    "sftp": "sftp",
}
