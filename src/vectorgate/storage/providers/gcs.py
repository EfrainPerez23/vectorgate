from importlib import import_module
from typing import Any, Final
from urllib.parse import urlparse

from vectorgate.config.models.storage_config import StorageConfig
from vectorgate.storage.constants import DEFAULT_ENCODING


def _parse_gcs_uri(location: str) -> tuple[str, str]:
    parsed = urlparse(location)
    bucket = parsed.netloc.strip()
    blob_name = parsed.path.lstrip("/")
    if parsed.scheme != "gs" or not bucket or not blob_name:
        raise ValueError(
            f"Invalid GCS URI '{location}'. Expected format: gs://<bucket>/<object>"
        )
    return bucket, blob_name


class GcsStorageBackend:
    def __init__(self, config: StorageConfig | None = None) -> None:
        self._config: Final[StorageConfig] = (
            config if config is not None else StorageConfig()
        )

    def _get_blob(self, location: str) -> Any:
        bucket_name, blob_name = _parse_gcs_uri(location)
        try:
            gcs_storage = import_module("google.cloud.storage")
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "GCS storage backend requires the 'gcs' optional extra. "
                "Install it with: pip install 'vectorgate[gcs]' (or uv sync --extra gcs)."
            ) from exc

        kwargs: dict[str, Any] = {}
        if self._config.gcp.project:
            kwargs["project"] = self._config.gcp.project
        client = gcs_storage.Client(**kwargs)
        return client.bucket(bucket_name).blob(blob_name)

    def read_text(self, location: str, encoding: str = DEFAULT_ENCODING) -> str:
        blob = self._get_blob(location)
        try:
            data: bytes = blob.download_as_bytes()
            return data.decode(encoding)
        except FileNotFoundError as exc:
            raise FileNotFoundError(f"GCS object not found: {location}") from exc
        except Exception as exc:
            if exc.__class__.__name__ == "NotFound":
                raise FileNotFoundError(f"GCS object not found: {location}") from exc
            raise RuntimeError(
                f"Failed to read GCS object '{location}': {exc}"
            ) from exc

    def write_text(
        self,
        location: str,
        content: str,
        encoding: str = DEFAULT_ENCODING,
    ) -> None:
        blob = self._get_blob(location)
        try:
            blob.upload_from_string(
                content.encode(encoding), content_type="application/json"
            )
        except Exception as exc:
            raise RuntimeError(
                f"Failed to write GCS object '{location}': {exc}"
            ) from exc

    def exists(self, location: str) -> bool:
        blob = self._get_blob(location)
        try:
            return bool(blob.exists())
        except Exception as exc:
            raise RuntimeError(
                f"Failed to check GCS object '{location}': {exc}"
            ) from exc
