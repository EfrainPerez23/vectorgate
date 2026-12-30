from importlib import import_module
from typing import Any, Final
from urllib.parse import urlparse

from vectorgate.config.models.storage_config import StorageConfig
from vectorgate.storage.constants import DEFAULT_ENCODING


def _parse_azure_uri(location: str) -> tuple[str, str]:
    parsed = urlparse(location)
    container = parsed.netloc.strip()
    blob_name = parsed.path.lstrip("/")
    if parsed.scheme != "az" or not container or not blob_name:
        raise ValueError(
            f"Invalid Azure Blob URI '{location}'. Expected format: az://<container>/<blob>"
        )
    return container, blob_name


class AzureStorageBackend:
    def __init__(self, config: StorageConfig | None = None) -> None:
        self._config: Final[StorageConfig] = (
            config if config is not None else StorageConfig()
        )

    def _get_blob_client(self, location: str) -> Any:
        container, blob_name = _parse_azure_uri(location)
        try:
            azure_blob = import_module("azure.storage.blob")
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "Azure Blob storage backend requires the 'azure' optional extra. "
                "Install it with: pip install 'vectorgate[azure]' (or uv sync --extra azure)."
            ) from exc

        conn_str_secret = self._config.azure.connection_string
        if conn_str_secret is not None and conn_str_secret.get_secret_value().strip():
            service_client = azure_blob.BlobServiceClient.from_connection_string(
                conn_str_secret.get_secret_value()
            )
            return service_client.get_blob_client(container=container, blob=blob_name)

        if self._config.azure.account_url:
            try:
                azure_identity = import_module("azure.identity")
            except ModuleNotFoundError as exc:
                raise RuntimeError(
                    "Azure DefaultAzureCredential requires the 'azure' optional extra. "
                    "Install it with: pip install 'vectorgate[azure]' (or uv sync --extra azure)."
                ) from exc
            credential = azure_identity.DefaultAzureCredential()
            service_client = azure_blob.BlobServiceClient(
                account_url=self._config.azure.account_url,
                credential=credential,
            )
            return service_client.get_blob_client(container=container, blob=blob_name)

        raise RuntimeError(
            "Azure Blob storage credentials are not configured. Set "
            "AZURE_STORAGE_CONNECTION_STRING (or VECTORGATE_STORAGE_AZURE_CONNECTION_STRING) "
            "or VECTORGATE_STORAGE_AZURE_ACCOUNT_URL."
        )

    def read_text(self, location: str, encoding: str = DEFAULT_ENCODING) -> str:
        blob_client = self._get_blob_client(location)
        try:
            data: bytes = blob_client.download_blob().readall()
            return data.decode(encoding)
        except FileNotFoundError as exc:
            raise FileNotFoundError(f"Azure blob not found: {location}") from exc
        except Exception as exc:
            if exc.__class__.__name__ == "ResourceNotFoundError":
                raise FileNotFoundError(f"Azure blob not found: {location}") from exc
            raise RuntimeError(
                f"Failed to read Azure blob '{location}': {exc}"
            ) from exc

    def write_text(
        self,
        location: str,
        content: str,
        encoding: str = DEFAULT_ENCODING,
    ) -> None:
        blob_client = self._get_blob_client(location)
        try:
            blob_client.upload_blob(content.encode(encoding), overwrite=True)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to write Azure blob '{location}': {exc}"
            ) from exc

    def exists(self, location: str) -> bool:
        blob_client = self._get_blob_client(location)
        try:
            return bool(blob_client.exists())
        except Exception as exc:
            raise RuntimeError(
                f"Failed to check Azure blob '{location}': {exc}"
            ) from exc
