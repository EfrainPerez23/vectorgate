from importlib import import_module
from typing import Any, Final
from urllib.parse import urlparse

from vectorgate.config.models.storage_config import StorageConfig
from vectorgate.storage.constants import DEFAULT_ENCODING


def _parse_s3_uri(location: str) -> tuple[str, str]:
    parsed = urlparse(location)
    bucket = parsed.netloc.strip()
    key = parsed.path.lstrip("/")
    if parsed.scheme != "s3" or not bucket or not key:
        raise ValueError(
            f"Invalid S3 URI '{location}'. Expected format: s3://<bucket>/<key>"
        )
    return bucket, key


class S3StorageBackend:
    def __init__(self, config: StorageConfig | None = None) -> None:
        self._config: Final[StorageConfig] = (
            config if config is not None else StorageConfig()
        )

    def _get_client(self) -> Any:
        try:
            boto3 = import_module("boto3")
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "S3 storage backend requires the 's3' optional extra. "
                "Install it with: pip install 'vectorgate[s3]' (or uv sync --extra s3)."
            ) from exc

        kwargs: dict[str, Any] = {}
        if self._config.s3.endpoint_url:
            kwargs["endpoint_url"] = self._config.s3.endpoint_url
        if self._config.s3.region:
            kwargs["region_name"] = self._config.s3.region
        return boto3.client("s3", **kwargs)

    def read_text(self, location: str, encoding: str = DEFAULT_ENCODING) -> str:
        bucket, key = _parse_s3_uri(location)
        client = self._get_client()
        try:
            response = client.get_object(Bucket=bucket, Key=key)
            body: bytes = response["Body"].read()
            return body.decode(encoding)
        except FileNotFoundError as exc:
            raise FileNotFoundError(f"S3 object not found: {location}") from exc
        except KeyError as exc:
            raise FileNotFoundError(f"S3 object not found: {location}") from exc
        except Exception as exc:
            code = getattr(exc, "response", {}).get("Error", {}).get("Code")
            if code in {"NoSuchKey", "404", "NotFound"}:
                raise FileNotFoundError(f"S3 object not found: {location}") from exc
            raise RuntimeError(f"Failed to read S3 object '{location}': {exc}") from exc

    def write_text(
        self,
        location: str,
        content: str,
        encoding: str = DEFAULT_ENCODING,
    ) -> None:
        bucket, key = _parse_s3_uri(location)
        client = self._get_client()
        try:
            client.put_object(Bucket=bucket, Key=key, Body=content.encode(encoding))
        except Exception as exc:
            raise RuntimeError(
                f"Failed to write S3 object '{location}': {exc}"
            ) from exc

    def exists(self, location: str) -> bool:
        bucket, key = _parse_s3_uri(location)
        client = self._get_client()
        try:
            client.head_object(Bucket=bucket, Key=key)
            return True
        except KeyError:
            return False
        except Exception as exc:
            code = getattr(exc, "response", {}).get("Error", {}).get("Code")
            if code in {"NoSuchKey", "404", "NotFound"}:
                return False
            raise RuntimeError(
                f"Failed to check S3 object '{location}': {exc}"
            ) from exc
