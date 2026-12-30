from collections.abc import Mapping
from json import JSONDecodeError, dumps, loads
from pathlib import Path
from typing import Any, Final

from vectorgate.config.models.config import VectorGateConfig
from vectorgate.config.models.storage_config import StorageConfig
from vectorgate.storage.constants import DEFAULT_ENCODING
from vectorgate.storage.factory import StorageBackendFactory
from vectorgate.storage.protocols.storage_backend import StorageBackend


class JsonStateStore:
    def __init__(
        self,
        path: Path | str,
        encoding: str = DEFAULT_ENCODING,
        *,
        backend: StorageBackend | None = None,
        storage_config: VectorGateConfig | StorageConfig | None = None,
    ) -> None:
        self._path: Final[Path | str] = path
        self._location: Final[str] = str(path)
        self._encoding: Final[str] = encoding
        self._backend: Final[StorageBackend] = (
            backend
            if backend is not None
            else StorageBackendFactory(config=storage_config).resolve(self._location)
        )

    @property
    def path(self) -> Path | str:
        return self._path

    @property
    def location(self) -> str:
        return self._location

    def load(self) -> dict[str, Any]:
        if not self._backend.exists(self._location):
            return {}
        try:
            raw = loads(
                self._backend.read_text(self._location, encoding=self._encoding)
            )
        except FileNotFoundError:
            return {}
        except JSONDecodeError as exc:
            raise ValueError(
                f"Corrupted JSON state file at {self._location}: {exc}"
            ) from exc
        if not isinstance(raw, dict):
            raise ValueError(f"Expected JSON object in state file at {self._location}")
        return dict(raw)

    def save(self, data: Mapping[str, Any]) -> None:
        serialized = dumps(dict(data), indent=2, sort_keys=True)
        self._backend.write_text(self._location, serialized, encoding=self._encoding)
