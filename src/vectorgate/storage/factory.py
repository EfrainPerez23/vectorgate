from collections.abc import Sequence
from pathlib import Path
from typing import Final
from urllib.parse import urlparse

from vectorgate.config.models.config import VectorGateConfig
from vectorgate.config.models.storage_config import StorageConfig
from vectorgate.storage.protocols.storage_backend import StorageBackend
from vectorgate.storage.registry import (
    DEFAULT_SCHEME_TO_BACKEND,
    DEFAULT_STORAGE_BACKENDS,
    StorageBackendBuilder,
)


class StorageBackendFactory:
    def __init__(
        self,
        config: VectorGateConfig | StorageConfig | None = None,
    ) -> None:
        if isinstance(config, VectorGateConfig):
            self._storage_config: Final[StorageConfig] = config.storage
        elif isinstance(config, StorageConfig):
            self._storage_config = config
        else:
            self._storage_config = StorageConfig()
        self._builders: dict[str, StorageBackendBuilder] = dict(
            DEFAULT_STORAGE_BACKENDS
        )
        self._scheme_map: dict[str, str] = dict(DEFAULT_SCHEME_TO_BACKEND)

    def register(
        self,
        name: str,
        builder: StorageBackendBuilder,
        schemes: Sequence[str] = (),
    ) -> None:
        normalized = name.strip().lower()
        if not normalized:
            raise ValueError("Storage backend name must be a non-empty string.")
        self._builders[normalized] = builder
        for scheme in schemes:
            clean_scheme = scheme.strip().lower().rstrip(":/")
            if clean_scheme:
                self._scheme_map[clean_scheme] = normalized

    def create(self, backend_name: str | None = None) -> StorageBackend:
        target = (backend_name or self._storage_config.backend).strip().lower()
        builder = self._builders.get(target)
        if builder is None:
            available = ", ".join(sorted(self._builders))
            raise ValueError(
                f"Unknown storage backend '{target}'. Available backends: {available}."
            )
        return builder(self._storage_config)

    def resolve(self, location: str | Path) -> StorageBackend:
        raw = str(location).strip()
        if "://" in raw:
            scheme = urlparse(raw).scheme.lower()
            mapped = self._scheme_map.get(scheme)
            if mapped is None:
                supported = ", ".join(sorted(self._scheme_map))
                raise ValueError(
                    f"Unsupported storage URI scheme '{scheme}://' in '{location}'. "
                    f"Supported schemes: {supported}."
                )
            return self.create(mapped)
        return self.create("local")
