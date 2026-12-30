from typing import Final

from vectorgate.config.models.config import VectorGateConfig
from vectorgate.vectorstores.protocols.vector_store import VectorStoreProvider
from vectorgate.vectorstores.registry import DEFAULT_VECTOR_STORES, VectorStoreBuilder


class VectorStoreFactory:
    def __init__(self, config: VectorGateConfig | None = None) -> None:
        self._config: Final[VectorGateConfig] = config or VectorGateConfig()
        self._builders: dict[str, VectorStoreBuilder] = dict(DEFAULT_VECTOR_STORES)

    @property
    def available_providers(self) -> tuple[str, ...]:
        return tuple(sorted(self._builders))

    def register(self, name: str, builder: VectorStoreBuilder) -> None:
        normalized = name.strip().lower()
        if not normalized:
            raise ValueError("Vector store provider name must be a non-empty string.")
        self._builders[normalized] = builder

    def create(self, provider_name: str | None = None) -> VectorStoreProvider:
        target = (provider_name or self._config.vector_store.provider).strip().lower()
        builder = self._builders.get(target)
        if builder is None:
            available = ", ".join(self.available_providers)
            raise ValueError(
                f"Unknown vector store provider '{target}'. Available providers: {available}."
            )
        return builder(self._config)
