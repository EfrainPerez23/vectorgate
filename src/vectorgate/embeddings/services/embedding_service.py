from collections.abc import Callable, Sequence
from typing import Final

from vectorgate.config import VectorGateConfig, load_config
from vectorgate.embeddings.constants import (
    DEFAULT_EMBEDDING_PROVIDER,
    EMBEDDING_PROVIDERS,
    EmbeddingProviderFactory,
)
from vectorgate.embeddings.constants.defaults import (
    ANTHROPIC_PROVIDER_ALIASES,
    DEFAULT_FASTEMBED_MODEL,
    PROVIDER_DEFAULT_MODELS,
)
from vectorgate.embeddings.protocols.embedding import EmbeddingProvider
from vectorgate.embeddings.providers.fastembed import FastEmbedProvider
from vectorgate.embeddings.providers.google import GoogleEmbeddingProvider
from vectorgate.embeddings.providers.ollama import OllamaEmbeddingProvider
from vectorgate.embeddings.providers.openai import OpenAIEmbeddingProvider
from vectorgate.embeddings.providers.voyage import VoyageEmbeddingProvider


def register_embedding_provider(
    name: str,
    provider_cls: EmbeddingProviderFactory,
) -> None:
    EMBEDDING_PROVIDERS[name] = provider_cls


def _resolve_model_for_provider(provider_name: str, configured_model: str) -> str:
    if (
        provider_name != "fastembed"
        and configured_model == DEFAULT_FASTEMBED_MODEL
        and provider_name in PROVIDER_DEFAULT_MODELS
    ):
        return PROVIDER_DEFAULT_MODELS[provider_name]
    return configured_model


def get_embedding_provider(
    config: VectorGateConfig | None = None,
    confirm_low_vram: Callable[[float], bool] | None = None,
    on_info: Callable[[str], None] | None = None,
) -> EmbeddingProvider:
    resolved_config: Final[VectorGateConfig] = (
        config if config is not None else load_config()
    )
    emb = resolved_config.embedding
    provider_name: Final[str] = emb.provider.strip().lower()
    if provider_name in ANTHROPIC_PROVIDER_ALIASES:
        raise ValueError(
            f"Anthropic ('{provider_name}') does not offer a native embeddings API. "
            "Anthropic officially recommends Voyage AI for embeddings: set "
            "VECTORGATE_EMBEDDING_PROVIDER=voyage and configure VOYAGE_API_KEY."
        )
    provider_cls: Final[EmbeddingProviderFactory | None] = EMBEDDING_PROVIDERS.get(
        provider_name
    )
    if provider_cls is None:
        valid_providers: Final[str] = ", ".join(sorted(EMBEDDING_PROVIDERS))
        raise ValueError(
            f"Unknown embedding provider '{provider_name}'. Valid providers: {valid_providers}"
        )
    resolved_model: Final[str] = _resolve_model_for_provider(provider_name, emb.model)
    if provider_cls is FastEmbedProvider:
        return FastEmbedProvider(
            model_name=resolved_model,
            device=emb.device,
            batch_size=emb.batch_size,
            cuda_device_ids=emb.cuda_device_ids,
            gpu_max_memory=emb.gpu_max_memory,
            allow_low_vram=emb.allow_low_vram,
            confirm_low_vram=confirm_low_vram,
            on_info=on_info,
        )
    if provider_cls is OpenAIEmbeddingProvider:
        return OpenAIEmbeddingProvider(
            model_name=resolved_model,
            api_key=emb.openai_api_key,
        )
    if provider_cls is GoogleEmbeddingProvider:
        return GoogleEmbeddingProvider(
            model_name=resolved_model,
            api_key=emb.google_api_key,
        )
    if provider_cls is VoyageEmbeddingProvider:
        return VoyageEmbeddingProvider(
            model_name=resolved_model,
            api_key=emb.voyage_api_key,
        )
    if provider_cls is OllamaEmbeddingProvider:
        return OllamaEmbeddingProvider(
            model_name=resolved_model,
            base_url=emb.ollama_base_url,
        )
    return provider_cls(resolved_model)


class EmbeddingService:
    def __init__(self, provider: EmbeddingProvider) -> None:
        self._provider: Final[EmbeddingProvider] = provider

    @classmethod
    def from_config(
        cls,
        config: VectorGateConfig | None = None,
        confirm_low_vram: Callable[[float], bool] | None = None,
        on_info: Callable[[str], None] | None = None,
    ) -> "EmbeddingService":
        return cls(
            provider=get_embedding_provider(
                config,
                confirm_low_vram=confirm_low_vram,
                on_info=on_info,
            )
        )

    @property
    def execution_device(self) -> str:
        return str(getattr(self._provider, "execution_device", "CPU"))

    @property
    def dimension(self) -> int:
        return self._provider.dimension

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return self._provider.embed_documents(texts)

    def embed_queries(self, texts: Sequence[str]) -> list[list[float]]:
        return self._provider.embed_queries(texts)


__all__ = [
    "DEFAULT_EMBEDDING_PROVIDER",
    "EMBEDDING_PROVIDERS",
    "EmbeddingProviderFactory",
    "EmbeddingService",
    "get_embedding_provider",
    "register_embedding_provider",
]
