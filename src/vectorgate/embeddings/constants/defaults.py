from collections.abc import Callable
from typing import Final

from vectorgate.config.models.embedding_config import EmbeddingConfig
from vectorgate.embeddings.protocols.embedding import EmbeddingProvider
from vectorgate.embeddings.providers.fastembed import FastEmbedProvider
from vectorgate.embeddings.providers.google import (
    DEFAULT_GOOGLE_EMBEDDING_MODEL,
    GoogleEmbeddingProvider,
)
from vectorgate.embeddings.providers.ollama import (
    DEFAULT_OLLAMA_EMBEDDING_MODEL,
    OllamaEmbeddingProvider,
)
from vectorgate.embeddings.providers.openai import (
    DEFAULT_OPENAI_EMBEDDING_MODEL,
    OpenAIEmbeddingProvider,
)
from vectorgate.embeddings.providers.voyage import (
    DEFAULT_VOYAGE_EMBEDDING_MODEL,
    VoyageEmbeddingProvider,
)

CUDA_EXECUTION_PROVIDER: Final[str] = "CUDAExecutionProvider"
CPU_EXECUTION_PROVIDER: Final[str] = "CPUExecutionProvider"

DEFAULT_EMBEDDING_PROVIDER: Final[str] = str(
    EmbeddingConfig.model_fields["provider"].default
)
DEFAULT_FASTEMBED_MODEL: Final[str] = str(EmbeddingConfig.model_fields["model"].default)

PROVIDER_DEFAULT_MODELS: Final[dict[str, str]] = {
    "fastembed": DEFAULT_FASTEMBED_MODEL,
    "openai": DEFAULT_OPENAI_EMBEDDING_MODEL,
    "google": DEFAULT_GOOGLE_EMBEDDING_MODEL,
    "voyage": DEFAULT_VOYAGE_EMBEDDING_MODEL,
    "ollama": DEFAULT_OLLAMA_EMBEDDING_MODEL,
}

ANTHROPIC_PROVIDER_ALIASES: Final[frozenset[str]] = frozenset({"claude", "anthropic"})

EmbeddingProviderFactory = Callable[[str], EmbeddingProvider]

EMBEDDING_PROVIDERS: Final[dict[str, EmbeddingProviderFactory]] = {
    DEFAULT_EMBEDDING_PROVIDER: FastEmbedProvider,
    "openai": OpenAIEmbeddingProvider,
    "google": GoogleEmbeddingProvider,
    "voyage": VoyageEmbeddingProvider,
    "ollama": OllamaEmbeddingProvider,
}
