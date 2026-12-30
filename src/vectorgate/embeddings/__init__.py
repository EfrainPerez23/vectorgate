from vectorgate.embeddings.protocols.embedding import EmbeddingProvider
from vectorgate.embeddings.protocols.multimodal import MultimodalEmbeddingProvider
from vectorgate.embeddings.providers.clip_multimodal import (
    ClipMultimodalEmbeddingProvider,
)
from vectorgate.embeddings.providers.fastembed import FastEmbedProvider
from vectorgate.embeddings.providers.google import GoogleEmbeddingProvider
from vectorgate.embeddings.providers.ollama import OllamaEmbeddingProvider
from vectorgate.embeddings.providers.openai import OpenAIEmbeddingProvider
from vectorgate.embeddings.providers.voyage import VoyageEmbeddingProvider
from vectorgate.embeddings.services.embedding_service import (
    DEFAULT_EMBEDDING_PROVIDER,
    EmbeddingProviderFactory,
    EmbeddingService,
    get_embedding_provider,
    register_embedding_provider,
)

__all__ = [
    "ClipMultimodalEmbeddingProvider",
    "DEFAULT_EMBEDDING_PROVIDER",
    "EmbeddingProvider",
    "EmbeddingProviderFactory",
    "EmbeddingService",
    "FastEmbedProvider",
    "GoogleEmbeddingProvider",
    "MultimodalEmbeddingProvider",
    "OllamaEmbeddingProvider",
    "OpenAIEmbeddingProvider",
    "VoyageEmbeddingProvider",
    "get_embedding_provider",
    "register_embedding_provider",
]
