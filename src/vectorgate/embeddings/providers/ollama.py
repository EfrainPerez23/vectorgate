from collections.abc import Sequence
from importlib import import_module
from os import environ
from typing import Any, Final

DEFAULT_OLLAMA_EMBEDDING_MODEL: Final[str] = "nomic-embed-text"
DEFAULT_OLLAMA_BASE_URL: Final[str] = "http://localhost:11434"
OLLAMA_BASE_URL_ENV_VAR: Final[str] = "OLLAMA_BASE_URL"
OLLAMA_EXTRA_INSTALL_HINT: Final[str] = "uv sync --extra ollama"


class OllamaEmbeddingProvider:
    """Lazy-loaded local Ollama text embedding provider."""

    def __init__(
        self,
        model_name: str = DEFAULT_OLLAMA_EMBEDDING_MODEL,
        base_url: str | None = None,
        client: Any | None = None,
    ) -> None:
        resolved_base_url = (
            base_url
            if base_url is not None
            else environ.get(OLLAMA_BASE_URL_ENV_VAR, DEFAULT_OLLAMA_BASE_URL)
        )
        self._model_name: Final[str] = model_name
        self._base_url: Final[str] = resolved_base_url.rstrip("/")
        self._client: Any | None = client
        self._dimension: int | None = None

    def _get_client(self) -> Any:
        if self._client is None:
            try:
                httpx_mod = import_module("httpx")
            except ImportError as exc:
                raise ImportError(
                    "Ollama embedding provider requires the optional 'ollama' extra. "
                    f"Install it with: {OLLAMA_EXTRA_INSTALL_HINT}"
                ) from exc
            self._client = httpx_mod.Client(timeout=60.0)
        return self._client

    def _embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        client = self._get_client()
        endpoint = f"{self._base_url}/api/embed"
        try:
            response = client.post(
                endpoint,
                json={"model": self._model_name, "input": list(texts)},
            )
            response.raise_for_status()
            payload = response.json()
        except Exception as exc:
            raise RuntimeError(
                f"Failed to generate embeddings from Ollama endpoint '{self._base_url}' "
                f"for model '{self._model_name}': {exc}"
            ) from exc
        raw_embeddings = payload.get("embeddings", [])
        vectors = [[float(value) for value in vec] for vec in raw_embeddings]
        if vectors and self._dimension is None:
            self._dimension = len(vectors[0])
        return vectors

    @property
    def execution_device(self) -> str:
        return "OLLAMA"

    @property
    def dimension(self) -> int:
        if self._dimension is None:
            probe = self._embed_batch(["dimension probe"])
            if not probe or not probe[0]:
                raise RuntimeError(
                    f"Ollama endpoint '{self._base_url}' returned an empty embedding vector "
                    f"for model '{self._model_name}'."
                )
            self._dimension = len(probe[0])
        return self._dimension

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return self._embed_batch(texts)

    def embed_query(self, query: str) -> list[float]:
        return self.embed_queries([query])[0]

    def embed_queries(self, queries: Sequence[str]) -> list[list[float]]:
        return self._embed_batch(queries)
