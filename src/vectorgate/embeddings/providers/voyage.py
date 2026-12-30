from collections.abc import Sequence
from importlib import import_module
from os import environ
from typing import Any, Final

from pydantic import SecretStr

DEFAULT_VOYAGE_EMBEDDING_MODEL: Final[str] = "voyage-3-lite"
VOYAGE_API_KEY_ENV_VAR: Final[str] = "VOYAGE_API_KEY"
VOYAGE_EXTRA_INSTALL_HINT: Final[str] = "uv sync --extra voyage"


class VoyageEmbeddingProvider:
    """Lazy-loaded Voyage AI text embedding provider (Anthropic's recommended partner)."""

    def __init__(
        self,
        model_name: str = DEFAULT_VOYAGE_EMBEDDING_MODEL,
        api_key: SecretStr | str | None = None,
        client: Any | None = None,
    ) -> None:
        self._model_name: Final[str] = model_name
        self._api_key: Final[SecretStr | None] = (
            SecretStr(api_key) if isinstance(api_key, str) else api_key
        )
        self._client: Any | None = client
        self._dimension: int | None = None

    def _resolve_api_key(self) -> str:
        if self._api_key is not None:
            secret = self._api_key.get_secret_value().strip()
            if secret:
                return secret
        env_key = environ.get(VOYAGE_API_KEY_ENV_VAR, "").strip()
        if env_key:
            return env_key
        raise RuntimeError(
            f"Voyage AI embedding provider requires {VOYAGE_API_KEY_ENV_VAR} to be set "
            "in the environment or configuration."
        )

    def _get_client(self) -> Any:
        if self._client is None:
            api_key = self._resolve_api_key()
            try:
                voyage_mod = import_module("voyageai")
            except ImportError as exc:
                raise ImportError(
                    "Voyage AI embedding provider requires the optional 'voyage' extra. "
                    f"Install it with: {VOYAGE_EXTRA_INSTALL_HINT}"
                ) from exc
            self._client = voyage_mod.Client(api_key=api_key)
        return self._client

    def _embed_batch(
        self, texts: Sequence[str], *, input_type: str
    ) -> list[list[float]]:
        if not texts:
            return []
        client = self._get_client()
        response = client.embed(
            list(texts),
            model=self._model_name,
            input_type=input_type,
        )
        vectors = [[float(value) for value in vec] for vec in response.embeddings]
        if vectors and self._dimension is None:
            self._dimension = len(vectors[0])
        return vectors

    @property
    def execution_device(self) -> str:
        return "VOYAGE"

    @property
    def dimension(self) -> int:
        if self._dimension is None:
            probe = self._embed_batch(["dimension probe"], input_type="document")
            if not probe or not probe[0]:
                raise RuntimeError(
                    "Voyage AI embedding provider returned an empty embedding vector "
                    f"for model '{self._model_name}'."
                )
            self._dimension = len(probe[0])
        return self._dimension

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return self._embed_batch(texts, input_type="document")

    def embed_query(self, query: str) -> list[float]:
        return self.embed_queries([query])[0]

    def embed_queries(self, queries: Sequence[str]) -> list[list[float]]:
        return self._embed_batch(queries, input_type="query")
