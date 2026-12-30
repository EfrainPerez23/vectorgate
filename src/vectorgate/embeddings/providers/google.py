from collections.abc import Sequence
from importlib import import_module
from os import environ
from typing import Any, Final

from pydantic import SecretStr

DEFAULT_GOOGLE_EMBEDDING_MODEL: Final[str] = "gemini-embedding-001"
GEMINI_API_KEY_ENV_VAR: Final[str] = "GEMINI_API_KEY"
GOOGLE_API_KEY_ENV_VAR: Final[str] = "GOOGLE_API_KEY"
GOOGLE_EXTRA_INSTALL_HINT: Final[str] = "uv sync --extra google"


class GoogleEmbeddingProvider:
    """Lazy-loaded Google Gemini text embedding provider."""

    def __init__(
        self,
        model_name: str = DEFAULT_GOOGLE_EMBEDDING_MODEL,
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
        for env_var in (GEMINI_API_KEY_ENV_VAR, GOOGLE_API_KEY_ENV_VAR):
            env_key = environ.get(env_var, "").strip()
            if env_key:
                return env_key
        raise RuntimeError(
            "Google Gemini embedding provider requires "
            f"{GEMINI_API_KEY_ENV_VAR} or {GOOGLE_API_KEY_ENV_VAR} to be set "
            "in the environment or configuration."
        )

    def _get_client(self) -> Any:
        if self._client is None:
            api_key = self._resolve_api_key()
            try:
                genai_mod = import_module("google.genai")
            except ImportError as exc:
                raise ImportError(
                    "Google Gemini embedding provider requires the optional 'google' extra. "
                    f"Install it with: {GOOGLE_EXTRA_INSTALL_HINT}"
                ) from exc
            self._client = genai_mod.Client(api_key=api_key)
        return self._client

    def _embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        client = self._get_client()
        text_list = list(texts)
        response = client.models.embed_content(
            model=self._model_name,
            contents=text_list,
        )
        vectors = [
            [float(value) for value in item.values] for item in response.embeddings
        ]
        if len(vectors) != len(text_list):
            vectors = []
            for text in text_list:
                single_resp = client.models.embed_content(
                    model=self._model_name,
                    contents=text,
                )
                vectors.append(
                    [float(value) for value in single_resp.embeddings[0].values]
                )
        if vectors and self._dimension is None:
            self._dimension = len(vectors[0])
        return vectors

    @property
    def execution_device(self) -> str:
        return "GOOGLE"

    @property
    def dimension(self) -> int:
        if self._dimension is None:
            probe = self._embed_batch(["dimension probe"])
            if not probe or not probe[0]:
                raise RuntimeError(
                    "Google Gemini embedding provider returned an empty embedding vector "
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
