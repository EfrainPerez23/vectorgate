from unittest import TestCase
from unittest.mock import patch

from vectorgate.embeddings.providers.ollama import OllamaEmbeddingProvider


class _FakeHttpResponse:
    def __init__(self, payload: dict[str, object]) -> None:
        self._payload = payload

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict[str, object]:
        return self._payload


class _FakeOllamaHttpClient:
    def __init__(self, should_fail: bool = False) -> None:
        self.should_fail = should_fail
        self.calls: list[dict[str, object]] = []

    def post(self, url: str, *, json: dict[str, object]) -> _FakeHttpResponse:
        if self.should_fail:
            raise ConnectionError("Connection refused")
        self.calls.append({"url": url, "json": dict(json)})
        texts = json["input"]
        assert isinstance(texts, list)
        embeddings = [[float(idx + 1), 0.1, 0.2] for idx, _ in enumerate(texts)]
        return _FakeHttpResponse({"embeddings": embeddings})


class TestOllamaEmbeddingProvider(TestCase):
    def test_ollama_provider_embeds_documents_queries_and_reports_dimension(
        self,
    ) -> None:
        fake_http = _FakeOllamaHttpClient()
        provider = OllamaEmbeddingProvider(
            model_name="nomic-embed-text",
            base_url="http://127.0.0.1:11434",
            client=fake_http,
        )

        docs = provider.embed_documents(["doc 1", "doc 2"])
        self.assertEqual(docs, [[1.0, 0.1, 0.2], [2.0, 0.1, 0.2]])
        self.assertEqual(provider.dimension, 3)

        self.assertEqual(provider.embed_query("query 1"), [1.0, 0.1, 0.2])
        self.assertEqual(
            provider.embed_queries(["q1", "q2"]),
            [[1.0, 0.1, 0.2], [2.0, 0.1, 0.2]],
        )
        self.assertEqual(provider.embed_documents([]), [])
        self.assertEqual(provider.embed_queries([]), [])

        self.assertEqual(fake_http.calls[0]["url"], "http://127.0.0.1:11434/api/embed")
        self.assertEqual(fake_http.calls[0]["json"]["model"], "nomic-embed-text")

    def test_ollama_provider_missing_extra_or_unreachable_endpoint(self) -> None:
        failing_http = _FakeOllamaHttpClient(should_fail=True)
        provider_unreachable = OllamaEmbeddingProvider(
            model_name="nomic-embed-text",
            base_url="http://127.0.0.1:11434",
            client=failing_http,
        )
        with self.assertRaises(RuntimeError) as conn_ctx:
            provider_unreachable.embed_documents(["hello"])
        self.assertIn("http://127.0.0.1:11434", str(conn_ctx.exception))

        provider_missing_sdk = OllamaEmbeddingProvider(
            model_name="nomic-embed-text",
            base_url="http://127.0.0.1:11434",
        )
        with patch(
            "vectorgate.embeddings.providers.ollama.import_module",
            side_effect=ImportError("No module named 'httpx'"),
        ):
            with self.assertRaises(ImportError) as import_ctx:
                provider_missing_sdk.embed_documents(["hello"])
        self.assertIn("uv sync --extra ollama", str(import_ctx.exception))

    def test_ollama_provider_dimension_raises_actionable_error_on_empty_probe(
        self,
    ) -> None:
        class _EmptyHttpClient:
            def post(self, url: str, *, json: dict[str, object]) -> _FakeHttpResponse:
                return _FakeHttpResponse({"embeddings": []})

        provider = OllamaEmbeddingProvider(
            model_name="nomic-embed-text",
            base_url="http://127.0.0.1:11434",
            client=_EmptyHttpClient(),
        )
        with self.assertRaises(RuntimeError) as ctx:
            _ = provider.dimension
        self.assertIn("empty embedding vector", str(ctx.exception))
