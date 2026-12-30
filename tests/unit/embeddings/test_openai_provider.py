from os import environ
from types import SimpleNamespace
from typing import Final
from unittest import TestCase
from unittest.mock import patch

from pydantic import SecretStr

from vectorgate.embeddings.providers.openai import OpenAIEmbeddingProvider


class _FakeOpenAIEmbeddings:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def create(self, *, model: str, input: list[str]) -> SimpleNamespace:
        self.calls.append({"model": model, "input": list(input)})
        data = [
            SimpleNamespace(embedding=[float(idx + 1), 0.5, 0.25])
            for idx, _ in enumerate(input)
        ]
        return SimpleNamespace(data=data)


class _FakeOpenAIClient:
    def __init__(self) -> None:
        self.embeddings = _FakeOpenAIEmbeddings()


class TestOpenAIEmbeddingProvider(TestCase):
    def test_openai_provider_embeds_documents_queries_and_reports_dimension(
        self,
    ) -> None:
        fake_client = _FakeOpenAIClient()
        provider = OpenAIEmbeddingProvider(
            model_name="text-embedding-3-small",
            api_key=SecretStr("sk-fake-openai"),
            client=fake_client,
        )

        docs = provider.embed_documents(["doc one", "doc two"])
        self.assertEqual(docs, [[1.0, 0.5, 0.25], [2.0, 0.5, 0.25]])
        self.assertEqual(provider.dimension, 3)

        single = provider.embed_query("query one")
        self.assertEqual(single, [1.0, 0.5, 0.25])

        queries = provider.embed_queries(["q1", "q2"])
        self.assertEqual(queries, [[1.0, 0.5, 0.25], [2.0, 0.5, 0.25]])
        self.assertEqual(provider.embed_documents([]), [])
        self.assertEqual(provider.embed_queries([]), [])

        self.assertEqual(
            fake_client.embeddings.calls[0]["model"], "text-embedding-3-small"
        )

    def test_openai_provider_missing_extra_and_missing_api_key(self) -> None:
        provider_no_key = OpenAIEmbeddingProvider(model_name="text-embedding-3-small")
        with patch.dict(environ, {}, clear=True):
            with self.assertRaises(RuntimeError) as ctx:
                provider_no_key.embed_documents(["hello"])
        self.assertIn("OPENAI_API_KEY", str(ctx.exception))

        secret_value: Final[str] = "sk-do-not-leak"
        provider_missing_sdk = OpenAIEmbeddingProvider(
            model_name="text-embedding-3-small",
            api_key=SecretStr(secret_value),
        )
        with patch(
            "vectorgate.embeddings.providers.openai.import_module",
            side_effect=ImportError("No module named 'openai'"),
        ):
            with self.assertRaises(ImportError) as import_ctx:
                provider_missing_sdk.embed_documents(["hello"])
        error_msg = str(import_ctx.exception)
        self.assertIn("uv sync --extra openai", error_msg)
        self.assertNotIn(secret_value, error_msg)
