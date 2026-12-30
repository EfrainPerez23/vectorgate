from os import environ
from types import SimpleNamespace
from typing import Final
from unittest import TestCase
from unittest.mock import patch

from pydantic import SecretStr

from vectorgate.embeddings.providers.voyage import VoyageEmbeddingProvider


class _FakeVoyageClient:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def embed(
        self,
        texts: list[str],
        *,
        model: str,
        input_type: str,
    ) -> SimpleNamespace:
        self.calls.append(
            {"texts": list(texts), "model": model, "input_type": input_type}
        )
        embeddings = [[float(idx + 1), 0.75] for idx, _ in enumerate(texts)]
        return SimpleNamespace(embeddings=embeddings)


class TestVoyageEmbeddingProvider(TestCase):
    def test_voyage_provider_embeds_documents_queries_and_reports_dimension(
        self,
    ) -> None:
        fake_client = _FakeVoyageClient()
        provider = VoyageEmbeddingProvider(
            model_name="voyage-3-lite",
            api_key=SecretStr("vg-fake-secret"),
            client=fake_client,
        )

        docs = provider.embed_documents(["doc 1", "doc 2"])
        self.assertEqual(docs, [[1.0, 0.75], [2.0, 0.75]])
        self.assertEqual(provider.dimension, 2)
        self.assertEqual(fake_client.calls[0]["input_type"], "document")

        self.assertEqual(provider.embed_query("query 1"), [1.0, 0.75])
        self.assertEqual(fake_client.calls[1]["input_type"], "query")

        queries = provider.embed_queries(["q1", "q2"])
        self.assertEqual(queries, [[1.0, 0.75], [2.0, 0.75]])
        self.assertEqual(provider.embed_documents([]), [])
        self.assertEqual(provider.embed_queries([]), [])

    def test_voyage_provider_missing_extra_and_missing_api_key(self) -> None:
        provider_no_key = VoyageEmbeddingProvider(model_name="voyage-3-lite")
        with patch.dict(environ, {}, clear=True):
            with self.assertRaises(RuntimeError) as ctx:
                provider_no_key.embed_documents(["hello"])
        self.assertIn("VOYAGE_API_KEY", str(ctx.exception))

        secret_value: Final[str] = "vg-do-not-leak"
        provider_missing_sdk = VoyageEmbeddingProvider(
            model_name="voyage-3-lite",
            api_key=SecretStr(secret_value),
        )
        with patch(
            "vectorgate.embeddings.providers.voyage.import_module",
            side_effect=ImportError("No module named 'voyageai'"),
        ):
            with self.assertRaises(ImportError) as import_ctx:
                provider_missing_sdk.embed_documents(["hello"])
        error_msg = str(import_ctx.exception)
        self.assertIn("uv sync --extra voyage", error_msg)
        self.assertNotIn(secret_value, error_msg)
