from os import environ
from types import SimpleNamespace
from typing import Final
from unittest import TestCase
from unittest.mock import patch

from pydantic import SecretStr

from vectorgate.embeddings.providers.google import GoogleEmbeddingProvider


class _FakeGoogleModels:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def embed_content(self, *, model: str, contents: list[str]) -> SimpleNamespace:
        self.calls.append({"model": model, "contents": list(contents)})
        embeddings = [
            SimpleNamespace(values=[0.1 * (idx + 1), 0.2, 0.3, 0.4])
            for idx, _ in enumerate(contents)
        ]
        return SimpleNamespace(embeddings=embeddings)


class _FakeGoogleClient:
    def __init__(self) -> None:
        self.models = _FakeGoogleModels()


class TestGoogleEmbeddingProvider(TestCase):
    def test_google_provider_embeds_documents_queries_and_reports_dimension(
        self,
    ) -> None:
        fake_client = _FakeGoogleClient()
        provider = GoogleEmbeddingProvider(
            model_name="gemini-embedding-001",
            api_key=SecretStr("gm-fake-secret"),
            client=fake_client,
        )

        docs = provider.embed_documents(["doc a", "doc b"])
        self.assertEqual(docs, [[0.1, 0.2, 0.3, 0.4], [0.2, 0.2, 0.3, 0.4]])
        self.assertEqual(provider.dimension, 4)

        self.assertEqual(provider.embed_query("query a"), [0.1, 0.2, 0.3, 0.4])
        self.assertEqual(
            provider.embed_queries(["q1", "q2"]),
            [[0.1, 0.2, 0.3, 0.4], [0.2, 0.2, 0.3, 0.4]],
        )
        self.assertEqual(provider.embed_documents([]), [])
        self.assertEqual(provider.embed_queries([]), [])
        self.assertEqual(fake_client.models.calls[0]["model"], "gemini-embedding-001")

    def test_google_provider_missing_extra_and_missing_api_key(self) -> None:
        provider_no_key = GoogleEmbeddingProvider(model_name="gemini-embedding-001")
        with patch.dict(environ, {}, clear=True):
            with self.assertRaises(RuntimeError) as ctx:
                provider_no_key.embed_documents(["hello"])
        self.assertIn("GEMINI_API_KEY", str(ctx.exception))
        self.assertIn("GOOGLE_API_KEY", str(ctx.exception))

        secret_value: Final[str] = "gm-do-not-leak"
        provider_missing_sdk = GoogleEmbeddingProvider(
            model_name="gemini-embedding-001",
            api_key=SecretStr(secret_value),
        )
        with patch(
            "vectorgate.embeddings.providers.google.import_module",
            side_effect=ImportError("No module named 'google'"),
        ):
            with self.assertRaises(ImportError) as import_ctx:
                provider_missing_sdk.embed_documents(["hello"])
        error_msg = str(import_ctx.exception)
        self.assertIn("uv sync --extra google", error_msg)
        self.assertNotIn(secret_value, error_msg)

    def test_google_provider_falls_back_to_per_item_when_model_merges_batch(
        self,
    ) -> None:
        class _MergingGoogleModels:
            def embed_content(
                self,
                *,
                model: str,
                contents: list[str] | str,
            ) -> SimpleNamespace:
                if isinstance(contents, list):
                    return SimpleNamespace(
                        embeddings=[SimpleNamespace(values=[0.9, 0.9])]
                    )
                val = 1.0 if contents == "first" else 2.0
                return SimpleNamespace(embeddings=[SimpleNamespace(values=[val, 0.5])])

        fake_client = SimpleNamespace(models=_MergingGoogleModels())
        provider = GoogleEmbeddingProvider(
            model_name="gemini-embedding-2",
            api_key=SecretStr("gm-fake-secret"),
            client=fake_client,
        )
        docs = provider.embed_documents(["first", "second"])
        self.assertEqual(docs, [[1.0, 0.5], [2.0, 0.5]])
        self.assertEqual(provider.dimension, 2)
