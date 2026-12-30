from os import environ
from unittest import TestCase
from unittest.mock import MagicMock, patch

from vectorgate.config.models.config import VectorGateConfig
from vectorgate.vectorstores.factory import VectorStoreFactory
from vectorgate.vectorstores.models.vector_store_capabilities import (
    VectorStoreCapabilities,
)
from vectorgate.vectorstores.protocols.vector_store import VectorStoreProvider


class TestVectorStoreFactory(TestCase):
    def test_factory_resolves_all_six_builtin_providers_and_custom_registered_provider(
        self,
    ) -> None:
        with patch.dict(environ, {}, clear=True):
            cfg = VectorGateConfig()
            factory = VectorStoreFactory(config=cfg)

            for provider_name in (
                "qdrant",
                "pgvector",
                "milvus",
                "opensearch",
                "chroma",
                "pinecone",
            ):
                self.assertIn(provider_name, factory.available_providers)

            default_store = factory.create()
            self.assertEqual(default_store.provider_name, "qdrant")
            self.assertIsInstance(default_store.capabilities, VectorStoreCapabilities)

            custom_store = MagicMock(spec=VectorStoreProvider)
            custom_store.provider_name = "weaviate"
            factory.register("weaviate", lambda _cfg: custom_store)

            resolved_custom = factory.create("weaviate")
            self.assertIs(resolved_custom, custom_store)

    def test_factory_raises_clear_error_for_unknown_provider_or_missing_optional_extra(
        self,
    ) -> None:
        cfg = VectorGateConfig()
        factory = VectorStoreFactory(config=cfg)

        with self.assertRaises(ValueError) as ctx:
            factory.create("nonexistent_db")

        message = str(ctx.exception)
        self.assertIn("nonexistent_db", message)
        self.assertIn("qdrant", message)
