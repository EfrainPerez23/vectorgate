from os import environ
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from vectorgate.config.services.settings import load_config


class TestVectorStoreConfig(TestCase):
    def test_default_vector_store_config_preserves_qdrant_backward_compatibility(
        self,
    ) -> None:
        with patch.dict(
            environ,
            {
                "QDRANT_URL": "http://qdrant.internal:6333",
                "QDRANT_API_KEY": "qdrant-secret-token",
                "QDRANT_TIMEOUT": "45",
            },
            clear=True,
        ):
            cfg = load_config()

        self.assertEqual(cfg.vector_store.provider, "qdrant")
        self.assertEqual(cfg.qdrant.url, "http://qdrant.internal:6333")
        self.assertEqual(cfg.qdrant.timeout, 45)
        self.assertIsNotNone(cfg.qdrant.api_key)
        assert cfg.qdrant.api_key is not None
        self.assertEqual(cfg.qdrant.api_key.get_secret_value(), "qdrant-secret-token")
        self.assertNotIn("qdrant-secret-token", repr(cfg.qdrant))
        self.assertNotIn("qdrant-secret-token", repr(cfg.vector_store))

    def test_vector_store_config_supports_yaml_and_env_overrides_with_masked_secrets(
        self,
    ) -> None:
        yaml_content = """
vector_store:
  provider: pgvector
  pgvector:
    schema_name: rag_vectors
    table_prefix: docs_
  milvus:
    uri: http://milvus.internal:19530
    db_name: default
  opensearch:
    hosts:
      - https://opensearch.internal:9200
    verify_certs: false
  chroma:
    mode: persistent
    persist_directory: .vectorgate/chroma
  pinecone:
    index_name: vectorgate-prod
    cloud: aws
    region: us-east-1
"""
        with TemporaryDirectory() as tmp:
            override_file = Path(tmp) / "vector_store.yaml"
            override_file.write_text(yaml_content, encoding="utf-8")
            with patch.dict(
                environ,
                {
                    "VECTORGATE_VECTOR_STORE_PROVIDER": "pinecone",
                    "VECTORGATE_PGVECTOR_DSN": "postgresql://user:pg-super-secret@localhost:5432/rag",
                    "VECTORGATE_MILVUS_TOKEN": "milvus-super-secret",
                    "VECTORGATE_OPENSEARCH_PASSWORD": "os-super-secret",
                    "VECTORGATE_CHROMA_AUTH_TOKEN": "chroma-super-secret",
                    "PINECONE_API_KEY": "pc-super-secret",
                },
                clear=True,
            ):
                cfg = load_config(config_files=override_file)

        self.assertEqual(cfg.vector_store.provider, "pinecone")
        self.assertEqual(cfg.vector_store.pgvector.schema_name, "rag_vectors")
        self.assertEqual(cfg.vector_store.milvus.uri, "http://milvus.internal:19530")
        self.assertEqual(
            cfg.vector_store.opensearch.hosts, ["https://opensearch.internal:9200"]
        )
        self.assertFalse(cfg.vector_store.opensearch.verify_certs)
        self.assertEqual(cfg.vector_store.chroma.mode, "persistent")
        self.assertEqual(cfg.vector_store.pinecone.index_name, "vectorgate-prod")

        # Secrets must be masked in repr/str
        dumped_repr = repr(cfg.vector_store)
        for secret in (
            "pg-super-secret",
            "milvus-super-secret",
            "os-super-secret",
            "chroma-super-secret",
            "pc-super-secret",
        ):
            self.assertNotIn(secret, dumped_repr)

        assert cfg.vector_store.pgvector.dsn is not None
        self.assertEqual(
            cfg.vector_store.pgvector.dsn.get_secret_value(),
            "postgresql://user:pg-super-secret@localhost:5432/rag",
        )
        assert cfg.vector_store.milvus.token is not None
        self.assertEqual(
            cfg.vector_store.milvus.token.get_secret_value(), "milvus-super-secret"
        )
        assert cfg.vector_store.opensearch.password is not None
        self.assertEqual(
            cfg.vector_store.opensearch.password.get_secret_value(), "os-super-secret"
        )
        assert cfg.vector_store.chroma.auth_token is not None
        self.assertEqual(
            cfg.vector_store.chroma.auth_token.get_secret_value(),
            "chroma-super-secret",
        )
        assert cfg.vector_store.pinecone.api_key is not None
        self.assertEqual(
            cfg.vector_store.pinecone.api_key.get_secret_value(), "pc-super-secret"
        )
