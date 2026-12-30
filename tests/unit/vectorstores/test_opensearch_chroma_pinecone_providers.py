from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import MagicMock, patch

from pydantic import SecretStr

from vectorgate.config.models.chroma_config import ChromaConfig
from vectorgate.config.models.opensearch_config import OpenSearchConfig
from vectorgate.config.models.pinecone_config import PineconeConfig
from vectorgate.vectorstores.models.vector_point import VectorPoint
from vectorgate.vectorstores.protocols.vector_store import VectorStoreProvider
from vectorgate.vectorstores.providers.chroma import ChromaVectorStore
from vectorgate.vectorstores.providers.opensearch import OpenSearchVectorStore
from vectorgate.vectorstores.providers.pinecone import (
    ALIAS_NAMESPACE,
    PineconeVectorStore,
)


class TestOpenSearchVectorStore(TestCase):
    def setUp(self) -> None:
        self.mock_client = MagicMock()
        self.store = OpenSearchVectorStore(client=self.mock_client)

    def test_protocol_and_capabilities(self) -> None:
        self.assertIsInstance(self.store, VectorStoreProvider)
        self.assertEqual(self.store.provider_name, "opensearch")
        self.assertTrue(self.store.capabilities.native_aliases)
        self.assertTrue(self.store.capabilities.cross_dimension_aliases)
        self.assertTrue(self.store.capabilities.named_vectors)
        self.assertTrue(self.store.capabilities.editable_metadata)

    def test_collection_crud_and_info(self) -> None:
        self.mock_client.indices.exists.return_value = True
        self.assertTrue(self.store.collection_exists("docs_v1"))
        self.mock_client.indices.exists.assert_called_once_with(index="docs_v1")

        self.mock_client.indices.get.return_value = {
            "docs_v2": {},
            ".kibana": {},
            "docs_v1": {},
        }
        self.assertEqual(self.store.list_collections(), ["docs_v1", "docs_v2"])

        self.store.create_collection(
            "docs_v1", vector_size=384, metadata={"env": "green"}
        )
        create_call = self.mock_client.indices.create.call_args
        self.assertEqual(create_call.kwargs["index"], "docs_v1")
        body = create_call.kwargs["body"]
        self.assertEqual(body["mappings"]["properties"]["vector"]["dimension"], 384)
        self.assertEqual(body["mappings"]["_meta"], {"env": "green"})

        self.mock_client.indices.get.return_value = {
            "docs_v1": {
                "mappings": {
                    "_meta": {"env": "green"},
                    "properties": {"vector": {"type": "knn_vector", "dimension": 384}},
                }
            }
        }
        info = self.store.get_collection_info("docs_v1")
        self.assertEqual(info.name, "docs_v1")
        self.assertEqual(info.dimension, 384)
        self.assertEqual(info.metadata, {"env": "green"})

        self.store.delete_collection("docs_v1")
        self.mock_client.indices.delete.assert_called_once_with(index="docs_v1")

    def test_named_vectors_create_upsert_and_search(self) -> None:
        self.store.create_collection(
            "docs_mm",
            vector_size=512,
            named_vectors={"text": 384, "image": 512},
        )
        body = self.mock_client.indices.create.call_args.kwargs["body"]
        self.assertEqual(body["mappings"]["properties"]["text"]["dimension"], 384)
        self.assertEqual(body["mappings"]["properties"]["image"]["dimension"], 512)

        self.store.upsert_points(
            "docs_mm",
            [
                VectorPoint(
                    id="p1",
                    vector={"text": [0.1, 0.2], "image": [0.3, 0.4]},
                    payload={"doc_id": "d1", "text": "hello"},
                )
            ],
        )
        index_call = self.mock_client.index.call_args
        self.assertEqual(index_call.kwargs["index"], "docs_mm")
        self.assertEqual(index_call.kwargs["id"], "p1")
        self.assertEqual(index_call.kwargs["body"]["image"], [0.3, 0.4])

        self.mock_client.search.return_value = {
            "hits": {
                "hits": [
                    {
                        "_id": "p1",
                        "_score": 0.92,
                        "_source": {"doc_id": "d1", "image": [0.3, 0.4]},
                    }
                ]
            }
        }
        hits = self.store.search("docs_mm", [0.3, 0.4], limit=3, vector_name="image")
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].id, "p1")
        self.assertAlmostEqual(hits[0].score, 0.92)
        self.assertEqual(hits[0].payload, {"doc_id": "d1"})

    def test_atomic_alias_swap_and_listing(self) -> None:
        self.store.swap_alias(
            "prod_rag", target_collection="docs_v2", current_collection="docs_v1"
        )
        self.mock_client.indices.update_aliases.assert_called_once_with(
            body={
                "actions": [
                    {"remove": {"index": "docs_v1", "alias": "prod_rag"}},
                    {"add": {"index": "docs_v2", "alias": "prod_rag"}},
                ]
            }
        )

        self.mock_client.indices.get_alias.return_value = {
            "docs_v2": {"aliases": {"prod_rag": {}}},
        }
        self.assertEqual(self.store.list_aliases(), {"prod_rag": "docs_v2"})
        self.assertEqual(self.store.resolve_alias("prod_rag"), "docs_v2")

        self.store.delete_alias("prod_rag")
        self.assertEqual(
            self.mock_client.indices.update_aliases.call_args.kwargs["body"],
            {"actions": [{"remove": {"index": "docs_v2", "alias": "prod_rag"}}]},
        )

    def test_missing_extra_raises_runtime_error(self) -> None:
        with patch.dict("sys.modules", {"opensearchpy": None}):
            with self.assertRaises(RuntimeError) as ctx:
                OpenSearchVectorStore(config=OpenSearchConfig())
            self.assertIn("pip install 'vectorgate[opensearch]'", str(ctx.exception))

    def test_partial_basic_auth_raises_secret_free_error(self) -> None:
        fake_mod = SimpleNamespace(OpenSearch=MagicMock())
        with patch.dict("sys.modules", {"opensearchpy": fake_mod}):
            with self.assertRaises(ValueError) as ctx:
                OpenSearchVectorStore(
                    config=OpenSearchConfig(
                        username=None,
                        password=SecretStr("super-secret-password"),
                    )
                )
            self.assertNotIn("super-secret-password", str(ctx.exception))


class TestChromaVectorStore(TestCase):
    def setUp(self) -> None:
        self.mock_client = MagicMock()
        self.mock_collection = MagicMock()
        self.mock_collection.metadata = {
            "hnsw:space": "cosine",
            "vectorgate_dimension": 384,
        }
        self.mock_client.get_collection.return_value = self.mock_collection
        self.store = ChromaVectorStore(client=self.mock_client)

    def test_protocol_and_capabilities(self) -> None:
        self.assertIsInstance(self.store, VectorStoreProvider)
        self.assertEqual(self.store.provider_name, "chroma")
        self.assertFalse(self.store.capabilities.native_aliases)
        self.assertTrue(self.store.capabilities.cross_dimension_aliases)
        self.assertFalse(self.store.capabilities.named_vectors)
        self.assertTrue(self.store.capabilities.editable_metadata)

    def test_list_collections_handles_strings_and_objects(self) -> None:
        self.mock_client.list_collections.return_value = [
            "docs_v1",
            SimpleNamespace(name="docs_v2"),
        ]
        self.assertEqual(self.store.list_collections(), ["docs_v1", "docs_v2"])
        self.assertTrue(self.store.collection_exists("docs_v1"))
        self.assertFalse(self.store.collection_exists("docs_v3"))

    def test_create_upsert_search_and_named_vectors_guard(self) -> None:
        with self.assertRaises(ValueError):
            self.store.create_collection(
                "docs_mm", vector_size=384, named_vectors={"text": 384}
            )

        self.store.create_collection("docs_v1", vector_size=384)
        self.mock_client.create_collection.assert_called_once_with(
            name="docs_v1",
            metadata={"hnsw:space": "cosine", "vectorgate_dimension": 384},
        )

        info = self.store.get_collection_info("docs_v1")
        self.assertEqual(info.dimension, 384)

        self.store.upsert_points(
            "docs_v1",
            [
                VectorPoint(
                    id="p1",
                    vector=[0.5, 0.5],
                    payload={"doc_id": "d1", "text": "hello"},
                )
            ],
        )
        self.mock_collection.upsert.assert_called_once_with(
            ids=["p1"],
            embeddings=[[0.5, 0.5]],
            metadatas=[{"doc_id": "d1", "text": "hello"}],
            documents=["hello"],
        )

        self.mock_collection.query.return_value = {
            "ids": [["p1"]],
            "distances": [[0.15]],
            "metadatas": [[{"doc_id": "d1", "text": "hello"}]],
        }
        hits = self.store.search("docs_v1", [0.5, 0.5], limit=2)
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].id, "p1")
        self.assertAlmostEqual(hits[0].score, 0.85)
        self.assertEqual(hits[0].payload["doc_id"], "d1")

        with self.assertRaises(ValueError):
            self.store.search("docs_v1", [0.5, 0.5], limit=2, vector_name="text")

    def test_control_plane_alias_behavior(self) -> None:
        self.assertIsNone(self.store.resolve_alias("prod_rag"))
        self.assertEqual(self.store.list_aliases(), {})
        with self.assertRaises(NotImplementedError) as ctx:
            self.store.swap_alias("prod_rag", target_collection="docs_v1")
        self.assertIn("control-plane", str(ctx.exception))
        with self.assertRaises(NotImplementedError):
            self.store.delete_alias("prod_rag")

    def test_missing_extra_raises_runtime_error(self) -> None:
        with patch.dict("sys.modules", {"chromadb": None}):
            with self.assertRaises(RuntimeError) as ctx:
                ChromaVectorStore(config=ChromaConfig(mode="ephemeral"))
            self.assertIn("pip install 'vectorgate[chroma]'", str(ctx.exception))


class TestPineconeVectorStore(TestCase):
    def setUp(self) -> None:
        self.mock_index = MagicMock()
        self.mock_index.describe_index_stats.return_value = {
            "dimension": 384,
            "namespaces": {
                "docs_v1": {"vector_count": 10},
                ALIAS_NAMESPACE: {"vector_count": 1},
            },
        }
        self.store = PineconeVectorStore(index=self.mock_index)

    def test_protocol_and_capabilities(self) -> None:
        self.assertIsInstance(self.store, VectorStoreProvider)
        self.assertEqual(self.store.provider_name, "pinecone")
        self.assertTrue(self.store.capabilities.native_aliases)
        self.assertFalse(self.store.capabilities.cross_dimension_aliases)
        self.assertFalse(self.store.capabilities.named_vectors)
        self.assertFalse(self.store.capabilities.editable_metadata)

    def test_collection_crud_and_fixed_dimension_constraint(self) -> None:
        self.assertEqual(self.store.list_collections(), ["docs_v1"])
        self.assertTrue(self.store.collection_exists("docs_v1"))

        with self.assertRaises(ValueError):
            self.store.create_collection(
                "docs_mm", vector_size=384, named_vectors={"text": 384}
            )

        with self.assertRaises(ValueError) as ctx:
            self.store.create_collection("docs_v2", vector_size=768)
        self.assertIn("384", str(ctx.exception))
        self.assertIn("768", str(ctx.exception))

        self.store.create_collection("docs_v2", vector_size=384)
        self.assertIn("docs_v2", self.store.list_collections())
        self.assertEqual(self.store.get_collection_info("docs_v2").dimension, 384)

        self.store.delete_collection("docs_v2")
        self.mock_index.delete.assert_called_once_with(
            delete_all=True, namespace="docs_v2"
        )

    def test_upsert_and_search(self) -> None:
        self.store.upsert_points(
            "docs_v1",
            [VectorPoint(id="p1", vector=[0.1, 0.2], payload={"doc_id": "d1"})],
        )
        self.mock_index.upsert.assert_called_once_with(
            vectors=[{"id": "p1", "values": [0.1, 0.2], "metadata": {"doc_id": "d1"}}],
            namespace="docs_v1",
        )

        self.mock_index.query.return_value = {
            "matches": [{"id": "p1", "score": 0.95, "metadata": {"doc_id": "d1"}}]
        }
        hits = self.store.search("docs_v1", [0.1, 0.2], limit=3)
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].id, "p1")
        self.assertAlmostEqual(hits[0].score, 0.95)
        self.assertEqual(hits[0].payload, {"doc_id": "d1"})

    def test_namespace_alias_swap_and_cross_dimension_guard(self) -> None:
        self.store.create_collection("docs_v1", vector_size=384)
        self.store.create_collection("docs_v2", vector_size=384)
        self.store.swap_alias(
            "prod_rag", target_collection="docs_v2", current_collection="docs_v1"
        )
        self.assertEqual(self.store.resolve_alias("prod_rag"), "docs_v2")
        self.assertEqual(self.store.list_aliases(), {"prod_rag": "docs_v2"})

        self.store._collection_dimensions["docs_v3_768"] = 768
        with self.assertRaises(ValueError) as ctx:
            self.store.swap_alias(
                "prod_rag",
                target_collection="docs_v3_768",
                current_collection="docs_v2",
            )
        self.assertIn("cross-dimension", str(ctx.exception))

        self.store.delete_alias("prod_rag")
        self.assertIsNone(self.store.resolve_alias("prod_rag"))

    def test_missing_api_key_and_missing_extra(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            PineconeVectorStore(config=PineconeConfig(api_key=None))
        self.assertIn("PINECONE_API_KEY", str(ctx.exception))

        with patch.dict("sys.modules", {"pinecone": None}):
            with self.assertRaises(RuntimeError) as ctx:
                PineconeVectorStore(
                    config=PineconeConfig(api_key=SecretStr("pcsk_secret_value"))
                )
            self.assertIn("pip install 'vectorgate[pinecone]'", str(ctx.exception))
            self.assertNotIn("pcsk_secret_value", str(ctx.exception))
