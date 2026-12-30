from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import MagicMock

from qdrant_client.models import CreateAliasOperation, DeleteAliasOperation

from vectorgate.vectorstores.models.vector_point import VectorPoint
from vectorgate.vectorstores.providers.qdrant import QdrantVectorStore


class TestQdrantVectorStore(TestCase):
    def test_qdrant_provider_crud_search_named_vectors_and_atomic_alias_swap(
        self,
    ) -> None:
        mock_client = MagicMock()
        mock_client.collection_exists.return_value = True
        mock_client.get_collections.return_value = SimpleNamespace(
            collections=[
                SimpleNamespace(name="docs_v1"),
                SimpleNamespace(name="docs_v2"),
            ]
        )
        mock_client.get_aliases.return_value = SimpleNamespace(
            aliases=[SimpleNamespace(alias_name="prod_rag", collection_name="docs_v1")]
        )
        mock_client.query_points.return_value = SimpleNamespace(
            points=[
                SimpleNamespace(
                    id="pt-1", score=0.95, payload={"doc_id": "runbook-1", "text": "ok"}
                )
            ]
        )

        store = QdrantVectorStore(client=mock_client)
        self.assertEqual(store.provider_name, "qdrant")
        self.assertTrue(store.capabilities.native_aliases)
        self.assertTrue(store.capabilities.cross_dimension_aliases)
        self.assertTrue(store.capabilities.named_vectors)

        store.create_collection(
            "docs_v2", vector_size=384, named_vectors={"text": 512, "image": 512}
        )
        mock_client.create_collection.assert_called_once()

        store.upsert_points(
            "docs_v2",
            [
                VectorPoint(
                    id="pt-1", vector=[0.1, 0.2], payload={"doc_id": "runbook-1"}
                )
            ],
        )
        mock_client.upsert.assert_called_once()

        hits = store.search("docs_v2", [0.1, 0.2], limit=3, vector_name="text")
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].payload["doc_id"], "runbook-1")
        self.assertEqual(mock_client.query_points.call_args.kwargs["using"], "text")

        self.assertEqual(store.resolve_alias("prod_rag"), "docs_v1")
        store.swap_alias(
            "prod_rag", target_collection="docs_v2", current_collection="docs_v1"
        )
        ops = mock_client.update_collection_aliases.call_args.kwargs[
            "change_aliases_operations"
        ]
        self.assertEqual(len(ops), 2)
        self.assertIsInstance(ops[0], DeleteAliasOperation)
        self.assertIsInstance(ops[1], CreateAliasOperation)
