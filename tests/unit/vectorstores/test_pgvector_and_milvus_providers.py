from sys import modules as sys_modules
from typing import Any
from unittest import TestCase
from unittest.mock import MagicMock, patch

from pydantic import SecretStr

from vectorgate.config.models.milvus_config import MilvusConfig
from vectorgate.config.models.pgvector_config import PgVectorConfig
from vectorgate.vectorstores.models.vector_point import VectorPoint
from vectorgate.vectorstores.protocols.vector_store import VectorStoreProvider
from vectorgate.vectorstores.providers.milvus import MilvusVectorStore
from vectorgate.vectorstores.providers.pgvector import PgVectorStore


class _FakeCursor:
    def __init__(self) -> None:
        self.executed: list[tuple[str, Any]] = []
        self.fetchone_queue: list[Any] = []
        self.fetchall_queue: list[list[Any]] = []

    def __enter__(self) -> "_FakeCursor":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        return None

    def execute(self, sql: str, params: Any = None) -> None:
        self.executed.append((sql, params))

    def fetchone(self) -> Any:
        if self.fetchone_queue:
            return self.fetchone_queue.pop(0)
        return None

    def fetchall(self) -> list[Any]:
        if self.fetchall_queue:
            return self.fetchall_queue.pop(0)
        return []


class _FakePgConnection:
    def __init__(self) -> None:
        self.cursor_obj = _FakeCursor()
        self.commit_count = 0

    def cursor(self) -> _FakeCursor:
        return self.cursor_obj

    def commit(self) -> None:
        self.commit_count += 1


class TestPgVectorStore(TestCase):
    def setUp(self) -> None:
        self.conn = _FakePgConnection()
        self.config = PgVectorConfig(schema_name="public", table_prefix="vg_")
        self.store = PgVectorStore(conn=self.conn, config=self.config)

    def test_protocol_and_capabilities(self) -> None:
        self.assertIsInstance(self.store, VectorStoreProvider)
        self.assertEqual(self.store.provider_name, "pgvector")
        self.assertTrue(self.store.capabilities.native_aliases)
        self.assertTrue(self.store.capabilities.cross_dimension_aliases)
        self.assertFalse(self.store.capabilities.named_vectors)
        self.assertFalse(self.store.capabilities.editable_metadata)

    def test_create_list_exists_info_delete_collection(self) -> None:
        self.store.create_collection("docs_v1", vector_size=384)
        sql, _ = self.conn.cursor_obj.executed[-1]
        self.assertIn('CREATE TABLE IF NOT EXISTS "public"."vg_docs_v1"', sql)
        self.assertIn("embedding vector(384)", sql)
        self.assertEqual(self.conn.commit_count, 1)

        self.conn.cursor_obj.fetchone_queue.append((1,))
        self.assertTrue(self.store.collection_exists("docs_v1"))

        self.conn.cursor_obj.fetchall_queue.append(
            [("vg_docs_v1",), ("vg_docs_v2",), ("vg__aliases",), ("other_table",)]
        )
        self.assertEqual(self.store.list_collections(), ["docs_v1", "docs_v2"])

        self.conn.cursor_obj.fetchone_queue.extend([(1,), ("vector(384)",)])
        info = self.store.get_collection_info("docs_v1")
        self.assertEqual(info.name, "docs_v1")
        self.assertEqual(info.dimension, 384)

        self.store.delete_collection("docs_v1")
        drop_sql, _ = self.conn.cursor_obj.executed[-1]
        self.assertIn('DROP TABLE IF EXISTS "public"."vg_docs_v1"', drop_sql)
        self.assertEqual(self.conn.commit_count, 2)

    def test_upsert_and_search(self) -> None:
        points = [
            VectorPoint(
                id="p1",
                vector=[0.1, 0.2, 0.3],
                payload={"doc_id": "runbook-1", "text": "hello"},
            )
        ]
        self.store.upsert_points("docs_v1", points)
        upsert_sql, upsert_params = self.conn.cursor_obj.executed[-1]
        self.assertIn("ON CONFLICT (id) DO UPDATE", upsert_sql)
        self.assertEqual(upsert_params[0], "p1")
        self.assertEqual(upsert_params[1], "[0.1,0.2,0.3]")
        self.assertEqual(self.conn.commit_count, 1)

        self.conn.cursor_obj.fetchall_queue.append(
            [("p1", 0.92, {"doc_id": "runbook-1", "text": "hello"})]
        )
        hits = self.store.search("docs_v1", [0.1, 0.2, 0.3], limit=3)
        search_sql, search_params = self.conn.cursor_obj.executed[-1]
        self.assertIn("1 - (embedding <=> %s::vector) AS score", search_sql)
        self.assertIn("ORDER BY embedding <=> %s::vector LIMIT %s", search_sql)
        self.assertEqual(search_params, ("[0.1,0.2,0.3]", "[0.1,0.2,0.3]", 3))
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].id, "p1")
        self.assertAlmostEqual(hits[0].score, 0.92)
        self.assertEqual(hits[0].payload["doc_id"], "runbook-1")

    def test_atomic_view_swap_resolve_list_delete_alias(self) -> None:
        self.store.swap_alias("prod_rag", "docs_v2", current_collection="docs_v1")
        executed_sqls = [sql for sql, _ in self.conn.cursor_obj.executed]
        expected_view_sql = (
            'CREATE OR REPLACE VIEW "public"."vg_prod_rag" '
            'AS SELECT * FROM "public"."vg_docs_v2"'
        )
        self.assertTrue(any(expected_view_sql in sql for sql in executed_sqls))
        self.assertEqual(self.conn.commit_count, 1)

        self.conn.cursor_obj.fetchone_queue.append(("docs_v2",))
        self.assertEqual(self.store.resolve_alias("prod_rag"), "docs_v2")

        self.conn.cursor_obj.fetchall_queue.append([("prod_rag", "docs_v2")])
        self.assertEqual(self.store.list_aliases(), {"prod_rag": "docs_v2"})

        self.store.delete_alias("prod_rag")
        self.assertTrue(
            any(
                'DROP VIEW IF EXISTS "public"."vg_prod_rag"' in sql
                for sql, _ in self.conn.cursor_obj.executed
            )
        )
        self.assertEqual(self.conn.commit_count, 2)

    def test_named_vectors_capability_guard(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            self.store.create_collection(
                "docs_mm",
                vector_size=512,
                named_vectors={"text": 512, "image": 512},
            )
        self.assertIn("named_vectors", str(ctx.exception))

        with self.assertRaises(ValueError):
            self.store.upsert_points(
                "docs_mm",
                [VectorPoint(id="p1", vector={"text": [0.1, 0.2]}, payload={})],
            )

        with self.assertRaises(ValueError):
            self.store.search("docs_mm", [0.1, 0.2], limit=3, vector_name="text")

    def test_missing_dsn_and_missing_extra_errors_are_secret_free(self) -> None:
        with self.assertRaises(ValueError) as missing_dsn_ctx:
            PgVectorStore(config=PgVectorConfig(dsn=None))
        self.assertIn("VECTORGATE_PGVECTOR_DSN", str(missing_dsn_ctx.exception))

        secret_dsn = "postgresql://user:super_secret_pw@localhost:5432/vectorgate"
        with patch.dict(sys_modules, {"psycopg": None}):
            with self.assertRaises(RuntimeError) as extra_ctx:
                PgVectorStore(config=PgVectorConfig(dsn=SecretStr(secret_dsn)))
        self.assertIn("pip install 'vectorgate[pgvector]'", str(extra_ctx.exception))
        self.assertNotIn("super_secret_pw", str(extra_ctx.exception))

        fake_psycopg = MagicMock()
        fake_psycopg.connect.side_effect = RuntimeError(
            f"failed to connect to {secret_dsn}"
        )
        with patch.dict(sys_modules, {"psycopg": fake_psycopg}):
            with self.assertRaises(RuntimeError) as conn_ctx:
                PgVectorStore(config=PgVectorConfig(dsn=SecretStr(secret_dsn)))
        self.assertNotIn("super_secret_pw", str(conn_ctx.exception))


class TestMilvusVectorStore(TestCase):
    def setUp(self) -> None:
        self.client = MagicMock()
        self.store = MilvusVectorStore(client=self.client)

    def test_protocol_and_capabilities(self) -> None:
        self.assertIsInstance(self.store, VectorStoreProvider)
        self.assertEqual(self.store.provider_name, "milvus")
        self.assertTrue(self.store.capabilities.native_aliases)
        self.assertTrue(self.store.capabilities.cross_dimension_aliases)
        self.assertFalse(self.store.capabilities.named_vectors)
        self.assertTrue(self.store.capabilities.editable_metadata)

    def test_crud_and_collection_info(self) -> None:
        self.store.create_collection("docs_v1", vector_size=384)
        self.client.create_collection.assert_called_once_with(
            collection_name="docs_v1",
            dimension=384,
            id_type="string",
            max_length=512,
            metric_type="COSINE",
            auto_id=False,
        )

        self.client.has_collection.return_value = True
        self.assertTrue(self.store.collection_exists("docs_v1"))

        self.client.list_collections.return_value = ["docs_v1", "docs_v2"]
        self.assertEqual(self.store.list_collections(), ["docs_v1", "docs_v2"])

        self.client.describe_collection.return_value = {
            "fields": [{"name": "vector", "params": {"dim": 384}}]
        }
        info = self.store.get_collection_info("docs_v1")
        self.assertEqual(info.name, "docs_v1")
        self.assertEqual(info.dimension, 384)

        self.store.delete_collection("docs_v1")
        self.client.drop_collection.assert_called_once_with(collection_name="docs_v1")

    def test_upsert_and_search(self) -> None:
        points = [
            VectorPoint(
                id="p1",
                vector=[0.1, 0.2, 0.3],
                payload={"doc_id": "runbook-1", "text": "hello"},
            )
        ]
        self.store.upsert_points("docs_v1", points)
        self.client.upsert.assert_called_once_with(
            collection_name="docs_v1",
            data=[
                {
                    "id": "p1",
                    "vector": [0.1, 0.2, 0.3],
                    "doc_id": "runbook-1",
                    "text": "hello",
                }
            ],
        )

        self.client.search.return_value = [
            [
                {
                    "id": "p1",
                    "distance": 0.95,
                    "entity": {"doc_id": "runbook-1", "text": "hello"},
                }
            ]
        ]
        hits = self.store.search("docs_v1", [0.1, 0.2, 0.3], limit=3)
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].id, "p1")
        self.assertAlmostEqual(hits[0].score, 0.95)
        self.assertEqual(hits[0].payload["doc_id"], "runbook-1")

    def test_alias_create_alter_resolve_list_delete(self) -> None:
        self.client.describe_alias.side_effect = RuntimeError("alias not found")
        self.store.swap_alias("prod_rag", "docs_v1")
        self.client.create_alias.assert_called_once_with(
            collection_name="docs_v1",
            alias="prod_rag",
        )

        self.client.describe_alias.side_effect = None
        self.client.describe_alias.return_value = {"collection_name": "docs_v1"}
        self.assertEqual(self.store.resolve_alias("prod_rag"), "docs_v1")

        self.store.swap_alias("prod_rag", "docs_v2", current_collection="docs_v1")
        self.client.alter_alias.assert_called_once_with(
            collection_name="docs_v2",
            alias="prod_rag",
        )

        self.client.list_collections.return_value = ["docs_v2"]
        self.client.list_aliases.return_value = {"aliases": ["prod_rag"]}
        self.assertEqual(self.store.list_aliases(), {"prod_rag": "docs_v2"})

        self.store.delete_alias("prod_rag")
        self.client.drop_alias.assert_called_once_with(alias="prod_rag")

    def test_named_vectors_capability_guard(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            self.store.create_collection(
                "docs_mm",
                vector_size=512,
                named_vectors={"text": 512, "image": 512},
            )
        self.assertIn("named_vectors", str(ctx.exception))

        with self.assertRaises(ValueError):
            self.store.upsert_points(
                "docs_mm",
                [VectorPoint(id="p1", vector={"text": [0.1, 0.2]}, payload={})],
            )

        with self.assertRaises(ValueError):
            self.store.search("docs_mm", [0.1, 0.2], limit=3, vector_name="text")

    def test_missing_extra_and_secret_free_connection_errors(self) -> None:
        secret_token = "milvus_super_secret_token_999"
        cfg = MilvusConfig(
            uri="https://in01-example.api.gcp-us-west1.zillizcloud.com",
            token=SecretStr(secret_token),
        )
        with patch.dict(sys_modules, {"pymilvus": None}):
            with self.assertRaises(RuntimeError) as extra_ctx:
                MilvusVectorStore(config=cfg)
        self.assertIn("pip install 'vectorgate[milvus]'", str(extra_ctx.exception))
        self.assertNotIn(secret_token, str(extra_ctx.exception))

        fake_pymilvus = MagicMock()
        fake_pymilvus.MilvusClient.side_effect = RuntimeError(
            f"auth failed for token {secret_token}"
        )
        with patch.dict(sys_modules, {"pymilvus": fake_pymilvus}):
            with self.assertRaises(RuntimeError) as conn_ctx:
                MilvusVectorStore(config=cfg)
        self.assertNotIn(secret_token, str(conn_ctx.exception))
