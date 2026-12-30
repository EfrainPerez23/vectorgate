from collections.abc import Sequence
from json import dumps, loads
from re import Pattern
from re import compile as compile_regex
from typing import Any, Final

from vectorgate.config.models.pgvector_config import PgVectorConfig
from vectorgate.vectorstores.models.collection_info import CollectionInfo
from vectorgate.vectorstores.models.vector_point import VectorPoint
from vectorgate.vectorstores.models.vector_search_hit import VectorSearchHit
from vectorgate.vectorstores.models.vector_store_capabilities import (
    VectorStoreCapabilities,
)

PGVECTOR_PROVIDER_NAME: Final[str] = "pgvector"
PGVECTOR_CAPABILITIES: Final[VectorStoreCapabilities] = VectorStoreCapabilities(
    native_aliases=True,
    cross_dimension_aliases=True,
    named_vectors=False,
    editable_metadata=False,
)
_IDENTIFIER_PATTERN: Final[Pattern[str]] = compile_regex(r"^[A-Za-z_][A-Za-z0-9_-]*$")
_VECTOR_DIM_PATTERN: Final[Pattern[str]] = compile_regex(r"vector\((\d+)\)")
_ALIAS_TABLE_SUFFIX: Final[str] = "_aliases"


def _quote_identifier(identifier: str) -> str:
    if not _IDENTIFIER_PATTERN.match(identifier):
        raise ValueError(
            f"Invalid PostgreSQL identifier '{identifier}'. "
            "Identifiers must start with a letter or underscore and contain only "
            "alphanumeric characters, underscores, or hyphens."
        )
    return f'"{identifier}"'


def _format_vector_literal(values: Sequence[float]) -> str:
    return f"[{','.join(str(float(value)) for value in values)}]"


class PgVectorStore:
    def __init__(
        self,
        conn: Any | None = None,
        config: PgVectorConfig | None = None,
    ) -> None:
        self._config: PgVectorConfig = config or PgVectorConfig()
        if conn is not None:
            self._conn: Any = conn
        else:
            self._conn = self._connect(self._config)

    @staticmethod
    def _connect(config: PgVectorConfig) -> Any:
        if config.dsn is None or not config.dsn.get_secret_value().strip():
            raise ValueError(
                "PgVectorStore requires a PostgreSQL DSN. "
                "Set VECTORGATE_PGVECTOR_DSN or PGVECTOR_DSN, or pass PgVectorConfig(dsn=...)."
            )
        try:
            from psycopg import connect as psycopg_connect
        except ImportError as exc:
            raise RuntimeError(
                "PostgreSQL pgvector support requires the 'pgvector' optional extra. "
                "Install it with: pip install 'vectorgate[pgvector]'"
            ) from exc

        try:
            return psycopg_connect(
                config.dsn.get_secret_value(),
                connect_timeout=config.timeout,
            )
        except Exception as exc:
            raise RuntimeError(
                "Failed to connect to PostgreSQL pgvector database. "
                "Verify VECTORGATE_PGVECTOR_DSN and database availability."
            ) from type(exc)("PostgreSQL connection error")

    @property
    def provider_name(self) -> str:
        return PGVECTOR_PROVIDER_NAME

    @property
    def capabilities(self) -> VectorStoreCapabilities:
        return PGVECTOR_CAPABILITIES

    def _prefixed_name(self, name: str) -> str:
        return f"{self._config.table_prefix}{name}"

    def _qualified_name(self, name: str) -> str:
        schema_q = _quote_identifier(self._config.schema_name)
        table_q = _quote_identifier(self._prefixed_name(name))
        return f"{schema_q}.{table_q}"

    def _alias_table_name(self) -> str:
        return f"{self._config.table_prefix}{_ALIAS_TABLE_SUFFIX}"

    def _alias_table_qualified(self) -> str:
        schema_q = _quote_identifier(self._config.schema_name)
        table_q = _quote_identifier(self._alias_table_name())
        return f"{schema_q}.{table_q}"

    def collection_exists(self, collection_name: str) -> bool:
        table_name = self._prefixed_name(collection_name)
        with self._conn.cursor() as cur:
            cur.execute(
                "SELECT 1 FROM information_schema.tables "
                "WHERE table_schema = %s AND table_name = %s AND table_type = 'BASE TABLE'",
                (self._config.schema_name, table_name),
            )
            return cur.fetchone() is not None

    def list_collections(self) -> list[str]:
        prefix = self._config.table_prefix
        alias_table = self._alias_table_name()
        with self._conn.cursor() as cur:
            cur.execute(
                "SELECT table_name FROM information_schema.tables "
                "WHERE table_schema = %s AND table_type = 'BASE TABLE' "
                "ORDER BY table_name",
                (self._config.schema_name,),
            )
            rows = cur.fetchall()

        collections: list[str] = []
        for row in rows:
            table_name = str(row[0])
            if table_name == alias_table:
                continue
            if prefix and not table_name.startswith(prefix):
                continue
            collections.append(table_name[len(prefix) :])
        return collections

    def create_collection(
        self,
        collection_name: str,
        vector_size: int,
        named_vectors: dict[str, int] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        if named_vectors:
            raise ValueError(
                "PgVectorStore does not support named_vectors "
                "(capabilities.named_vectors is False)."
            )
        if vector_size <= 0:
            raise ValueError(
                f"vector_size must be a positive integer, got {vector_size}."
            )
        qualified = self._qualified_name(collection_name)
        with self._conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
            cur.execute(
                f"CREATE TABLE IF NOT EXISTS {qualified} ("
                "id TEXT PRIMARY KEY, "
                f"embedding vector({int(vector_size)}), "
                "payload JSONB NOT NULL DEFAULT '{}'::jsonb"
                ")"
            )
        self._conn.commit()

    def delete_collection(self, collection_name: str) -> None:
        qualified = self._qualified_name(collection_name)
        with self._conn.cursor() as cur:
            cur.execute(f"DROP TABLE IF EXISTS {qualified}")
        self._conn.commit()

    def get_collection_info(self, collection_name: str) -> CollectionInfo:
        if not self.collection_exists(collection_name):
            raise ValueError(
                f"Collection '{collection_name}' does not exist in pgvector."
            )
        table_name = self._prefixed_name(collection_name)
        dimension: int | None = None
        with self._conn.cursor() as cur:
            cur.execute(
                "SELECT format_type(a.atttypid, a.atttypmod) "
                "FROM pg_attribute a "
                "JOIN pg_class c ON a.attrelid = c.oid "
                "JOIN pg_namespace n ON c.relnamespace = n.oid "
                "WHERE n.nspname = %s AND c.relname = %s AND a.attname = 'embedding'",
                (self._config.schema_name, table_name),
            )
            row = cur.fetchone()
            if row and row[0]:
                match = _VECTOR_DIM_PATTERN.search(str(row[0]))
                if match:
                    dimension = int(match.group(1))
        return CollectionInfo(name=collection_name, dimension=dimension)

    def upsert_points(
        self,
        collection_name: str,
        points: Sequence[VectorPoint],
    ) -> None:
        if not points:
            return
        qualified = self._qualified_name(collection_name)
        sql = (
            f"INSERT INTO {qualified} (id, embedding, payload) "
            "VALUES (%s, %s::vector, %s::jsonb) "
            "ON CONFLICT (id) DO UPDATE "
            "SET embedding = EXCLUDED.embedding, payload = EXCLUDED.payload"
        )
        with self._conn.cursor() as cur:
            for point in points:
                if isinstance(point.vector, dict):
                    raise ValueError(
                        "PgVectorStore does not support named vectors on points "
                        "(capabilities.named_vectors is False)."
                    )
                cur.execute(
                    sql,
                    (
                        point.id,
                        _format_vector_literal(point.vector),
                        dumps(dict(point.payload)),
                    ),
                )
        self._conn.commit()

    def search(
        self,
        collection_name: str,
        query_vector: Sequence[float],
        limit: int,
        vector_name: str | None = None,
    ) -> list[VectorSearchHit]:
        if vector_name is not None:
            raise ValueError(
                "PgVectorStore does not support named_vectors search "
                "(vector_name must be None)."
            )
        qualified = self._qualified_name(collection_name)
        vec_literal = _format_vector_literal(query_vector)
        with self._conn.cursor() as cur:
            cur.execute(
                f"SELECT id, 1 - (embedding <=> %s::vector) AS score, payload "
                f"FROM {qualified} "
                "ORDER BY embedding <=> %s::vector LIMIT %s",
                (vec_literal, vec_literal, limit),
            )
            rows = cur.fetchall()

        hits: list[VectorSearchHit] = []
        for row in rows:
            raw_payload = row[2]
            if isinstance(raw_payload, dict):
                payload = dict(raw_payload)
            elif isinstance(raw_payload, str):
                payload = dict(loads(raw_payload))
            else:
                payload = {}
            hits.append(
                VectorSearchHit(
                    id=str(row[0]),
                    score=float(row[1]),
                    payload=payload,
                )
            )
        return hits

    def swap_alias(
        self,
        alias_name: str,
        target_collection: str,
        current_collection: str | None = None,
    ) -> None:
        alias_view = self._qualified_name(alias_name)
        target_table = self._qualified_name(target_collection)
        alias_table = self._alias_table_qualified()
        with self._conn.cursor() as cur:
            cur.execute(
                f"CREATE OR REPLACE VIEW {alias_view} AS SELECT * FROM {target_table}"
            )
            cur.execute(
                f"CREATE TABLE IF NOT EXISTS {alias_table} ("
                "alias_name TEXT PRIMARY KEY, "
                "collection_name TEXT NOT NULL"
                ")"
            )
            cur.execute(
                f"INSERT INTO {alias_table} (alias_name, collection_name) "
                "VALUES (%s, %s) "
                "ON CONFLICT (alias_name) DO UPDATE "
                "SET collection_name = EXCLUDED.collection_name",
                (alias_name, target_collection),
            )
        self._conn.commit()

    def _rollback_quietly(self) -> None:
        rollback = getattr(self._conn, "rollback", None)
        if callable(rollback):
            rollback()

    def resolve_alias(self, alias_name: str) -> str | None:
        alias_table = self._alias_table_qualified()
        try:
            with self._conn.cursor() as cur:
                cur.execute(
                    f"SELECT collection_name FROM {alias_table} WHERE alias_name = %s",
                    (alias_name,),
                )
                row = cur.fetchone()
        except Exception as exc:
            if "does not exist" in str(exc).lower():
                self._rollback_quietly()
                return None
            raise RuntimeError(
                f"Failed to resolve PostgreSQL alias '{alias_name}': {type(exc).__name__}"
            ) from exc
        return str(row[0]) if row is not None else None

    def delete_alias(self, alias_name: str) -> None:
        alias_view = self._qualified_name(alias_name)
        alias_table = self._alias_table_qualified()
        with self._conn.cursor() as cur:
            cur.execute(f"DROP VIEW IF EXISTS {alias_view}")
            cur.execute(
                f"CREATE TABLE IF NOT EXISTS {alias_table} ("
                "alias_name TEXT PRIMARY KEY, "
                "collection_name TEXT NOT NULL"
                ")"
            )
            cur.execute(
                f"DELETE FROM {alias_table} WHERE alias_name = %s",
                (alias_name,),
            )
        self._conn.commit()

    def list_aliases(self) -> dict[str, str]:
        alias_table = self._alias_table_qualified()
        try:
            with self._conn.cursor() as cur:
                cur.execute(
                    f"SELECT alias_name, collection_name FROM {alias_table} "
                    "ORDER BY alias_name"
                )
                rows = cur.fetchall()
        except Exception as exc:
            if "does not exist" in str(exc).lower():
                self._rollback_quietly()
                return {}
            raise RuntimeError(
                f"Failed to list PostgreSQL aliases: {type(exc).__name__}"
            ) from exc
        return {str(row[0]): str(row[1]) for row in rows}
