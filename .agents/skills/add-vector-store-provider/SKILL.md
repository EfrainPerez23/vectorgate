---
name: add-vector-store-provider
description: Step-by-step workflow and coding standards for adding or swapping a VectorStoreProvider in VectorGate's vectorstores module (`src/vectorgate/vectorstores/`). Works across any AI coding agent (Antigravity, Claude Code, Codex, Cursor, Gemini CLI).
---

# Add or Swap a Vector Store Provider in VectorGate

VectorGate's vector-store layer (`src/vectorgate/vectorstores/`) follows a vertical-slice plugin architecture enabling zero-downtime Blue/Green swaps, Eval Gates, canary routing, drift sync, safe pruning, and live RAG queries across heterogeneous vector databases (`qdrant`, `pgvector`, `milvus`, `opensearch`, `chroma`, `pinecone`).

## Architecture Overview

```text
src/vectorgate/vectorstores/
├── protocols/
│   └── vector_store.py              # VectorStoreProvider protocol
├── models/
│   ├── collection_info.py           # CollectionInfo (name, dimension, named_vectors, metadata)
│   ├── vector_point.py              # VectorPoint (id, vector, payload)
│   ├── vector_search_hit.py         # VectorSearchHit (id, score, payload)
│   └── vector_store_capabilities.py # VectorStoreCapabilities (native_aliases, cross_dimension_aliases, named_vectors, editable_metadata)
├── providers/
│   ├── qdrant.py                    # QdrantVectorStore (default, atomic update_collection_aliases)
│   ├── pgvector.py                  # PgVectorStore (PostgreSQL transactional CREATE OR REPLACE VIEW)
│   ├── milvus.py                    # MilvusVectorStore (native alter_alias / create_alias)
│   ├── opensearch.py                # OpenSearchVectorStore (atomic _aliases update)
│   ├── chroma.py                    # ChromaVectorStore (control-plane alias fallback)
│   └── pinecone.py                  # PineconeVectorStore (namespace aliases, fixed-dimension index)
├── registry.py                      # DEFAULT_VECTOR_STORES
└── factory.py                       # VectorStoreFactory (create() + register())
```

## Step-by-Step Checklist

1. **Extend `VectorStoreConfig` (`src/vectorgate/config/models/`)**
   - Create a dedicated Pydantic model file (`<name>_config.py`) with `ConfigDict(frozen=True)` and `SecretStr | None = Field(default=None, ...)` for all credentials (API keys, tokens, DSNs, passwords).
   - Add the sub-config field to `src/vectorgate/config/models/vector_store_config.py`.
   - Add non-secret defaults to `src/vectorgate/defaults.yaml` under `vector_store:` and regenerate `src/vectorgate/defaults.schema.json`.
   - Map `VECTORGATE_<PROVIDER>_*` environment variables in `VectorGateConfig._apply_nested_env_overrides` (`src/vectorgate/config/models/config.py`).

2. **Add Optional Dependency Extra (`pyproject.toml`)**
   - Keep default `qdrant` installs free of non-default database SDKs.
   - Add the third-party SDK under `[project.optional-dependencies]` (and include it in `vectorstores-all`).
   - Lazy-import the SDK inside the provider (`from importlib import import_module`) and raise a clear `RuntimeError` with `pip install 'vectorgate[<extra>]'` when missing.

3. **Implement the Provider (`src/vectorgate/vectorstores/providers/<name>.py`)**
   - Implement the `VectorStoreProvider` protocol (`provider_name`, `capabilities`, `collection_exists`, `list_collections`, `create_collection`, `delete_collection`, `get_collection_info`, `upsert_points`, `search`, `resolve_alias`, `swap_alias`, `delete_alias`, `list_aliases`).
   - Declare accurate `VectorStoreCapabilities`:
     - `native_aliases`: `True` if the database natively supports atomic alias swaps; `False` to delegate alias resolution to VectorGate's control-plane state (`DeploymentService`).
     - `cross_dimension_aliases`: `False` if the backend shares a fixed-dimension index across namespaces (e.g. Pinecone).
     - `named_vectors`: `True` only if the backend supports multiple named vectors per point (multimodal CLIP).
     - `editable_metadata`: `True` if collection-level metadata can be updated.
   - Fail fast with clear, actionable, secret-free errors when an unsupported capability or missing credential is encountered.
   - Use `from <module> import <symbol>` and `Final[...]` for constants. Never use bare `raise`.

4. **Register the Provider (`src/vectorgate/vectorstores/registry.py`)**
   - Add the builder to `DEFAULT_VECTOR_STORES` and export the provider class from `src/vectorgate/vectorstores/providers/__init__.py`.

5. **Write Offline Unit Tests (`tests/unit/vectorstores/`)**
   - Group tests in `unittest.TestCase` classes using `self.assert*`.
   - Test CRUD, search, atomic/control-plane alias swap, capability guards, missing optional extra error, and secret-free missing-credential errors using mocked drivers.
   - Verify `uv run ruff check .` and `uv run pytest tests/unit/` pass with zero warnings.
