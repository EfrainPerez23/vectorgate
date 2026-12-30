---
name: add-storage-backend
description: Step-by-step workflow and coding standards for adding or swapping a StorageBackend in VectorGate's storage module (`src/vectorgate/storage/`). Works across any AI coding agent (Antigravity, Claude Code, Codex, Cursor, Gemini CLI).
---

# Add or Swap a Storage Backend in VectorGate

VectorGate's storage layer (`src/vectorgate/storage/`) follows a vertical-slice plugin architecture for persisting release state (`JsonStateStore`) and reading golden evaluation datasets (`EvaluationService`) across local and remote backends (`local`, `s3`, `gcs`, `azure`, `sftp`).

## Architecture Overview

```text
src/vectorgate/storage/
├── protocols/
│   └── storage_backend.py   # StorageBackend protocol (read_text, write_text, exists)
├── providers/
│   ├── local.py             # LocalStorageBackend (zero-cost default, atomic temp+replace)
│   ├── s3.py                # S3StorageBackend (s3://, optional endpoint_url for MinIO/R2)
│   ├── gcs.py               # GcsStorageBackend (gs://)
│   ├── azure.py             # AzureStorageBackend (az://)
│   └── sftp.py              # SftpStorageBackend (sftp://, atomic temp upload + posix_rename)
├── registry.py              # DEFAULT_STORAGE_BACKENDS & DEFAULT_SCHEME_TO_BACKEND
├── factory.py               # StorageBackendFactory (URI auto-detection + register())
└── services/
    └── json_store.py        # JsonStateStore (delegates to StorageBackend)
```

## Step-by-Step Checklist

1. **Extend `StorageConfig` (`src/vectorgate/config/models/storage_config.py`)**
   - Add any backend-specific settings (use `SecretStr | None = Field(default=None, ...)` for credentials so secrets are never leaked in `repr()` or logs).
   - Add non-secret defaults to `src/vectorgate/defaults.yaml` under `storage:`.
   - Map `VECTORGATE_STORAGE_*` environment variables in `VectorGateConfig._apply_nested_env_overrides` (`src/vectorgate/config/models/config.py`).

2. **Add Optional Dependency Extra (`pyproject.toml`)**
   - Keep zero-cost local execution free of cloud SDKs.
   - Add the third-party SDK under `[project.optional-dependencies]` (and include it in `storage-all`).
   - Lazy-import the SDK via `from importlib import import_module` inside the backend and raise a clear `RuntimeError` with the exact install command (`pip install 'vectorgate[<extra>]'`) when missing.

3. **Implement the Backend (`src/vectorgate/storage/providers/<name>.py`)**
   - Implement `read_text(location: str, encoding: str = DEFAULT_ENCODING) -> str`, `write_text(location: str, content: str, encoding: str = DEFAULT_ENCODING) -> None`, and `exists(location: str) -> bool`.
   - Use `from <module> import <symbol>` and `Final[...]` for constants/immutable fields.
   - Never include secret values in exception messages.
   - Prefer atomic write semantics (temp file + rename) wherever the protocol supports it.

4. **Register the Backend (`src/vectorgate/storage/registry.py` & `__init__.py`)**
   - Add the builder to `DEFAULT_STORAGE_BACKENDS` and its URI scheme(s) to `DEFAULT_SCHEME_TO_BACKEND`.
   - Export the backend class from `src/vectorgate/storage/providers/__init__.py` and `src/vectorgate/storage/__init__.py`.

5. **Write Offline Unit Tests (`tests/unit/storage/`)**
   - Group tests in `unittest.TestCase` classes using `self.assert*`.
   - Stub the third-party SDK via `unittest.mock.patch(..., import_module)` to test read/write/exists round-trips, missing-SDK error messages, and secret-free error handling without network calls.
   - Verify `ruff check .` and `uv run pytest tests/unit/` pass with zero warnings.
