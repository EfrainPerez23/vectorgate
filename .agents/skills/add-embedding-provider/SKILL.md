---
name: add-embedding-provider
description: Step-by-step workflow and coding standards for adding or swapping a text EmbeddingProvider or multimodal/visual MultimodalEmbeddingProvider in VectorGate (`src/vectorgate/embeddings/`). Works across any AI coding agent (Antigravity, Claude Code, Codex, Cursor, Gemini CLI).
---

# Add or Swap an Embedding Provider in VectorGate (Text & Multimodal/Visual)

Follow this workflow whenever you add or swap a **text embedding provider** (e.g., Gemini, OpenAI, Voyage AI, Cohere, Ollama) or a **multimodal/visual embedding provider** (e.g., CLIP, Gemini Multimodal, Voyage Multimodal) in VectorGate.

## Quick Decision Table (Pick the Right Extension Point First)

| What does the model return? | Examples | Where it belongs |
| :--- | :--- | :--- |
| **Text vectors** (`list[float]` for text chunks & queries) | FastEmbed, Gemini `text-embedding-004`, OpenAI `text-embedding-3-*`, Voyage `voyage-3`, Ollama | `EmbeddingProvider` in `src/vectorgate/embeddings/` (this skill) |
| **Aligned image + text vectors** (`list[float]` in a shared visual-text space) | FastEmbed CLIP, Gemini Multimodal Embedding, Voyage `voyage-multimodal-3` | `MultimodalEmbeddingProvider` in `src/vectorgate/embeddings/` (this skill) |
| **Descriptive text from images** (VLM captioning / OCR) | Claude Vision (Anthropic), GPT-4o Vision, Gemini Vision, Ollama LLaVA | `DocumentParser` in `src/vectorgate/parsers/` (use `add-document-parser` skill instead) |

> **Note on Anthropic (Claude):** Anthropic does not offer a native embeddings API — their official recommendation for text and multimodal embeddings is **Voyage AI** (`voyage-3` / `voyage-multimodal-3`). If the user wants Claude Vision to *describe* diagrams into text, implement a `DocumentParser` via `add-document-parser`.

---

## Architecture Overview

Embedding providers live in `src/vectorgate/embeddings/`:

- `src/vectorgate/embeddings/protocols/embedding.py` — `EmbeddingProvider` protocol (`dimension`, `embed_documents`, `embed_queries`).
- `src/vectorgate/embeddings/protocols/multimodal.py` — `MultimodalEmbeddingProvider` protocol (`image_dimension`, `text_dimension`, `embed_images`, `embed_text_queries`).
- `src/vectorgate/embeddings/providers/` — one file per provider (e.g., `fastembed.py`, `clip_multimodal.py`, `gemini.py`, `gemini_multimodal.py`).
- `src/vectorgate/embeddings/services/embedding_service.py` — `EmbeddingProviderFactory`, `register_embedding_provider`, `get_embedding_provider`.
- `src/vectorgate/embeddings/__init__.py` — public re-exports.

---

## Step-by-Step Checklist

### 1. Declare Optional Dependencies in `pyproject.toml`
Default CPU and CI installs MUST stay lightweight with zero external API keys required.
- Add third-party SDKs under `[project.optional-dependencies]` (e.g., `gemini = ["google-genai>=1.0.0"]`, `voyage = ["voyageai>=0.3.0"]`), NOT under core `[project.dependencies]`.

### 2. Implement the Provider
Create `src/vectorgate/embeddings/providers/<provider>.py`:
- Prefer `from <module> import <symbol>` over bare `import <module>`.
- Use strict Python 3.11+ type hints and `Final[...]` (`from typing import Final`) for constants and immutable variables.
- **Never use bare `raise` statements** or raise exceptions without a clear, actionable, user-facing custom error message.
- **Lazy-import** optional SDKs inside `_get_backend()` / `_get_client()` and wrap `ImportError` with an actionable install command (e.g., `uv sync --extra <name>`).
- **Never hardcode API keys.** Read credentials from environment variables (e.g., `GEMINI_API_KEY`, `VOYAGE_API_KEY`) and raise a clear `RuntimeError` naming the exact env var if missing.
- **Accept an injectable backend/client** in `__init__` (e.g., `client: ... | None = None`) so unit tests run 100% offline with zero network calls.
- Implement the matching protocol:
  - **Text:** `dimension`, `embed_documents(texts)`, `embed_queries(queries)`
  - **Multimodal:** `image_dimension`, `text_dimension`, `embed_images(image_paths)`, `embed_text_queries(queries)`

### 3. Register & Export the Provider
1. Export the new class in `src/vectorgate/embeddings/__init__.py`.
2. For **text providers**, register the provider key in `src/vectorgate/embeddings/services/embedding_service.py` via `register_embedding_provider("<name>", ...)`.
3. For **multimodal providers**, wire selection in `IndexingService._get_multimodal_provider()` and `EvaluationService._get_multimodal_provider()` (or a shared `get_multimodal_embedding_provider(config)` factory) based on `config.multimodal`.

### 4. Update Centralized Config & Schema (if adding new config fields)
1. Update `src/vectorgate/config/models/embedding_config.py` or `src/vectorgate/config/models/multimodal_config.py` and `src/vectorgate/defaults.yaml` (plus env-var overrides in `src/vectorgate/config/models/config.py`).
2. Regenerate `src/vectorgate/defaults.schema.json`:
   ```bash
   .venv/bin/python -c "
   from json import dumps
   from pathlib import Path
   from vectorgate.config import VectorGateConfig
   schema = VectorGateConfig.model_json_schema(by_alias=False)
   Path('src/vectorgate/defaults.schema.json').write_text(dumps(schema, indent=2) + '\n', encoding='utf-8')
   "
   ```

### 5. Write Offline Unit Tests (`unittest.TestCase`)
In `tests/unit/embeddings/test_service.py`:
- Test successful embedding generation (`embed_documents`/`embed_queries` or `embed_images`/`embed_text_queries`) and `dimension` using an injected fake client/backend.
- Test missing optional extra (`ImportError` → actionable install message).
- Test missing API key env var (actionable error naming the env var).

### 6. Verify Definition of Done
```bash
.venv/bin/ruff check .
.venv/bin/pytest tests/unit
```
All checks and tests must pass with zero warnings and zero external network calls.

