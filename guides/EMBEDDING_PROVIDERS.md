# Embedding Providers Guide

VectorGate supports pluggable `EmbeddingProvider` adapters so you can evaluate and migrate between local and commercial embedding models (even across different vector dimensions) with **zero downtime** using the Blue/Green WAP pipeline.

> [!TIP]
> **Using an AI coding agent (Antigravity, Claude Code, Codex, Cursor, Gemini CLI)?**
> This repository includes an agent-agnostic skill at [`.agents/skills/add-embedding-provider/SKILL.md`](../.agents/skills/add-embedding-provider/SKILL.md) that automates adding or swapping text and multimodal embedding providers following all VectorGate coding standards, lazy-import patterns, secret masking, and offline unit tests.

---

## Supported Providers at a Glance

| Provider | `VECTORGATE_EMBEDDING_PROVIDER` | Optional Extra | Default Model | Required Env Var(s) |
| :--- | :--- | :--- | :--- | :--- |
| **FastEmbed** *(default)* | `fastembed` | *(built-in)* | `BAAI/bge-small-en-v1.5` | None (zero-cost local) |
| **OpenAI** | `openai` | `uv sync --extra openai` | `text-embedding-3-small` | `OPENAI_API_KEY` |
| **Google Gemini** | `google` | `uv sync --extra google` | `gemini-embedding-001` | `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) |
| **Voyage AI** *(Anthropic recommended)* | `voyage` | `uv sync --extra voyage` | `voyage-3-lite` | `VOYAGE_API_KEY` |
| **Ollama** *(local open-weights)* | `ollama` | `uv sync --extra ollama` | `nomic-embed-text` | Optional `OLLAMA_BASE_URL` (default `http://localhost:11434`) |

> **Note on Anthropic / Claude:** Anthropic does not offer a native embeddings API and officially recommends **Voyage AI** (`VECTORGATE_EMBEDDING_PROVIDER=voyage` with `VOYAGE_API_KEY`). Configuring `claude` or `anthropic` directly fails fast with an actionable remediation message.

---

## 1. Installing Optional Extras

Core installs (`uv sync`) stay lightweight with FastEmbed only. Install one or more provider extras as needed:

```bash
# Single provider
uv sync --extra google

# Combine with GPU support (recommended if you also use FastEmbed on CUDA)
uv sync --extra gpu --extra ollama --extra google

# Or install all optional extras at once
uv sync --all-extras
```

---

## 2. Configuring Credentials & Models (`.env` or Shell)

API keys are loaded as Pydantic `SecretStr` values and are never printed in logs or error messages.

Example `.env`:
```env
# Pick your provider
VECTORGATE_EMBEDDING_PROVIDER=google

# Optional: override the provider's default model
# VECTORGATE_EMBEDDING_MODEL=gemini-embedding-2

# Provider credentials (set only the ones you use)
OPENAI_API_KEY=sk-...
GEMINI_API_KEY=AIza...
VOYAGE_API_KEY=pa-...
OLLAMA_BASE_URL=http://localhost:11434
```

> **Tip:** If you only set `VECTORGATE_EMBEDDING_PROVIDER` without `VECTORGATE_EMBEDDING_MODEL`, VectorGate automatically picks that provider's default model instead of sending FastEmbed's `BAAI/bge-small-en-v1.5`.

---

## 3. Verifying Your Setup with `Makefile` Probes

Start Qdrant (`make up`) and run a `build` + `eval` probe against `./docs` and `./evals/golden_dataset.json`:

```bash
make probe-fastembed   # Local FastEmbed (no API keys)
make probe-ollama      # Local Ollama (requires `ollama pull nomic-embed-text`)
make probe-openai      # OpenAI (reads OPENAI_API_KEY from .env or shell)
make probe-google      # Google Gemini (reads GEMINI_API_KEY / GOOGLE_API_KEY)
make probe-voyage      # Voyage AI (reads VOYAGE_API_KEY)
```

Override the model on the fly:
```bash
VECTORGATE_EMBEDDING_MODEL=gemini-embedding-2 make probe-google
VECTORGATE_EMBEDDING_MODEL=text-embedding-3-large make probe-openai
```

---

## 4. Zero-Downtime Cross-Provider / Cross-Dimension Migration

Because VectorGate builds each version into a separate Qdrant collection (`docs_<version>`) and switches traffic via an atomic alias swap, you can migrate from e.g. FastEmbed (`384d`) to Google Gemini (`3072d`) or Ollama (`768d`) with zero downtime:

```bash
# 1. Blue (FastEmbed 384d)
vectorgate build --docs ./docs --version v1-fastembed
vectorgate eval --collection docs_v1-fastembed --dataset ./evals/golden_dataset.json
vectorgate promote --alias prod_rag --to docs_v1-fastembed

# 2. Green (Google Gemini 3072d)
VECTORGATE_EMBEDDING_PROVIDER=google vectorgate build --docs ./docs --version v2-google
VECTORGATE_EMBEDDING_PROVIDER=google vectorgate eval --collection docs_v2-google --dataset ./evals/golden_dataset.json
vectorgate promote --alias prod_rag --to docs_v2-google

# 3. Instant rollback to Blue if needed
vectorgate rollback --alias prod_rag
```

---

## 5. Adding a Custom Embedding Provider

To add a new provider (e.g., Cohere, Mistral, Bedrock, etc.):

1. Declare the optional SDK under `[project.optional-dependencies]` in `pyproject.toml`.
2. Create `src/vectorgate/embeddings/providers/<provider>.py` implementing the `EmbeddingProvider` protocol (`dimension`, `embed_documents`, `embed_query`, `embed_queries`, plus `execution_device`) with:
   - Lazy SDK import (`import_module`) and an actionable `ImportError` (`uv sync --extra <name>`).
   - Secret API key resolution via `SecretStr` / env var without leaking secrets in errors.
   - Injectable `client` in `__init__` for 100% offline unit tests.
3. Register the provider in `src/vectorgate/embeddings/constants/defaults.py` (`EMBEDDING_PROVIDERS` and `PROVIDER_DEFAULT_MODELS`), wire config fields in `src/vectorgate/embeddings/services/embedding_service.py`, and re-export in `src/vectorgate/embeddings/__init__.py`.
4. Add offline unit tests under `tests/unit/embeddings/` using injected fake clients.

For the full agent-agnostic checklist, see `.agents/skills/add-embedding-provider/SKILL.md`.

