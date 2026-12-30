# VectorGate — Installation Guide

Step-by-step setup instructions for installing **VectorGate** as a CLI/library in your own Python project or setting up the full local repository for development, demos, and DevSecOps workflows.

---

## 1. Prerequisites

| Requirement                          | Version                          | Notes                                                                                                               |
| :----------------------------------- | :------------------------------- | :------------------------------------------------------------------------------------------------------------------ |
| **Python**                           | `3.11` – `3.14` (`>=3.11,<3.15`) | Managed automatically if using `uv`                                                                                 |
| **`uv`** _(recommended)_             | Latest                           | Fast Python package & virtualenv manager ([install guide](https://docs.astral.sh/uv/getting-started/installation/)) |
| **Docker** or **Podman**             | Recent with Compose v2           | Required for local Qdrant (`make up`) and live integration tests                                                    |
| **`make`** _(optional)_              | GNU Make                         | Simplifies local workflows (`make up`, `make demo`, `make check-all`)                                               |
| **NVIDIA GPU + Driver** _(optional)_ | CUDA 12/13 compatible            | Only needed for GPU-accelerated FastEmbed (`--extra gpu`)                                                           |

Install `uv` if you don't have it yet:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

---

## 2. Option A — Install into an Existing Python Project (Library or CLI)

You can install VectorGate directly from GitHub into any Python `3.11+` project without cloning the repo.

### Using `uv` (recommended)

```bash
# Core install (local FastEmbed CPU + Qdrant + 12+ text/office parsers)
uv add "vectorgate @ git+https://github.com/EfrainPerez23/vectorgate.git"

# With optional extras (example: OpenAI embeddings + S3 remote state + pgvector)
uv add "vectorgate[openai,s3,pgvector] @ git+https://github.com/EfrainPerez23/vectorgate.git"
```

### Using `pip`

```bash
pip install "git+https://github.com/EfrainPerez23/vectorgate.git"

# Or with extras
pip install "vectorgate[openai,s3,pgvector] @ git+https://github.com/EfrainPerez23/vectorgate.git"
```

### Standalone Global CLI (`uv tool`)

```bash
uv tool install "git+https://github.com/EfrainPerez23/vectorgate.git"
vectorgate --help
```

---

## 3. Option B — Clone & Run Locally (Demos, Benchmarks & Contributing)

```bash
git clone https://github.com/EfrainPerez23/vectorgate.git
cd vectorgate

# 1. Install core + dev dependencies (creates .venv automatically)
uv sync

# 2. Build & start the hardened local Qdrant container (port 6333 + web dashboard)
make up

# 3. Verify linting and offline unit tests
make check

# 4. Run the full 4-phase Blue/Green WAP demo
make demo
```

> [!NOTE]
> `make up` builds [`Dockerfile.qdrant`](../Dockerfile.qdrant) with `no-new-privileges:true` and `cap_drop: ALL` (patching the Qdrant Web UI bundle so Trivy reports zero HIGH/CRITICAL CVEs while preserving `http://localhost:6333/dashboard`). The first build takes ~20–40 seconds and is cached by Docker thereafter.

---

## 4. Optional Feature Extras

Default installs stay lightweight and zero-cost (local `fastembed` + `qdrant`). Install only the optional extras you need via `uv sync --extra <name>` (or combine multiple `--extra` flags):

### Embeddings & Hardware

| Extra    | Installs                                  | Use Case                                                              |
| :------- | :---------------------------------------- | :-------------------------------------------------------------------- |
| `gpu`    | `onnxruntime-gpu` + NVIDIA CUDA libraries | Local NVIDIA CUDA acceleration (`make sync-gpu`)                      |
| `vision` | `pillow`, `rapidocr-onnxruntime`          | Local OCR & multimodal CLIP image ingestion (`.png`, `.jpg`, `.webp`) |
| `openai` | `openai`                                  | OpenAI embeddings (`OPENAI_API_KEY`)                                  |
| `google` | `google-genai`                            | Google Gemini embeddings (`GEMINI_API_KEY` / `GOOGLE_API_KEY`)        |
| `voyage` | `voyageai`                                | Voyage AI / Anthropic-recommended embeddings (`VOYAGE_API_KEY`)       |
| `ollama` | `httpx`                                   | Local Ollama embeddings (`OLLAMA_BASE_URL`)                           |

### Vector Databases

| Extra              | Installs                          | Use Case                                                       |
| :----------------- | :-------------------------------- | :------------------------------------------------------------- |
| `pgvector`         | `psycopg[binary]`, `pgvector`     | PostgreSQL + `pgvector` (`CREATE OR REPLACE VIEW` atomic swap) |
| `milvus`           | `pymilvus`                        | Milvus / Zilliz (`alter_alias` atomic swap)                    |
| `opensearch`       | `opensearch-py`                   | OpenSearch / Elasticsearch (`_aliases` atomic swap)            |
| `chroma`           | `chromadb`                        | Local embedded, persistent, or HTTP ChromaDB                   |
| `pinecone`         | `pinecone`                        | Pinecone Cloud serverless/index adapter (`PINECONE_API_KEY`)   |
| `vectorstores-all` | All 5 opt-in vector DB SDKs above | Install all vector database providers at once                  |

### Remote State & Dataset Storage Backends

| Extra         | Installs                               | Use Case                                          |
| :------------ | :------------------------------------- | :------------------------------------------------ |
| `s3`          | `boto3`                                | AWS S3, MinIO, Cloudflare R2 (`s3://bucket/key`)  |
| `gcs`         | `google-cloud-storage`                 | Google Cloud Storage (`gs://bucket/object`)       |
| `azure`       | `azure-identity`, `azure-storage-blob` | Azure Blob Storage (`az://container/blob`)        |
| `sftp`        | `paramiko`                             | Remote SSH/SFTP file servers (`sftp://host/path`) |
| `storage-all` | All 4 remote storage SDKs above        | Install all cloud & SFTP storage backends at once |

**Combining multiple extras locally:**

```bash
uv sync --extra vision --extra s3 --extra pgvector
```

---

## 5. NVIDIA GPU / CUDA Setup (Optional)

If you have an NVIDIA GPU with a working Linux/WSL2 CUDA driver (`nvidia-smi` succeeds):

```bash
# Install ONNX Runtime GPU + CUDA runtime wheels
make sync-gpu

# Confirm GPU & CUDAExecutionProvider detection
uv run vectorgate hardware
```

VectorGate defaults to `embedding.device: auto` (uses CUDA when healthy VRAM is available, guards against OOM at `85%` VRAM utilization, and falls back to CPU automatically). To force CPU on any run, export `VECTORGATE_EMBEDDING_DEVICE=cpu`.

---

## 6. Environment & Credentials Setup

1. Copy the template if you plan to connect to Qdrant Cloud or remote providers:

   ```bash
   cp .env.example .env
   ```

2. Edit `.env` with your credentials (`.env` is strictly `.gitignore`d — **never commit real secrets**).
3. Whenever you have a `.env` pointing to a remote cluster but want to target local Docker Qdrant temporarily, pass the global `--local` flag:

   ```bash
   uv run vectorgate --local status --alias prod_rag
   ```

For full YAML overlay (`VECTORGATE_CONFIG_FILES`) and environment-variable override tables, see [`guides/USAGE_AND_TROUBLESHOOTING.md`](USAGE_AND_TROUBLESHOOTING.md#2-configuration-overrides-yaml--environment-variables).

---

## 7. Contributor & DevSecOps Hooks Setup

Enable the local git `pre-commit` and `pre-push` hooks so linting, security checks, and unit tests run automatically before your code leaves your machine:

```bash
# Activate local .githooks/ (pre-commit + pre-push)
make hooks

# Run linters + security scans (zizmor, pip-audit) + offline unit tests
make check-all

# Generate a local quality & security gate report
make report
```

---

## 8. Verify Your Installation

Run these commands after setup to confirm everything is ready:

```bash
uv run vectorgate --help       # CLI entrypoint works
uv run vectorgate hardware     # CPU/GPU and ONNX Runtime check
make check                     # Ruff lint + offline unit tests pass
make test-integration          # Live Qdrant integration tests pass (requires `make up`)
```

Next step: open [`guides/USAGE_AND_TROUBLESHOOTING.md`](USAGE_AND_TROUBLESHOOTING.md) for FastAPI backend snippets, YAML/env overrides, full CLI examples, and troubleshooting.
