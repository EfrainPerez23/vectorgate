# VectorGate — Production Usage, Configuration & Troubleshooting Guide

Practical cookbook for embedding **VectorGate** into a Python backend, overriding defaults via YAML files or environment variables, operating every CLI command, and diagnosing common issues.

---

## Table of Contents

1. [Backend Integration (Python & FastAPI)](#1-backend-integration-python--fastapi)
2. [Configuration Overrides (YAML & Environment Variables)](#2-configuration-overrides-yaml--environment-variables)
3. [Complete CLI Command Reference](#3-complete-cli-command-reference)
4. [CI/CD Integration (GitHub Actions)](#4-cicd-integration-github-actions)
5. [Troubleshooting](#5-troubleshooting)

---

## 1. Backend Integration (Python & FastAPI)

### 1.1 Zero-Downtime RAG Query Endpoint (with Canary & Drift Sync)

Your application never hardcodes `docs_v1` or `docs_v2`. It routes every query through `DeploymentService` + `TrafficRouter` + `VectorStoreFactory`, so atomic promotions, `80/20` canary splits, emergency rollbacks, and out-of-band Qdrant Dashboard edits take effect **with zero server restarts**.

```python
from pathlib import Path
from typing import Final

from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel

from vectorgate.config import VectorGateConfig, load_config
from vectorgate.deployment import DeploymentService, TrafficRouter
from vectorgate.embeddings import EmbeddingProvider, get_embedding_provider
from vectorgate.vectorstores import VectorStoreFactory, VectorStoreProvider

# Load defaults.yaml + optional YAML overlay + environment variables
config: Final[VectorGateConfig] = load_config(Path("vectorgate.prod.yaml"))
vector_store: Final[VectorStoreProvider] = VectorStoreFactory(config=config).create()
embedder: Final[EmbeddingProvider] = get_embedding_provider(config)
deployment: Final[DeploymentService] = DeploymentService(
    vector_store=vector_store,
    config=config,
)
router: Final[TrafficRouter] = TrafficRouter()

app: Final[FastAPI] = FastAPI(title="Production RAG Service")


class SearchRequest(BaseModel):
    query: str
    alias: str = "prod_rag"
    top_k: int = 5
    routing_key: str | None = None  # Optional user/session ID for sticky canary routing


@app.post("/search")
def search(req: SearchRequest, response: Response) -> dict[str, object]:
    status = deployment.get_status(alias_name=req.alias)
    if status.active_collection is None and not status.traffic_weights:
        raise HTTPException(
            status_code=404,
            detail=f"Alias '{req.alias}' is not assigned to any collection.",
        )

    # Select target collection (100% pure alias when no canary weights are configured)
    decision = router.select_collection(
        alias_name=req.alias,
        active_collection=status.active_collection,
        traffic_weights=status.traffic_weights,
        routing_key=req.routing_key,
    )

    query_vector = embedder.embed_queries([req.query])[0]
    hits = vector_store.search(
        collection_name=decision.selected_collection,
        query_vector=query_vector,
        limit=req.top_k,
    )

    # Expose routing observability headers for DevOps / load balancers
    response.headers["X-VectorGate-Collection"] = decision.selected_collection
    response.headers["X-VectorGate-Routing-Mode"] = decision.routing_mode

    return {
        "collection": decision.selected_collection,
        "routing_mode": decision.routing_mode,
        "results": [
            {
                "doc_id": hit.payload.get("doc_id"),
                "source": hit.payload.get("source"),
                "score": hit.score,
                "text": hit.payload.get("text"),
            }
            for hit in hits
        ],
    }
```

> [!TIP]
> For a full reference implementation including TTL-throttled bidirectional drift reconciliation, `/compare` side-by-side diffs, and 1-click emergency control-plane endpoints, see [`examples/rag_api/`](../examples/rag_api/).

---

### 1.2 Running the Full Write-Audit-Publish Pipeline in Python

You can also orchestrate `build -> eval -> traffic -> promote -> rollback` directly from background jobs (Airflow, Dagster, Prefect, Temporal, or FastAPI background tasks):

```python
from pathlib import Path
from typing import Final

from vectorgate.config import load_config
from vectorgate.deployment import DeploymentService
from vectorgate.evaluation import EvaluationService
from vectorgate.indexing import IndexingService

cfg = load_config()
alias: Final[str] = "prod_rag"
version: Final[str] = "v2"
collection: Final[str] = f"{cfg.indexer.collection_prefix}{version}"

# 1. WRITE — build isolated Green collection without touching Blue
build_summary = IndexingService(config=cfg).build(
    docs_dir=Path("./docs"),
    version=version,
)
print(f"Indexed {build_summary.total_chunks} chunks into {build_summary.collection_name}")

# 2. AUDIT — run deterministic Eval Gate (supports local paths or s3://, gs://, az://, sftp://)
report, record = EvaluationService(config=cfg).run_eval_gate(
    collection_name=collection,
    dataset_path="./evals/golden_dataset.json",
    k=3,
    min_recall=0.80,
)
if not record.passed:
    raise RuntimeError(
        f"Eval Gate blocked release: Recall@3={record.recall:.3f}, MRR={record.mrr:.3f}"
    )

# 3. PUBLISH — optional 80/20 canary first, then atomic 100% promotion
deploy = DeploymentService(config=cfg)
deploy.set_traffic(alias_name=alias, weights={"docs_v1": 80, collection: 20})
promo = deploy.promote(alias_name=alias, target_collection=collection)
print(f"Promoted {promo.target_collection} in {promo.swap_duration_ms:.2f} ms")

# Emergency instant recovery (reverts to previous_collection in one atomic call)
# deploy.rollback(alias_name=alias)
```

---

## 2. Configuration Overrides (YAML & Environment Variables)

VectorGate uses `pydantic-settings` with strict precedence (highest wins):

```text
1. Explicit Python constructor args (init_settings)
2. Environment variables (VECTORGATE_*, QDRANT_*, OPENAI_API_KEY, etc.)
3. Local .env file (auto-loaded unless --local CLI flag is passed)
4. Custom YAML overlays via VECTORGATE_CONFIG_FILES or load_config(Path(...))
5. Built-in defaults: src/vectorgate/defaults.yaml
```

### 2.1 Overriding via Custom YAML Overlay File

Create a partial YAML file (only include keys you want to override; everything else inherits from [`src/vectorgate/defaults.yaml`](../src/vectorgate/defaults.yaml)):

```yaml
# vectorgate.prod.yaml
# yaml-language-server: $schema=./src/vectorgate/defaults.schema.json

timezone: America/Panama

indexer:
  chunk_size: 700
  overlap: 80
  upsert_batch_size: 512

evaluation:
  top_k: 5
  min_recall: 0.85

deployment:
  prune_keep: 3
  drift_refresh_ttl_seconds: 5.0

embedding:
  provider: fastembed          # fastembed | openai | google | voyage | ollama
  model: BAAI/bge-small-en-v1.5
  device: auto                 # auto | cpu | gpu
  gpu_max_memory: 0.85

vector_store:
  provider: qdrant             # qdrant | pgvector | milvus | opensearch | chroma | pinecone
  pgvector:
    schema_name: public
    table_prefix: vg_

storage:
  backend: s3                  # local | s3 | gcs | azure | sftp
  state_path: s3://my-mlops-bucket/vectorgate/prod/state.json
  s3:
    region: us-east-1
    # endpoint_url: http://localhost:9000   # Uncomment for MinIO / Cloudflare R2
```

**Activate your YAML overlay from CLI (supports comma-separated layers, last file wins):**

```bash
export VECTORGATE_CONFIG_FILES="./vectorgate.base.yaml,./vectorgate.prod.yaml"
uv run vectorgate status --alias prod_rag
```

**Or load it explicitly in Python:**

```python
from pathlib import Path
from vectorgate.config import load_config

cfg = load_config([Path("vectorgate.base.yaml"), Path("vectorgate.prod.yaml")])
```

> [!WARNING]
> **Never commit API keys, passwords, or connection strings into YAML files.** Keep all secrets in environment variables or a secret manager; VectorGate masks secret fields via Pydantic `SecretStr`.

---

### 2.2 Overriding via Environment Variables

#### Core, Qdrant & Config Files

| Variable | Overrides | Example |
| :--- | :--- | :--- |
| `VECTORGATE_CONFIG_FILES` | Comma-separated YAML overlays | `./vectorgate.prod.yaml` |
| `VECTORGATE_ENCODING` | `encoding` | `utf-8` |
| `VECTORGATE_TIMEZONE` | `timezone` | `UTC`, `America/Panama` |
| `QDRANT_URL` | `qdrant.url` | `https://xxx.aws.cloud.qdrant.io:6333` |
| `QDRANT_API_KEY` | `qdrant.api_key` (`SecretStr`) | `<qdrant-cloud-key>` |
| `QDRANT_TIMEOUT` | `qdrant.timeout` | `60` |

#### Embeddings, GPU & Multimodal

| Variable | Overrides | Example |
| :--- | :--- | :--- |
| `VECTORGATE_EMBEDDING_PROVIDER` | `embedding.provider` | `fastembed`, `openai`, `google`, `voyage`, `ollama` |
| `VECTORGATE_EMBEDDING_MODEL` | `embedding.model` | `text-embedding-3-small`, `nomic-embed-text` |
| `VECTORGATE_EMBEDDING_DEVICE` | `embedding.device` | `auto`, `cpu`, `gpu` |
| `VECTORGATE_EMBEDDING_BATCH_SIZE` | `embedding.batch_size` | `256` |
| `VECTORGATE_EMBEDDING_CUDA_DEVICE_IDS` | `embedding.cuda_device_ids` | `0` or `0,1` |
| `VECTORGATE_EMBEDDING_GPU_MAX_MEMORY` | `embedding.gpu_max_memory` | `0.85` |
| `VECTORGATE_EMBEDDING_ALLOW_LOW_VRAM` | `embedding.allow_low_vram` | `true` |
| `OPENAI_API_KEY` | `embedding.openai_api_key` | `sk-...` |
| `GEMINI_API_KEY` / `GOOGLE_API_KEY` | `embedding.google_api_key` | `AIza...` |
| `VOYAGE_API_KEY` | `embedding.voyage_api_key` | `pa-...` |
| `OLLAMA_BASE_URL` | `embedding.ollama_base_url` | `http://localhost:11434` |
| `VECTORGATE_MULTIMODAL_ENABLED` | `multimodal.enabled` | `true` |
| `VECTORGATE_REPORTS_ENABLED` | `reports.enabled` | `true` / `false` |
| `VECTORGATE_REPORTS_DIR` | `reports.output_dir` | `.vectorgate/reports` |

#### Vector Databases (`VECTORGATE_VECTOR_STORE_PROVIDER`)

| Provider | Install Extra | Key Environment Variables |
| :--- | :--- | :--- |
| `qdrant` *(default)* | *(core)* | `QDRANT_URL`, `QDRANT_API_KEY`, `QDRANT_TIMEOUT` |
| `pgvector` | `uv sync --extra pgvector` | `VECTORGATE_VECTOR_STORE_PROVIDER=pgvector`, `PGVECTOR_DSN` (or `VECTORGATE_PGVECTOR_DSN`), `VECTORGATE_PGVECTOR_SCHEMA`, `VECTORGATE_PGVECTOR_TABLE_PREFIX` |
| `milvus` | `uv sync --extra milvus` | `VECTORGATE_VECTOR_STORE_PROVIDER=milvus`, `MILVUS_URI`, `MILVUS_TOKEN`, `VECTORGATE_MILVUS_DB_NAME` |
| `opensearch` | `uv sync --extra opensearch` | `VECTORGATE_VECTOR_STORE_PROVIDER=opensearch`, `VECTORGATE_OPENSEARCH_HOSTS` (comma-separated), `VECTORGATE_OPENSEARCH_USERNAME`, `VECTORGATE_OPENSEARCH_PASSWORD`, `VECTORGATE_OPENSEARCH_API_KEY`, `VECTORGATE_OPENSEARCH_VERIFY_CERTS` |
| `chroma` | `uv sync --extra chroma` | `VECTORGATE_VECTOR_STORE_PROVIDER=chroma`, `VECTORGATE_CHROMA_MODE` (`ephemeral`/`persistent`/`http`), `VECTORGATE_CHROMA_PERSIST_DIRECTORY`, `VECTORGATE_CHROMA_HOST`, `VECTORGATE_CHROMA_PORT`, `VECTORGATE_CHROMA_AUTH_TOKEN` |
| `pinecone` | `uv sync --extra pinecone` | `VECTORGATE_VECTOR_STORE_PROVIDER=pinecone`, `PINECONE_API_KEY`, `VECTORGATE_PINECONE_INDEX_NAME`, `VECTORGATE_PINECONE_HOST`, `VECTORGATE_PINECONE_CLOUD`, `VECTORGATE_PINECONE_REGION` |

#### Remote State & Dataset Storage (`VECTORGATE_STORAGE_BACKEND`)

| Backend | Install Extra | Key Environment Variables |
| :--- | :--- | :--- |
| `local` *(default)* | *(core)* | `VECTORGATE_STATE_PATH=.vectorgate/state.json` |
| `s3` (AWS / MinIO / R2) | `uv sync --extra s3` | `VECTORGATE_STORAGE_BACKEND=s3`, `VECTORGATE_STATE_PATH=s3://bucket/state.json`, `VECTORGATE_STORAGE_S3_ENDPOINT_URL`, `VECTORGATE_STORAGE_S3_REGION`, standard `AWS_ACCESS_KEY_ID`/`AWS_SECRET_ACCESS_KEY` |
| `gcs` (Google Cloud) | `uv sync --extra gcs` | `VECTORGATE_STORAGE_BACKEND=gcs`, `VECTORGATE_STATE_PATH=gs://bucket/state.json`, `VECTORGATE_STORAGE_GCP_PROJECT`, `GOOGLE_APPLICATION_CREDENTIALS` (or ADC) |
| `azure` (Azure Blob) | `uv sync --extra azure` | `VECTORGATE_STORAGE_BACKEND=azure`, `VECTORGATE_STATE_PATH=az://container/state.json`, `AZURE_STORAGE_CONNECTION_STRING` (or `VECTORGATE_STORAGE_AZURE_ACCOUNT_URL` + `DefaultAzureCredential`) |
| `sftp` (SSH/SFTP) | `uv sync --extra sftp` | `VECTORGATE_STORAGE_BACKEND=sftp`, `VECTORGATE_STATE_PATH=sftp://host/path/state.json`, `VECTORGATE_STORAGE_SFTP_HOST`, `VECTORGATE_STORAGE_SFTP_PORT`, `VECTORGATE_STORAGE_SFTP_USERNAME`, `VECTORGATE_STORAGE_SFTP_KEY_PATH` (or `VECTORGATE_STORAGE_SFTP_PASSWORD`), `VECTORGATE_STORAGE_SFTP_KNOWN_HOSTS_PATH` |

---

## 3. Complete CLI Command Reference

> [!TIP]
> Pass `--local` before any subcommand (`vectorgate --local status --alias prod_rag`) to ignore `.env` and force local Docker Qdrant defaults.

### 3.1 Phase 1 — `build` (Write Parallel Green Collection)

```bash
# Standard build from local multi-format docs
uv run vectorgate build --docs ./docs --version v2 --chunk-size 500 --overlap 50

# Rebuild an existing NON-production collection (blocked if currently aliased)
uv run vectorgate build --docs ./docs --version v2 --overwrite

# Enable CLIP multimodal named vectors for images alongside text
uv run vectorgate build --docs ./docs --version v2-clip --multimodal

# Skip low-VRAM interactive prompt in unattended GPU jobs
uv run vectorgate build --docs ./docs --version v2 --allow-low-vram
```

### 3.2 Phase 2 — `eval` (Audit Against Golden Dataset)

```bash
# Local golden dataset (exits 0 on PASS, 1 on FAIL)
uv run vectorgate eval \
  --collection docs_v2 \
  --dataset ./evals/golden_dataset.json \
  --k 3 \
  --min-recall 0.80

# Remote golden dataset directly from S3 / GCS / Azure / SFTP (URI auto-detected)
uv run vectorgate eval \
  --collection docs_v2 \
  --dataset s3://my-mlops-bucket/evals/golden_dataset.json \
  --min-recall 0.85

# Multimodal evaluation (queries both text and CLIP image named vectors)
uv run vectorgate eval \
  --collection docs_v2-clip \
  --dataset ./evals/golden_dataset.json \
  --multimodal
```

### 3.3 Phase 3 — `traffic`, `promote`, `rollback`, `sync`

```bash
# Canary 80/20 weighted traffic split (blocked unless both collections passed eval)
uv run vectorgate traffic --alias prod_rag --weights docs_v1=80,docs_v2=20

# Clear canary weights and return cleanly to 100% pure alias routing
uv run vectorgate traffic --alias prod_rag --clear

# Atomic 100% promotion (blocked unless docs_v2 passed eval; --force overrides)
uv run vectorgate promote --alias prod_rag --to docs_v2

# Instant atomic rollback to previous_collection
uv run vectorgate rollback --alias prod_rag

# Reconcile out-of-band Qdrant Dashboard alias or metadata.vectorgate edits into state.json
uv run vectorgate sync --alias prod_rag
```

### 3.4 Operations & Telemetry — `status`, `prune`, `hardware`, `report-diff`

```bash
# Inspect active collection, rollback target, canary weights, and eval history
uv run vectorgate status --alias prod_rag

# Delete old inactive collections (strictly protects active, rollback, and canary >0% targets)
uv run vectorgate prune --alias prod_rag --keep 2

# Inspect detected CPU/GPU, CUDA availability, and VRAM usage
uv run vectorgate hardware

# Generate an interactive HTML diff comparing two build/eval JSON execution reports
uv run vectorgate report-diff \
  --left .vectorgate/reports/cpu/build_v1.json \
  --right .vectorgate/reports/gpu/build_v2.json \
  --output diff_report.html
```

---

## 4. CI/CD Integration (GitHub Actions)

Any repository can call VectorGate's reusable Eval Gate workflow directly:

```yaml
# .github/workflows/rag-eval-gate.yml
name: RAG Eval Gate

on:
  pull_request:
    branches: [main]

permissions:
  contents: read

jobs:
  eval-gate:
    uses: EfrainPerez23/vectorgate/.github/workflows/vectorgate-eval-gate.yml@main
    with:
      collection_version: pr-${{ github.event.number }}
      dataset_path: ./evals/golden_dataset.json
      top_k: 3
      min_recall: "0.80"
      qdrant_image: qdrant/qdrant:v1.20.2
```

---

## 5. Troubleshooting

### `Promotion blocked: collection 'docs_v2' has no persisted evaluation record` (or `failed evaluation`)
- **Cause:** Architectural Invariant #2 (Eval Gate) prevents promoting or assigning canary traffic to unverified or failing collections.
- **Fix:**
  1. Run `uv run vectorgate eval --collection docs_v2 --dataset ./evals/golden_dataset.json --min-recall 0.80` and verify `Recall@K >= --min-recall`.
  2. Check that `VECTORGATE_STATE_PATH` / `storage.state_path` points to the **same** state file/bucket used during `eval`.
  3. Only for deliberate emergency overrides, pass `--force`.

### `Collection 'docs_v2' already exists` or `Cannot overwrite active production collection`
- **Cause:** Architectural Invariant #1 blocks mutating collections in-place.
- **Fix:**
  - Use a new version identifier (`--version v3`), **or**
  - Pass `--overwrite` only if the collection is **not** currently pointed to by a production alias.

### `Rollback failed: no previous collection recorded for alias 'prod_rag'`
- **Cause:** Either `prod_rag` has only been promoted once (no prior `Blue` exists), or `.vectorgate/state.json` was wiped/reset locally.
- **Fix:**
  - Verify current state with `uv run vectorgate status --alias prod_rag`.
  - In team or CI setups, move `state.json` to a shared remote backend (`s3://`, `gs://`, `az://`, `sftp://`) so every machine sees the same `previous_collection`.

### `Connection refused` or unexpected Qdrant Cloud connection when running locally
- **Cause:** Local Docker Qdrant isn't running, **or** a `.env` file in the repo root is overriding `QDRANT_URL` to a remote cluster.
- **Fix:**
  - Start local Qdrant: `make up` (verifies `http://localhost:6333/healthz`).
  - Force local defaults ignoring `.env`: `uv run vectorgate --local status --alias prod_rag` (or `make demo LOCAL=1`).

### `Missing optional extra` / `ImportError` when enabling a provider or backend
- **Cause:** Cloud/database SDKs are isolated in optional `pyproject.toml` extras to keep default local/CI installs lightweight.
- **Fix:** Install the matching extra via `uv sync --extra <name>`:
  - Embeddings: `openai`, `google`, `voyage`, `ollama`
  - Vision / OCR: `vision`
  - CUDA GPU: `make sync-gpu` (or `uv sync --extra gpu`)
  - Remote Storage: `s3`, `gcs`, `azure`, `sftp` (or `storage-all`)
  - Vector DBs: `pgvector`, `milvus`, `opensearch`, `chroma`, `pinecone`

### GPU VRAM warning or non-interactive CI job aborting on GPU
- **Cause:** `embedding.gpu_max_memory` (`0.85` default) guards against CUDA OOM. In non-TTY shells, low VRAM automatically falls back to CPU or aborts depending on configuration.
- **Fix:**
  - Force CPU deterministically: `VECTORGATE_EMBEDDING_DEVICE=cpu`
  - Or explicitly allow high VRAM utilization: pass `--allow-low-vram` or set `VECTORGATE_EMBEDDING_ALLOW_LOW_VRAM=true`.
  - Run `uv run vectorgate hardware` to inspect GPU detection and ONNX Runtime providers.

### Out-of-band Qdrant Dashboard edits or invalid manual canary weights
- **Cause:** Someone changed the alias or edited `metadata.vectorgate` directly in the Qdrant Dashboard (e.g., during an incident), causing `state.json` to drift—or introducing weights that don't sum to `100`.
- **Fix:**
  - Run `uv run vectorgate sync --alias prod_rag` to inspect the drift diff and reconcile `state.json`.
  - If manual weights are invalid (sum `!= 100` or unknown collection), VectorGate logs an `ERROR` without crashing and safely routes `100%` to the live Qdrant alias until fixed via `vectorgate traffic --alias prod_rag --weights ...` or `--clear`.

### Cross-dimension or capability errors on non-Qdrant Vector DBs
- **Cause:** Not all vector databases support every Qdrant feature natively:
  - **Pinecone (`supports_cross_dimension_aliases=False`):** Namespace aliases live inside a single fixed-dimension index, so swapping a `384d` collection to a `1536d` model requires a new index rather than an in-index namespace alias swap.
  - **ChromaDB (`supports_native_aliases=False`):** Aliases are resolved transparently by VectorGate's control plane; queries must go through VectorGate / `VectorStoreProvider`.
  - **Multimodal Named Vectors (`--multimodal`):** Supported natively on Qdrant (`supports_named_vectors=True`); other providers raise a clear capability error.
- **Fix:** Check provider capabilities via `VectorStoreFactory(config).create().capabilities` before enabling multimodal or cross-dimension swaps.

### SFTP `Unknown host key` error
- **Cause:** Secure-by-default host key verification rejects unrecognized SSH servers.
- **Fix:** Provide a verified `known_hosts` file via `VECTORGATE_STORAGE_SFTP_KNOWN_HOSTS_PATH=~/.ssh/known_hosts`. Only set `VECTORGATE_STORAGE_SFTP_TRUST_UNKNOWN_HOST=true` in ephemeral local dev/test environments.
