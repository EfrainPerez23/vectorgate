<div align="center">

<img src="assets/vectorgate-logo.svg" alt="VectorGate" width="340" />

<p>
  <strong>Zero-Downtime Blue/Green Deployment Pipeline for RAG Vector Databases</strong><br />
  Write-Audit-Publish (WAP) • Automated Eval Gate • 80/20 Canary &amp; Drift Sync • Pluggable Vector DBs, Embeddings &amp; Remote State
</p>

<p>
  <img src="https://img.shields.io/badge/Python-3.11+-89b4fa?style=for-the-badge&logo=python&logoColor=09090b&labelColor=18181b" alt="Python 3.11+" />
  <img src="https://img.shields.io/badge/Vector_DBs-6_Providers-f38ba8?style=for-the-badge&logo=qdrant&logoColor=09090b&labelColor=18181b" alt="6 Vector DB Providers" />
  <img src="https://img.shields.io/badge/Embeddings-5_Providers_+_CUDA-a6e3a1?style=for-the-badge&logo=nvidia&logoColor=09090b&labelColor=18181b" alt="5 Embedding Providers" />
  <img src="https://img.shields.io/badge/Remote_State-S3_|_GCS_|_Azure_|_SFTP-94e2d5?style=for-the-badge&logo=cloudflare&logoColor=09090b&labelColor=18181b" alt="Remote State Backends" />
  <img src="https://img.shields.io/badge/Tooling-uv_+_ruff-cba6f7?style=for-the-badge&logo=astral&logoColor=09090b&labelColor=18181b" alt="uv + ruff" />
  <a href="https://github.com/EfrainPerez23/vectorgate/actions/workflows/ci.yml">
    <img src="https://img.shields.io/github/actions/workflow/status/EfrainPerez23/vectorgate/ci.yml?branch=main&style=for-the-badge&logo=githubactions&logoColor=f4f4f5&label=CI&labelColor=18181b" alt="CI Status" />
  </a>
  <a href="./LICENSE">
    <img src="https://img.shields.io/badge/License-MIT-fab387?style=for-the-badge&labelColor=18181b" alt="MIT License" />
  </a>
</p>

<p>
  <a href="#-installation--quickstart">Installation</a> •
  <a href="#-highlights">Highlights</a> •
  <a href="#-architecture">Architecture</a> •
  <a href="#-safety-invariants">Invariants</a> •
  <a href="#-daily-workflow">Daily Workflow</a> •
  <a href="#-guides--cookbook">Guides</a> •
  <a href="#-quick-edit-map">Quick Edit Map</a>
</p>

</div>

---

<div align="center">
  <a href="assets/vectorgate-architecture-light.mp4">
    <img src="assets/vectorgate-preview.gif" alt="VectorGate Blue/Green WAP Architecture Animated Walkthrough" width="100%" />
  </a>
  <br />
  <sub><strong>38-Second Architecture Walkthrough</strong> • Click the preview to open the 16:9 HD video with audio: <a href="assets/vectorgate-architecture-light.mp4"><code>Light Mode MP4</code></a> · <a href="assets/vectorgate-architecture-dark.mp4"><code>Dark Mode MP4</code></a></sub>
</div>

<table>
  <tr>
    <td align="center" width="50%">
      <img src="assets/stage-1-bypass.png" alt="01 Bypass: Zero-Mutation Blue/Green Parallel Indexing" width="100%" /><br />
      <sub><strong>01 · Parallel Bypass</strong> • Never mutate live production—build <code>docs_v2</code> while Blue serves 100% live traffic</sub>
    </td>
    <td align="center" width="50%">
      <img src="assets/stage-2-eval-gate.png" alt="02 Eval Gate: Recall@K and MRR Quality Gate" width="100%" /><br />
      <sub><strong>02 · Eval Gate</strong> • Deterministic <code>Recall@K</code> & <code>MRR</code> gate blocks broken indexes (<code>exit 1</code>)</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="assets/stage-3-switchboard.png" alt="03 Switchboard: 80/20 Canary, Atomic Swap, and Instant Rollback" width="100%" /><br />
      <sub><strong>03 · Switchboard</strong> • Progressive <code>80/20</code> Canary, atomic swap in milliseconds, instant rollback & Drift Sync</sub>
    </td>
    <td align="center" width="50%">
      <img src="assets/stage-4-pluggable-stack.png" alt="04 Pluggable Stack: Parsers, Embeddings, Vector DBs, and Remote State" width="100%" /><br />
      <sub><strong>04 · Pluggable Stack</strong> • 12+ parsers, 5 embedding providers, 6 vector DBs & 5 remote state backends</sub>
    </td>
  </tr>
</table>

## 🚀 Installation & Quickstart

**Prerequisites:** Python `3.11+`, [`uv`](https://docs.astral.sh/uv/), Docker (or Podman), and `make`.
👉 For all optional extras (`gpu`, `vision`, 5 embedding providers, 6 vector DBs, 5 remote storage backends), CUDA setup, and `.githooks/`, read the full [**Installation Guide (`guides/INSTALLATION.md`)**](guides/INSTALLATION.md).

### 1. Install into an Existing Python Project (Library or CLI)

```bash
# Core install (local FastEmbed CPU + Qdrant + 12+ parsers)
uv add "vectorgate @ git+https://github.com/EfrainPerez23/vectorgate.git"

# With optional extras (example: OpenAI + S3 remote state + pgvector)
uv add "vectorgate[openai,s3,pgvector] @ git+https://github.com/EfrainPerez23/vectorgate.git"
```

### 2. Or Clone & Run the 4-Phase Blue/Green Demo Locally

```bash
git clone https://github.com/EfrainPerez23/vectorgate.git
cd vectorgate

make up       # Build & start hardened local Qdrant (dashboard at http://localhost:6333/dashboard)
uv sync       # Install core + dev dependencies
make check    # Run ruff lint + offline unit tests
make demo     # Build v1 -> block v2-bad -> promote v2-good -> rollback to v1
```

> [!TIP]
> Have an NVIDIA GPU? Run `make sync-gpu` for CUDA ONNX acceleration with automatic VRAM protection and CPU fallback. Want to enable another provider? Install its optional extra via `uv sync --extra <vision|openai|google|voyage|ollama|s3|gcs|azure|sftp|pgvector|milvus|opensearch|chroma|pinecone>`.

### 3. Core CLI Workflow

```bash
# 1. WRITE — build isolated Green collection without touching Blue
uv run vectorgate build --docs ./docs --version v2 --chunk-size 500 --overlap 50

# 2. AUDIT — evaluate against local or remote (s3://, gs://, az://, sftp://) golden dataset
uv run vectorgate eval --collection docs_v2 --dataset ./evals/golden_dataset.json --k 3 --min-recall 0.80

# 3. CANARY & PUBLISH — optional 80/20 split, atomic promote, instant rollback & drift sync
uv run vectorgate traffic  --alias prod_rag --weights docs_v1=80,docs_v2=20   # or --clear
uv run vectorgate promote  --alias prod_rag --to docs_v2 [--force]
uv run vectorgate rollback --alias prod_rag
uv run vectorgate sync     --alias prod_rag
uv run vectorgate status   --alias prod_rag
uv run vectorgate prune    --alias prod_rag --keep 2
```

### 4. Optional: Interactive RAG Demo & BEIR Benchmarks

```bash
# Export a real public BEIR corpus (scifact, nfcorpus, or fiqa) as raw files + golden_dataset.json
make prepare-beir DATASET=scifact MAX_DOCS=1000

# Launch the standalone FastAPI demo + interactive Diff & Emergency Control-Plane UI at :8085
make rag-api
```

---

## ✨ Highlights

- **🛡️ Zero-Downtime Blue/Green Aliases, Canary 80/20 & Drift Sync** — [`DeploymentService`](src/vectorgate/deployment/services/deployment_service.py) never mutates production in-place: `build` writes a parallel `docs_<version>` collection, `traffic` shifts progressive weighted canary splits (`80/20` + `--clear`), `promote` flips the alias atomically in milliseconds, `rollback` reverts instantly, `sync` reconciles out-of-band Qdrant Dashboard edits bidirectionally, and `prune` strictly protects active, rollback, and canary targets.
- **🎯 Deterministic Eval Gate (`Recall@K` & `MRR`)** — [`EvaluationService`](src/vectorgate/evaluation/services/evaluation_service.py) audits every candidate collection against local or remote golden datasets, persists pass/fail metadata, and blocks unverified promotions with CI-friendly exit codes (`0` / `1`) + a reusable GitHub Actions workflow.
- **🗄️ 6 Pluggable Vector Databases** — [`src/vectorgate/vectorstores/`](src/vectorgate/vectorstores/) defaults to zero-cost local **Qdrant** while offering opt-in adapters for **PostgreSQL (`pgvector`)**, **Milvus**, **OpenSearch**, **ChromaDB**, and **Pinecone** with explicit capability flags.
- **📄 12+ Enterprise Parsers & Multimodal Vision** — [`src/vectorgate/parsers/`](src/vectorgate/parsers/) ingests `.md`, `.txt`, `.pdf`, `.docx`, `.html`/`.htm`, `.csv`, `.json`/`.jsonl`, `.xlsx`, `.pptx`, and `.xml` locally at zero API cost, plus images (`.png`, `.jpg`, `.jpeg`, `.webp`) via optional local ONNX OCR or **CLIP Named Vectors** (`--multimodal`).
- **⚡ Local GPU/CUDA & 5 Embedding Providers** — Defaults to zero-cost local **FastEmbed** with automatic CUDA detection, VRAM guard, and CPU fallback, alongside lazy-loaded adapters for **OpenAI**, **Google Gemini**, **Voyage AI** (Anthropic/Claude recommended), and local **Ollama**—enabling zero-downtime migrations across different vector dimensions.
- **☁️ Terraform-Style Remote State & Dataset Backends** — [`src/vectorgate/storage/`](src/vectorgate/storage/) stores `state.json` and loads `golden_dataset.json` locally by default or transparently via **AWS S3 / MinIO / R2** (`s3://`), **Google Cloud Storage** (`gs://`), **Azure Blob** (`az://`), and **SFTP** (`sftp://`).

---

## 🏛️ Architecture

```mermaid
flowchart LR
    Docs["Docs / BEIR<br/>.md .pdf .docx .html<br/>.csv .json .xlsx .pptx .png"] --> Write["1. WRITE · IndexingService<br/>Parsers + Chonkie + Embeddings"]
    Write -->|Batched Upsert| Green[("GREEN · docs_v2")]
    Green <--> Audit["2. AUDIT · EvaluationService<br/>Recall@K & MRR"]
    Audit -->|PASS / FAIL| State[("StorageBackend<br/>Local · S3 · GCS · Azure · SFTP")]
    Audit -.->|Eval Gate| Publish["3. PUBLISH · DeploymentService<br/>Canary · Promote · Rollback · Sync"]
    State <--> Publish
    Publish ==>|Atomic Alias Swap| Alias["Alias: prod_rag"]
    API["Your RAG Backend<br/>TrafficRouter + VectorStoreProvider"] -->|0 Restarts| Alias
    Alias -.-> Blue[("BLUE · docs_v1")]
    Alias ==> Green
```

| Layer                    | Built-In Options                                                                                                | Default (`$0` Local / CI)                                 | Module                                                         |
| :----------------------- | :-------------------------------------------------------------------------------------------------------------- | :-------------------------------------------------------- | :------------------------------------------------------------- |
| **1. Ingestion**         | `.md`, `.txt`, `.pdf`, `.docx`, `.html`, `.csv`, `.json`, `.jsonl`, `.xlsx`, `.pptx`, `.xml`, OCR & CLIP images | All text/office formats built-in (`vision` extra for OCR) | [`src/vectorgate/parsers/`](src/vectorgate/parsers/)           |
| **2. Embeddings**        | `fastembed` (CPU/CUDA/CLIP), `openai`, `google`, `voyage`, `ollama`                                             | `fastembed` (`BAAI/bge-small-en-v1.5`)                    | [`src/vectorgate/embeddings/`](src/vectorgate/embeddings/)     |
| **3. Vector Store**      | `qdrant`, `pgvector`, `milvus`, `opensearch`, `chroma`, `pinecone`                                              | `qdrant` (`http://localhost:6333`)                        | [`src/vectorgate/vectorstores/`](src/vectorgate/vectorstores/) |
| **4. State & Datasets**  | `local`, `s3` (AWS / MinIO / R2), `gcs`, `azure`, `sftp`                                                        | `local` (`.vectorgate/state.json`)                        | [`src/vectorgate/storage/`](src/vectorgate/storage/)           |
| **5. Deployment & Eval** | `Recall@K`, `MRR`, Eval Gate, Canary `80/20`, Drift Sync, Atomic Swap, Rollback, Safe Prune                     | All core WAP guardrails enabled                           | [`src/vectorgate/deployment/`](src/vectorgate/deployment/)     |

> [!NOTE]
> **Why not use a vector database directly?** Vector engines handle storage and search; **VectorGate** enforces Write-Audit-Publish release engineering on top—blocking in-place mutations, gating rollouts on deterministic retrieval quality, routing canary percentages, reconciling out-of-band drift, and preserving warm rollback targets automatically.

---

## 🔒 Safety Invariants

Every CLI command, Python service, and CI check enforces **6 non-negotiable invariants** defined in [`AGENTS.md`](AGENTS.md):

| Invariant                               | What It Guarantees                                                                                                                  |
| :-------------------------------------- | :---------------------------------------------------------------------------------------------------------------------------------- |
| **1. No In-Place Production Mutations** | `build` always writes to a versioned `docs_<version>` collection and blocks `--overwrite` on any active production collection       |
| **2. Eval Gate Enforcement**            | `promote` and `traffic` block collections without a passing persisted `Recall@K` evaluation unless `--force` is explicitly passed   |
| **3. Atomic Alias Switching**           | `promote` and `rollback` execute in a single atomic database alias operation (or transactional view swap) with zero dropped queries |
| **4. Rollback & Prune Safety**          | Promoting `Green` never deletes `Blue`; `prune` strictly protects active, `previous_collection`, and active canary (`>0%`) targets  |
| **5. Zero-Cost Local & CI Execution**   | Runs 100% locally with `fastembed` + Docker Qdrant; third-party cloud/DB SDKs live in optional extras with zero required API keys   |
| **6. CI-Friendly Exit Codes**           | Every CLI command exits `0` on pass and `1` on gate, drift, or safety validation failure                                            |

---

## 🛠️ Daily Workflow

Run `make` (or `make help`) in the repository root to list all targets:

| Command                    | Description                                                                                 |
| :------------------------- | :------------------------------------------------------------------------------------------ |
| `make up` / `make down`    | Start (with healthcheck) or stop the local Qdrant container                                 |
| `make check`               | Run `ruff check .` + fast offline unit tests (`tests/unit`)                                 |
| `make security`            | Run local DevSecOps scans (`zizmor` on workflows + `pip-audit` on dependencies)             |
| `make check-all`           | Run all linters, security scans, and offline unit tests                                     |
| `make report`              | Generate a local quality & security gate report                                             |
| `make hooks`               | Activate local `.githooks/` (`pre-commit` & `pre-push`)                                     |
| `make test`                | Run the full suite (offline unit + live Qdrant integration tests)                           |
| `make format`              | Format all Python files with `ruff format .`                                                |
| `make demo`                | Execute the repeatable 4-phase Blue/Green WAP CLI demo (`LOCAL=1` for in-memory)            |
| `make rag-api`             | Start the standalone FastAPI demo + HTML Diff & Control-Plane UI on `RAG_API_PORT` (`8085`) |
| `make prepare-beir`        | Export a real BEIR benchmark corpus (`DATASET=scifact MAX_DOCS=1000`)                       |
| `make prepare-multiformat` | Export BEIR into single-format & combined multi-format directories                          |
| `make sync-gpu`            | Install optional CUDA GPU dependencies via `uv`                                             |
| `make probe-<provider>`    | Probe `fastembed`, `ollama`, `openai`, `google`, or `voyage` against `./docs`               |
| `make cloud-smoke`         | Run the opt-in 6-step WAP smoke test against Qdrant Cloud (requires `.env`)                 |

### Continuous Integration

GitHub Actions workflow under [`.github/workflows/ci.yml`](.github/workflows/ci.yml) calls the reusable Eval Gate workflow [`.github/workflows/vectorgate-eval-gate.yml`](.github/workflows/vectorgate-eval-gate.yml) on every push to `main` and Pull Request:

- **Lint & Tests:** Runs `uv run ruff check .`, offline unit tests (`tests/unit`), and live Qdrant integration tests (`tests/integration`) against a pinned `qdrant/qdrant:v1.20.2` service container.
- **Real WAP Eval Gate:** Indexes `./docs` into `docs_ci` and runs `vectorgate eval --min-recall 0.80` locally with `fastembed` and **zero external API secrets**.
- **Reusable in Any Repo:** See [`guides/USAGE_AND_TROUBLESHOOTING.md`](guides/USAGE_AND_TROUBLESHOOTING.md#4-cicd-integration-github-actions) for a drop-in workflow snippet.

---

## 📚 Guides & Cookbook

Detailed copy-paste snippets, configuration overrides, extension guides, and troubleshooting live in [`guides/`](guides/):

| Guide                                                                      | What's Inside                                                                                                                                                               |
| :------------------------------------------------------------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [**Installation Guide**](guides/INSTALLATION.md)                           | Installing VectorGate into another project (`uv add` / `pip install` / `uv tool`), local repo setup, all optional extras (`gpu`, `vision`, embeddings, vector DBs, storage), CUDA & `.githooks/` |
| [**Usage, Config & Troubleshooting**](guides/USAGE_AND_TROUBLESHOOTING.md) | Python/FastAPI backend integration snippets, YAML (`VECTORGATE_CONFIG_FILES`) & env-var overrides, full CLI reference, reusable CI workflow, and real-world troubleshooting |
| [**Document Parsers Guide**](guides/DOCUMENT_PARSERS.md)                   | Supported formats (`.pdf`, `.docx`, `.html`, `.xlsx`, `.pptx`, `.csv`, `.json`, `.xml`, OCR/CLIP) and how to plug in a custom `DocumentParser`                              |
| [**Embedding Providers Guide**](guides/EMBEDDING_PROVIDERS.md)             | Local FastEmbed CUDA/CPU, OpenAI, Google Gemini, Voyage AI, Ollama setup and cross-dimension migration notes                                                                |

---

## 🗺️ Quick Edit Map

<details>
<summary><strong>Click to expand the repository structure & edit map</strong></summary>

```text
vectorgate/
├── src/vectorgate/              # Vertical-slice OOP core package
│   ├── defaults.yaml            # Centralized typed defaults (single source of truth)
│   ├── defaults.schema.json     # Generated JSON Schema for IDE autocomplete
│   ├── config/                  # Nested pydantic-settings & YAML/env overrides
│   ├── parsers/                 # DocumentParser protocol, Factory & 12+ format/OCR providers
│   ├── embeddings/              # FastEmbed (CPU/CUDA/CLIP), OpenAI, Google, Voyage, Ollama
│   ├── vectorstores/            # VectorStoreProvider protocol & 6 DB adapters
│   ├── storage/                 # StorageBackend protocol & 5 backends (local, s3, gcs, azure, sftp)
│   ├── indexing/                # ChonkieTextChunker & IndexingService (batched upserts & named vectors)
│   ├── evaluation/              # EvaluationService (Recall@K, MRR & multimodal retrieval eval)
│   ├── deployment/              # DeploymentService, TrafficRouter (Canary 80/20) & Drift Sync
│   ├── reporting/               # Execution reports (gpu/ & cpu/), hardware snapshots & HTML diff
│   └── cli/                     # Typer app, Rich presenter & one-file-per-command handlers
├── .github/workflows/           # CI pipeline + reusable vectorgate-eval-gate.yml
├── guides/                      # Production usage, troubleshooting, parsers & embeddings guides
├── assets/                      # Split Gate V SVG brand kit, preview GIF, 4 stage PNGs & Light/Dark MP4s
├── examples/                    # CLI demo, standalone FastAPI + Diff UI demo & Qdrant Cloud smoke
├── tests/                       # Mirrored offline unit tests & live Qdrant integration tests
├── docs/                        # Sample operational runbooks (indexed by demo & CI)
├── evals/                       # Golden dataset (queries -> expected doc_ids)
├── .agents/                     # Agent skills (parser, embedding, storage, vectorstore) & `.env` guardrail
├── docker-compose.yml           # Hardened local Qdrant stack with healthcheck
├── Dockerfile.qdrant            # Multi-stage patched Qdrant image (0 HIGH/CRITICAL CVEs)
├── Makefile                     # Developer, demo, security & probe automation
├── CHANGELOG.md                 # Release history
├── CONTRIBUTING.md              # Contribution & local quality-gate guidelines
├── SECURITY.md                  # Security policy & vulnerability disclosure
├── LICENSE                      # MIT License
└── AGENTS.md                    # Architectural invariants & coding standards
```

| What you want to change                                                     | File                                                                                                                                                                                            |
| :-------------------------------------------------------------------------- | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Default URLs, chunk size, recall gate, GPU/VRAM, vector DB & remote storage | [`src/vectorgate/defaults.yaml`](src/vectorgate/defaults.yaml) · [`defaults.schema.json`](src/vectorgate/defaults.schema.json)                                                                  |
| Typed config models & env-var mappings                                      | [`src/vectorgate/config/models/config.py`](src/vectorgate/config/models/config.py)                                                                                                              |
| Add or swap a document parser                                               | [`src/vectorgate/parsers/registry.py`](src/vectorgate/parsers/registry.py) · [`.agents/skills/add-document-parser/SKILL.md`](.agents/skills/add-document-parser/SKILL.md)                       |
| Add or swap an embedding provider                                           | [`src/vectorgate/embeddings/providers/`](src/vectorgate/embeddings/providers/) · [`.agents/skills/add-embedding-provider/SKILL.md`](.agents/skills/add-embedding-provider/SKILL.md)             |
| Add or swap a vector database provider                                      | [`src/vectorgate/vectorstores/registry.py`](src/vectorgate/vectorstores/registry.py) · [`.agents/skills/add-vector-store-provider/SKILL.md`](.agents/skills/add-vector-store-provider/SKILL.md) |
| Add or swap a remote storage backend                                        | [`src/vectorgate/storage/registry.py`](src/vectorgate/storage/registry.py) · [`.agents/skills/add-storage-backend/SKILL.md`](.agents/skills/add-storage-backend/SKILL.md)                       |
| Retrieval metrics (`Recall@K`, `MRR`) & Eval Gate                           | [`src/vectorgate/evaluation/services/evaluation_service.py`](src/vectorgate/evaluation/services/evaluation_service.py)                                                                          |
| Atomic `promote`, `rollback`, `traffic`, `sync`, `prune`                    | [`src/vectorgate/deployment/services/deployment_service.py`](src/vectorgate/deployment/services/deployment_service.py)                                                                          |
| CI & reusable Eval Gate workflow                                            | [`.github/workflows/ci.yml`](.github/workflows/ci.yml) · [`.github/workflows/vectorgate-eval-gate.yml`](.github/workflows/vectorgate-eval-gate.yml)                                             |
| Release notes, contributing & security policy                               | [`CHANGELOG.md`](CHANGELOG.md) · [`CONTRIBUTING.md`](CONTRIBUTING.md) · [`SECURITY.md`](SECURITY.md)                                                                                            |

</details>

---

## 📄 License

Distributed under the [MIT License](./LICENSE).
