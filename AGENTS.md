# AGENTS.md — VectorGate Technical Specification & Agent Rules

## 1. Project Overview & Goal
**VectorGate** is a production-grade, zero-downtime **Blue/Green deployment pipeline** (implementing the **Write-Audit-Publish / WAP** pattern) for RAG vector databases.

Instead of mutating production vector collections in-place when documents, chunking strategies, or embedding models change, VectorGate:
1. **Writes** a new versioned `Green` collection in parallel.
2. **Audits** retrieval quality against a golden dataset (`Recall@K`, `MRR`) in an automated Eval Gate.
3. **Publishes** via an atomic Qdrant alias swap (`Blue -> Green`) with zero downtime, keeping `Blue` warm for instant rollback.

---

## 2. Non-Negotiable Architectural Invariants
Every task, feature, and test generated from this document MUST obey these rules:
1. **No In-Place Production Mutations:** `build` MUST always create a new versioned collection (`docs_<version>`). If the collection already exists, it MUST fail safely unless `--overwrite` is explicitly passed for non-production collections.
2. **Eval Gate Enforcement:** `promote` MUST block promotion if the target collection has not passed `eval` (verified via persisted evaluation metadata), unless `--force` is explicitly provided.
3. **Atomic Alias Switching:** `promote` and `rollback` MUST use Qdrant's `update_collection_aliases` in a **single atomic API call** (delete old alias + create new alias together) to guarantee zero downtime.
4. **Rollback Safety:** Promoting `Green` MUST NOT delete the previous `Blue` collection. State metadata MUST record the previous active collection so `rollback` is always sub-second and deterministic.
5. **Zero-Cost Local & CI Execution:** No paid external LLM/embedding API keys may be required. Default embeddings MUST run locally via `fastembed` (`BAAI/bge-small-en-v1.5`).
6. **CI-Friendly Exit Codes:** All CLI commands MUST return exit code `0` on success and non-zero (`1`) when a gate fails (e.g., `Recall@K < --min-recall`).

---

## 3. Tech Stack & Conventions
* **Language:** Python 3.11+ (strict type hints, `ruff` for linting/formatting).
  * Prefer `from <module> import <symbol>` over bare `import <module>` across all Python code unless strictly necessary.
  * Enforce strict typing using `Final[...]` (`from typing import Final`) for constants and immutable variables across all Python code.
  * Never use bare `raise` statements or raise exceptions without a clear, actionable, user-facing custom error message.
  * Each domain under `src/vectorgate/` is organized into vertical-slice subpackages (`models/`, `services/`, `constants/`, `protocols/`, `providers/` as needed), with cross-domain models in `src/vectorgate/shared/models/`.
  * Each Pydantic model MUST live in its own dedicated file (one model per file).
  * Default values MUST be centralized in `src/vectorgate/defaults.yaml` (backed by `defaults.schema.json` and `pydantic-settings` `YamlConfigSettingsSource` with in-memory caching and env-var overrides via `QDRANT_URL`, `VECTORGATE_*`, and `VECTORGATE_CONFIG_FILES`).
* **CLI:** `typer` + `rich` (structured tables, colored pass/fail panels).
* **Vector DB:** Qdrant (`qdrant-client`), defaulting to `QDRANT_URL=http://localhost:6333`.
* **Chunking & Embeddings:** `chonkie` (deterministic local `TokenChunker`) + `fastembed` (`BAAI/bge-small-en-v1.5`).
* **Testing:** `pytest` (unit tests with mocks + integration tests against local Qdrant).
  * Group tests in classes inheriting from `unittest.TestCase` (`from unittest import TestCase`) and use `self.assert*` assertions.
* **IaC & Containers:** `docker-compose.yml` (local Qdrant) + Terraform (`terraform/local-docker/` and `terraform/aws-ecs/`).
* **CI/CD:** GitHub Actions (`.github/workflows/ci.yml`) using a Qdrant service container.
* **Git:** Conventional Commits (`feat:`, `fix:`, `ci:`, `docs:`, `refactor:`, `test:`). Never commit `.env`, secrets, or Qdrant local storage volumes.

---

## 4. Target Directory Structure
```text
vectorgate/
├── src/vectorgate/
│   ├── __init__.py
│   ├── defaults.yaml            # Centralized YAML defaults (single source of truth)
│   ├── defaults.schema.json     # Generated JSON Schema for editor autocomplete
│   ├── config/                  # constants/, models/, services/ (YAML + env settings)
│   ├── storage/                 # constants/, services/ (shared atomic JsonStateStore)
│   ├── shared/                  # constants/ (timezone), models/ (EvalRecord)
│   ├── embeddings/              # constants/, protocols/, providers/, services/
│   ├── parsers/                 # protocols/, providers/, registry.py (DEFAULT_PARSERS), factory.py
│   ├── indexing/                # constants/, models/, services/ (ChonkieTextChunker, IndexingService)
│   ├── evaluation/              # constants/, models/, services/ (EvaluationService)
│   ├── deployment/              # constants/, models/, services/ (DeploymentService)
│   └── cli/                     # app.py, presenter.py, commands/ (one module per command)
├── examples/
│   └── cli_demo/                # Standalone 4-phase Blue/Green WAP CLI demo
├── tests/
│   ├── unit/                    # Unit tests mirroring src/vectorgate/
│   └── integration/             # Live Qdrant integration tests mirroring src/vectorgate/
├── docs/                        # Sample knowledge base (at least 5 realistic markdown runbooks)
├── evals/
│   └── golden_dataset.json      # Test queries mapped to expected doc_ids
├── terraform/
│   ├── local-docker/            # Local Qdrant container provisioning
│   └── aws-ecs/                 # Production blueprint (ECS Fargate + EFS + SG + FinOps tags)
├── .github/workflows/
│   └── ci.yml                   # Lint, pytest, build, eval gate, and terraform validate
├── docker-compose.yml           # Local Qdrant with healthcheck
├── Makefile                     # Targets: up, down, lint, test, test-unit, test-integration, demo
├── pyproject.toml               # Package metadata, dependencies, CLI entrypoint `vectorgate`
├── README.md
└── AGENTS.md
```

---

## 5. Functional Requirements & CLI Contracts

### 5.1 `vectorgate build` (Phase 1: WRITE)
* **Command:** `vectorgate build --docs ./docs --version <version> [--chunk-size 500] [--overlap 50]`
* **Behavior:**
  * Reads supported enterprise document formats (`.md`, `.txt`, `.pdf`, `.docx`, `.html`, `.htm`, `.csv`, `.json`, `.jsonl`, `.xlsx`, `.pptx`) from `--docs` via `DocumentParserFactory` (`src/vectorgate/parsers/`). To add or swap a parser, follow `.agents/skills/add-document-parser/SKILL.md` and update `DEFAULT_PARSERS` in `src/vectorgate/parsers/registry.py`.
  * Splits text deterministically; each point payload in Qdrant MUST store: `doc_id`, `source`, `chunk_index`, and `text`.
  * Generates embeddings locally with `fastembed` and upserts into collection `docs_<version>`.
  * Outputs a `rich` summary (documents processed, total chunks, collection name, duration).

### 5.2 `vectorgate eval` (Phase 2: AUDIT)
* **Command:** `vectorgate eval --collection <name> --dataset ./evals/golden_dataset.json [--k 3] [--min-recall 0.80]`
* **Golden Dataset Schema (`evals/golden_dataset.json`):**
  ```json
  [
    {
      "query": "How do I rotate the database credentials?",
      "expected_doc_ids": ["runbook-db-rotation"]
    }
  ]
  ```
* **Behavior:**
  * Embeds each query and retrieves top-`K` chunks from `--collection`.
  * Computes `Recall@K` and `MRR` (Mean Reciprocal Rank).
  * Displays a per-query `rich` table (Query, Expected Doc, Retrieved Docs, Hit/Miss) plus aggregate scores.
  * Persists evaluation status (`passed: true/false`, `recall`, `mrr`, `timestamp`) for that collection.
  * Exits `0` if `Recall@K >= --min-recall`, else exits `1`.

### 5.3 `vectorgate promote` (Phase 3: PUBLISH)
* **Command:** `vectorgate promote --alias prod_rag --to <collection> [--force]`
* **Behavior:**
  * Verifies `<collection>` passed `eval` (unless `--force`).
  * Reads current collection behind `--alias` (if any) and saves it as `previous_collection` in release state.
  * Atomically updates `--alias` to point to `<collection>`.

### 5.4 `vectorgate rollback` (Emergency Recovery)
* **Command:** `vectorgate rollback --alias prod_rag`
* **Behavior:**
  * Atomically reverts `--alias` to `previous_collection` from release state.
  * Fails cleanly with a clear error message if no previous collection exists.

### 5.5 `vectorgate status` & `vectorgate prune`
* `vectorgate status --alias prod_rag`: Shows active collection, previous rollback target, and all collections in Qdrant with their eval status.
* `vectorgate prune --alias prod_rag --keep 2`: Deletes old inactive collections while strictly protecting the active `Blue` and most recent rollback target.

### 5.6 End-to-End Local Demo (`make demo`)
* Must run cleanly in under 2 minutes against local Docker Qdrant and demonstrate:
  1. Initial `v1` (`Blue`) build -> eval (PASS) -> promote.
  2. Degraded `v2-bad` (`Green`) build -> eval (FAIL / exit code 1) -> promote blocked.
  3. Valid `v2-good` (`Green`) build -> eval (PASS) -> atomic switch to `Green`.
  4. Instant `rollback` back to `v1`.

### 5.7 CI/CD & Terraform
* `.github/workflows/ci.yml`: Runs on `push` and `pull_request` to `main`. Starts Qdrant as a service container, runs `ruff check .`, `pytest`, `vectorgate build`, `vectorgate eval`, and `terraform fmt -check` + `terraform validate`.
* `terraform/local-docker/` & `terraform/aws-ecs/`: Validated with `terraform init -backend=false && terraform validate`.

---

## 6. Definition of Done (DoD) for Every Task
A task is only complete when:
1. Code passes `ruff check .` with zero warnings.
2. Relevant `pytest` unit/integration tests are written and passing.
3. CLI exit codes and error messages are verified.
4. No hardcoded secrets or machine-specific paths exist.