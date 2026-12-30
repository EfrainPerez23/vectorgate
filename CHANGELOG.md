# Changelog

All notable changes to **VectorGate** will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2026-12-30

### Added

- **Write-Audit-Publish (WAP) Blue/Green Core:** Versioned parallel indexing (`vectorgate build`), deterministic retrieval evaluation (`vectorgate eval` with `Recall@K` and `MRR`), eval-gated atomic alias promotion (`vectorgate promote`), sub-second rollback (`vectorgate rollback`), cluster inspection (`vectorgate status`), and safe collection pruning (`vectorgate prune`).
- **Canary Traffic Splitting & Bidirectional Drift Sync:** Eval-gated percentage traffic routing (`vectorgate traffic --weights ...` / `--clear`), weighted & sticky-key routing (`TrafficRouter`), structured routing logs + HTTP trace headers, and bidirectional reconciliation (`vectorgate sync`) for out-of-band Qdrant Dashboard edits.
- **Pluggable Multi-Vector-DB Layer (`VectorStoreProvider`):** Default zero-cost `qdrant` adapter plus opt-in adapters for `pgvector` (PostgreSQL transactional views), `milvus` (`alter_alias`), `opensearch` (atomic `_aliases`), `chroma` (embedded/persistent/HTTP), and `pinecone` (namespace aliases).
- **12+ Enterprise Document Parsers & Multimodal Vision:** Local zero-cost parsing for `.md`, `.txt`, `.pdf`, `.docx`, `.html`/`.htm`, `.csv`, `.json`/`.jsonl`, `.xlsx`, `.pptx`, and `.xml`, plus optional local ONNX OCR and CLIP Named Vectors (`--multimodal`).
- **5 Embedding Providers & CUDA GPU Acceleration:** Default local `fastembed` with automatic CUDA detection, VRAM guard, and CPU fallback, plus opt-in `openai`, `google` (Gemini), `voyage` (Anthropic/Claude recommended), and local `ollama` adapters.
- **Terraform-Style Remote State & Dataset Storage (`StorageBackend`):** Pluggable `local`, `s3` (AWS S3 / MinIO / Cloudflare R2), `gcs` (Google Cloud Storage), `azure` (Azure Blob), and `sftp` backends for `state.json` and `golden_dataset.json`.
- **DevSecOps CI/CD & Examples:** Reusable GitHub Actions Eval Gate workflow, static linters (`ruff`, `black`, `yamllint`, `checkmake`, `docker compose config`), security scanning (`actionlint`, `zizmor`, `pip-audit`, `trivy` image & hardened runtime container audit), standalone FastAPI Diff & Control-Plane demo (`examples/rag_api/`), BEIR exporters, and execution reports (`gpu/` & `cpu/`).
