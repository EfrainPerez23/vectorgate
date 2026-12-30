SHELL := /usr/bin/env bash
.SHELLFLAGS := -eu -o pipefail -c
.DEFAULT_GOAL := help

# ---------------------------------------------------------------------------
# Project & Tool Configuration
# ---------------------------------------------------------------------------
COMPOSE ?= $(if $(shell command -v docker 2>/dev/null),docker compose,podman compose)
UV ?= uv
UV_ENV := $(if $(wildcard .env),--env-file .env,)

QDRANT_HEALTH_URL ?= http://localhost:6333/healthz
QDRANT_DASHBOARD_URL ?= http://localhost:6333/dashboard
RAG_API_PORT ?= 8085
LOCAL ?= 0

DOCS_DIR ?= ./docs
GOLDEN_DATASET ?= ./evals/golden_dataset.json

# Verbose mode: run `make V=1 <target>` to echo full commands
V ?= 0
Q := $(if $(filter 1 true yes,$(V)),,@)

.PHONY: help up down reset lint format security check-all report hooks test test-unit test-integration check clean \
	demo cloud-smoke rag-api prepare-beir prepare-multiformat sync-gpu \
	probe-fastembed probe-ollama probe-openai probe-google probe-voyage

# ---------------------------------------------------------------------------
# Help
# ---------------------------------------------------------------------------
help: ## Show available make targets
	@awk 'BEGIN {FS = ":.*## "; printf "\nUsage:\n  make \033[36m<target>\033[0m [V=1]\n\nTargets:\n"} \
		/^[a-zA-Z0-9_-]+:.*## / { printf "  \033[36m%-22s\033[0m %s\n", $$1, $$2 }' $(MAKEFILE_LIST)

# ---------------------------------------------------------------------------
# Infrastructure (Qdrant)
# ---------------------------------------------------------------------------
up: ## Start local Qdrant container and wait until healthy
	$(Q)$(COMPOSE) up -d
	@for i in $$(seq 1 30); do \
		if curl -fsS $(QDRANT_HEALTH_URL) >/dev/null 2>&1; then \
			echo "Qdrant is healthy at $(QDRANT_HEALTH_URL)"; \
			echo "Qdrant dashboard: $(QDRANT_DASHBOARD_URL)"; \
			exit 0; \
		fi; \
		sleep 1; \
	done; \
	echo "Timed out waiting for Qdrant at $(QDRANT_HEALTH_URL)" >&2; \
	exit 1

down: ## Stop local Qdrant container
	$(Q)$(COMPOSE) down

reset: ## Wipe local Qdrant storage & .vectorgate state, then start fresh Qdrant
	$(Q)$(COMPOSE) down -v
	$(Q)rm -rf qdrant_storage .vectorgate
	$(Q)$(MAKE) up

# ---------------------------------------------------------------------------
# Code Quality & Tests
# ---------------------------------------------------------------------------
lint: ## Run ruff linter
	$(Q)uv run ruff check .

format: ## Format codebase with ruff
	$(Q)uv run ruff format .

test: ## Run full pytest suite (unit + integration)
	$(Q)uv run pytest

test-unit: ## Run offline unit tests only
	$(Q)uv run pytest tests/unit

test-integration: ## Run live Qdrant integration tests
	$(Q)uv run pytest tests/integration

check: lint test-unit ## Run linter + offline unit tests

security: ## Run local security scans (zizmor, pip-audit)
	$(Q)uvx zizmor .github/workflows
	$(Q)uvx pip-audit

check-all: lint security test-unit ## Run all linters, security scans, and unit tests

report: ## Generate SonarQube-style quality & security gate report
	$(Q)uv run python scripts/generate_quality_report.py

hooks: ## Install opt-in git pre-commit and pre-push hooks
	$(Q)git config core.hooksPath .githooks
	$(Q)chmod +x .githooks/pre-commit .githooks/pre-push

clean: ## Remove local cache artifacts (.pytest_cache, .ruff_cache)
	$(Q)rm -rf .pytest_cache .ruff_cache

# ---------------------------------------------------------------------------
# Demos, Datasets & Environment
# ---------------------------------------------------------------------------
demo: ## Run 4-phase Blue/Green WAP CLI demo (LOCAL=1 for in-memory)
	$(Q)$(UV) run --no-sync $(if $(filter 1 true yes,$(LOCAL)),,$(UV_ENV)) python -m examples.cli_demo.run_demo $(if $(filter 1 true yes,$(LOCAL)),--local,)

cloud-smoke: ## Run Qdrant Cloud smoke test
	$(Q)$(UV) run --no-sync python -m examples.cloud_smoke.run_cloud_smoke

rag-api: ## Run FastAPI RAG demo server on RAG_API_PORT
	$(Q)$(UV) run --no-sync $(if $(filter 1 true yes,$(LOCAL)),,$(UV_ENV)) uvicorn examples.rag_api.app:app --reload --host 0.0.0.0 --port $(RAG_API_PORT)

prepare-beir: ## Download and prepare BEIR dataset (DATASET=scifact MAX_DOCS=1000)
	$(Q)$(UV) run --no-sync python -m examples.rag_api.beir_dataset --dataset $(or $(DATASET),scifact) --max-docs $(or $(MAX_DOCS),1000) --output-dir .datasets/$(or $(DATASET),scifact)

prepare-multiformat: ## Prepare multiformat dataset from BEIR
	$(Q)$(UV) run --no-sync python -m examples.rag_api.multiformat_dataset --dataset $(or $(DATASET),scifact) --max-docs $(or $(MAX_DOCS),100) --max-queries $(or $(MAX_QUERIES),25) --output-dir .datasets/$(or $(DATASET),scifact)-multiformat

sync-gpu: ## Install GPU optional dependencies via uv
	$(Q)$(UV) sync --extra gpu

# ---------------------------------------------------------------------------
# Embedding Provider Probes (build + eval against local docs)
# ---------------------------------------------------------------------------
define PROBE_PROVIDER
	$(Q)VECTORGATE_EMBEDDING_PROVIDER=$(1) $(UV) run --no-sync $(UV_ENV) vectorgate build --docs $(DOCS_DIR) --version probe-$(1) --overwrite
	$(Q)VECTORGATE_EMBEDDING_PROVIDER=$(1) $(UV) run --no-sync $(UV_ENV) vectorgate eval --collection docs_probe-$(1) --dataset $(GOLDEN_DATASET)
endef

probe-fastembed: ## Probe local FastEmbed provider (zero API keys)
	$(call PROBE_PROVIDER,fastembed)

probe-ollama: ## Probe local Ollama provider (OLLAMA_BASE_URL)
	$(call PROBE_PROVIDER,ollama)

probe-openai: ## Probe OpenAI provider (OPENAI_API_KEY + extra openai)
	$(call PROBE_PROVIDER,openai)

probe-google: ## Probe Google Gemini provider (GEMINI_API_KEY + extra google)
	$(call PROBE_PROVIDER,google)

probe-voyage: ## Probe Voyage AI / Anthropic provider (VOYAGE_API_KEY + extra voyage)
	$(call PROBE_PROVIDER,voyage)
