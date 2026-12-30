# Contributing to VectorGate

Contributions are welcome—whether you are adding a new document parser, embedding provider, vector database adapter, remote storage backend, or improving the Write-Audit-Publish (WAP) core.

## Local Development Setup

```bash
git clone https://github.com/EfrainPerez23/vectorgate.git
cd vectorgate

uv sync
make up         # Start hardened local Qdrant container
make hooks      # Optional: enable .githooks/ pre-commit and pre-push checks
```

## Quality & Security Checks

Run the full local quality gate before opening a pull request:

```bash
make check-all  # Ruff lint + zizmor + pip-audit + offline unit tests
make test       # Full unit + live Qdrant integration suite (requires `make up`)
```

Individual checks:

```bash
uv run ruff check .
uvx black --check .
uvx yamllint .
docker compose config -q
```

## Extending VectorGate

Follow the project-local guides and agent skills to keep new adapters aligned with VectorGate's vertical-slice architecture and 6 non-negotiable invariants (`AGENTS.md`):

- **Document Parsers:** [`.agents/skills/add-document-parser/SKILL.md`](.agents/skills/add-document-parser/SKILL.md)
- **Embedding Providers:** [`.agents/skills/add-embedding-provider/SKILL.md`](.agents/skills/add-embedding-provider/SKILL.md)
- **Vector Store Providers:** [`.agents/skills/add-vector-store-provider/SKILL.md`](.agents/skills/add-vector-store-provider/SKILL.md)
- **Remote Storage Backends:** [`.agents/skills/add-storage-backend/SKILL.md`](.agents/skills/add-storage-backend/SKILL.md)

## Coding & Commit Conventions

- Python `3.11+` with strict type hints, `Final[...]` for constants, and `from <module> import <symbol>` imports.
- Group unit and integration tests under `unittest.TestCase` classes mirroring `src/vectorgate/`.
- Keep third-party cloud/DB SDKs isolated in optional `pyproject.toml` extras so default local/CI runs remain `$0` and fast.
- Use [Conventional Commits](https://www.conventionalcommits.org/) (`feat:`, `fix:`, `ci:`, `docs:`, `refactor:`, `test:`).
- Never commit `.env` files, API keys, credentials, or local storage volumes.
