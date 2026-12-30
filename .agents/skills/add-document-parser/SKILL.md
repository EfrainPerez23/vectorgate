---
name: add-document-parser
description: Step-by-step workflow and coding standards for adding or swapping a DocumentParser in VectorGate's standalone parsers module (`src/vectorgate/parsers/`). Works across any AI coding agent (Antigravity, Claude Code, Codex, Cursor, Gemini CLI).
---

# Add or Swap a DocumentParser in VectorGate

Follow this workflow whenever you add support for a new file format or replace an existing parser in VectorGate.

## Architecture Overview

Document parsing lives in its own vertical-slice module (`src/vectorgate/parsers/`) using the **Factory + Registry** pattern:

- `src/vectorgate/parsers/protocols/document_parser.py` — `DocumentParser` protocol (`parse(path: Path) -> str`) and `DocumentParseError`.
- `src/vectorgate/parsers/providers/<format>.py` — one file per concrete parser implementation (e.g., `pdf.py`, `docx.py`, `xml.py`).
- `src/vectorgate/parsers/registry.py` — `DEFAULT_PARSERS: Final[dict[str, DocumentParser]]`, the single central dictionary mapping file extensions to parser instances.
- `src/vectorgate/parsers/factory.py` — `DocumentParserFactory` (resolves parsers by extension and supports runtime `register(ext, parser)` overrides).
- `src/vectorgate/parsers/__init__.py` — public re-exports.

## Step-by-Step Checklist

### 1. Implement the Parser Provider
Create `src/vectorgate/parsers/providers/<format>.py`:
- Prefer `from <module> import <symbol>` over bare `import <module>`.
- Use strict Python 3.11+ type hints and `Final[...]` (`from typing import Final`) for constants and immutable local variables.
- Implement `parse(self, path: Path) -> str` returning clean, deterministic text (no random ordering; sort dict keys if flattening structured data).
- Catch library/IO/encoding exceptions and wrap them in `DocumentParseError(f"Failed to parse <FORMAT> file '{path.name}': {exc}") from exc` so the CLI always exits cleanly with code `1` and the filename.
- If the extracted text is empty after `.strip()`, raise `DocumentParseError(f"<FORMAT> document '{path.name}' contains no extractable text.")`.
- Prefer lightweight, zero-API-cost, pure-Python local libraries. If a new dependency is needed, add it to `pyproject.toml` under `[project.dependencies]`.

### 2. Export and Register the Parser
1. Export the new parser class in `src/vectorgate/parsers/providers/__init__.py` and `src/vectorgate/parsers/__init__.py`.
2. Add or update the extension mapping in `DEFAULT_PARSERS` inside `src/vectorgate/parsers/registry.py` (lowercase extension with leading dot, e.g. `".xml": XmlParser()`).

### 3. Update Centralized Config & Schema
1. Add the new extension to `indexer.supported_extensions` in `src/vectorgate/defaults.yaml`.
2. Regenerate `src/vectorgate/defaults.schema.json`:
   ```bash
   uv run python -c "
   import json
   from pathlib import Path
   from vectorgate.config import VectorGateConfig
   schema = VectorGateConfig.model_json_schema(by_alias=False)
   Path('src/vectorgate/defaults.schema.json').write_text(json.dumps(schema, indent=2) + '\n', encoding='utf-8')
   "
   ```

### 4. Write Tests (TDD / `unittest.TestCase`)
1. In `tests/unit/parsers/test_parsers.py`:
   - Add a test generating a real sample file of the new format and verifying `DocumentParserFactory.create_default().parse(path)` extracts the expected text.
   - Add a corrupted/unreadable sample to `test_corrupted_or_unreadable_files_raise_domain_error_with_filename` verifying `DocumentParseError` includes the filename.
2. In `tests/unit/indexing/test_service.py`:
   - Update `test_defaults_yaml_includes_all_supported_extensions` and `test_build_ingests_all_supported_formats_deterministically_with_valid_payloads` if the new format is built-in.

### 5. Verify Definition of Done
```bash
uv run ruff check .
uv run pytest tests/unit
```
All checks and tests must pass with zero warnings.

