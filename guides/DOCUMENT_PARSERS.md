# Document Parsers Guide

VectorGate includes a modular, zero-cost **Factory + Registry** parsing layer (`src/vectorgate/parsers/`) that extracts clean text from enterprise document formats before chunking and embedding.

> [!TIP]
> **Using an AI coding agent (Antigravity, Claude Code, Codex, Cursor, Gemini CLI)?**
> This repository includes an agent-agnostic skill at [`.agents/skills/add-document-parser/SKILL.md`](../.agents/skills/add-document-parser/SKILL.md) that automates adding or swapping a `DocumentParser` (including OCR and VLM captioning parsers) following all VectorGate coding standards and offline unit tests.

---

## Built-in Supported Formats

| Extension(s) | Parser Class | Library / Extra |
| :--- | :--- | :--- |
| `.md`, `.txt` | `PlainTextParser` | Python stdlib (built-in) |
| `.pdf` | `PdfParser` | `pypdf` (built-in) |
| `.docx` | `DocxParser` | `python-docx` (built-in) |
| `.html`, `.htm` | `HtmlParser` | `beautifulsoup4` (built-in) |
| `.csv` | `CsvParser` | Python `csv` (built-in) |
| `.json`, `.jsonl` | `JsonParser` | Python `json` (built-in) |
| `.xlsx` | `XlsxParser` | `openpyxl` (built-in) |
| `.pptx` | `PptxParser` | `python-pptx` (built-in) |
| `.xml` | `XmlParser` | Python `xml.etree.ElementTree` (built-in) |
| `.png`, `.jpg`, `.jpeg`, `.webp` | `ImageOcrParser` | Optional `vision` extra (`uv sync --extra vision` — `pillow` + `rapidocr-onnxruntime`) |

> **Tip:** To enable local OCR for image files, install the `vision` extra:
> ```bash
> uv sync --extra vision
> ```

---

## Architecture

- **`src/vectorgate/parsers/protocols/`** — `DocumentParser` protocol (`parse(path: Path, encoding: str = "utf-8") -> str`).
- **`src/vectorgate/parsers/providers/`** — One file per parser (e.g., `pdf_parser.py`, `docx_parser.py`, `image_ocr_parser.py`).
- **`src/vectorgate/parsers/registry.py`** — `DEFAULT_PARSERS`: central `extension -> DocumentParser` mapping.
- **`src/vectorgate/parsers/factory.py`** — `DocumentParserFactory`: resolves the parser for a file extension and supports runtime `register(...)` overrides.

---

## Swapping or Adding a Parser

### Option A: Runtime override (no core edits)
```python
from pathlib import Path
from vectorgate.parsers import DocumentParserFactory


class CustomPdfParser:
    def parse(self, path: Path, encoding: str = "utf-8") -> str:
        return f"custom extracted text from {path.name}"


factory = DocumentParserFactory()
factory.register(".pdf", CustomPdfParser())
```

### Option B: Built-in parser in the repository
1. Create `src/vectorgate/parsers/providers/<format>_parser.py` implementing `DocumentParser` (`parse(self, path: Path, encoding: str = "utf-8") -> str`).
   - If the parser uses an optional third-party library or VLM API, lazy-import it inside `parse()` and raise an actionable `ImportError` / `RuntimeError` if missing.
2. Export the class in `src/vectorgate/parsers/providers/__init__.py` and register its extension(s) in `DEFAULT_PARSERS` (`src/vectorgate/parsers/registry.py`).
3. Add the extension(s) to `indexer.supported_extensions` in `src/vectorgate/defaults.yaml` and regenerate `src/vectorgate/defaults.schema.json` if needed.
4. Add offline unit tests in `tests/unit/parsers/test_parsers.py` and verify with `make check`.

For the full agent-agnostic checklist, see `.agents/skills/add-document-parser/SKILL.md`.

