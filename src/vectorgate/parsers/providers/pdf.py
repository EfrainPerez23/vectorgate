from pathlib import Path
from typing import Final

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from vectorgate.parsers.protocols.document_parser import DocumentParseError


class PdfParser:
    def parse(self, path: Path) -> str:
        try:
            reader: Final[PdfReader] = PdfReader(str(path))
            pages: Final[list[str]] = [
                text.strip()
                for page in reader.pages
                if (text := (page.extract_text() or "").strip())
            ]
        except (OSError, PdfReadError, ValueError) as exc:
            raise DocumentParseError(
                f"Failed to parse PDF file '{path.name}': {exc}"
            ) from exc
        combined: Final[str] = "\n\n".join(pages).strip()
        if not combined:
            raise DocumentParseError(
                f"PDF document '{path.name}' contains no extractable text."
            )
        return combined
