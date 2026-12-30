from pathlib import Path

from vectorgate.parsers.protocols.document_parser import DocumentParseError
from vectorgate.storage.constants import DEFAULT_ENCODING


class PlainTextParser:
    def parse(self, path: Path) -> str:
        try:
            text = path.read_text(encoding=DEFAULT_ENCODING).strip()
        except (OSError, UnicodeDecodeError) as exc:
            raise DocumentParseError(
                f"Failed to parse text file '{path.name}': {exc}"
            ) from exc
        if not text:
            raise DocumentParseError(
                f"Document '{path.name}' contains no extractable text."
            )
        return text
