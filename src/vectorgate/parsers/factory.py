from collections.abc import Mapping
from pathlib import Path
from typing import Final

from vectorgate.parsers.protocols import DocumentParseError, DocumentParser
from vectorgate.parsers.registry import DEFAULT_PARSERS


class DocumentParserFactory:
    """Extensible Factory + Registry that resolves a DocumentParser by file extension."""

    def __init__(self, parsers: Mapping[str, DocumentParser] | None = None) -> None:
        self._parsers: dict[str, DocumentParser] = {}
        if parsers:
            for ext, parser in parsers.items():
                self.register(ext, parser)

    @staticmethod
    def _normalize_extension(extension: str) -> str:
        normalized: Final[str] = extension.strip().lower()
        if not normalized:
            raise ValueError("File extension must not be empty.")
        return normalized if normalized.startswith(".") else f".{normalized}"

    def register(self, extension: str, parser: DocumentParser) -> None:
        self._parsers[self._normalize_extension(extension)] = parser

    def get_parser(self, path: Path) -> DocumentParser:
        ext: Final[str] = path.suffix.lower()
        parser: Final[DocumentParser | None] = self._parsers.get(ext)
        if parser is None:
            raise DocumentParseError(
                f"No parser registered for extension '{ext or '<none>'}' (file: '{path.name}')."
            )
        return parser

    def parse(self, path: Path) -> str:
        return self.get_parser(path).parse(path)

    @property
    def supported_extensions(self) -> tuple[str, ...]:
        return tuple(sorted(self._parsers.keys()))

    @classmethod
    def create_default(cls) -> "DocumentParserFactory":
        return cls(DEFAULT_PARSERS)
