from pathlib import Path
from typing import Protocol, runtime_checkable


class DocumentParseError(ValueError):
    """Raised when a document cannot be parsed or produces no readable text."""


@runtime_checkable
class DocumentParser(Protocol):
    def parse(self, path: Path) -> str:
        """Extract clean, deterministic text from the given file path."""
        ...
