from pathlib import Path
from typing import Final

from bs4 import BeautifulSoup

from vectorgate.parsers.protocols.document_parser import DocumentParseError
from vectorgate.storage.constants import DEFAULT_ENCODING

_STRIP_TAGS: Final[tuple[str, ...]] = (
    "script",
    "style",
    "noscript",
    "nav",
    "footer",
    "header",
)


class HtmlParser:
    def parse(self, path: Path) -> str:
        try:
            raw_html: Final[str] = path.read_text(encoding=DEFAULT_ENCODING)
            soup = BeautifulSoup(raw_html, "html.parser")
            for tag in soup(_STRIP_TAGS):
                tag.decompose()
            lines: Final[list[str]] = [
                line.strip()
                for line in soup.get_text(separator="\n").splitlines()
                if line.strip()
            ]
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            raise DocumentParseError(
                f"Failed to parse HTML file '{path.name}': {exc}"
            ) from exc
        combined: Final[str] = "\n".join(lines).strip()
        if not combined:
            raise DocumentParseError(
                f"HTML document '{path.name}' contains no extractable text."
            )
        return combined
