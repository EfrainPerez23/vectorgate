from pathlib import Path
from typing import Final
from zipfile import BadZipFile

from docx import Document
from docx.opc.exceptions import PackageNotFoundError

from vectorgate.parsers.protocols.document_parser import DocumentParseError


class DocxParser:
    def parse(self, path: Path) -> str:
        try:
            doc = Document(str(path))
            sections: list[str] = [
                text for p in doc.paragraphs if (text := p.text.strip())
            ]
            for table in doc.tables:
                for row in table.rows:
                    cells: list[str] = [
                        cell.text.strip() for cell in row.cells if cell.text.strip()
                    ]
                    if cells:
                        sections.append(" | ".join(cells))
        except (OSError, BadZipFile, PackageNotFoundError, ValueError, KeyError) as exc:
            raise DocumentParseError(
                f"Failed to parse DOCX file '{path.name}': {exc}"
            ) from exc
        combined: Final[str] = "\n".join(sections).strip()
        if not combined:
            raise DocumentParseError(
                f"DOCX document '{path.name}' contains no extractable text."
            )
        return combined
