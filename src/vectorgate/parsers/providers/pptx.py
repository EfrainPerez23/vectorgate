from pathlib import Path
from typing import Final
from zipfile import BadZipFile

from pptx import Presentation
from pptx.exc import PackageNotFoundError

from vectorgate.parsers.protocols.document_parser import DocumentParseError


class PptxParser:
    def parse(self, path: Path) -> str:
        try:
            presentation = Presentation(str(path))
            slides: list[str] = []
            for idx, slide in enumerate(presentation.slides, start=1):
                lines: list[str] = []
                for shape in slide.shapes:
                    if shape.has_text_frame:
                        text = shape.text_frame.text.strip()
                        if text:
                            lines.append(text)
                    if shape.has_table:
                        for row in shape.table.rows:
                            cells = [
                                cell.text.strip()
                                for cell in row.cells
                                if cell.text.strip()
                            ]
                            if cells:
                                lines.append(" | ".join(cells))
                if lines:
                    slides.append(f"Slide {idx}:\n" + "\n".join(lines))
        except (OSError, BadZipFile, PackageNotFoundError, ValueError, KeyError) as exc:
            raise DocumentParseError(
                f"Failed to parse PPTX file '{path.name}': {exc}"
            ) from exc
        combined: Final[str] = "\n\n".join(slides).strip()
        if not combined:
            raise DocumentParseError(
                f"PPTX document '{path.name}' contains no extractable text."
            )
        return combined
