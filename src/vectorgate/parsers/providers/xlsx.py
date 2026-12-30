from pathlib import Path
from typing import Final
from zipfile import BadZipFile

from openpyxl import load_workbook
from openpyxl.utils.exceptions import InvalidFileException

from vectorgate.parsers.protocols.document_parser import DocumentParseError


class XlsxParser:
    def parse(self, path: Path) -> str:
        try:
            workbook = load_workbook(filename=str(path), read_only=True, data_only=True)
            sections: list[str] = []
            try:
                for sheet in workbook.worksheets:
                    sheet_rows: list[str] = []
                    for row in sheet.iter_rows(values_only=True):
                        cells = [
                            str(cell).strip()
                            for cell in row
                            if cell is not None and str(cell).strip()
                        ]
                        if cells:
                            sheet_rows.append(" | ".join(cells))
                    if sheet_rows:
                        sections.append(
                            f"Sheet: {sheet.title}\n" + "\n".join(sheet_rows)
                        )
            finally:
                workbook.close()
        except (OSError, BadZipFile, InvalidFileException, ValueError, KeyError) as exc:
            raise DocumentParseError(
                f"Failed to parse XLSX file '{path.name}': {exc}"
            ) from exc
        combined: Final[str] = "\n\n".join(sections).strip()
        if not combined:
            raise DocumentParseError(
                f"XLSX document '{path.name}' contains no extractable text."
            )
        return combined
