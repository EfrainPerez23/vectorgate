from csv import Error as CsvError
from csv import reader as csv_reader
from pathlib import Path
from typing import Final

from vectorgate.parsers.protocols.document_parser import DocumentParseError
from vectorgate.storage.constants import DEFAULT_ENCODING


class CsvParser:
    def parse(self, path: Path) -> str:
        try:
            with path.open("r", encoding=DEFAULT_ENCODING, newline="") as handle:
                rows: Final[list[list[str]]] = [
                    [cell.strip() for cell in row]
                    for row in csv_reader(handle)
                    if any(cell.strip() for cell in row)
                ]
        except (OSError, UnicodeDecodeError, CsvError) as exc:
            raise DocumentParseError(
                f"Failed to parse CSV file '{path.name}': {exc}"
            ) from exc
        if not rows:
            raise DocumentParseError(
                f"CSV document '{path.name}' contains no extractable rows."
            )
        if len(rows) == 1:
            return " | ".join(cell for cell in rows[0] if cell)
        headers: Final[list[str]] = rows[0]
        formatted: list[str] = []
        for row in rows[1:]:
            pairs: list[str] = []
            for idx, value in enumerate(row):
                if not value:
                    continue
                key = (
                    headers[idx]
                    if idx < len(headers) and headers[idx]
                    else f"col_{idx}"
                )
                pairs.append(f"{key}: {value}")
            if pairs:
                formatted.append(" | ".join(pairs))
        combined: Final[str] = "\n".join(formatted).strip()
        if not combined:
            raise DocumentParseError(
                f"CSV document '{path.name}' contains no extractable text."
            )
        return combined
