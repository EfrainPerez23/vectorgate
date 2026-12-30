from json import JSONDecodeError, loads
from pathlib import Path
from typing import Any, Final

from vectorgate.parsers.protocols.document_parser import DocumentParseError
from vectorgate.storage.constants import DEFAULT_ENCODING


def _flatten_json(value: Any, prefix: str = "") -> list[str]:
    if isinstance(value, dict):
        lines: list[str] = []
        for key in sorted(value.keys(), key=str):
            child_prefix = f"{prefix}.{key}" if prefix else str(key)
            lines.extend(_flatten_json(value[key], child_prefix))
        return lines
    if isinstance(value, list):
        lines = []
        for item in value:
            lines.extend(_flatten_json(item, prefix))
        return lines
    if value is None:
        return []
    text = str(value).strip()
    if not text:
        return []
    return [f"{prefix}: {text}" if prefix else text]


class JsonParser:
    def parse(self, path: Path) -> str:
        try:
            raw: Final[str] = path.read_text(encoding=DEFAULT_ENCODING).strip()
            if not raw:
                raise DocumentParseError(
                    f"JSON document '{path.name}' contains no extractable text."
                )
            lines: list[str] = []
            if path.suffix.lower() == ".jsonl":
                for line in raw.splitlines():
                    stripped = line.strip()
                    if not stripped:
                        continue
                    record = loads(stripped)
                    record_lines = _flatten_json(record)
                    if record_lines:
                        lines.append(" | ".join(record_lines))
            else:
                data = loads(raw)
                lines = _flatten_json(data)
        except DocumentParseError:
            raise
        except (OSError, UnicodeDecodeError, JSONDecodeError, ValueError) as exc:
            raise DocumentParseError(
                f"Failed to parse JSON file '{path.name}': {exc}"
            ) from exc
        combined: Final[str] = "\n".join(lines).strip()
        if not combined:
            raise DocumentParseError(
                f"JSON document '{path.name}' contains no extractable text."
            )
        return combined
