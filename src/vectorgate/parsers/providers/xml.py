from pathlib import Path
from typing import Final
from xml.etree.ElementTree import Element, ParseError, fromstring

from vectorgate.parsers.protocols.document_parser import DocumentParseError
from vectorgate.storage.constants import DEFAULT_ENCODING


def _strip_namespace(tag: str) -> str:
    if "}" in tag:
        return tag.split("}", 1)[1]
    return tag


def _flatten_xml(element: Element, prefix: str = "") -> list[str]:
    tag: Final[str] = _strip_namespace(element.tag)
    current_prefix: Final[str] = f"{prefix}.{tag}" if prefix else tag
    lines: list[str] = []

    if element.text is not None:
        text: Final[str] = element.text.strip()
        if text:
            lines.append(f"{current_prefix}: {text}")

    for attr_key in sorted(element.attrib.keys()):
        attr_val: Final[str] = element.attrib[attr_key].strip()
        if attr_val:
            lines.append(f"{current_prefix}.@{attr_key}: {attr_val}")

    for child in element:
        lines.extend(_flatten_xml(child, current_prefix))
        if child.tail is not None:
            tail: Final[str] = child.tail.strip()
            if tail:
                lines.append(f"{current_prefix}: {tail}")

    return lines


class XmlParser:
    def parse(self, path: Path) -> str:
        try:
            raw_xml: Final[str] = path.read_text(encoding=DEFAULT_ENCODING).strip()
        except (OSError, UnicodeDecodeError) as exc:
            raise DocumentParseError(
                f"Failed to parse XML file '{path.name}': {exc}"
            ) from exc

        if not raw_xml:
            raise DocumentParseError(
                f"XML document '{path.name}' contains no extractable text."
            )

        try:
            root: Final[Element] = fromstring(raw_xml)
            lines: Final[list[str]] = _flatten_xml(root)
        except (ParseError, ValueError) as exc:
            raise DocumentParseError(
                f"Failed to parse XML file '{path.name}': {exc}"
            ) from exc

        combined: Final[str] = "\n".join(lines).strip()
        if not combined:
            raise DocumentParseError(
                f"XML document '{path.name}' contains no extractable text."
            )
        return combined
