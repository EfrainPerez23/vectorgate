from typing import Final

from vectorgate.parsers.protocols import DocumentParser
from vectorgate.parsers.providers import (
    CsvParser,
    DocxParser,
    HtmlParser,
    ImageOcrParser,
    JsonParser,
    PdfParser,
    PlainTextParser,
    PptxParser,
    XlsxParser,
    XmlParser,
)

_PLAIN_TEXT_PARSER: Final[PlainTextParser] = PlainTextParser()
_HTML_PARSER: Final[HtmlParser] = HtmlParser()
_JSON_PARSER: Final[JsonParser] = JsonParser()
_IMAGE_OCR_PARSER: Final[ImageOcrParser] = ImageOcrParser()

# Central extension -> parser mapping.
# To add or swap a built-in parser for any file type, update this dictionary.
DEFAULT_PARSERS: Final[dict[str, DocumentParser]] = {
    ".md": _PLAIN_TEXT_PARSER,
    ".txt": _PLAIN_TEXT_PARSER,
    ".pdf": PdfParser(),
    ".docx": DocxParser(),
    ".html": _HTML_PARSER,
    ".htm": _HTML_PARSER,
    ".csv": CsvParser(),
    ".json": _JSON_PARSER,
    ".jsonl": _JSON_PARSER,
    ".xlsx": XlsxParser(),
    ".pptx": PptxParser(),
    ".xml": XmlParser(),
    ".png": _IMAGE_OCR_PARSER,
    ".jpg": _IMAGE_OCR_PARSER,
    ".jpeg": _IMAGE_OCR_PARSER,
    ".webp": _IMAGE_OCR_PARSER,
}
