from collections.abc import Callable
from importlib import import_module
from pathlib import Path
from typing import Final

from vectorgate.parsers.protocols import DocumentParseError

IMAGE_EXTENSIONS: Final[frozenset[str]] = frozenset({".png", ".jpg", ".jpeg", ".webp"})
_VISION_INSTALL_HINT: Final[str] = (
    "Install optional vision dependencies with: uv sync --extra vision "
    "(or pip install 'vectorgate[vision]')."
)

OcrEngine = Callable[[str], tuple[list[tuple[object, str, float]] | None, object]]


class ImageOcrParser:
    """Local ONNX Runtime OCR parser for PNG, JPEG, and WebP images."""

    def __init__(self, ocr_engine: OcrEngine | None = None) -> None:
        self._ocr_engine: OcrEngine | None = ocr_engine

    def _get_engine(self) -> OcrEngine:
        if self._ocr_engine is not None:
            return self._ocr_engine
        try:
            module = import_module("rapidocr_onnxruntime")
            rapid_ocr_cls = module.RapidOCR
        except ImportError as exc:
            raise DocumentParseError(
                f"Image OCR requires the optional 'vision' extra. {_VISION_INSTALL_HINT}"
            ) from exc
        self._ocr_engine = rapid_ocr_cls()
        return self._ocr_engine

    def _validate_image(self, path: Path) -> None:
        if not path.is_file():
            raise DocumentParseError(
                f"Failed to parse IMAGE file '{path.name}': file not found."
            )
        try:
            pil_image = import_module("PIL.Image")
        except ImportError:
            return
        try:
            with pil_image.open(path) as img:
                img.verify()
        except Exception as exc:
            raise DocumentParseError(
                f"Failed to parse IMAGE file '{path.name}': {exc}"
            ) from exc

    def parse(self, path: Path) -> str:
        engine: Final[OcrEngine] = self._get_engine()
        self._validate_image(path)
        try:
            result, _ = engine(str(path))
        except DocumentParseError as exc:
            raise DocumentParseError(str(exc)) from exc
        except Exception as exc:
            raise DocumentParseError(
                f"Failed to parse IMAGE file '{path.name}': {exc}"
            ) from exc

        lines: list[str] = []
        if result:
            for item in result:
                if len(item) >= 2 and isinstance(item[1], str):
                    cleaned = item[1].strip()
                    if cleaned:
                        lines.append(cleaned)

        extracted: Final[str] = "\n".join(lines).strip()
        if not extracted:
            raise DocumentParseError(
                f"IMAGE document '{path.name}' contains no extractable text."
            )
        return extracted
