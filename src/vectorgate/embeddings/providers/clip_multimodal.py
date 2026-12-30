from collections.abc import Iterable, Sequence
from importlib import import_module
from pathlib import Path
from typing import Any, Final, Literal, Protocol

from vectorgate.embeddings.providers.fastembed import get_available_onnx_providers

_VISION_INSTALL_HINT: Final[str] = (
    "Install optional vision dependencies with: uv sync --extra vision "
    "(or pip install 'vectorgate[vision]')."
)


class _VectorBackend(Protocol):
    def embed(self, items: Sequence[str]) -> Iterable[Sequence[float]]: ...


class ClipMultimodalEmbeddingProvider:
    """Local FastEmbed CLIP adapter for aligned image and text query embeddings."""

    def __init__(
        self,
        vision_model: str = "Qdrant/clip-ViT-B-32-vision",
        text_model: str = "Qdrant/clip-ViT-B-32-text",
        device: Literal["auto", "cpu", "gpu"] = "auto",
        cuda_device_ids: Sequence[int] | None = None,
        vision_backend: _VectorBackend | None = None,
        text_backend: _VectorBackend | None = None,
    ) -> None:
        self._vision_model_name: Final[str] = vision_model
        self._text_model_name: Final[str] = text_model
        self._device: Final[Literal["auto", "cpu", "gpu"]] = device
        self._cuda_device_ids: Final[tuple[int, ...] | None] = (
            tuple(cuda_device_ids) if cuda_device_ids is not None else None
        )
        self._vision_backend: _VectorBackend | None = vision_backend
        self._text_backend: _VectorBackend | None = text_backend
        self._image_dimension: int | None = None
        self._text_dimension: int | None = None

    def _build_backend_kwargs(self, model_name: str) -> dict[str, Any]:
        available: Final[list[str]] = get_available_onnx_providers()
        cuda_available: Final[bool] = "CUDAExecutionProvider" in available

        if self._device == "gpu":
            if not cuda_available:
                raise RuntimeError(
                    "GPU mode requested for CLIP multimodal embeddings, but "
                    "'CUDAExecutionProvider' is not available. "
                    "Install GPU dependencies with: uv sync --extra gpu --extra vision"
                )
            use_cuda = True
        elif self._device == "cpu":
            use_cuda = False
        else:
            use_cuda = cuda_available

        kwargs: dict[str, Any] = {
            "model_name": model_name,
            "providers": (
                ["CUDAExecutionProvider"] if use_cuda else ["CPUExecutionProvider"]
            ),
        }
        if use_cuda and self._cuda_device_ids is not None:
            kwargs["device_ids"] = list(self._cuda_device_ids)
        return kwargs

    def _get_vision_backend(self) -> _VectorBackend:
        if self._vision_backend is not None:
            return self._vision_backend
        try:
            import_module("PIL.Image")
            fastembed_mod = import_module("fastembed")
            image_embedding_cls = fastembed_mod.ImageEmbedding
        except ImportError as exc:
            raise RuntimeError(
                f"CLIP multimodal image embedding requires the optional 'vision' extra. "
                f"{_VISION_INSTALL_HINT}"
            ) from exc
        self._vision_backend = image_embedding_cls(
            **self._build_backend_kwargs(self._vision_model_name)
        )
        return self._vision_backend

    def _get_text_backend(self) -> _VectorBackend:
        if self._text_backend is not None:
            return self._text_backend
        try:
            fastembed_mod = import_module("fastembed")
            text_embedding_cls = fastembed_mod.TextEmbedding
        except ImportError as exc:
            raise RuntimeError(
                f"CLIP multimodal text embedding requires 'fastembed'. {exc}"
            ) from exc
        self._text_backend = text_embedding_cls(
            **self._build_backend_kwargs(self._text_model_name)
        )
        return self._text_backend

    @staticmethod
    def _to_float_list(vector: Sequence[float]) -> list[float]:
        return [float(value) for value in vector]

    def embed_images(self, image_paths: Sequence[Path]) -> list[list[float]]:
        if not image_paths:
            return []
        backend: Final[_VectorBackend] = self._get_vision_backend()
        vectors: Final[list[list[float]]] = [
            self._to_float_list(vec)
            for vec in backend.embed([str(path) for path in image_paths])
        ]
        if vectors and self._image_dimension is None:
            self._image_dimension = len(vectors[0])
        return vectors

    def embed_text_queries(self, queries: Sequence[str]) -> list[list[float]]:
        if not queries:
            return []
        backend: Final[_VectorBackend] = self._get_text_backend()
        vectors: Final[list[list[float]]] = [
            self._to_float_list(vec) for vec in backend.embed(list(queries))
        ]
        if vectors and self._text_dimension is None:
            self._text_dimension = len(vectors[0])
        return vectors

    @property
    def text_dimension(self) -> int:
        if self._text_dimension is None:
            probe = self.embed_text_queries(["dimension probe"])
            self._text_dimension = len(probe[0])
        return self._text_dimension

    @property
    def image_dimension(self) -> int:
        if self._image_dimension is None:
            self._image_dimension = self.text_dimension
        return self._image_dimension
