from collections.abc import Sequence
from pathlib import Path
from typing import Protocol, runtime_checkable


@runtime_checkable
class MultimodalEmbeddingProvider(Protocol):
    @property
    def image_dimension(self) -> int: ...

    @property
    def text_dimension(self) -> int: ...

    def embed_images(self, image_paths: Sequence[Path]) -> list[list[float]]: ...

    def embed_text_queries(self, queries: Sequence[str]) -> list[list[float]]: ...
