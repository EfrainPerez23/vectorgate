from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class CollectionInfo(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str = Field(min_length=1, description="Collection / table / namespace name.")
    dimension: int | None = Field(
        default=None,
        description="Primary vector dimension if known.",
    )
    named_vectors: dict[str, int] | None = Field(
        default=None,
        description="Mapping of named vector keys to their dimensions if multimodal.",
    )
    metadata: dict[str, Any] | None = Field(
        default=None,
        description="Optional collection-level metadata.",
    )
