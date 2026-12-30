from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class IndexerConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    chunk_size: int = Field(
        default=500,
        gt=0,
        description="Maximum number of characters per document chunk.",
    )
    overlap: int = Field(
        default=50,
        ge=0,
        description="Number of overlapping characters between consecutive chunks.",
    )
    supported_extensions: frozenset[str] = Field(
        default=frozenset({".md", ".txt"}),
        description="File extensions included when scanning a documents directory.",
    )
    collection_prefix: str = Field(
        default="docs_",
        min_length=1,
        description="Prefix prepended to version names when creating Qdrant collections.",
    )
    version_pattern: str = Field(
        default=r"^[A-Za-z0-9][A-Za-z0-9._-]*$",
        min_length=1,
        description="Regular expression validating collection version identifiers.",
    )
    upsert_batch_size: int = Field(
        default=256,
        gt=0,
        description="Maximum number of Qdrant points sent per upsert request.",
    )

    @model_validator(mode="after")
    def validate_overlap_less_than_chunk_size(self) -> Self:
        if self.overlap >= self.chunk_size:
            raise ValueError(
                f"overlap ({self.overlap}) must be less than chunk_size ({self.chunk_size})"
            )
        return self
