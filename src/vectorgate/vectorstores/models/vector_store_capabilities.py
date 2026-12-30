from pydantic import BaseModel, ConfigDict, Field


class VectorStoreCapabilities(BaseModel):
    model_config = ConfigDict(frozen=True)

    native_aliases: bool = Field(
        default=True,
        description=(
            "Whether the database natively supports atomic alias resolution and swapping. "
            "When False (e.g. ChromaDB), VectorGate falls back to control-plane alias pointers."
        ),
    )
    cross_dimension_aliases: bool = Field(
        default=True,
        description=(
            "Whether an alias can be swapped between collections of different vector dimensions. "
            "False for single-index namespace backends such as Pinecone."
        ),
    )
    named_vectors: bool = Field(
        default=False,
        description=(
            "Whether the backend supports multiple named vectors per point "
            "(required for multimodal CLIP text+image indexing)."
        ),
    )
    editable_metadata: bool = Field(
        default=True,
        description="Whether collection-level metadata can be stored and updated.",
    )
