from pydantic import BaseModel, ConfigDict, Field


class MultimodalConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    enabled: bool = Field(
        default=False,
        description=(
            "Enable multimodal CLIP named-vector indexing and retrieval "
            "(override via VECTORGATE_MULTIMODAL_ENABLED)."
        ),
    )
    vision_model: str = Field(
        default="Qdrant/clip-ViT-B-32-vision",
        min_length=1,
        description=(
            "Local FastEmbed CLIP vision model for image embeddings "
            "(override via VECTORGATE_MULTIMODAL_VISION_MODEL)."
        ),
    )
    text_model: str = Field(
        default="Qdrant/clip-ViT-B-32-text",
        min_length=1,
        description=(
            "Local FastEmbed CLIP text model aligned with the vision model "
            "(override via VECTORGATE_MULTIMODAL_TEXT_MODEL)."
        ),
    )
    text_vector_name: str = Field(
        default="text",
        min_length=1,
        description=(
            "Qdrant named vector key for text chunk embeddings in multimodal collections "
            "(override via VECTORGATE_MULTIMODAL_TEXT_VECTOR_NAME)."
        ),
    )
    image_vector_name: str = Field(
        default="image",
        min_length=1,
        description=(
            "Qdrant named vector key for visual image embeddings in multimodal collections "
            "(override via VECTORGATE_MULTIMODAL_IMAGE_VECTOR_NAME)."
        ),
    )
