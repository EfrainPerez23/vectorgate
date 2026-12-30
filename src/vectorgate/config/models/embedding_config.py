from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, SecretStr


class EmbeddingConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    provider: str = Field(
        default="fastembed",
        min_length=1,
        description=(
            "Embedding provider identifier (override via VECTORGATE_EMBEDDING_PROVIDER)."
        ),
    )
    model: str = Field(
        default="BAAI/bge-small-en-v1.5",
        min_length=1,
        description=(
            "Embedding model name used by the provider (override via VECTORGATE_EMBEDDING_MODEL)."
        ),
    )
    device: Literal["auto", "cpu", "gpu"] = Field(
        default="auto",
        description="Execution device mode for local embeddings ('auto', 'cpu', or 'gpu').",
    )
    batch_size: int = Field(
        default=256,
        gt=0,
        description="Batch size used when encoding documents and queries.",
    )
    cuda_device_ids: list[int] | None = Field(
        default=None,
        description="Optional CUDA GPU device IDs (e.g. [0]) for ONNX Runtime.",
    )
    gpu_max_memory: float = Field(
        default=0.85,
        gt=0.0,
        le=1.0,
        description="Maximum GPU VRAM utilization ratio (0-1] before warning or falling back.",
    )
    allow_low_vram: bool = Field(
        default=False,
        description="Allow GPU execution even when VRAM utilization exceeds gpu_max_memory.",
    )
    prompt_timeout_seconds: int = Field(
        default=300,
        gt=0,
        description="Seconds to wait for interactive low-VRAM prompt input before aborting.",
    )
    ollama_base_url: str = Field(
        default="http://localhost:11434",
        min_length=1,
        description="Base URL for a local Ollama server (override via OLLAMA_BASE_URL).",
    )
    openai_api_key: SecretStr | None = Field(
        default=None,
        description="Optional OpenAI API key (override via OPENAI_API_KEY).",
    )
    google_api_key: SecretStr | None = Field(
        default=None,
        description=(
            "Optional Google Gemini API key (override via GEMINI_API_KEY or GOOGLE_API_KEY)."
        ),
    )
    voyage_api_key: SecretStr | None = Field(
        default=None,
        description="Optional Voyage AI API key (override via VOYAGE_API_KEY).",
    )
