from pathlib import Path

from pydantic import BaseModel, ConfigDict


class BuildSummary(BaseModel):
    model_config = ConfigDict(frozen=True)

    collection_name: str
    documents_processed: int
    total_chunks: int
    duration_seconds: float
    execution_device: str = "CPU"
    report_path: Path | None = None
