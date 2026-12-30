from pathlib import Path

from pydantic import BaseModel, ConfigDict


class BeirExportSummary(BaseModel):
    model_config = ConfigDict(frozen=True)

    dataset_name: str
    output_dir: Path
    docs_dir: Path
    golden_dataset_path: Path
    docs_exported: int
    queries_exported: int
