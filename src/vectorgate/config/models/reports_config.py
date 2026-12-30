from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field


class ReportsConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    enabled: bool = Field(
        default=True,
        description=(
            "Enable writing JSON execution reports for `vectorgate build` and `vectorgate eval` "
            "(override via VECTORGATE_REPORTS_ENABLED)."
        ),
    )
    output_dir: Path = Field(
        default=Path(".vectorgate/reports"),
        description=(
            "Base directory for JSON execution reports organized into gpu/ and cpu/ subdirectories "
            "(override via VECTORGATE_REPORTS_DIR)."
        ),
    )
