from typing import TypeAlias

from pydantic import BaseModel, ConfigDict, Field

from vectorgate.reporting.models.hardware_snapshot import HardwareSnapshot
from vectorgate.reporting.models.phase_timings import PhaseTimings

ReportMetricValue: TypeAlias = str | int | float | bool | None


class ExecutionReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    command: str = Field(min_length=1)
    timestamp: str = Field(min_length=1)
    device: str = Field(min_length=1)
    pre_hardware: HardwareSnapshot
    post_hardware: HardwareSnapshot
    timings: PhaseTimings
    metrics: dict[str, ReportMetricValue] = Field(default_factory=dict)
