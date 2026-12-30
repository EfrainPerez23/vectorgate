from pydantic import BaseModel, ConfigDict


class GpuDeviceInfo(BaseModel):
    model_config = ConfigDict(frozen=True)

    index: int
    name: str
    memory_total_mb: int
    memory_used_mb: int
    memory_free_mb: int

    @property
    def utilization_percent(self) -> float:
        if self.memory_total_mb <= 0:
            return 0.0
        return (self.memory_used_mb / self.memory_total_mb) * 100.0
