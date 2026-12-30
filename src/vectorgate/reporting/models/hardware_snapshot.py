from pydantic import BaseModel, ConfigDict, Field

from vectorgate.embeddings.models.gpu_device_info import GpuDeviceInfo


class HardwareSnapshot(BaseModel):
    model_config = ConfigDict(frozen=True)

    timestamp: str = Field(min_length=1)
    configured_device: str = Field(min_length=1)
    resolved_device: str = Field(min_length=1)
    cuda_available: bool
    cpu_model: str | None = Field(default=None)
    cpu_count: int = Field(ge=1)
    host_memory_total_mb: int | None = Field(default=None, ge=0)
    host_memory_available_mb: int | None = Field(default=None, ge=0)
    gpus: tuple[GpuDeviceInfo, ...] = Field(default=())
