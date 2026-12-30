from pydantic import BaseModel, ConfigDict

from vectorgate.embeddings.models.gpu_device_info import GpuDeviceInfo


class HardwareInfo(BaseModel):
    model_config = ConfigDict(frozen=True)

    configured_device: str
    resolved_device: str
    cuda_available: bool
    onnx_providers: tuple[str, ...]
    cpu_count: int
    gpus: tuple[GpuDeviceInfo, ...] = ()
