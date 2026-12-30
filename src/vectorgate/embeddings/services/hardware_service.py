from os import cpu_count
from subprocess import CalledProcessError, run
from typing import Final

from vectorgate.config import VectorGateConfig, load_config
from vectorgate.embeddings.constants.defaults import CUDA_EXECUTION_PROVIDER
from vectorgate.embeddings.models.gpu_device_info import GpuDeviceInfo
from vectorgate.embeddings.models.hardware_info import HardwareInfo
from vectorgate.embeddings.providers.fastembed import get_available_onnx_providers


def query_nvidia_gpus() -> list[tuple[int, str, int, int, int]]:
    try:
        result = run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,memory.used,memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
    except (FileNotFoundError, CalledProcessError, TimeoutError, OSError):
        return []

    gpus: list[tuple[int, str, int, int, int]] = []
    for line in result.stdout.strip().splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 5:
            continue
        try:
            gpus.append(
                (
                    int(parts[0]),
                    parts[1],
                    int(float(parts[2])),
                    int(float(parts[3])),
                    int(float(parts[4])),
                )
            )
        except ValueError:
            continue
    return gpus


def inspect_hardware(config: VectorGateConfig | None = None) -> HardwareInfo:
    resolved_config: Final[VectorGateConfig] = (
        config if config is not None else load_config()
    )
    providers: Final[list[str]] = get_available_onnx_providers()
    cuda_available: Final[bool] = CUDA_EXECUTION_PROVIDER in providers
    configured_device: Final[str] = resolved_config.embedding.device

    if configured_device == "cpu":
        resolved_device = "CPU"
    elif configured_device == "gpu":
        resolved_device = "CUDA" if cuda_available else "UNAVAILABLE (CUDA missing)"
    else:
        resolved_device = "CUDA" if cuda_available else "CPU"

    gpus: Final[tuple[GpuDeviceInfo, ...]] = tuple(
        GpuDeviceInfo(
            index=idx,
            name=name,
            memory_total_mb=total_mb,
            memory_used_mb=used_mb,
            memory_free_mb=free_mb,
        )
        for idx, name, total_mb, used_mb, free_mb in query_nvidia_gpus()
    )

    return HardwareInfo(
        configured_device=configured_device,
        resolved_device=resolved_device,
        cuda_available=cuda_available,
        onnx_providers=tuple(providers),
        cpu_count=cpu_count() or 1,
        gpus=gpus,
    )
