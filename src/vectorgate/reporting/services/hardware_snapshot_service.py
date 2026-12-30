from datetime import datetime
from pathlib import Path
from platform import processor
from typing import Final
from zoneinfo import ZoneInfo

from vectorgate.config import VectorGateConfig, load_config
from vectorgate.embeddings.services.hardware_service import inspect_hardware
from vectorgate.reporting.models.hardware_snapshot import HardwareSnapshot

PROC_MEMINFO_PATH: Final[Path] = Path("/proc/meminfo")
PROC_CPUINFO_PATH: Final[Path] = Path("/proc/cpuinfo")


def _read_cpu_model() -> str | None:
    if PROC_CPUINFO_PATH.is_file():
        try:
            for line in PROC_CPUINFO_PATH.read_text(encoding="utf-8").splitlines():
                if line.startswith("model name"):
                    _, _, value = line.partition(":")
                    cleaned = value.strip()
                    if cleaned:
                        return cleaned
        except OSError:
            pass
    fallback = processor().strip()
    return fallback if fallback else None


def _read_host_memory_mb() -> tuple[int | None, int | None]:
    if not PROC_MEMINFO_PATH.is_file():
        return None, None
    try:
        content = PROC_MEMINFO_PATH.read_text(encoding="utf-8")
    except OSError:
        return None, None

    total_kb: int | None = None
    available_kb: int | None = None
    for line in content.splitlines():
        if line.startswith("MemTotal:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                total_kb = int(parts[1])
        elif line.startswith("MemAvailable:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                available_kb = int(parts[1])

    total_mb = total_kb // 1024 if total_kb is not None else None
    available_mb = available_kb // 1024 if available_kb is not None else None
    return total_mb, available_mb


class HardwareSnapshotService:
    def __init__(self, config: VectorGateConfig | None = None) -> None:
        self._config: Final[VectorGateConfig] = (
            config if config is not None else load_config()
        )

    def capture(self) -> HardwareSnapshot:
        info = inspect_hardware(self._config)
        total_mb, available_mb = _read_host_memory_mb()
        now_iso: Final[str] = datetime.now(ZoneInfo(self._config.timezone)).isoformat()
        return HardwareSnapshot(
            timestamp=now_iso,
            configured_device=info.configured_device,
            resolved_device=info.resolved_device,
            cuda_available=info.cuda_available,
            cpu_model=_read_cpu_model(),
            cpu_count=info.cpu_count,
            host_memory_total_mb=total_mb,
            host_memory_available_mb=available_mb,
            gpus=info.gpus,
        )
