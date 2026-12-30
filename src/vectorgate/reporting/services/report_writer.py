from os import replace
from pathlib import Path
from re import sub
from tempfile import NamedTemporaryFile
from typing import Final

from vectorgate.config.models.reports_config import ReportsConfig
from vectorgate.reporting.models.execution_report import ExecutionReport

GPU_SUBDIR: Final[str] = "gpu"
CPU_SUBDIR: Final[str] = "cpu"


class ExecutionReportWriter:
    def __init__(self, config: ReportsConfig, encoding: str = "utf-8") -> None:
        self._config: Final[ReportsConfig] = config
        self._encoding: Final[str] = encoding

    def write(self, report: ExecutionReport) -> Path | None:
        if not self._config.enabled:
            return None

        device_subdir: Final[str] = (
            GPU_SUBDIR if report.device.upper() == "CUDA" else CPU_SUBDIR
        )
        target_dir: Final[Path] = self._config.output_dir / device_subdir
        target_dir.mkdir(parents=True, exist_ok=True)

        safe_ts: Final[str] = sub(r"[^0-9A-Za-z]+", "-", report.timestamp).strip("-")
        target_path: Final[Path] = target_dir / f"{report.command}_{safe_ts}.json"
        payload: Final[str] = report.model_dump_json(indent=2) + "\n"

        tmp_path: Path | None = None
        try:
            with NamedTemporaryFile(
                mode="w",
                encoding=self._encoding,
                dir=target_dir,
                prefix=f".{target_path.name}.",
                suffix=".tmp",
                delete=False,
            ) as tmp_file:
                tmp_path = Path(tmp_file.name)
                tmp_file.write(payload)
            replace(tmp_path, target_path)
        except Exception:
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise
        return target_path
