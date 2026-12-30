from json import loads
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Final
from unittest import TestCase
from unittest.mock import patch

from vectorgate.config.models.reports_config import ReportsConfig
from vectorgate.embeddings.models.gpu_device_info import GpuDeviceInfo
from vectorgate.embeddings.models.hardware_info import HardwareInfo
from vectorgate.reporting.models.execution_report import ExecutionReport
from vectorgate.reporting.models.hardware_snapshot import HardwareSnapshot
from vectorgate.reporting.models.phase_timings import PhaseTimings
from vectorgate.reporting.services.hardware_snapshot_service import (
    HardwareSnapshotService,
)
from vectorgate.reporting.services.report_writer import ExecutionReportWriter


class TestExecutionReportWriter(TestCase):
    def _sample_snapshot(
        self, resolved_device: str, with_gpu: bool
    ) -> HardwareSnapshot:
        gpus: Final[tuple[GpuDeviceInfo, ...]] = (
            (
                GpuDeviceInfo(
                    index=0,
                    name="NVIDIA RTX 4090",
                    memory_total_mb=24576,
                    memory_used_mb=1024,
                    memory_free_mb=23552,
                ),
            )
            if with_gpu
            else ()
        )
        return HardwareSnapshot(
            timestamp="2026-12-07T02:00:00+00:00",
            configured_device="auto",
            resolved_device=resolved_device,
            cuda_available=with_gpu,
            cpu_count=8,
            host_memory_total_mb=32768,
            host_memory_available_mb=16384,
            gpus=gpus,
        )

    def test_writer_routes_cuda_report_to_gpu_folder_atomically(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            output_dir = Path(tmp_dir) / "reports"
            writer = ExecutionReportWriter(
                ReportsConfig(enabled=True, output_dir=output_dir),
            )
            report = ExecutionReport(
                command="build",
                timestamp="2026-12-07T02:00:05+00:00",
                device="CUDA",
                pre_hardware=self._sample_snapshot("CUDA", with_gpu=True),
                post_hardware=self._sample_snapshot("CUDA", with_gpu=True),
                timings=PhaseTimings(
                    total_seconds=1.25,
                    phases={"chunking": 0.15, "embedding": 0.85, "upsert": 0.25},
                ),
                metrics={"collection": "docs_v1", "documents": 5, "chunks": 20},
            )

            saved_path = writer.write(report)

            self.assertIsNotNone(saved_path)
            assert saved_path is not None
            self.assertEqual(saved_path.parent, output_dir / "gpu")
            self.assertTrue(saved_path.is_file())
            self.assertEqual(saved_path.suffix, ".json")
            self.assertIn("build", saved_path.name)

            payload = loads(saved_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["command"], "build")
            self.assertEqual(payload["device"], "CUDA")
            self.assertEqual(payload["metrics"]["collection"], "docs_v1")
            self.assertEqual(payload["timings"]["phases"]["embedding"], 0.85)
            self.assertEqual(len(payload["pre_hardware"]["gpus"]), 1)

    def test_writer_routes_cpu_report_to_cpu_folder(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            output_dir = Path(tmp_dir) / "reports"
            writer = ExecutionReportWriter(
                ReportsConfig(enabled=True, output_dir=output_dir),
            )
            report = ExecutionReport(
                command="eval",
                timestamp="2026-12-07T02:01:00+00:00",
                device="CPU",
                pre_hardware=self._sample_snapshot("CPU", with_gpu=False),
                post_hardware=self._sample_snapshot("CPU", with_gpu=False),
                timings=PhaseTimings(
                    total_seconds=0.4, phases={"embedding": 0.2, "search": 0.2}
                ),
                metrics={
                    "collection": "docs_v1",
                    "k": 3,
                    "recall": 1.0,
                    "mrr": 1.0,
                    "passed": True,
                },
            )

            saved_path = writer.write(report)

            self.assertIsNotNone(saved_path)
            assert saved_path is not None
            self.assertEqual(saved_path.parent, output_dir / "cpu")
            self.assertTrue(saved_path.is_file())

    def test_writer_skips_when_disabled(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            output_dir = Path(tmp_dir) / "reports"
            writer = ExecutionReportWriter(
                ReportsConfig(enabled=False, output_dir=output_dir),
            )
            report = ExecutionReport(
                command="build",
                timestamp="2026-12-07T02:00:05+00:00",
                device="CPU",
                pre_hardware=self._sample_snapshot("CPU", with_gpu=False),
                post_hardware=self._sample_snapshot("CPU", with_gpu=False),
                timings=PhaseTimings(total_seconds=0.1, phases={}),
                metrics={"collection": "docs_v1"},
            )

            saved_path = writer.write(report)

            self.assertIsNone(saved_path)
            self.assertFalse(output_dir.exists())

    def test_hardware_snapshot_degrades_gracefully_without_probes(self) -> None:
        cpu_only_info = HardwareInfo(
            configured_device="auto",
            resolved_device="CPU",
            cuda_available=False,
            onnx_providers=("CPUExecutionProvider",),
            cpu_count=4,
            gpus=(),
        )

        with (
            patch(
                "vectorgate.reporting.services.hardware_snapshot_service.inspect_hardware",
                return_value=cpu_only_info,
            ),
            patch(
                "vectorgate.reporting.services.hardware_snapshot_service._read_host_memory_mb",
                return_value=(None, None),
            ),
        ):
            snapshot = HardwareSnapshotService().capture()

        self.assertEqual(snapshot.resolved_device, "CPU")
        self.assertFalse(snapshot.cuda_available)
        self.assertEqual(snapshot.cpu_count, 4)
        self.assertIsNone(snapshot.host_memory_total_mb)
        self.assertIsNone(snapshot.host_memory_available_mb)
        self.assertEqual(snapshot.gpus, ())

    def test_writer_cleans_up_temp_file_when_replace_fails(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            output_dir = Path(tmp_dir) / "reports"
            writer = ExecutionReportWriter(
                ReportsConfig(enabled=True, output_dir=output_dir),
            )
            report = ExecutionReport(
                command="build",
                timestamp="2026-12-07T02:00:05+00:00",
                device="CPU",
                pre_hardware=self._sample_snapshot("CPU", with_gpu=False),
                post_hardware=self._sample_snapshot("CPU", with_gpu=False),
                timings=PhaseTimings(total_seconds=0.1, phases={}),
                metrics={"collection": "docs_v1"},
            )

            with (
                patch(
                    "vectorgate.reporting.services.report_writer.replace",
                    side_effect=OSError("disk full"),
                ),
                self.assertRaises(OSError),
            ):
                writer.write(report)

            leftover_tmps = list((output_dir / "cpu").glob("*.tmp"))
            self.assertEqual(leftover_tmps, [])
