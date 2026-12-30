from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from vectorgate.embeddings.models.gpu_device_info import GpuDeviceInfo
from vectorgate.reporting.models.execution_report import ExecutionReport
from vectorgate.reporting.models.hardware_snapshot import HardwareSnapshot
from vectorgate.reporting.models.phase_timings import PhaseTimings
from vectorgate.reporting.services.report_diff import ExecutionReportDiffService


class TestExecutionReportDiffService(TestCase):
    def _make_report(
        self,
        device: str,
        total_seconds: float,
        embed_seconds: float,
        with_gpu: bool,
    ) -> ExecutionReport:
        gpus = (
            (
                GpuDeviceInfo(
                    index=0,
                    name="NVIDIA RTX 3060",
                    memory_total_mb=12288,
                    memory_used_mb=1500,
                    memory_free_mb=10788,
                ),
            )
            if with_gpu
            else ()
        )
        snap = HardwareSnapshot(
            timestamp="2026-12-07T02:00:00+00:00",
            configured_device="auto",
            resolved_device=device,
            cuda_available=with_gpu,
            cpu_count=16,
            host_memory_total_mb=32768,
            host_memory_available_mb=16384,
            gpus=gpus,
        )
        return ExecutionReport(
            command="build",
            timestamp="2026-12-07T02:00:05+00:00",
            device=device,
            pre_hardware=snap,
            post_hardware=snap,
            timings=PhaseTimings(
                total_seconds=total_seconds,
                phases={"chunking": 0.1, "embedding": embed_seconds, "upsert": 0.2},
            ),
            metrics={"collection": "docs_v1", "documents": 5, "chunks": 20},
        )

    def test_render_html_writes_visual_diff_with_speedup_and_phases(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            cpu_path = tmp / "cpu_build.json"
            gpu_path = tmp / "gpu_build.json"
            out_path = tmp / "diff.html"

            cpu_path.write_text(
                self._make_report(
                    "CPU", total_seconds=4.0, embed_seconds=3.7, with_gpu=False
                ).model_dump_json(indent=2),
                encoding="utf-8",
            )
            gpu_path.write_text(
                self._make_report(
                    "CUDA", total_seconds=1.0, embed_seconds=0.7, with_gpu=True
                ).model_dump_json(indent=2),
                encoding="utf-8",
            )

            saved = ExecutionReportDiffService().render_html(
                baseline_path=cpu_path,
                candidate_path=gpu_path,
                output_path=out_path,
            )

            self.assertEqual(saved, out_path)
            self.assertTrue(out_path.is_file())
            html = out_path.read_text(encoding="utf-8")
            self.assertIn("<!DOCTYPE html>", html)
            self.assertIn("4.00x", html)
            self.assertIn("embedding", html)
            self.assertIn("NVIDIA RTX 3060", html)
            self.assertIn("docs_v1", html)

    def test_render_html_raises_for_missing_report_file(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            with self.assertRaises(FileNotFoundError):
                ExecutionReportDiffService().render_html(
                    baseline_path=tmp / "missing_a.json",
                    candidate_path=tmp / "missing_b.json",
                    output_path=tmp / "diff.html",
                )

    def test_render_html_shows_dash_when_host_memory_probes_unavailable(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            cpu_report = self._make_report(
                "CPU", total_seconds=2.0, embed_seconds=1.5, with_gpu=False
            )
            no_ram_snap = cpu_report.post_hardware.model_copy(
                update={"host_memory_total_mb": None, "host_memory_available_mb": None}
            )
            no_ram_report = cpu_report.model_copy(
                update={"pre_hardware": no_ram_snap, "post_hardware": no_ram_snap}
            )
            a_path = tmp / "a.json"
            b_path = tmp / "b.json"
            out_path = tmp / "diff.html"
            a_path.write_text(no_ram_report.model_dump_json(), encoding="utf-8")
            b_path.write_text(no_ram_report.model_dump_json(), encoding="utf-8")

            ExecutionReportDiffService().render_html(a_path, b_path, out_path)
            html = out_path.read_text(encoding="utf-8")
            self.assertNotIn("None / None MiB", html)
            self.assertIn('<td class="mono">-</td>', html)
