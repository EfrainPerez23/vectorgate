from typing import Final
from unittest import TestCase
from unittest.mock import patch

from typer.testing import CliRunner

from vectorgate.cli import app
from vectorgate.cli.presenter import CliPresenter
from vectorgate.deployment.models import (
    ClusterStatus,
    PromotionResult,
    PruneResult,
    RollbackResult,
)
from vectorgate.evaluation.models import EvalReport
from vectorgate.indexing.models import BuildSummary
from vectorgate.shared.models import EvalRecord


class TestModularCliCommands(TestCase):
    def setUp(self) -> None:
        self.runner: Final[CliRunner] = CliRunner()

    def test_cli_commands_preserve_flags_output_and_exit_codes(self) -> None:
        self.assertIsNotNone(CliPresenter)

        with patch("vectorgate.cli.commands.build.IndexingService") as mock_idx_cls:
            mock_idx_cls.return_value.build.return_value = BuildSummary(
                collection_name="docs_v1",
                documents_processed=5,
                total_chunks=12,
                duration_seconds=0.42,
            )
            res = self.runner.invoke(
                app, ["build", "--docs", "./docs", "--version", "v1"]
            )
            self.assertEqual(res.exit_code, 0)
            self.assertIn("docs_v1", res.stdout)

        with patch("vectorgate.cli.commands.eval.EvaluationService") as mock_eval_cls:
            mock_eval_cls.return_value.run_eval_gate.return_value = (
                EvalReport(
                    collection_name="docs_v1",
                    k=3,
                    results=(),
                    recall_at_k=0.5,
                    mrr=0.5,
                ),
                EvalRecord(passed=False, recall=0.5, mrr=0.5),
            )
            res = self.runner.invoke(
                app,
                [
                    "eval",
                    "--collection",
                    "docs_v1",
                    "--dataset",
                    "./evals/golden_dataset.json",
                ],
            )
            self.assertEqual(res.exit_code, 1)
            self.assertIn("FAIL", res.stdout)

        with patch("vectorgate.cli.commands.promote.DeploymentService") as mock_dep_cls:
            mock_dep_cls.return_value.promote.return_value = PromotionResult(
                alias_name="prod_rag",
                target_collection="docs_v1",
                previous_collection=None,
                swap_duration_ms=1.2,
                forced=False,
            )
            res = self.runner.invoke(
                app, ["promote", "--alias", "prod_rag", "--to", "docs_v1"]
            )
            self.assertEqual(res.exit_code, 0)
            self.assertIn("Promotion Complete", res.stdout)

        with patch(
            "vectorgate.cli.commands.rollback.DeploymentService"
        ) as mock_dep_cls:
            mock_dep_cls.return_value.rollback.return_value = RollbackResult(
                alias_name="prod_rag",
                restored_collection="docs_v1",
                previous_active_collection="docs_v2",
                swap_duration_ms=0.9,
            )
            res = self.runner.invoke(app, ["rollback", "--alias", "prod_rag"])
            self.assertEqual(res.exit_code, 0)
            self.assertIn("Rollback Complete", res.stdout)

        with patch("vectorgate.cli.commands.status.DeploymentService") as mock_dep_cls:
            mock_dep_cls.return_value.get_status.return_value = ClusterStatus(
                alias_name="prod_rag",
                active_collection="docs_v1",
                rollback_collection=None,
                collections=(),
            )
            res = self.runner.invoke(app, ["status", "--alias", "prod_rag"])
            self.assertEqual(res.exit_code, 0)
            self.assertIn("Cluster Status", res.stdout)

        with patch("vectorgate.cli.commands.prune.DeploymentService") as mock_dep_cls:
            mock_dep_cls.return_value.prune.return_value = PruneResult(
                alias_name="prod_rag",
                keep=2,
                deleted_collections=("docs_v0",),
                protected_collections=("docs_v1",),
                kept_collections=("docs_v1",),
            )
            res = self.runner.invoke(
                app, ["prune", "--alias", "prod_rag", "--keep", "2"]
            )
            self.assertEqual(res.exit_code, 0)
            self.assertIn("Prune Complete", res.stdout)

    def test_cli_commands_return_exit_code_one_on_domain_errors(self) -> None:
        with patch("vectorgate.cli.commands.build.IndexingService") as mock_idx_cls:
            mock_idx_cls.return_value.build.side_effect = ValueError(
                "collection exists"
            )
            res = self.runner.invoke(
                app, ["build", "--docs", "./docs", "--version", "v1"]
            )
            self.assertEqual(res.exit_code, 1)
            self.assertIn("Build Failed", res.stdout)

        with patch("vectorgate.cli.commands.eval.EvaluationService") as mock_eval_cls:
            mock_eval_cls.return_value.run_eval_gate.side_effect = FileNotFoundError(
                "no dataset"
            )
            res = self.runner.invoke(
                app,
                ["eval", "--collection", "docs_v1", "--dataset", "./missing.json"],
            )
            self.assertEqual(res.exit_code, 1)
            self.assertIn("Eval Failed", res.stdout)

        with patch("vectorgate.cli.commands.promote.DeploymentService") as mock_dep_cls:
            mock_dep_cls.return_value.promote.side_effect = ValueError(
                "eval gate blocked"
            )
            res = self.runner.invoke(
                app, ["promote", "--alias", "prod_rag", "--to", "docs_v2"]
            )
            self.assertEqual(res.exit_code, 1)
            self.assertIn("Promotion Failed", res.stdout)

        with patch(
            "vectorgate.cli.commands.rollback.DeploymentService"
        ) as mock_dep_cls:
            mock_dep_cls.return_value.rollback.side_effect = ValueError(
                "no previous collection"
            )
            res = self.runner.invoke(app, ["rollback", "--alias", "prod_rag"])
            self.assertEqual(res.exit_code, 1)
            self.assertIn("Rollback Failed", res.stdout)

        with patch("vectorgate.cli.commands.status.DeploymentService") as mock_dep_cls:
            mock_dep_cls.return_value.get_status.side_effect = ValueError(
                "invalid alias"
            )
            res = self.runner.invoke(app, ["status", "--alias", " "])
            self.assertEqual(res.exit_code, 1)
            self.assertIn("Status Failed", res.stdout)

        with patch("vectorgate.cli.commands.prune.DeploymentService") as mock_dep_cls:
            mock_dep_cls.return_value.prune.side_effect = ValueError("negative keep")
            res = self.runner.invoke(
                app, ["prune", "--alias", "prod_rag", "--keep", "-1"]
            )
            self.assertEqual(res.exit_code, 1)
            self.assertIn("Prune Failed", res.stdout)

    def test_build_cli_displays_resolved_execution_device(self) -> None:
        with patch("vectorgate.cli.commands.build.IndexingService") as mock_idx_cls:
            mock_idx_cls.return_value.build.return_value = BuildSummary(
                collection_name="docs_v1",
                documents_processed=5,
                total_chunks=12,
                duration_seconds=0.42,
                execution_device="CUDA",
            )
            res = self.runner.invoke(
                app,
                ["build", "--docs", "./docs", "--version", "v1", "--allow-low-vram"],
            )
            self.assertEqual(res.exit_code, 0)
            self.assertIn("CUDA", res.stdout)
            passed_cfg = mock_idx_cls.call_args.kwargs["config"]
            self.assertTrue(passed_cfg.embedding.allow_low_vram)

    def test_hardware_cli_command_displays_hardware_panel(self) -> None:
        from vectorgate.embeddings.models.gpu_device_info import GpuDeviceInfo
        from vectorgate.embeddings.models.hardware_info import HardwareInfo

        fake_info = HardwareInfo(
            configured_device="auto",
            resolved_device="CUDA",
            cuda_available=True,
            onnx_providers=("CUDAExecutionProvider", "CPUExecutionProvider"),
            cpu_count=12,
            gpus=(
                GpuDeviceInfo(
                    index=0,
                    name="NVIDIA GeForce RTX 3060",
                    memory_total_mb=12288,
                    memory_used_mb=1024,
                    memory_free_mb=11264,
                ),
            ),
        )
        with patch(
            "vectorgate.cli.commands.hardware.inspect_hardware",
            return_value=fake_info,
        ):
            res = self.runner.invoke(app, ["hardware"])
            self.assertEqual(res.exit_code, 0)
            self.assertIn("NVIDIA GeForce RTX 3060", res.stdout)
            self.assertIn("11264", res.stdout)
            self.assertIn("CUDA", res.stdout)

    def test_build_and_eval_cli_display_report_path_and_preserve_exit_codes(
        self,
    ) -> None:
        from pathlib import Path

        build_report_path = Path(".vectorgate/reports/gpu/build_2026-12-07.json")
        with patch("vectorgate.cli.commands.build.IndexingService") as mock_idx_cls:
            mock_idx_cls.return_value.build.return_value = BuildSummary(
                collection_name="docs_v1",
                documents_processed=5,
                total_chunks=12,
                duration_seconds=0.42,
                execution_device="CUDA",
                report_path=build_report_path,
            )
            res = self.runner.invoke(
                app, ["build", "--docs", "./docs", "--version", "v1"]
            )
            self.assertEqual(res.exit_code, 0)
            self.assertIn("Execution Report", res.stdout)
            self.assertIn("build_2026-12-07.json", res.stdout)

        eval_report_path = Path(".vectorgate/reports/cpu/eval_2026-12-07.json")
        with patch("vectorgate.cli.commands.eval.EvaluationService") as mock_eval_cls:
            mock_eval_cls.return_value.run_eval_gate.return_value = (
                EvalReport(
                    collection_name="docs_v1",
                    k=3,
                    results=(),
                    recall_at_k=0.5,
                    mrr=0.5,
                    report_path=eval_report_path,
                ),
                EvalRecord(passed=False, recall=0.5, mrr=0.5),
            )
            res = self.runner.invoke(
                app,
                [
                    "eval",
                    "--collection",
                    "docs_v1",
                    "--dataset",
                    "./evals/golden_dataset.json",
                ],
            )
            self.assertEqual(res.exit_code, 1)
            self.assertIn("Execution Report", res.stdout)
            self.assertIn("eval_2026-12-07.json", res.stdout)

            mock_eval_cls.return_value.run_eval_gate.return_value = (
                EvalReport(
                    collection_name="docs_v1",
                    k=3,
                    results=(),
                    recall_at_k=1.0,
                    mrr=1.0,
                    report_path=None,
                ),
                EvalRecord(passed=True, recall=1.0, mrr=1.0),
            )
            res_disabled = self.runner.invoke(
                app,
                [
                    "eval",
                    "--collection",
                    "docs_v1",
                    "--dataset",
                    "./evals/golden_dataset.json",
                ],
            )
            self.assertEqual(res_disabled.exit_code, 0)
            self.assertNotIn("Execution Report", res_disabled.stdout)

    def test_report_diff_cli_writes_html_and_handles_missing_file(self) -> None:
        from pathlib import Path

        with patch(
            "vectorgate.cli.commands.report_diff.ExecutionReportDiffService"
        ) as mock_diff:
            mock_diff.return_value.render_html.return_value = Path(
                ".vectorgate/reports/diff.html"
            )
            res = self.runner.invoke(
                app,
                [
                    "report-diff",
                    "--baseline",
                    "a.json",
                    "--candidate",
                    "b.json",
                    "--output",
                    ".vectorgate/reports/diff.html",
                ],
            )
            self.assertEqual(res.exit_code, 0)
            self.assertIn("diff.html", res.stdout)

            mock_diff.return_value.render_html.side_effect = FileNotFoundError(
                "missing"
            )
            res_err = self.runner.invoke(
                app,
                ["report-diff", "--baseline", "a.json", "--candidate", "b.json"],
            )
            self.assertEqual(res_err.exit_code, 1)
            self.assertIn("Report Diff Failed", res_err.stdout)

    def test_cli_build_and_eval_multimodal_flag_and_ocr_error_exit_code(self) -> None:
        from vectorgate.parsers import DocumentParseError

        with patch("vectorgate.cli.commands.build.IndexingService") as mock_idx:
            mock_idx.return_value.build.return_value = BuildSummary(
                collection_name="docs_v1-mm",
                documents_processed=2,
                total_chunks=3,
                duration_seconds=0.1,
            )
            res_build = self.runner.invoke(
                app,
                ["build", "--docs", "./docs", "--version", "v1-mm", "--multimodal"],
            )
            self.assertEqual(res_build.exit_code, 0)
            self.assertTrue(mock_idx.return_value.build.call_args.kwargs["multimodal"])

            mock_idx.return_value.build.side_effect = DocumentParseError(
                "Image OCR requires the optional 'vision' extra."
            )
            res_ocr_err = self.runner.invoke(
                app,
                ["build", "--docs", "./docs", "--version", "v1-ocr"],
            )
            self.assertEqual(res_ocr_err.exit_code, 1)
            self.assertIn("vision", res_ocr_err.stdout.lower())

        with patch("vectorgate.cli.commands.eval.EvaluationService") as mock_eval:
            mock_eval.return_value.run_eval_gate.return_value = (
                EvalReport(
                    collection_name="docs_v1-mm",
                    k=3,
                    results=(),
                    recall_at_k=1.0,
                    mrr=1.0,
                ),
                EvalRecord(passed=True, recall=1.0, mrr=1.0),
            )
            res_eval = self.runner.invoke(
                app,
                [
                    "eval",
                    "--collection",
                    "docs_v1-mm",
                    "--dataset",
                    "./evals/golden_dataset.json",
                    "--multimodal",
                ],
            )
            self.assertEqual(res_eval.exit_code, 0)
            self.assertTrue(
                mock_eval.return_value.run_eval_gate.call_args.kwargs["multimodal"]
            )

    def test_cli_traffic_sets_and_clears_weights_exiting_zero(self) -> None:
        from vectorgate.deployment import TrafficUpdateResult

        with patch("vectorgate.cli.commands.traffic.DeploymentService") as mock_dep_cls:
            mock_dep_cls.return_value.set_traffic.return_value = TrafficUpdateResult(
                alias_name="prod_rag",
                traffic_weights={"docs_v1": 80, "docs_v2": 20},
                cleared=False,
                forced=False,
            )
            res = self.runner.invoke(
                app,
                [
                    "traffic",
                    "--alias",
                    "prod_rag",
                    "--weights",
                    "docs_v1=80,docs_v2=20",
                ],
            )
            self.assertEqual(res.exit_code, 0)
            self.assertIn("Traffic Split Updated", res.stdout)
            self.assertIn("docs_v1", res.stdout)
            self.assertIn("80%", res.stdout)
            mock_dep_cls.return_value.set_traffic.assert_called_once_with(
                alias_name="prod_rag",
                weights={"docs_v1": 80, "docs_v2": 20},
                force=False,
            )

        with patch("vectorgate.cli.commands.status.DeploymentService") as mock_dep_cls:
            mock_dep_cls.return_value.get_status.return_value = ClusterStatus(
                alias_name="prod_rag",
                active_collection="docs_v1",
                rollback_collection=None,
                traffic_weights={"docs_v1": 80, "docs_v2": 20},
                collections=(),
            )
            res_status = self.runner.invoke(app, ["status", "--alias", "prod_rag"])
            self.assertEqual(res_status.exit_code, 0)
            self.assertIn("docs_v1: 80%", res_status.stdout)
            self.assertIn("docs_v2: 20%", res_status.stdout)

        with patch("vectorgate.cli.commands.traffic.DeploymentService") as mock_dep_cls:
            mock_dep_cls.return_value.clear_traffic.return_value = TrafficUpdateResult(
                alias_name="prod_rag",
                traffic_weights={},
                cleared=True,
                forced=False,
            )
            res_clear = self.runner.invoke(
                app,
                ["traffic", "--alias", "prod_rag", "--clear"],
            )
            self.assertEqual(res_clear.exit_code, 0)
            self.assertIn("Traffic Split Cleared", res_clear.stdout)

    def test_cli_traffic_rejects_invalid_or_conflicting_args_exiting_one(self) -> None:
        res_conflict = self.runner.invoke(
            app,
            ["traffic", "--alias", "prod_rag", "--weights", "docs_v1=100", "--clear"],
        )
        self.assertEqual(res_conflict.exit_code, 1)
        self.assertIn("Traffic Update Failed", res_conflict.stdout)

        res_missing = self.runner.invoke(app, ["traffic", "--alias", "prod_rag"])
        self.assertEqual(res_missing.exit_code, 1)
        self.assertIn("Traffic Update Failed", res_missing.stdout)

        res_malformed = self.runner.invoke(
            app,
            ["traffic", "--alias", "prod_rag", "--weights", "docs_v1:80"],
        )
        self.assertEqual(res_malformed.exit_code, 1)
        self.assertIn("Traffic Update Failed", res_malformed.stdout)

        with patch("vectorgate.cli.commands.traffic.DeploymentService") as mock_dep_cls:
            mock_dep_cls.return_value.set_traffic.side_effect = ValueError(
                "Traffic split blocked: eval gate failed"
            )
            res_gate = self.runner.invoke(
                app,
                [
                    "traffic",
                    "--alias",
                    "prod_rag",
                    "--weights",
                    "docs_v1=80,docs_v2=20",
                ],
            )
            self.assertEqual(res_gate.exit_code, 1)
            self.assertIn("Traffic Update Failed", res_gate.stdout)
