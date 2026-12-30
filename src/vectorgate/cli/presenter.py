from typing import Final

from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.status import Status
from rich.table import Table

from vectorgate.deployment.models.cluster_status import ClusterStatus
from vectorgate.deployment.models.drift_sync_result import DriftSyncResult
from vectorgate.deployment.models.promotion_result import PromotionResult
from vectorgate.deployment.models.prune_result import PruneResult
from vectorgate.deployment.models.rollback_result import RollbackResult
from vectorgate.deployment.models.traffic_update_result import TrafficUpdateResult
from vectorgate.embeddings.models.hardware_info import HardwareInfo
from vectorgate.evaluation.models.eval_report import EvalReport
from vectorgate.indexing.models.build_summary import BuildSummary
from vectorgate.shared.models.eval_record import EvalRecord


class CliPresenter:
    def __init__(self, console: Console | None = None) -> None:
        self._console: Final[Console] = console if console is not None else Console()

    def status(self, message: str) -> Status:
        return self._console.status(message)

    def render_error(self, title: str, message: str) -> None:
        self._console.print(Panel(escape(message), title=title, border_style="red"))

    def render_info(self, message: str) -> None:
        self._console.print(f"[cyan]INFO:[/cyan] {escape(message)}")

    def render_hardware_info(
        self,
        info: HardwareInfo,
        title: str = "Hardware & Execution Environment",
    ) -> None:
        table: Final[Table] = Table(show_header=False, box=None)
        table.add_column("Field", style="bold cyan")
        table.add_column("Value")
        table.add_row("Configured Mode", escape(info.configured_device))
        table.add_row("Execution Device", escape(info.resolved_device))
        table.add_row(
            "CUDA Available", "[green]YES[/green]" if info.cuda_available else "NO"
        )
        table.add_row("CPU Cores", str(info.cpu_count))
        table.add_row(
            "ONNX Providers",
            escape(", ".join(info.onnx_providers)) if info.onnx_providers else "-",
        )
        if info.gpus:
            for gpu in info.gpus:
                table.add_row(
                    f"GPU [{gpu.index}]",
                    escape(
                        f"{gpu.name} — {gpu.memory_free_mb} MiB free / "
                        f"{gpu.memory_total_mb} MiB total "
                        f"({gpu.utilization_percent:.0f}% used)"
                    ),
                )
        else:
            table.add_row("GPU", "None detected")
        border: Final[str] = "green" if info.cuda_available else "cyan"
        self._console.print(Panel(table, title=title, border_style=border))

    def render_build_summary(self, summary: BuildSummary) -> None:
        table: Final[Table] = Table(show_header=False, box=None)
        table.add_column("Field", style="bold cyan")
        table.add_column("Value")
        table.add_row("Collection", summary.collection_name)
        table.add_row("Documents Processed", str(summary.documents_processed))
        table.add_row("Total Chunks", str(summary.total_chunks))
        table.add_row("Execution Device", summary.execution_device)
        table.add_row("Duration", f"{summary.duration_seconds:.2f}s")
        if summary.report_path is not None:
            table.add_row("Execution Report", escape(str(summary.report_path)))
        self._console.print(Panel(table, title="Build Complete", border_style="green"))

    def render_eval_result(
        self,
        report: EvalReport,
        record: EvalRecord,
        min_recall: float,
    ) -> None:
        escaped_collection: Final[str] = escape(report.collection_name)
        results_table: Final[Table] = Table(
            title=f"Evaluation Breakdown ({escaped_collection})"
        )
        results_table.add_column("Query", style="bold")
        results_table.add_column("Expected Doc", style="cyan")
        results_table.add_column("Retrieved Docs")
        results_table.add_column("Hit/Miss", justify="center")

        for item in report.results:
            expected_text: Final[str] = ", ".join(item.expected_doc_ids)
            retrieved_text: Final[str] = (
                ", ".join(item.retrieved_doc_ids) if item.retrieved_doc_ids else "-"
            )
            status_text: Final[str] = (
                "[green]HIT[/green]" if item.hit else "[red]MISS[/red]"
            )
            results_table.add_row(
                escape(item.query),
                escape(expected_text),
                escape(retrieved_text),
                status_text,
            )

        self._console.print(results_table)

        status_label: Final[str] = "PASS" if record.passed else "FAIL"
        border_style: Final[str] = "green" if record.passed else "red"

        summary_table: Final[Table] = Table(show_header=False, box=None)
        summary_table.add_column("Field", style="bold cyan")
        summary_table.add_column("Value")
        summary_table.add_row("Collection", escaped_collection)
        summary_table.add_row("Status", status_label)
        summary_table.add_row(f"Recall@{report.k}", f"{report.recall_at_k:.4f}")
        summary_table.add_row("Min Recall", f"{min_recall:.4f}")
        summary_table.add_row("MRR", f"{report.mrr:.4f}")
        if report.report_path is not None:
            summary_table.add_row("Execution Report", escape(str(report.report_path)))
        self._console.print(
            Panel(
                summary_table,
                title=f"Eval Gate: {status_label}",
                border_style=border_style,
            )
        )

    def render_promotion_result(self, result: PromotionResult) -> None:
        table: Final[Table] = Table(show_header=False, box=None)
        table.add_column("Field", style="bold cyan")
        table.add_column("Value")
        table.add_row("Alias", escape(result.alias_name))
        table.add_row("Target Collection", escape(result.target_collection))
        table.add_row(
            "Previous Collection",
            escape(result.previous_collection) if result.previous_collection else "-",
        )
        table.add_row("Swap Duration", f"{result.swap_duration_ms:.2f} ms")
        self._console.print(
            Panel(table, title="Promotion Complete", border_style="green")
        )

    def render_rollback_result(self, result: RollbackResult) -> None:
        table: Final[Table] = Table(show_header=False, box=None)
        table.add_column("Field", style="bold cyan")
        table.add_column("Value")
        table.add_row("Alias", escape(result.alias_name))
        table.add_row("Restored Collection", escape(result.restored_collection))
        table.add_row(
            "Previous Active",
            (
                escape(result.previous_active_collection)
                if result.previous_active_collection
                else "-"
            ),
        )
        table.add_row("Swap Duration", f"{result.swap_duration_ms:.2f} ms")
        self._console.print(
            Panel(table, title="Rollback Complete", border_style="green")
        )

    def render_cluster_status(self, cluster_status: ClusterStatus) -> None:
        summary_table: Final[Table] = Table(show_header=False, box=None)
        summary_table.add_column("Field", style="bold cyan")
        summary_table.add_column("Value")
        summary_table.add_row("Alias", escape(cluster_status.alias_name))
        summary_table.add_row(
            "Active Collection",
            (
                escape(cluster_status.active_collection)
                if cluster_status.active_collection
                else "-"
            ),
        )
        summary_table.add_row(
            "Rollback Target",
            (
                escape(cluster_status.rollback_collection)
                if cluster_status.rollback_collection
                else "-"
            ),
        )
        if cluster_status.traffic_weights:
            weights_text: Final[str] = ", ".join(
                f"{col}: {weight}%"
                for col, weight in sorted(cluster_status.traffic_weights.items())
            )
            summary_table.add_row("Traffic Split", escape(weights_text))
        else:
            summary_table.add_row("Traffic Split", "100% pure alias routing")
        self._console.print(
            Panel(summary_table, title="Cluster Status", border_style="cyan")
        )

        collections_table: Final[Table] = Table(title="Qdrant Collections")
        collections_table.add_column("Collection", style="bold")
        collections_table.add_column("Role", justify="center")
        collections_table.add_column("Traffic", justify="right")
        collections_table.add_column("Eval Status", justify="center")
        collections_table.add_column("Recall", justify="right")
        collections_table.add_column("MRR", justify="right")

        if not cluster_status.collections:
            collections_table.add_row("-", "-", "-", "-", "-", "-")
        else:
            for entry in cluster_status.collections:
                if entry.eval_status == "PASS":
                    status_markup = "[green]PASS[/green]"
                elif entry.eval_status == "FAIL":
                    status_markup = "[red]FAIL[/red]"
                else:
                    status_markup = "[yellow]UNEVALUATED[/yellow]"
                roles: list[str] = []
                if entry.name == cluster_status.active_collection:
                    roles.append("[blue]BLUE (Active)[/blue]")
                elif cluster_status.traffic_weights.get(entry.name, 0) > 0:
                    roles.append("[green]GREEN (Canary)[/green]")
                if entry.name == cluster_status.rollback_collection:
                    roles.append("[yellow]ROLLBACK[/yellow]")
                role_markup: str = " ".join(roles) if roles else "-"
                if cluster_status.traffic_weights:
                    weight = cluster_status.traffic_weights.get(entry.name)
                    traffic_str = f"{weight}%" if weight is not None else "-"
                elif entry.name == cluster_status.active_collection:
                    traffic_str = "100%"
                else:
                    traffic_str = "-"
                recall_str = f"{entry.recall:.4f}" if entry.recall is not None else "-"
                mrr_str = f"{entry.mrr:.4f}" if entry.mrr is not None else "-"
                collections_table.add_row(
                    escape(entry.name),
                    role_markup,
                    traffic_str,
                    status_markup,
                    recall_str,
                    mrr_str,
                )

        self._console.print(collections_table)

    def render_prune_result(self, result: PruneResult) -> None:
        table: Final[Table] = Table(show_header=False, box=None)
        table.add_column("Field", style="bold cyan")
        table.add_column("Value")
        table.add_row("Alias", escape(result.alias_name))
        table.add_row("Keep Limit", str(result.keep))
        table.add_row("Deleted Count", str(len(result.deleted_collections)))
        table.add_row(
            "Deleted Collections",
            (
                escape(", ".join(result.deleted_collections))
                if result.deleted_collections
                else "-"
            ),
        )
        table.add_row(
            "Protected Collections",
            (
                escape(", ".join(result.protected_collections))
                if result.protected_collections
                else "-"
            ),
        )
        self._console.print(Panel(table, title="Prune Complete", border_style="green"))

    def render_traffic_result(self, result: TrafficUpdateResult) -> None:
        table: Final[Table] = Table(show_header=False, box=None)
        table.add_column("Field", style="bold cyan")
        table.add_column("Value")
        table.add_row("Alias", escape(result.alias_name))
        if result.cleared:
            table.add_row("Traffic Split", "Cleared (100% pure alias routing)")
            self._console.print(
                Panel(table, title="Traffic Split Cleared", border_style="green")
            )
            return

        weights_text: Final[str] = ", ".join(
            f"{col}: {weight}%"
            for col, weight in sorted(result.traffic_weights.items())
        )
        table.add_row("Traffic Split", escape(weights_text))
        if result.forced:
            table.add_row("Eval Gate", "[yellow]BYPASSED (--force)[/yellow]")
        self._console.print(
            Panel(table, title="Traffic Split Updated", border_style="green")
        )

    def render_sync_result(self, result: DriftSyncResult) -> None:
        table: Final[Table] = Table(
            title=f"Qdrant Drift Sync ({escape(result.alias_name)})"
        )
        table.add_column("Field", style="bold cyan")
        table.add_column("Before")
        table.add_column("After (Reconciled)")

        prev_weights_str: Final[str] = (
            ", ".join(
                f"{k}={v}%" for k, v in sorted(result.previous_traffic_weights.items())
            )
            if result.previous_traffic_weights
            else "100% live alias"
        )
        new_weights_str: Final[str] = (
            ", ".join(
                f"{k}={v}%"
                for k, v in sorted(result.reconciled_traffic_weights.items())
            )
            if result.reconciled_traffic_weights
            else "100% live alias"
        )
        table.add_row(
            "Active Collection",
            escape(result.previous_active_collection or "-"),
            escape(result.reconciled_active_collection or "-"),
        )
        table.add_row(
            "Rollback Target",
            escape(result.previous_rollback_collection or "-"),
            escape(result.reconciled_rollback_collection or "-"),
        )
        table.add_row(
            "Traffic Routing", escape(prev_weights_str), escape(new_weights_str)
        )
        table.add_row("Drift Type", "-", escape(result.drift_type))

        border: Final[str] = "yellow" if result.drift_detected else "green"
        title: Final[str] = (
            "Drift Reconciled" if result.drift_detected else "In Sync (No Drift)"
        )
        self._console.print(
            Panel(
                table, title=title, subtitle=escape(result.message), border_style=border
            )
        )
