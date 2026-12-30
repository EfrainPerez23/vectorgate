from datetime import datetime
from pathlib import Path
from typing import Annotated, Final
from zoneinfo import ZoneInfo

from typer import Exit, Option

from vectorgate.cli.presenter import CliPresenter
from vectorgate.config import load_config
from vectorgate.reporting import ExecutionReportDiffService


def report_diff_command(
    baseline: Annotated[
        Path,
        Option(
            "--baseline",
            help="Path to the baseline JSON execution report (e.g., CPU run).",
        ),
    ],
    candidate: Annotated[
        Path,
        Option(
            "--candidate",
            help="Path to the candidate JSON execution report (e.g., GPU run).",
        ),
    ],
    output: Annotated[
        Path | None,
        Option(
            "--output",
            help="Output HTML file path (defaults to <reports.output_dir>/diff_<timestamp>.html).",
        ),
    ] = None,
) -> None:
    """Generate a self-contained HTML visual diff comparing two JSON execution reports."""
    presenter: Final[CliPresenter] = CliPresenter()
    try:
        cfg = load_config()
        if output is not None:
            output_path = output
        else:
            ts = datetime.now(ZoneInfo(cfg.timezone)).strftime("%Y%m%dT%H%M%S")
            output_path = cfg.reports.output_dir / f"diff_{ts}.html"

        saved_path = ExecutionReportDiffService(encoding=cfg.encoding).render_html(
            baseline_path=baseline,
            candidate_path=candidate,
            output_path=output_path,
        )
    except (FileNotFoundError, ValueError, OSError) as exc:
        presenter.render_error("Report Diff Failed", str(exc))
        raise Exit(code=1) from exc

    presenter.render_info(f"Visual diff written to {saved_path}")
