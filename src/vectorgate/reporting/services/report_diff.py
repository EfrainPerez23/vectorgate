from html import escape
from os import replace
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Final

from vectorgate.reporting.models.execution_report import ExecutionReport
from vectorgate.reporting.models.hardware_snapshot import HardwareSnapshot


def _format_gpus(snapshot: HardwareSnapshot) -> str:
    if not snapshot.gpus:
        return "None"
    return "; ".join(
        f"{gpu.name} ({gpu.memory_used_mb}/{gpu.memory_total_mb} MiB)"
        for gpu in snapshot.gpus
    )


def _format_ram(snapshot: HardwareSnapshot) -> str:
    if (
        snapshot.host_memory_available_mb is None
        and snapshot.host_memory_total_mb is None
    ):
        return "-"
    avail = (
        str(snapshot.host_memory_available_mb)
        if snapshot.host_memory_available_mb is not None
        else "-"
    )
    total = (
        str(snapshot.host_memory_total_mb)
        if snapshot.host_memory_total_mb is not None
        else "-"
    )
    return f"{avail} / {total} MiB"


def _format_speedup(baseline_s: float, candidate_s: float) -> str:
    if candidate_s <= 0.0:
        return "N/A"
    return f"{baseline_s / candidate_s:.2f}x"


class ExecutionReportDiffService:
    def __init__(self, encoding: str = "utf-8") -> None:
        self._encoding: Final[str] = encoding

    def _load_report(self, path: Path) -> ExecutionReport:
        if not path.is_file():
            raise FileNotFoundError(f"Execution report not found: {path}")
        return ExecutionReport.model_validate_json(
            path.read_text(encoding=self._encoding)
        )

    def render_html(
        self,
        baseline_path: Path,
        candidate_path: Path,
        output_path: Path,
    ) -> Path:
        baseline: Final[ExecutionReport] = self._load_report(baseline_path)
        candidate: Final[ExecutionReport] = self._load_report(candidate_path)

        speedup: Final[str] = _format_speedup(
            baseline.timings.total_seconds,
            candidate.timings.total_seconds,
        )
        delta_s: Final[float] = (
            candidate.timings.total_seconds - baseline.timings.total_seconds
        )
        delta_cls: Final[str] = "badge-green" if delta_s <= 0.0 else "badge-red"

        all_phases: Final[list[str]] = list(
            dict.fromkeys(
                [*baseline.timings.phases.keys(), *candidate.timings.phases.keys()]
            )
        )
        max_phase_s: Final[float] = max(
            [
                1e-6,
                *baseline.timings.phases.values(),
                *candidate.timings.phases.values(),
            ]
        )
        phase_rows: list[str] = []
        for phase in all_phases:
            b_val = baseline.timings.phases.get(phase, 0.0)
            c_val = candidate.timings.phases.get(phase, 0.0)
            b_pct = min(100.0, (b_val / max_phase_s) * 100.0)
            c_pct = min(100.0, (c_val / max_phase_s) * 100.0)
            phase_speedup = (
                _format_speedup(b_val, c_val) if b_val > 0 and c_val > 0 else "-"
            )
            phase_rows.append(
                f"<tr><td class='mono'>{escape(phase)}</td>"
                f"<td><div class='bar-wrap'><span class='bar base' style='width:{b_pct:.1f}%'>"
                f"</span><span class='mono'>{b_val:.4f}s</span></div></td>"
                f"<td><div class='bar-wrap'><span class='bar cand' style='width:{c_pct:.1f}%'>"
                f"</span><span class='mono'>{c_val:.4f}s</span></div></td>"
                f"<td class='mono'>{escape(phase_speedup)}</td></tr>"
            )

        all_metrics: Final[list[str]] = list(
            dict.fromkeys([*baseline.metrics.keys(), *candidate.metrics.keys()])
        )
        metric_rows: list[str] = [
            f"<tr><td class='mono'>{escape(key)}</td>"
            f"<td class='mono'>{escape(str(baseline.metrics.get(key, '-')))}</td>"
            f"<td class='mono'>{escape(str(candidate.metrics.get(key, '-')))}</td></tr>"
            for key in all_metrics
        ]

        b_dev: Final[str] = escape(baseline.device)
        c_dev: Final[str] = escape(candidate.device)
        b_hw: Final[HardwareSnapshot] = baseline.post_hardware
        c_hw: Final[HardwareSnapshot] = candidate.post_hardware

        html_doc: Final[str] = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>VectorGate — Execution Report Diff ({b_dev} vs {c_dev})</title>
<style>
:root {{
  --bg: #fafafa; --surface: #ffffff; --surface-subtle: #f4f4f5;
  --border: #e4e4e7; --text: #09090b; --text-secondary: #52525b; --text-muted: #71717a;
  --primary: #18181b; --primary-text: #ffffff; --topbar-bg: rgba(255, 255, 255, 0.9);
  --green-bg: #ecfdf5; --green-text: #047857; --green-bar: #10b981;
  --red-bg: #fef2f2; --red-text: #b91c1c;
  --blue-bg: #eff6ff; --blue-text: #1d4ed8; --blue-bar: #3b82f6;
  --radius: 8px;
  --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  --sans: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
}}
[data-theme="dark"] {{
  --bg: #09090b; --surface: #111114; --surface-subtle: #18181b;
  --border: #27272a; --text: #fafafa; --text-secondary: #d4d4d8; --text-muted: #a1a1aa;
  --primary: #fafafa; --primary-text: #09090b; --topbar-bg: rgba(17, 17, 20, 0.9);
  --green-bg: rgba(16, 185, 129, 0.14); --green-text: #34d399; --green-bar: #10b981;
  --red-bg: rgba(239, 68, 68, 0.14); --red-text: #f87171;
  --blue-bg: rgba(59, 130, 246, 0.16); --blue-text: #60a5fa; --blue-bar: #60a5fa;
}}
* {{ box-sizing: border-box; }}
body {{
  margin: 0; font-family: var(--sans); background: var(--bg); color: var(--text);
  font-size: 14px; line-height: 1.5; -webkit-font-smoothing: antialiased;
}}
.topbar {{
  position: sticky; top: 0; z-index: 10; background: var(--topbar-bg);
  backdrop-filter: blur(8px); border-bottom: 1px solid var(--border);
}}
.topbar-inner {{
  max-width: 1120px; margin: 0 auto; padding: 12px 24px;
  display: flex; justify-content: space-between; align-items: center; gap: 16px;
}}
.brand {{ display: flex; align-items: center; gap: 10px; font-weight: 600; font-size: 15px; }}
.brand-mark {{
  width: 22px; height: 22px; border-radius: 6px; background: var(--primary);
  color: var(--primary-text); display: inline-flex; align-items: center;
  justify-content: center; font-family: var(--mono); font-size: 11px; font-weight: 700;
}}
.brand-sub {{
  color: var(--text-muted); font-weight: 400; font-size: 13px;
  border-left: 1px solid var(--border); padding-left: 10px;
}}
.theme-btn {{
  background: var(--surface); color: var(--text); border: 1px solid var(--border);
  border-radius: 6px; padding: 6px 10px; font-size: 12px; cursor: pointer;
}}
.container {{ max-width: 1120px; margin: 0 auto; padding: 24px; }}
.cards {{
  display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
  gap: 14px; margin-bottom: 20px;
}}
.card {{
  background: var(--surface); border: 1px solid var(--border);
  border-radius: var(--radius); padding: 16px 18px;
}}
.card-label {{ font-size: 12px; color: var(--text-muted); font-weight: 500; }}
.card-value {{ font-size: 24px; font-weight: 600; margin-top: 4px; font-family: var(--mono); }}
.badge {{
  display: inline-block; padding: 2px 8px; border-radius: 999px;
  font-size: 12px; font-weight: 600; font-family: var(--mono);
}}
.badge-green {{ background: var(--green-bg); color: var(--green-text); }}
.badge-red {{ background: var(--red-bg); color: var(--red-text); }}
.badge-blue {{ background: var(--blue-bg); color: var(--blue-text); }}
.panel {{
  background: var(--surface); border: 1px solid var(--border);
  border-radius: var(--radius); margin-bottom: 20px; overflow: hidden;
}}
.panel-head {{
  padding: 12px 18px; border-bottom: 1px solid var(--border);
  font-weight: 600; font-size: 14px; background: var(--surface-subtle);
}}
table {{ width: 100%; border-collapse: collapse; }}
th, td {{ padding: 10px 18px; border-bottom: 1px solid var(--border); text-align: left; }}
tr:last-child td {{ border-bottom: none; }}
th {{
  font-size: 11px; text-transform: uppercase; letter-spacing: 0.04em;
  color: var(--text-muted); font-weight: 600;
}}
.mono {{ font-family: var(--mono); font-size: 13px; }}
.bar-wrap {{ display: flex; align-items: center; gap: 8px; }}
.bar {{ display: inline-block; height: 8px; border-radius: 4px; min-width: 4px; }}
.bar.base {{ background: var(--blue-bar); }}
.bar.cand {{ background: var(--green-bar); }}
</style>
</head>
<body>
<header class="topbar">
  <div class="topbar-inner">
    <div class="brand">
      <span class="brand-mark">VG</span>
      <span>VectorGate</span>
      <span class="brand-sub">
        Execution Report Diff — {escape(baseline.command)} ({b_dev} vs {c_dev})
      </span>
    </div>
    <button class="theme-btn" id="themeToggle" type="button">Toggle Theme</button>
  </div>
</header>
<main class="container">
  <section class="cards">
    <div class="card">
      <div class="card-label">Baseline <span class="badge badge-blue">{b_dev}</span></div>
      <div class="card-value">{baseline.timings.total_seconds:.4f}s</div>
    </div>
    <div class="card">
      <div class="card-label">Candidate <span class="badge badge-green">{c_dev}</span></div>
      <div class="card-value">{candidate.timings.total_seconds:.4f}s</div>
    </div>
    <div class="card">
      <div class="card-label">Speedup</div>
      <div class="card-value"><span class="badge {delta_cls}">{escape(speedup)}</span></div>
    </div>
    <div class="card">
      <div class="card-label">Delta</div>
      <div class="card-value"><span class="badge {delta_cls}">{delta_s:+.4f}s</span></div>
    </div>
  </section>
  <section class="panel">
    <div class="panel-head">Phase Timings</div>
    <table>
      <thead>
        <tr>
          <th>Phase</th><th>Baseline ({b_dev})</th><th>Candidate ({c_dev})</th><th>Speedup</th>
        </tr>
      </thead>
      <tbody>{''.join(phase_rows)}</tbody>
    </table>
  </section>
  <section class="panel">
    <div class="panel-head">Hardware Snapshots (Post-Run)</div>
    <table>
      <thead><tr><th>Property</th><th>Baseline</th><th>Candidate</th></tr></thead>
      <tbody>
        <tr>
          <td>Device</td>
          <td class="mono">{escape(b_hw.resolved_device)}</td>
          <td class="mono">{escape(c_hw.resolved_device)}</td>
        </tr>
        <tr>
          <td>CPU Model</td>
          <td class="mono">{escape(b_hw.cpu_model or "-")}</td>
          <td class="mono">{escape(c_hw.cpu_model or "-")}</td>
        </tr>
        <tr>
          <td>CPU Cores</td>
          <td class="mono">{b_hw.cpu_count}</td>
          <td class="mono">{c_hw.cpu_count}</td>
        </tr>
        <tr>
          <td>Host RAM (Avail / Total)</td>
          <td class="mono">{escape(_format_ram(b_hw))}</td>
          <td class="mono">{escape(_format_ram(c_hw))}</td>
        </tr>
        <tr>
          <td>GPUs</td>
          <td class="mono">{escape(_format_gpus(b_hw))}</td>
          <td class="mono">{escape(_format_gpus(c_hw))}</td>
        </tr>
      </tbody>
    </table>
  </section>
  <section class="panel">
    <div class="panel-head">Run Metrics</div>
    <table>
      <thead><tr><th>Metric</th><th>Baseline</th><th>Candidate</th></tr></thead>
      <tbody>{''.join(metric_rows)}</tbody>
    </table>
  </section>
</main>
<script>
const btn = document.getElementById("themeToggle");
btn.addEventListener("click", () => {{
  const root = document.documentElement;
  root.dataset.theme = root.dataset.theme === "dark" ? "" : "dark";
}});
</script>
</body>
</html>
"""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path: Path | None = None
        try:
            with NamedTemporaryFile(
                mode="w",
                encoding=self._encoding,
                dir=output_path.parent,
                prefix=f".{output_path.name}.",
                suffix=".tmp",
                delete=False,
            ) as tmp_file:
                tmp_path = Path(tmp_file.name)
                tmp_file.write(html_doc)
            replace(tmp_path, output_path)
        except Exception:
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise
        return output_path
