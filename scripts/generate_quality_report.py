"""Generate a SonarQube-style Quality & Security Gate report."""

from datetime import UTC, datetime
from json import loads
from pathlib import Path
from subprocess import run
from typing import Final

REPORT_DIR: Final[Path] = Path("reports")
REPORT_MD: Final[Path] = REPORT_DIR / "quality-gate-report.md"


def _run_check(cmd: list[str]) -> tuple[bool, str]:
    result = run(cmd, capture_output=True, text=True, check=False)
    output = (result.stdout + "\n" + result.stderr).strip()
    return result.returncode == 0, output


def main() -> int:
    """Run linters, security scanners, and unit tests, then write a Markdown report."""
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    ruff_ok, ruff_out = _run_check(["uv", "run", "ruff", "check", "."])
    zizmor_ok, zizmor_out = _run_check(["uvx", "zizmor", ".github/workflows"])
    audit_ok, audit_out = _run_check(["uvx", "pip-audit", "--format", "json"])
    pytest_ok, pytest_out = _run_check(["uv", "run", "pytest", "tests/unit", "-q"])

    vuln_count = 0
    if audit_out:
        try:
            data = loads(audit_out)
            vuln_count = sum(
                len(dep.get("vulns", [])) for dep in data.get("dependencies", [])
            )
        except ValueError:
            vuln_count = -1

    gate_passed = ruff_ok and zizmor_ok and audit_ok and pytest_ok
    gate_badge = "PASSED" if gate_passed else "FAILED"
    timestamp = datetime.now(tz=UTC).strftime("%Y-%m-%d %H:%M:%S UTC")

    pytest_summary = pytest_out.splitlines()[-1] if pytest_out else "No output"
    vuln_label = f"{vuln_count} CVEs" if vuln_count >= 0 else "Parse error"

    ruff_status = "PASS" if ruff_ok else "FAIL"
    ruff_detail = "0 issues" if ruff_ok else "Lint errors found"
    zizmor_status = "PASS" if zizmor_ok else "FAIL"
    zizmor_detail = "0 findings" if zizmor_ok else "Findings detected"
    audit_status = "PASS" if audit_ok else "FAIL"
    pytest_status = "PASS" if pytest_ok else "FAIL"

    lines = [
        f"# VectorGate Quality & Security Gate: **{gate_badge}**",
        "",
        f"_Generated: {timestamp}_",
        "",
        "| Category | Tool | Status | Details |",
        "| :--- | :--- | :--- | :--- |",
        f"| **Code Quality** | `ruff check .` | {ruff_status} | {ruff_detail} |",
        f"| **Workflow Security (SAST)** | `zizmor` | {zizmor_status} | {zizmor_detail} |",
        f"| **Dependency CVEs (SCA)** | `pip-audit` | {audit_status} | {vuln_label} |",
        f"| **Unit Tests** | `pytest tests/unit` | {pytest_status} | `{pytest_summary}` |",
        "",
    ]

    REPORT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"Quality Gate: {gate_badge} -> {REPORT_MD}")
    return 0 if gate_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
