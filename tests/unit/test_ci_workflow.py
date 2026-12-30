from pathlib import Path
from typing import Final
from unittest import TestCase

from yaml import safe_load

CI_WORKFLOW_PATH: Final[Path] = Path(".github/workflows/ci.yml")
REUSABLE_WORKFLOW_PATH: Final[Path] = Path(".github/workflows/vectorgate-eval-gate.yml")
APPROVAL_WORKFLOW_PATH: Final[Path] = Path(".github/workflows/pr-approval-gate.yml")
CODEOWNERS_PATH: Final[Path] = Path(".github/CODEOWNERS")
MAKEFILE_PATH: Final[Path] = Path("Makefile")


class TestCIWorkflow(TestCase):
    """Validate GitHub Actions CI and reusable workflow structure."""

    def _load_yaml(self, path: Path) -> dict:
        self.assertTrue(path.exists(), f"Missing workflow file: {path}")
        data = safe_load(path.read_text(encoding="utf-8"))
        self.assertIsInstance(data, dict)
        return data

    def test_ci_workflow_triggers_permissions_and_reusable_call(self) -> None:
        workflow = self._load_yaml(CI_WORKFLOW_PATH)
        triggers = workflow.get("on") or workflow.get(True)
        self.assertIsInstance(triggers, dict)
        self.assertEqual(triggers["push"]["branches"], ["main"])
        self.assertEqual(triggers["pull_request"]["branches"], ["main"])
        self.assertEqual(workflow.get("permissions"), {"contents": "read"})

        eval_gate = workflow["jobs"]["eval-gate"]
        self.assertEqual(
            eval_gate["uses"], "./.github/workflows/vectorgate-eval-gate.yml"
        )
        self.assertEqual(eval_gate["with"]["collection_version"], "ci")
        self.assertEqual(
            eval_gate["with"]["dataset_path"], "./evals/golden_dataset.json"
        )
        self.assertEqual(eval_gate["with"]["min_recall"], "0.80")
        self.assertEqual(eval_gate["with"]["qdrant_image"], "qdrant/qdrant:v1.21.0")

    def test_reusable_workflow_qdrant_service_and_readiness(self) -> None:
        workflow = self._load_yaml(REUSABLE_WORKFLOW_PATH)
        triggers = workflow.get("on") or workflow.get(True)
        self.assertIn("workflow_call", triggers)
        self.assertEqual(
            triggers["workflow_call"]["inputs"]["qdrant_image"]["default"],
            "qdrant/qdrant:v1.21.0",
        )

        job = workflow["jobs"]["ci"]
        qdrant = job["services"]["qdrant"]
        self.assertIn("qdrant_image", qdrant["image"])
        self.assertIn("6333:6333", qdrant["ports"])

        step_runs = "\n".join(step.get("run", "") for step in job["steps"])
        self.assertIn("/healthz", step_runs)

    def test_reusable_workflow_uv_setup_caching_and_no_secrets(self) -> None:
        workflow = self._load_yaml(REUSABLE_WORKFLOW_PATH)
        raw_text = (
            CI_WORKFLOW_PATH.read_text(encoding="utf-8")
            + "\n"
            + REUSABLE_WORKFLOW_PATH.read_text(encoding="utf-8")
        )
        job = workflow["jobs"]["ci"]
        step_uses = [step.get("uses", "") for step in job["steps"]]

        self.assertTrue(any("astral-sh/setup-uv" in use for use in step_uses))
        self.assertTrue(any("actions/cache" in use for use in step_uses))
        self.assertNotIn("secrets.", raw_text)
        self.assertNotIn("/home/", raw_text)
        self.assertNotIn("/Users/", raw_text)

    def test_reusable_workflow_lint_test_and_wap_eval_gate(self) -> None:
        workflow = self._load_yaml(REUSABLE_WORKFLOW_PATH)
        job = workflow["jobs"]["ci"]
        step_runs = "\n".join(step.get("run", "") for step in job["steps"])

        self.assertIn("ruff check .", step_runs)
        self.assertIn("pytest tests/unit", step_runs)
        self.assertIn("pytest tests/integration", step_runs)
        self.assertIn("vectorgate build", step_runs)
        self.assertIn("--version", step_runs)
        self.assertIn("vectorgate eval", step_runs)
        self.assertIn("--collection", step_runs)
        self.assertIn("--dataset", step_runs)
        self.assertIn("--min-recall", step_runs)

    def test_ci_triggers_on_all_branches_and_main_prs(self) -> None:
        workflow = self._load_yaml(CI_WORKFLOW_PATH)
        triggers = workflow.get("on") or workflow.get(True)
        self.assertIsInstance(triggers, dict)
        self.assertIn("push", triggers)
        self.assertIn("branches", triggers["push"])
        self.assertIn("main", triggers["push"]["branches"])
        self.assertEqual(triggers["pull_request"]["branches"], ["main"])

    def test_ci_runs_all_required_linters(self) -> None:
        raw_text = CI_WORKFLOW_PATH.read_text(encoding="utf-8")
        tools = (
            "ruff check",
            "black --check",
            "yamllint",
            "checkmake",
            "docker compose config",
            "json.tool",
        )
        for tool in tools:
            self.assertIn(tool, raw_text)

    def test_ci_runs_all_security_and_container_scans(self) -> None:
        raw_text = CI_WORKFLOW_PATH.read_text(encoding="utf-8")
        for scanner in ("actionlint", "zizmor", "pip-audit", "trivy config", "trivy:"):
            self.assertIn(scanner, raw_text)
        self.assertIn("image --ignore-unfixed", raw_text)
        self.assertIn("docker inspect", raw_text)

    def test_ci_runs_unit_integration_and_eval_gate(self) -> None:
        workflow = self._load_yaml(CI_WORKFLOW_PATH)
        eval_gate = workflow["jobs"]["eval-gate"]
        self.assertEqual(
            eval_gate["uses"], "./.github/workflows/vectorgate-eval-gate.yml"
        )

    def test_ci_publishes_pr_summary_sticky_comment_and_artifacts(self) -> None:
        raw_text = CI_WORKFLOW_PATH.read_text(encoding="utf-8")
        self.assertIn("GITHUB_STEP_SUMMARY", raw_text)
        self.assertIn("actions/upload-artifact", raw_text)
        self.assertIn("pull-requests: write", raw_text)
        self.assertIn("vectorgate-ci-report", raw_text)

    def test_codeowners_enforces_owner_only_review(self) -> None:
        self.assertTrue(CODEOWNERS_PATH.exists(), "Missing .github/CODEOWNERS")
        content = CODEOWNERS_PATH.read_text(encoding="utf-8")
        self.assertIn("@EfrainPerez23", content)

    def test_approval_workflow_creates_updates_and_closes_issue(self) -> None:
        workflow = self._load_yaml(APPROVAL_WORKFLOW_PATH)
        triggers = workflow.get("on") or workflow.get(True)
        self.assertIn("pull_request_target", triggers)
        self.assertIn("issue_comment", triggers)
        raw_text = APPROVAL_WORKFLOW_PATH.read_text(encoding="utf-8")
        self.assertIn("EfrainPerez23", raw_text)
        self.assertIn("Approval", raw_text)
        self.assertIn("closed", raw_text)

    def test_approval_workflow_enforces_owner_only_approve_and_no_injection(
        self,
    ) -> None:
        raw_text = APPROVAL_WORKFLOW_PATH.read_text(encoding="utf-8")
        self.assertIn("/approve", raw_text)
        self.assertIn("EfrainPerez23", raw_text)
        self.assertNotIn("secrets.", raw_text)
        self.assertNotIn("/home/", raw_text)
        self.assertNotIn("/Users/", raw_text)
        self.assertIn("process.env.PR_TITLE", raw_text)
        self.assertIn("process.env.COMMENT_BODY", raw_text)

    def test_makefile_exposes_unified_local_check_commands(self) -> None:
        content = MAKEFILE_PATH.read_text(encoding="utf-8")
        for target in ("lint:", "security:", "check-all:", "hooks:"):
            self.assertIn(target, content)
