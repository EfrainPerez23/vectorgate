from pathlib import Path
from typing import Final
from unittest import TestCase

ROOT: Final[Path] = Path(__file__).resolve().parents[2]


class TestDockerCompose(TestCase):
    def test_defines_qdrant_service_on_port_6333_with_gitignored_storage(self) -> None:
        compose_path: Final[Path] = ROOT / "docker-compose.yml"
        self.assertTrue(
            compose_path.is_file(),
            "docker-compose.yml must exist at repository root",
        )

        content: Final[str] = compose_path.read_text(encoding="utf-8")
        gitignore_lines: Final[set[str]] = {
            line.strip().rstrip("/")
            for line in (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        }

        self.assertIn("qdrant", content)
        self.assertNotIn("qdrant/qdrant:latest", content)
        self.assertIn("6333:6333", content)
        self.assertIn("./qdrant_storage:/qdrant/storage", content)
        self.assertIn("qdrant_storage", gitignore_lines)
        self.assertNotIn("API_KEY", content)

    def test_defines_qdrant_healthcheck(self) -> None:
        compose_path: Final[Path] = ROOT / "docker-compose.yml"
        content: Final[str] = compose_path.read_text(encoding="utf-8")

        self.assertIn("healthcheck:", content)
        self.assertIn("/healthz", content)
        self.assertIn("6333", content)


class TestMakefile(TestCase):
    def test_defines_up_and_down_targets(self) -> None:
        makefile_path: Final[Path] = ROOT / "Makefile"
        self.assertTrue(
            makefile_path.is_file(),
            "Makefile must exist at repository root",
        )

        content: Final[str] = makefile_path.read_text(encoding="utf-8")
        self.assertIn("COMPOSE ?=", content)
        self.assertIn("docker compose", content)
        self.assertIn("podman compose", content)
        self.assertIn("up:", content)
        self.assertIn("$(COMPOSE) up -d", content)
        self.assertIn("http://localhost:6333/healthz", content)
        self.assertIn("down:", content)
        self.assertIn("$(COMPOSE) down", content)

    def test_defines_lint_and_test_targets_using_uv(self) -> None:
        makefile_path: Final[Path] = ROOT / "Makefile"
        content: Final[str] = makefile_path.read_text(encoding="utf-8")

        self.assertIn("lint:", content)
        self.assertIn("uv run ruff check .", content)
        self.assertIn("test:", content)
        self.assertIn("uv run pytest", content)

    def test_up_reports_qdrant_dashboard_url(self) -> None:
        makefile_path: Final[Path] = ROOT / "Makefile"
        content: Final[str] = makefile_path.read_text(encoding="utf-8")

        self.assertIn("http://localhost:6333/dashboard", content)
