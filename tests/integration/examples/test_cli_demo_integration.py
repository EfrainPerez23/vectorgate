from subprocess import run
from time import perf_counter
from unittest import TestCase
from urllib.error import URLError
from urllib.request import urlopen

from examples.cli_demo.run_demo import V2_GOOD_MARKER
from vectorgate.config import load_config


class TestDemoIntegration(TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        config = load_config()
        health_url = f"{config.qdrant.url.rstrip('/')}/healthz"
        try:
            with urlopen(health_url, timeout=2.0) as response:
                if response.status != 200:
                    raise RuntimeError(f"Qdrant unhealthy: HTTP {response.status}")
        except (URLError, OSError, RuntimeError) as exc:
            raise cls.skipTest(
                cls, f"Local Qdrant is not running at {health_url}: {exc}"
            ) from exc

    def test_make_demo_runs_back_to_back_against_local_qdrant_under_two_minutes(
        self,
    ) -> None:
        status_before = run(
            ["git", "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout

        for run_index in (1, 2):
            start = perf_counter()
            result = run(
                ["make", "demo"],
                capture_output=True,
                text=True,
                check=False,
            )
            elapsed = perf_counter() - start

            self.assertEqual(
                result.returncode,
                0,
                msg=f"Run #{run_index} failed:\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}",
            )
            self.assertLess(
                elapsed, 120.0, msg=f"Run #{run_index} took {elapsed:.1f}s (>= 120s)"
            )
            self.assertIn("Phase 1:", result.stdout)
            self.assertIn("Phase 2:", result.stdout)
            self.assertIn("Phase 3:", result.stdout)
            self.assertIn("Phase 4:", result.stdout)
            self.assertIn(V2_GOOD_MARKER, result.stdout)
            self.assertIn("Demo completed in", result.stdout)

        status_after = run(
            ["git", "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        self.assertEqual(status_after, status_before)
