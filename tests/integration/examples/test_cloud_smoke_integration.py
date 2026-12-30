from typing import Final
from unittest import TestCase, skipUnless

from examples.cloud_smoke.run_cloud_smoke import (
    CloudSmokeRunner,
    is_cloud_smoke_configured,
)


class TestCloudSmokeIntegration(TestCase):
    @skipUnless(
        is_cloud_smoke_configured(),
        "Opt-in Qdrant Cloud smoke test requires remote HTTPS QDRANT_URL and QDRANT_API_KEY.",
    )
    def test_cloud_smoke_full_lifecycle(self) -> None:
        runner: Final[CloudSmokeRunner] = CloudSmokeRunner()
        self.assertEqual(runner.run(), 0)
