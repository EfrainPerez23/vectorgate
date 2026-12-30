from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Final
from unittest import TestCase
from unittest.mock import MagicMock, patch

from rich.console import Console

from examples.cli_demo.run_demo import V2_GOOD_MARKER, prepare_demo_corpora, run_demo
from vectorgate.config import VectorGateConfig


class TestRelocatedCliDemo(TestCase):
    def test_relocated_cli_demo_runs_four_wap_phases_with_no_leftover_temp_files(
        self,
    ) -> None:
        with TemporaryDirectory() as tmp_dir:
            workspace = Path(tmp_dir)
            source_docs = workspace / "docs"
            source_docs.mkdir()
            (source_docs / "runbook-db.md").write_text(
                "# DB Rotation\nSteps.", encoding="utf-8"
            )

            v2_bad, v2_good = prepare_demo_corpora(source_docs, workspace / "out")
            self.assertTrue((v2_bad / "unrelated-notes.md").is_file())
            self.assertIn(
                V2_GOOD_MARKER, (v2_good / "runbook-db.md").read_text(encoding="utf-8")
            )

            expected_codes: Final[list[int]] = [0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0]
            recorded_commands: list[list[str]] = []

            def fake_runner(args: list[str]) -> int:
                recorded_commands.append(args)
                return expected_codes[len(recorded_commands) - 1]

            snapshots = iter(
                [
                    "v1 content",
                    "v1 content",
                    f"{V2_GOOD_MARKER}\nv1 content",
                    "v1 content",
                ]
            )
            config = VectorGateConfig(state_path=workspace / "state.json")

            with (
                patch("examples.cli_demo.run_demo.check_qdrant_health"),
                patch(
                    "examples.cli_demo.run_demo.VectorStoreFactory",
                    return_value=MagicMock(),
                ),
                patch("examples.cli_demo.run_demo.reset_demo_state"),
                patch(
                    "examples.cli_demo.run_demo.get_embedding_provider",
                    return_value=MagicMock(),
                ),
                patch(
                    "examples.cli_demo.run_demo.query_live_alias",
                    side_effect=lambda **_: next(snapshots),
                ),
            ):
                exit_code = run_demo(
                    config=config,
                    cli_runner=fake_runner,
                    console=Console(record=True),
                )

            self.assertEqual(exit_code, 0)
            self.assertEqual(len(recorded_commands), 11)
