from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Final
from unittest import TestCase

from vectorgate.storage import JsonStateStore


class TestJsonStateStore(TestCase):
    def test_load_returns_empty_dict_when_file_missing(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            store = JsonStateStore(Path(tmp_dir) / "missing.json")
            self.assertEqual(store.load(), {})

    def test_save_writes_atomically_and_roundtrips_json(self) -> None:
        payload: Final[dict[str, object]] = {
            "evals": {"docs_v1": {"passed": True, "recall": 0.95}},
            "aliases": {"prod_rag": {"previous_collection": "docs_v0"}},
        }
        with TemporaryDirectory() as tmp_dir:
            target = Path(tmp_dir) / "nested" / "state.json"
            store = JsonStateStore(target)
            store.save(payload)

            self.assertTrue(target.is_file())
            self.assertEqual(store.load(), payload)
            leftover_temps = list(target.parent.glob("*.tmp"))
            self.assertEqual(leftover_temps, [])

    def test_load_raises_on_corrupted_json(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            target = Path(tmp_dir) / "corrupted.json"
            target.write_text("{not valid json", encoding="utf-8")
            store = JsonStateStore(target)

            with self.assertRaises(ValueError):
                store.load()

    def test_json_state_store_round_trip_with_remote_backend(self) -> None:
        memory: dict[str, str] = {}

        class _MemoryBackend:
            def read_text(self, location: str, encoding: str = "utf-8") -> str:
                if location not in memory:
                    raise FileNotFoundError(location)
                return memory[location]

            def write_text(
                self, location: str, content: str, encoding: str = "utf-8"
            ) -> None:
                memory[location] = content

            def exists(self, location: str) -> bool:
                return location in memory

        store = JsonStateStore(
            "s3://ml-bucket/vectorgate/state.json",
            backend=_MemoryBackend(),
        )
        self.assertEqual(store.load(), {})
        payload: Final[dict[str, object]] = {
            "aliases": {"prod_rag": {"previous_collection": "v1"}}
        }
        store.save(payload)
        self.assertEqual(store.load(), payload)
        self.assertIn("s3://ml-bucket/vectorgate/state.json", memory)
