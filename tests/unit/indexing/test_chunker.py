from typing import Final
from unittest import TestCase

from pydantic import ValidationError

from vectorgate.indexing import ChonkieTextChunker


class TestChonkieTextChunker(TestCase):
    def test_chonkie_chunker_splits_text_deterministically_with_payload_fields(
        self,
    ) -> None:
        chunker: Final[ChonkieTextChunker] = ChonkieTextChunker(
            chunk_size=10, overlap=2
        )
        first_run = chunker.chunk(
            doc_id="runbook-db",
            source="runbook-db.md",
            text="abcdefghijklmnop",
        )
        second_run = chunker.chunk(
            doc_id="runbook-db",
            source="runbook-db.md",
            text="abcdefghijklmnop",
        )

        self.assertEqual(first_run, second_run)
        self.assertEqual(len(first_run), 2)
        self.assertEqual(first_run[0].doc_id, "runbook-db")
        self.assertEqual(first_run[0].source, "runbook-db.md")
        self.assertEqual(first_run[0].chunk_index, 0)
        self.assertEqual(first_run[0].text, "abcdefghij")
        self.assertEqual(first_run[1].chunk_index, 1)
        self.assertEqual(first_run[1].text, "ijklmnop")

    def test_chonkie_chunker_validates_chunk_size_and_overlap(self) -> None:
        with self.assertRaises(ValidationError):
            ChonkieTextChunker(chunk_size=0, overlap=0)
        with self.assertRaises(ValidationError):
            ChonkieTextChunker(chunk_size=10, overlap=10)
        with self.assertRaises(ValidationError):
            ChonkieTextChunker(chunk_size=10, overlap=-1)
