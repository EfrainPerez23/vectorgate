from json import loads
from pathlib import Path
from typing import Any, Final
from unittest import TestCase

from parameterized import parameterized

ROOT: Final[Path] = Path(__file__).resolve().parents[2]
DOCS_DIR: Final[Path] = ROOT / "docs"
GOLDEN_DATASET_PATH: Final[Path] = ROOT / "evals" / "golden_dataset.json"
MIN_RUNBOOK_COUNT: Final[int] = 5
DB_ROTATION_DOC_ID: Final[str] = "runbook-db-rotation"
DB_ROTATION_RUNBOOK: Final[str] = f"{DB_ROTATION_DOC_ID}.md"


def _load_runbook_cases() -> list[tuple[str, Path]]:
    if not DOCS_DIR.is_dir():
        return []
    return [(path.stem, path) for path in sorted(DOCS_DIR.glob("*.md"))]


def _load_golden_dataset_cases() -> list[tuple[str, object]]:
    if not GOLDEN_DATASET_PATH.is_file():
        return []
    raw: Final[object] = loads(GOLDEN_DATASET_PATH.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        return []
    return [(f"entry_{idx}", entry) for idx, entry in enumerate(raw)]


class TestSampleCorpus(TestCase):
    def test_docs_contains_at_least_five_markdown_runbooks_including_db_rotation(
        self,
    ) -> None:
        self.assertTrue(
            DOCS_DIR.is_dir(), "docs/ directory must exist at repository root"
        )

        runbooks: Final[list[Path]] = sorted(DOCS_DIR.glob("*.md"))
        self.assertGreaterEqual(
            len(runbooks),
            MIN_RUNBOOK_COUNT,
            f"Expected at least {MIN_RUNBOOK_COUNT} markdown runbooks in docs/",
        )

        runbook_names: Final[set[str]] = {path.name for path in runbooks}
        self.assertIn(DB_ROTATION_RUNBOOK, runbook_names)

    @parameterized.expand(_load_runbook_cases())
    def test_runbook_is_non_empty(self, _name: str, runbook: Path) -> None:
        content: Final[str] = runbook.read_text(encoding="utf-8").strip()
        self.assertTrue(content, f"Runbook {runbook.name} must not be empty")

    def test_golden_dataset_is_non_empty_list_including_db_rotation(self) -> None:
        self.assertTrue(
            GOLDEN_DATASET_PATH.is_file(),
            "evals/golden_dataset.json must exist",
        )

        dataset: Final[Any] = loads(GOLDEN_DATASET_PATH.read_text(encoding="utf-8"))
        self.assertIsInstance(dataset, list)
        self.assertGreater(
            len(dataset), 0, "Golden dataset must contain at least one entry"
        )

        seen_doc_ids: Final[set[str]] = {
            doc_id
            for entry in dataset
            if isinstance(entry, dict)
            and isinstance(entry.get("expected_doc_ids"), list)
            for doc_id in entry["expected_doc_ids"]
            if isinstance(doc_id, str)
        }
        self.assertIn(DB_ROTATION_DOC_ID, seen_doc_ids)

    @parameterized.expand(_load_golden_dataset_cases())
    def test_golden_dataset_entry_has_valid_schema_and_non_empty_fields(
        self, _name: str, entry: Any
    ) -> None:
        self.assertIsInstance(entry, dict)
        self.assertEqual(set(entry.keys()), {"query", "expected_doc_ids"})

        query: Final[Any] = entry["query"]
        self.assertIsInstance(query, str)
        self.assertTrue(query.strip(), "Each query must be a non-empty string")

        expected_doc_ids: Final[Any] = entry["expected_doc_ids"]
        self.assertIsInstance(expected_doc_ids, list)
        self.assertGreater(
            len(expected_doc_ids),
            0,
            "Each entry must specify at least one expected_doc_id",
        )

        for doc_id in expected_doc_ids:
            self.assertIsInstance(doc_id, str)
            self.assertTrue(doc_id.strip(), "Each expected_doc_id must be non-empty")

    def test_golden_dataset_referential_integrity_and_full_corpus_coverage(
        self,
    ) -> None:
        corpus_doc_ids: Final[set[str]] = {path.stem for path in DOCS_DIR.glob("*.md")}
        dataset: Final[list[dict[str, Any]]] = loads(
            GOLDEN_DATASET_PATH.read_text(encoding="utf-8")
        )
        referenced_doc_ids: Final[set[str]] = {
            doc_id for entry in dataset for doc_id in entry["expected_doc_ids"]
        }

        missing_from_corpus: Final[set[str]] = referenced_doc_ids - corpus_doc_ids
        self.assertEqual(
            missing_from_corpus,
            set(),
            f"Golden dataset references unknown runbooks: {sorted(missing_from_corpus)}",
        )

        uncovered_runbooks: Final[set[str]] = corpus_doc_ids - referenced_doc_ids
        self.assertEqual(
            uncovered_runbooks,
            set(),
            f"Corpus runbooks missing from golden dataset: {sorted(uncovered_runbooks)}",
        )
