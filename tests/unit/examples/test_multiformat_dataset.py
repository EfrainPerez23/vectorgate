from json import dumps, loads
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Final
from unittest import TestCase
from zipfile import ZipFile

from examples.rag_api.multiformat_dataset import (
    MULTIFORMAT_EXTENSIONS,
    prepare_multiformat_beir_dataset,
)


class TestMultiformatBeirDataset(TestCase):
    def test_prepare_multiformat_exports_single_and_combined_dirs_with_golden_dataset(
        self,
    ) -> None:
        with TemporaryDirectory() as tmp:
            root: Final[Path] = Path(tmp)
            archive_path: Final[Path] = root / "scifact.zip"
            with ZipFile(archive_path, "w") as zf:
                corpus_lines = [
                    dumps(
                        {
                            "_id": f"doc_{i}",
                            "title": f"Title {i}",
                            "text": f"Scientific fact number {i}.",
                        }
                    )
                    for i in range(1, 13)
                ]
                queries_lines = [
                    dumps({"_id": "q1", "text": "What is scientific fact number 1?"}),
                    dumps({"_id": "q2", "text": "What is scientific fact number 2?"}),
                ]
                qrels_lines = [
                    "query-id\tcorpus-id\tscore",
                    "q1\tdoc_1\t1",
                    "q2\tdoc_2\t1",
                ]
                zf.writestr("scifact/corpus.jsonl", "\n".join(corpus_lines))
                zf.writestr("scifact/queries.jsonl", "\n".join(queries_lines))
                zf.writestr("scifact/qrels/test.tsv", "\n".join(qrels_lines))

            output_dir: Final[Path] = root / "out"
            summary = prepare_multiformat_beir_dataset(
                dataset_name="scifact",
                output_dir=output_dir,
                max_docs=12,
                max_queries=2,
                archive_path=archive_path,
            )

            self.assertEqual(summary["documents_exported"], 12)
            self.assertEqual(summary["queries_exported"], 2)
            combined_dir: Final[Path] = output_dir / "combined"
            self.assertTrue(combined_dir.is_dir())
            combined_files = list(combined_dir.iterdir())
            self.assertEqual(len(combined_files), 12)
            combined_exts = {p.suffix.lower() for p in combined_files}
            for ext in MULTIFORMAT_EXTENSIONS:
                self.assertIn(ext, combined_exts)
                single_dir = output_dir / "single_format" / ext.lstrip(".")
                self.assertTrue(single_dir.is_dir())
                self.assertEqual(len(list(single_dir.iterdir())), 12)

            golden_path: Final[Path] = output_dir / "golden_dataset.json"
            self.assertTrue(golden_path.exists())
            golden = loads(golden_path.read_text(encoding="utf-8"))
            self.assertEqual(len(golden), 2)
            self.assertEqual(golden[0]["expected_doc_ids"], ["doc_1"])
