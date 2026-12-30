from json import dumps, loads
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from zipfile import ZipFile

from examples.rag_api.beir_dataset import prepare_beir_dataset


class TestBeirDataset(TestCase):
    def test_prepare_beir_dataset_exports_raw_docs_and_golden_dataset(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            archive_path = tmp_path / "scifact.zip"
            with ZipFile(archive_path, "w") as zf:
                corpus_lines = "\n".join(
                    [
                        dumps(
                            {
                                "_id": "101",
                                "title": "Cell Cycle",
                                "text": "Mitosis regulates cell division.",
                            }
                        ),
                        dumps(
                            {
                                "_id": "102",
                                "title": "DNA Repair",
                                "text": "BRCA1 assists homologous recombination.",
                            }
                        ),
                        dumps(
                            {
                                "_id": "103",
                                "title": "Extra Doc",
                                "text": "Unrelated filler document.",
                            }
                        ),
                    ]
                )
                queries_lines = "\n".join(
                    [
                        dumps({"_id": "q1", "text": "What regulates cell division?"}),
                        dumps({"_id": "q2", "text": "What does BRCA1 assist?"}),
                    ]
                )
                qrels_lines = "\n".join(
                    [
                        "query-id\tcorpus-id\tscore",
                        "q1\t101\t1",
                        "q2\t102\t1",
                    ]
                )
                zf.writestr("scifact/corpus.jsonl", corpus_lines)
                zf.writestr("scifact/queries.jsonl", queries_lines)
                zf.writestr("scifact/qrels/test.tsv", qrels_lines)

            output_dir = tmp_path / "exported"
            summary = prepare_beir_dataset(
                dataset_name="scifact",
                output_dir=output_dir,
                max_docs=2,
                max_queries=10,
                archive_path=archive_path,
            )

            self.assertEqual(summary.dataset_name, "scifact")
            self.assertEqual(summary.docs_exported, 2)
            self.assertEqual(summary.queries_exported, 2)
            self.assertTrue((output_dir / "docs" / "101.txt").is_file())
            self.assertTrue((output_dir / "docs" / "102.txt").is_file())
            doc_101_text = (output_dir / "docs" / "101.txt").read_text(encoding="utf-8")
            self.assertIn("Cell Cycle", doc_101_text)

            golden = loads(
                (output_dir / "golden_dataset.json").read_text(encoding="utf-8")
            )
            self.assertEqual(len(golden), 2)
            self.assertEqual(golden[0]["query"], "What regulates cell division?")
            self.assertEqual(golden[0]["expected_doc_ids"], ["101"])

    def test_prepare_beir_dataset_rejects_unsupported_dataset_name(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            with self.assertRaises(ValueError):
                prepare_beir_dataset(
                    dataset_name="unknown_ds", output_dir=Path(tmp_dir)
                )
