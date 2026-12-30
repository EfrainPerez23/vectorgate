from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Final
from unittest import TestCase
from unittest.mock import MagicMock

from vectorgate.indexing import IndexingService


class _FakeProvider:
    @property
    def dimension(self) -> int:
        return 4

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [[0.1, 0.2, 0.3, 0.4] for _ in texts]

    def embed_queries(self, texts: Sequence[str]) -> list[list[float]]:
        return [[0.1, 0.2, 0.3, 0.4] for _ in texts]


class TestIndexingService(TestCase):
    def test_indexing_service_builds_versioned_collection_and_guards_overwrite(
        self,
    ) -> None:
        with TemporaryDirectory() as tmp_dir:
            docs_dir = Path(tmp_dir)
            (docs_dir / "alpha.md").write_text(
                "Alpha runbook content.", encoding="utf-8"
            )

            client = MagicMock()
            client.collection_exists.return_value = False
            service: Final[IndexingService] = IndexingService(
                client=client,
                embedding_provider=_FakeProvider(),
            )

            summary = service.build(
                docs_dir=docs_dir, version="v1", chunk_size=50, overlap=5
            )

            self.assertEqual(summary.collection_name, "docs_v1")
            self.assertEqual(summary.documents_processed, 1)
            self.assertEqual(summary.total_chunks, 1)
            client.create_collection.assert_called_once()
            client.upsert.assert_called_once()

            client.collection_exists.return_value = True
            with self.assertRaises(ValueError):
                service.build(docs_dir=docs_dir, version="v1", overwrite=False)

    def test_build_upserts_points_in_configured_batches(self) -> None:
        from vectorgate.config import load_config

        with TemporaryDirectory() as tmp_dir:
            docs_dir = Path(tmp_dir)
            for idx in range(5):
                (docs_dir / f"doc_{idx}.txt").write_text(
                    f"Document number {idx} content.", encoding="utf-8"
                )

            base_cfg = load_config()
            batched_cfg = base_cfg.model_copy(
                update={
                    "indexer": base_cfg.indexer.model_copy(
                        update={"upsert_batch_size": 2}
                    ),
                }
            )
            client = MagicMock()
            client.collection_exists.return_value = False
            service: Final[IndexingService] = IndexingService(
                client=client,
                embedding_provider=_FakeProvider(),
                config=batched_cfg,
            )

            summary = service.build(docs_dir=docs_dir, version="v1-batched")

            self.assertEqual(summary.total_chunks, 5)
            self.assertEqual(client.upsert.call_count, 3)
            batch_sizes: Final[list[int]] = [
                len(call.kwargs["points"]) for call in client.upsert.call_args_list
            ]
            self.assertEqual(batch_sizes, [2, 2, 1])

    def test_build_summary_includes_resolved_execution_device(self) -> None:
        class _CudaFakeProvider(_FakeProvider):
            @property
            def execution_device(self) -> str:
                return "CUDA"

        with TemporaryDirectory() as tmp_dir:
            docs_dir = Path(tmp_dir)
            (docs_dir / "alpha.md").write_text(
                "Alpha runbook content.", encoding="utf-8"
            )

            client = MagicMock()
            client.collection_exists.return_value = False
            service: Final[IndexingService] = IndexingService(
                client=client,
                embedding_provider=_CudaFakeProvider(),
            )

            summary = service.build(docs_dir=docs_dir, version="v1-cuda")

            self.assertEqual(summary.execution_device, "CUDA")

    def test_build_writes_execution_report_with_timings_and_metrics(self) -> None:
        from json import loads

        from vectorgate.config import load_config

        with TemporaryDirectory() as tmp_dir:
            docs_dir = Path(tmp_dir) / "docs"
            docs_dir.mkdir()
            (docs_dir / "alpha.md").write_text(
                "Alpha runbook content.", encoding="utf-8"
            )
            reports_dir = Path(tmp_dir) / "reports"

            base_cfg = load_config()
            cfg = base_cfg.model_copy(
                update={
                    "reports": base_cfg.reports.model_copy(
                        update={"enabled": True, "output_dir": reports_dir}
                    )
                }
            )
            client = MagicMock()
            client.collection_exists.return_value = False
            service: Final[IndexingService] = IndexingService(
                client=client,
                embedding_provider=_FakeProvider(),
                config=cfg,
            )

            summary = service.build(docs_dir=docs_dir, version="v1-rep")

            self.assertIsNotNone(summary.report_path)
            assert summary.report_path is not None
            self.assertTrue(summary.report_path.is_file())
            self.assertEqual(summary.report_path.parent, reports_dir / "cpu")

            payload = loads(summary.report_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["command"], "build")
            self.assertEqual(payload["metrics"]["collection"], "docs_v1-rep")
            self.assertEqual(payload["metrics"]["documents"], 1)
            self.assertEqual(payload["metrics"]["chunks"], 1)
            self.assertIn("chunking", payload["timings"]["phases"])
            self.assertIn("embedding", payload["timings"]["phases"])
            self.assertIn("upsert", payload["timings"]["phases"])
            self.assertIn("pre_hardware", payload)
            self.assertIn("post_hardware", payload)

    def test_build_skips_report_when_disabled(self) -> None:
        from vectorgate.config import load_config

        with TemporaryDirectory() as tmp_dir:
            docs_dir = Path(tmp_dir) / "docs"
            docs_dir.mkdir()
            (docs_dir / "alpha.md").write_text(
                "Alpha runbook content.", encoding="utf-8"
            )
            reports_dir = Path(tmp_dir) / "reports"

            base_cfg = load_config()
            cfg = base_cfg.model_copy(
                update={
                    "reports": base_cfg.reports.model_copy(
                        update={"enabled": False, "output_dir": reports_dir}
                    )
                }
            )
            client = MagicMock()
            client.collection_exists.return_value = False
            service: Final[IndexingService] = IndexingService(
                client=client,
                embedding_provider=_FakeProvider(),
                config=cfg,
            )

            summary = service.build(docs_dir=docs_dir, version="v1-norep")

            self.assertIsNone(summary.report_path)
            self.assertFalse(reports_dir.exists())

    def test_defaults_yaml_includes_all_supported_extensions(self) -> None:
        from vectorgate.config import load_config

        expected: Final[tuple[str, ...]] = (
            ".csv",
            ".docx",
            ".htm",
            ".html",
            ".jpeg",
            ".jpg",
            ".json",
            ".jsonl",
            ".md",
            ".pdf",
            ".png",
            ".pptx",
            ".txt",
            ".webp",
            ".xlsx",
            ".xml",
        )
        cfg = load_config()
        self.assertEqual(tuple(sorted(cfg.indexer.supported_extensions)), expected)

    def test_build_ingests_all_supported_formats_deterministically_with_valid_payloads(
        self,
    ) -> None:
        from docx import Document as DocxDocument
        from openpyxl import Workbook
        from pptx import Presentation

        from tests.unit.parsers.test_parsers import _write_minimal_pdf

        with TemporaryDirectory() as tmp_dir:
            docs_dir = Path(tmp_dir)
            (docs_dir / "01_guide.md").write_text(
                "Markdown fact: blue-green deploy.", encoding="utf-8"
            )
            (docs_dir / "02_notes.txt").write_text(
                "Text fact: zero downtime.", encoding="utf-8"
            )
            _write_minimal_pdf(docs_dir / "03_arch.pdf", "PDF fact: Qdrant alias swap.")
            doc = DocxDocument()
            doc.add_paragraph("DOCX fact: SEV-1 SLA is 15 minutes.")
            doc.save(str(docs_dir / "04_sop.docx"))
            (docs_dir / "05_wiki.html").write_text(
                "<html><body><p>HTML fact: daily snapshots.</p></body></html>",
                encoding="utf-8",
            )
            (docs_dir / "06_legacy.htm").write_text(
                "<html><body><p>HTM fact: legacy wiki.</p></body></html>",
                encoding="utf-8",
            )
            (docs_dir / "07_services.csv").write_text(
                "service,port\nauth,8080\n", encoding="utf-8"
            )
            (docs_dir / "08_cfg.json").write_text(
                '{"region": "us-east-1"}', encoding="utf-8"
            )
            (docs_dir / "09_events.jsonl").write_text(
                '{"event": "promote_green"}\n', encoding="utf-8"
            )
            wb = Workbook()
            ws = wb.active
            assert ws is not None
            ws.append(["Service", "Cost"])
            ws.append(["Qdrant", 420])
            wb.save(str(docs_dir / "10_budget.xlsx"))
            prs = Presentation()
            slide = prs.slides.add_slide(prs.slide_layouts[1])
            slide.shapes.title.text = "PPTX fact: Q4 roadmap"
            prs.save(str(docs_dir / "11_deck.pptx"))
            (docs_dir / "12_manifest.xml").write_text(
                "<manifest><service>vectorgate</service></manifest>", encoding="utf-8"
            )

            client = MagicMock()
            client.collection_exists.return_value = False
            service: Final[IndexingService] = IndexingService(
                client=client,
                embedding_provider=_FakeProvider(),
            )
            summary = service.build(docs_dir=docs_dir, version="v1-multi")

            self.assertEqual(summary.documents_processed, 12)
            self.assertEqual(summary.total_chunks, 12)
            points = client.upsert.call_args.kwargs["points"]
            sources = [p.payload["source"] for p in points]
            self.assertEqual(sources, sorted(sources))
            for point in points:
                self.assertIn("doc_id", point.payload)
                self.assertIn("source", point.payload)
                self.assertIn("chunk_index", point.payload)
                self.assertTrue(point.payload["text"].strip())

    def test_build_uses_custom_registered_parser_without_modifying_service(
        self,
    ) -> None:
        from vectorgate.indexing import DocumentParserFactory

        class _CustomYamlParser:
            def parse(self, path: Path) -> str:
                return f"CUSTOM:{path.read_text(encoding='utf-8').strip()}"

        factory: Final[DocumentParserFactory] = DocumentParserFactory.create_default()
        factory.register(".custom", _CustomYamlParser())

        with TemporaryDirectory() as tmp_dir:
            docs_dir = Path(tmp_dir)
            (docs_dir / "policy.custom").write_text(
                "zero-downtime rule", encoding="utf-8"
            )

            client = MagicMock()
            client.collection_exists.return_value = False
            service: Final[IndexingService] = IndexingService(
                client=client,
                embedding_provider=_FakeProvider(),
                parser_factory=factory,
            )
            summary = service.build(docs_dir=docs_dir, version="v1-custom")

            self.assertEqual(summary.documents_processed, 1)
            points = client.upsert.call_args.kwargs["points"]
            self.assertEqual(points[0].payload["text"], "CUSTOM:zero-downtime rule")

    def test_build_fails_cleanly_on_empty_or_corrupted_document(self) -> None:
        from typer.testing import CliRunner

        from vectorgate.cli import app
        from vectorgate.indexing import DocumentParseError

        runner = CliRunner()
        with TemporaryDirectory() as tmp_dir:
            empty_dir = Path(tmp_dir) / "empty"
            empty_dir.mkdir()
            result_empty = runner.invoke(
                app,
                ["build", "--docs", str(empty_dir), "--version", "v1-empty"],
            )
            self.assertEqual(result_empty.exit_code, 1)
            self.assertIn("No supported documents found", result_empty.output)

            corrupt_dir = Path(tmp_dir) / "corrupt"
            corrupt_dir.mkdir()
            (corrupt_dir / "bad.pdf").write_bytes(b"%PDF-1.4\ncorrupted")

            client = MagicMock()
            client.collection_exists.return_value = False
            service: Final[IndexingService] = IndexingService(
                client=client,
                embedding_provider=_FakeProvider(),
            )
            with self.assertRaises(DocumentParseError) as ctx:
                service.build(docs_dir=corrupt_dir, version="v1-corrupt")
            self.assertIn("bad.pdf", str(ctx.exception))

            result_corrupt = runner.invoke(
                app,
                ["build", "--docs", str(corrupt_dir), "--version", "v1-corrupt"],
            )
            self.assertEqual(result_corrupt.exit_code, 1)
            self.assertIn("bad.pdf", result_corrupt.output)

    def test_build_multimodal_creates_named_vectors_and_indexes_images_and_text(
        self,
    ) -> None:
        from vectorgate.parsers import DocumentParserFactory, ImageOcrParser

        class _FakeMultimodalProvider:
            @property
            def image_dimension(self) -> int:
                return 4

            @property
            def text_dimension(self) -> int:
                return 4

            def embed_images(self, image_paths: list[Path]) -> list[list[float]]:
                return [[0.5, 0.5, 0.5, 0.5] for _ in image_paths]

            def embed_text_queries(self, queries: list[str]) -> list[list[float]]:
                return [[0.5, 0.5, 0.5, 0.5] for _ in queries]

        def _fake_ocr(
            image_path: str,
        ) -> tuple[list[tuple[object, str, float]] | None, object]:
            if "visual-only" in image_path:
                return (None, None)
            return ([(None, "Screenshot OCR runbook text", 0.99)], None)

        factory = DocumentParserFactory.create_default()
        ocr_parser = ImageOcrParser(ocr_engine=_fake_ocr)
        ocr_parser._validate_image = lambda _path: None  # type: ignore[method-assign]
        factory.register(".png", ocr_parser)

        with TemporaryDirectory() as tmp_dir:
            docs_dir = Path(tmp_dir)
            (docs_dir / "guide.md").write_text(
                "Blue/Green deployment guide.", encoding="utf-8"
            )
            (docs_dir / "visual-only.png").write_bytes(b"fake-png-visual")
            (docs_dir / "text-rich.png").write_bytes(b"fake-png-ocr")

            client = MagicMock()
            client.collection_exists.return_value = False
            service = IndexingService(
                client=client,
                embedding_provider=_FakeProvider(),
                multimodal_provider=_FakeMultimodalProvider(),
                parser_factory=factory,
            )
            summary = service.build(docs_dir=docs_dir, version="v1-mm", multimodal=True)

        self.assertEqual(summary.collection_name, "docs_v1-mm")
        self.assertEqual(summary.documents_processed, 3)
        # 1 text chunk from guide.md + 1 OCR chunk from text-rich.png + 2 image vectors
        self.assertEqual(summary.total_chunks, 4)

        create_kwargs = client.create_collection.call_args.kwargs
        vectors_config = create_kwargs["vectors_config"]
        self.assertIsInstance(vectors_config, dict)
        self.assertIn("text", vectors_config)
        self.assertIn("image", vectors_config)
        self.assertEqual(vectors_config["text"].size, 4)
        self.assertEqual(vectors_config["image"].size, 4)

        upserted_points = client.upsert.call_args.kwargs["points"]
        image_points = [p for p in upserted_points if "image" in p.vector]
        text_points = [p for p in upserted_points if "text" in p.vector]
        self.assertEqual(len(image_points), 2)
        self.assertEqual(len(text_points), 2)
        self.assertEqual(
            {p.payload["doc_id"] for p in image_points}, {"visual-only", "text-rich"}
        )
        self.assertEqual(
            {p.payload["doc_id"] for p in text_points}, {"guide", "text-rich"}
        )
