from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Final
from unittest import TestCase

from docx import Document as DocxDocument
from openpyxl import Workbook
from pptx import Presentation

from vectorgate.parsers import DocumentParseError, DocumentParserFactory


def _write_minimal_pdf(path: Path, text: str) -> None:
    escaped: Final[str] = (
        text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    )
    stream: Final[bytes] = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1")
    objects: Final[list[bytes]] = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        (
            b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>\nendobj\n"
        ),
        b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
        (
            f"5 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("latin-1")
            + stream
            + b"\nendstream\nendobj\n"
        ),
    ]
    parts: list[bytes] = [b"%PDF-1.4\n"]
    offsets: list[int] = [0]
    for obj in objects:
        offsets.append(sum(len(p) for p in parts))
        parts.append(obj)
    xref_offset: Final[int] = sum(len(p) for p in parts)
    xref_lines: list[bytes] = [f"xref\n0 {len(offsets)}\n".encode("latin-1")]
    xref_lines.append(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        xref_lines.append(f"{off:010d} 00000 n \n".encode("latin-1"))
    trailer: Final[bytes] = (
        f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n"
    ).encode("latin-1")
    path.write_bytes(b"".join(parts + xref_lines + [trailer]))


class TestDocumentParsers(TestCase):
    def test_markdown_and_text_parser_extracts_plain_text(self) -> None:
        factory: Final[DocumentParserFactory] = DocumentParserFactory.create_default()
        with TemporaryDirectory() as tmp:
            md_path: Final[Path] = Path(tmp) / "runbook.md"
            txt_path: Final[Path] = Path(tmp) / "notes.txt"
            md_path.write_text(
                "# Rotation\nRotate DB credentials every 90 days.\n", encoding="utf-8"
            )
            txt_path.write_text("Plain text fallback policy.", encoding="utf-8")

            self.assertEqual(
                factory.parse(md_path),
                "# Rotation\nRotate DB credentials every 90 days.",
            )
            self.assertEqual(
                factory.parse(txt_path),
                "Plain text fallback policy.",
            )

    def test_pdf_parser_extracts_text_from_real_pdf(self) -> None:
        factory: Final[DocumentParserFactory] = DocumentParserFactory.create_default()
        with TemporaryDirectory() as tmp:
            pdf_path: Final[Path] = Path(tmp) / "architecture.pdf"
            _write_minimal_pdf(
                pdf_path, "VectorGate uses atomic alias swaps for zero downtime."
            )

            extracted: Final[str] = factory.parse(pdf_path)
            self.assertIn(
                "VectorGate uses atomic alias swaps for zero downtime.", extracted
            )

    def test_docx_parser_extracts_paragraphs_and_tables(self) -> None:
        factory: Final[DocumentParserFactory] = DocumentParserFactory.create_default()
        with TemporaryDirectory() as tmp:
            docx_path: Final[Path] = Path(tmp) / "incident_sop.docx"
            doc = DocxDocument()
            doc.add_paragraph("Incident Escalation Policy")
            table = doc.add_table(rows=2, cols=2)
            table.cell(0, 0).text = "Severity"
            table.cell(0, 1).text = "SLA"
            table.cell(1, 0).text = "SEV-1"
            table.cell(1, 1).text = "15 minutes"
            doc.save(str(docx_path))

            extracted: Final[str] = factory.parse(docx_path)
            self.assertIn("Incident Escalation Policy", extracted)
            self.assertIn("SEV-1", extracted)
            self.assertIn("15 minutes", extracted)

    def test_html_parser_strips_scripts_styles_and_extracts_content(self) -> None:
        factory: Final[DocumentParserFactory] = DocumentParserFactory.create_default()
        with TemporaryDirectory() as tmp:
            html_path: Final[Path] = Path(tmp) / "wiki.html"
            htm_path: Final[Path] = Path(tmp) / "legacy.htm"
            html_content: Final[str] = (
                "<html><head><style>body{color:red;}</style>"
                "<script>console.log('ignore');</script></head>"
                "<body><nav>Menu</nav><main><h1>Qdrant Backup</h1>"
                "<p>Snapshots run daily at 02:00 UTC.</p></main>"
                "<footer>Footer</footer></body></html>"
            )
            html_path.write_text(html_content, encoding="utf-8")
            htm_path.write_text(
                "<html><body><p>Legacy HTM runbook.</p></body></html>", encoding="utf-8"
            )

            extracted: Final[str] = factory.parse(html_path)
            self.assertIn("Qdrant Backup", extracted)
            self.assertIn("Snapshots run daily at 02:00 UTC.", extracted)
            self.assertNotIn("console.log", extracted)
            self.assertNotIn("color:red", extracted)
            self.assertEqual(factory.parse(htm_path), "Legacy HTM runbook.")

    def test_csv_parser_formats_rows_deterministically(self) -> None:
        factory: Final[DocumentParserFactory] = DocumentParserFactory.create_default()
        with TemporaryDirectory() as tmp:
            csv_path: Final[Path] = Path(tmp) / "services.csv"
            csv_path.write_text(
                "service,owner,port\nauth,platform,8080\nbilling,finops,9090\n",
                encoding="utf-8",
            )

            extracted: Final[str] = factory.parse(csv_path)
            self.assertEqual(
                extracted,
                "service: auth | owner: platform | port: 8080\n"
                "service: billing | owner: finops | port: 9090",
            )

    def test_json_and_jsonl_parser_extracts_structured_records(self) -> None:
        factory: Final[DocumentParserFactory] = DocumentParserFactory.create_default()
        with TemporaryDirectory() as tmp:
            json_path: Final[Path] = Path(tmp) / "config.json"
            jsonl_path: Final[Path] = Path(tmp) / "events.jsonl"
            json_path.write_text(
                '{"service": "payments", "region": "us-east-1", "retries": 3}',
                encoding="utf-8",
            )
            jsonl_path.write_text(
                '{"id": 1, "event": "deploy_green"}\n{"id": 2, "event": "rollback_blue"}\n',
                encoding="utf-8",
            )

            json_text: Final[str] = factory.parse(json_path)
            jsonl_text: Final[str] = factory.parse(jsonl_path)
            self.assertIn("service: payments", json_text)
            self.assertIn("region: us-east-1", json_text)
            self.assertIn("deploy_green", jsonl_text)
            self.assertIn("rollback_blue", jsonl_text)

    def test_xlsx_parser_extracts_sheets_and_cells(self) -> None:
        factory: Final[DocumentParserFactory] = DocumentParserFactory.create_default()
        with TemporaryDirectory() as tmp:
            xlsx_path: Final[Path] = Path(tmp) / "budget.xlsx"
            wb = Workbook()
            ws = wb.active
            assert ws is not None
            ws.title = "FinOps"
            ws.append(["Service", "MonthlyCostUSD"])
            ws.append(["Qdrant-ECS", 420])
            wb.save(str(xlsx_path))

            extracted: Final[str] = factory.parse(xlsx_path)
            self.assertIn("FinOps", extracted)
            self.assertIn("Qdrant-ECS", extracted)
            self.assertIn("420", extracted)

    def test_pptx_parser_extracts_slide_text(self) -> None:
        factory: Final[DocumentParserFactory] = DocumentParserFactory.create_default()
        with TemporaryDirectory() as tmp:
            pptx_path: Final[Path] = Path(tmp) / "roadmap.pptx"
            prs = Presentation()
            slide = prs.slides.add_slide(prs.slide_layouts[1])
            slide.shapes.title.text = "Q4 VectorGate Roadmap"
            slide.placeholders[1].text = "Zero-downtime Blue/Green vector rollouts."
            prs.save(str(pptx_path))

            extracted: Final[str] = factory.parse(pptx_path)
            self.assertIn("Q4 VectorGate Roadmap", extracted)
            self.assertIn("Zero-downtime Blue/Green vector rollouts.", extracted)

    def test_xml_parser_extracts_elements_and_attributes_deterministically(
        self,
    ) -> None:
        factory: Final[DocumentParserFactory] = DocumentParserFactory.create_default()
        with TemporaryDirectory() as tmp:
            xml_path: Final[Path] = Path(tmp) / "runbook.xml"
            xml_path.write_text(
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<runbook xmlns="https://vectorgate.dev/ns" env="prod" id="rb-1">'
                "<title>Database Failover</title>"
                "<step>Promote standby replica to primary.</step>"
                "</runbook>",
                encoding="utf-8",
            )

            extracted: Final[str] = factory.parse(xml_path)
            self.assertEqual(
                extracted,
                "runbook.@env: prod\n"
                "runbook.@id: rb-1\n"
                "runbook.title: Database Failover\n"
                "runbook.step: Promote standby replica to primary.",
            )

    def test_registry_supports_custom_extension_and_override(self) -> None:
        class UppercaseParser:
            def parse(self, path: Path) -> str:
                return path.read_text(encoding="utf-8").strip().upper()

        factory: Final[DocumentParserFactory] = DocumentParserFactory.create_default()
        factory.register(".rst", UppercaseParser())
        factory.register(".txt", UppercaseParser())

        with TemporaryDirectory() as tmp:
            rst_path: Final[Path] = Path(tmp) / "guide.rst"
            txt_path: Final[Path] = Path(tmp) / "notes.txt"
            rst_path.write_text("custom rst body", encoding="utf-8")
            txt_path.write_text("overridden txt", encoding="utf-8")

            self.assertEqual(factory.parse(rst_path), "CUSTOM RST BODY")
            self.assertEqual(factory.parse(txt_path), "OVERRIDDEN TXT")
            self.assertIn(".rst", factory.supported_extensions)

    def test_corrupted_or_unreadable_files_raise_domain_error_with_filename(
        self,
    ) -> None:
        factory: Final[DocumentParserFactory] = DocumentParserFactory.create_default()
        with TemporaryDirectory() as tmp:
            for filename, content in (
                ("broken.pdf", b"%PDF-1.4\nnot-a-valid-pdf"),
                ("broken.docx", b"not-a-zip"),
                ("broken.json", b"{invalid json"),
                ("broken.xlsx", b"not-an-xlsx"),
                ("broken.pptx", b"not-a-pptx"),
                ("broken.xml", b"<unclosed><tag>broken"),
            ):
                bad_path = Path(tmp) / filename
                bad_path.write_bytes(content)
                with self.subTest(filename=filename):
                    with self.assertRaises(DocumentParseError) as ctx:
                        factory.parse(bad_path)
                    self.assertIn(filename, str(ctx.exception))

    def test_image_ocr_parser_extracts_text_from_supported_formats(self) -> None:
        from unittest.mock import patch

        from vectorgate.parsers import DEFAULT_PARSERS, ImageOcrParser

        for ext in (".png", ".jpg", ".jpeg", ".webp"):
            self.assertIn(ext, DEFAULT_PARSERS)
            self.assertIsInstance(DEFAULT_PARSERS[ext], ImageOcrParser)

        def _fake_ocr(
            image_path: str,
        ) -> tuple[list[tuple[object, str, float]], object]:
            return (
                [
                    (
                        [[0, 0], [10, 0], [10, 10], [0, 10]],
                        f"OCR line from {Path(image_path).name}",
                        0.99,
                    ),
                    (
                        [[0, 12], [10, 12], [10, 22], [0, 22]],
                        "Architecture Diagram",
                        0.95,
                    ),
                ],
                None,
            )

        parser = ImageOcrParser(ocr_engine=_fake_ocr)
        with TemporaryDirectory() as tmp:
            for ext in (".png", ".jpg", ".jpeg", ".webp"):
                img_path = Path(tmp) / f"diagram{ext}"
                img_path.write_bytes(b"fake-image-bytes")
                with patch.object(parser, "_validate_image", return_value=None):
                    extracted = parser.parse(img_path)
                self.assertIn(f"OCR line from diagram{ext}", extracted)
                self.assertIn("Architecture Diagram", extracted)

    def test_image_ocr_parser_raises_clear_error_when_extra_missing(self) -> None:
        from unittest.mock import patch

        from vectorgate.parsers import ImageOcrParser

        parser = ImageOcrParser()
        with TemporaryDirectory() as tmp:
            img_path = Path(tmp) / "screenshot.png"
            img_path.write_bytes(b"fake-png")
            with patch(
                "vectorgate.parsers.providers.image_ocr.import_module",
                side_effect=ImportError("No module named 'rapidocr_onnxruntime'"),
            ):
                with self.assertRaises(DocumentParseError) as ctx:
                    parser.parse(img_path)
        self.assertIn("vision", str(ctx.exception).lower())

    def test_image_ocr_parser_raises_clear_error_on_corrupted_or_textless_image(
        self,
    ) -> None:
        from unittest.mock import patch

        from vectorgate.parsers import ImageOcrParser

        def _corrupted_ocr(
            _image_path: str,
        ) -> tuple[list[tuple[object, str, float]] | None, object]:
            raise RuntimeError("cannot decode image")

        def _empty_ocr(
            _image_path: str,
        ) -> tuple[list[tuple[object, str, float]] | None, object]:
            return (None, None)

        with TemporaryDirectory() as tmp:
            bad_path = Path(tmp) / "corrupted.png"
            bad_path.write_bytes(b"not-a-valid-png")
            corrupted_parser = ImageOcrParser(ocr_engine=_corrupted_ocr)
            with patch.object(corrupted_parser, "_validate_image", return_value=None):
                with self.assertRaises(DocumentParseError) as bad_ctx:
                    corrupted_parser.parse(bad_path)
            self.assertIn("corrupted.png", str(bad_ctx.exception))

            blank_path = Path(tmp) / "blank.jpg"
            blank_path.write_bytes(b"valid-image-without-text")
            empty_parser = ImageOcrParser(ocr_engine=_empty_ocr)
            with patch.object(empty_parser, "_validate_image", return_value=None):
                with self.assertRaises(DocumentParseError) as blank_ctx:
                    empty_parser.parse(blank_path)
            self.assertIn("blank.jpg", str(blank_ctx.exception))
            self.assertIn("no extractable text", str(blank_ctx.exception).lower())
