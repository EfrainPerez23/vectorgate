from argparse import ArgumentParser
from csv import writer as csv_writer
from html import escape as html_escape
from json import dumps
from pathlib import Path
from typing import Any, Final

from docx import Document as DocxDocument
from openpyxl import Workbook
from pptx import Presentation

from examples.rag_api.beir_dataset import prepare_beir_dataset

MULTIFORMAT_EXTENSIONS: Final[tuple[str, ...]] = (
    ".md",
    ".txt",
    ".pdf",
    ".docx",
    ".html",
    ".htm",
    ".csv",
    ".json",
    ".jsonl",
    ".xlsx",
    ".pptx",
)


def _write_pdf(path: Path, title: str, body: str) -> None:
    ascii_text: Final[str] = f"{title}. {body}".encode("ascii", "ignore").decode(
        "ascii"
    )[:800]
    escaped: Final[str] = (
        ascii_text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    )
    stream: Final[bytes] = f"BT /F1 11 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1")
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


def _write_document_in_format(
    target_dir: Path, doc_id: str, title: str, body: str, ext: str
) -> Path:
    target_path: Final[Path] = target_dir / f"{doc_id}{ext}"
    if ext == ".md":
        target_path.write_text(f"# {title}\n\n{body}\n", encoding="utf-8")
    elif ext == ".txt":
        target_path.write_text(f"{title}\n\n{body}\n", encoding="utf-8")
    elif ext == ".pdf":
        _write_pdf(target_path, title, body)
    elif ext == ".docx":
        doc = DocxDocument()
        doc.add_heading(title, level=1)
        doc.add_paragraph(body)
        doc.save(str(target_path))
    elif ext in {".html", ".htm"}:
        html = (
            f"<html><body><main><h1>{html_escape(title)}</h1>"
            f"<p>{html_escape(body)}</p></main></body></html>"
        )
        target_path.write_text(html, encoding="utf-8")
    elif ext == ".csv":
        with target_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv_writer(handle)
            writer.writerow(["doc_id", "title", "content"])
            writer.writerow([doc_id, title, body])
    elif ext == ".json":
        target_path.write_text(
            dumps({"doc_id": doc_id, "title": title, "content": body}, indent=2),
            encoding="utf-8",
        )
    elif ext == ".jsonl":
        target_path.write_text(
            dumps({"doc_id": doc_id, "title": title, "content": body}) + "\n",
            encoding="utf-8",
        )
    elif ext == ".xlsx":
        wb = Workbook()
        ws = wb.active
        assert ws is not None
        ws.title = "Document"
        ws.append(["doc_id", "title", "content"])
        ws.append([doc_id, title, body])
        wb.save(str(target_path))
    elif ext == ".pptx":
        prs = Presentation()
        slide = prs.slides.add_slide(prs.slide_layouts[1])
        slide.shapes.title.text = title
        slide.placeholders[1].text = body
        prs.save(str(target_path))
    else:
        raise ValueError(f"Unsupported export extension: {ext}")
    return target_path


def prepare_multiformat_beir_dataset(
    dataset_name: str,
    output_dir: Path,
    max_docs: int = 100,
    max_queries: int = 25,
    archive_path: Path | None = None,
) -> dict[str, Any]:
    base_summary = prepare_beir_dataset(
        dataset_name=dataset_name,
        output_dir=output_dir,
        max_docs=max_docs,
        max_queries=max_queries,
        archive_path=archive_path,
    )
    source_docs: Final[list[Path]] = sorted(
        p for p in base_summary.docs_dir.iterdir() if p.is_file()
    )
    combined_dir: Final[Path] = output_dir / "combined"
    combined_dir.mkdir(parents=True, exist_ok=True)
    single_root: Final[Path] = output_dir / "single_format"
    for ext in MULTIFORMAT_EXTENSIONS:
        (single_root / ext.lstrip(".")).mkdir(parents=True, exist_ok=True)

    for idx, md_path in enumerate(source_docs):
        raw_lines = md_path.read_text(encoding="utf-8").splitlines()
        title = raw_lines[0].lstrip("# ").strip() if raw_lines else md_path.stem
        body = "\n".join(raw_lines[1:]).strip() or title
        doc_id = md_path.stem

        combined_ext = MULTIFORMAT_EXTENSIONS[idx % len(MULTIFORMAT_EXTENSIONS)]
        _write_document_in_format(combined_dir, doc_id, title, body, combined_ext)
        for ext in MULTIFORMAT_EXTENSIONS:
            _write_document_in_format(
                single_root / ext.lstrip("."), doc_id, title, body, ext
            )

    return {
        "dataset": dataset_name,
        "documents_exported": len(source_docs),
        "queries_exported": base_summary.queries_exported,
        "combined_dir": str(combined_dir),
        "single_format_dir": str(single_root),
        "golden_dataset_path": str(base_summary.golden_dataset_path),
    }


def main() -> None:
    parser = ArgumentParser(
        description="Export a BEIR benchmark corpus into multi-format directories."
    )
    parser.add_argument(
        "--dataset", default="scifact", choices=["scifact", "nfcorpus", "fiqa"]
    )
    parser.add_argument("--max-docs", type=int, default=100)
    parser.add_argument("--max-queries", type=int, default=25)
    parser.add_argument(
        "--output-dir", type=Path, default=Path(".datasets/scifact-multiformat")
    )
    args = parser.parse_args()
    summary = prepare_multiformat_beir_dataset(
        dataset_name=args.dataset,
        output_dir=args.output_dir,
        max_docs=args.max_docs,
        max_queries=args.max_queries,
    )
    print(dumps(summary, indent=2))


if __name__ == "__main__":
    main()
