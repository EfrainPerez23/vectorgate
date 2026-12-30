from argparse import ArgumentParser
from collections import defaultdict
from json import dumps, loads
from pathlib import Path
from typing import Final
from urllib.request import urlretrieve
from zipfile import ZipFile

from examples.rag_api.models import BeirExportSummary

BEIR_DATASET_URLS: Final[dict[str, str]] = {
    "scifact": "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip",
    "nfcorpus": "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/nfcorpus.zip",
    "fiqa": "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/fiqa.zip",
}


def _safe_filename(doc_id: str) -> str:
    return doc_id.replace("/", "_").replace("\\", "_")


def _find_zip_member(zf: ZipFile, suffix: str) -> str:
    for name in zf.namelist():
        if name.endswith(suffix) and not name.startswith("__MACOSX/"):
            return name
    raise FileNotFoundError(f"Expected '{suffix}' inside BEIR archive.")


def prepare_beir_dataset(
    dataset_name: str,
    output_dir: Path,
    max_docs: int = 1000,
    max_queries: int = 50,
    archive_path: Path | None = None,
) -> BeirExportSummary:
    if dataset_name not in BEIR_DATASET_URLS:
        supported: Final[str] = ", ".join(sorted(BEIR_DATASET_URLS))
        raise ValueError(
            f"Unsupported BEIR dataset '{dataset_name}'. Supported datasets: {supported}."
        )
    if max_docs <= 0:
        raise ValueError("max_docs must be greater than 0.")
    if max_queries <= 0:
        raise ValueError("max_queries must be greater than 0.")

    output_dir.mkdir(parents=True, exist_ok=True)
    docs_dir: Final[Path] = output_dir / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)

    resolved_archive: Final[Path] = (
        archive_path if archive_path is not None else output_dir / f"{dataset_name}.zip"
    )
    if not resolved_archive.exists():
        urlretrieve(BEIR_DATASET_URLS[dataset_name], resolved_archive)

    with ZipFile(resolved_archive, "r") as zf:
        qrels_member = _find_zip_member(zf, "qrels/test.tsv")
        queries_member = _find_zip_member(zf, "queries.jsonl")
        corpus_member = _find_zip_member(zf, "corpus.jsonl")

        qrels: dict[str, list[str]] = defaultdict(list)
        with zf.open(qrels_member) as qrels_file:
            next(qrels_file, None)
            for raw_line in qrels_file:
                parts = raw_line.decode("utf-8").strip().split("\t")
                if len(parts) >= 3 and int(parts[2]) > 0:
                    qrels[parts[0]].append(_safe_filename(parts[1]))

        queries_by_id: dict[str, str] = {}
        with zf.open(queries_member) as queries_file:
            for raw_line in queries_file:
                record = loads(raw_line.decode("utf-8"))
                qid = str(record["_id"])
                if qid in qrels:
                    queries_by_id[qid] = str(record["text"])

        selected_qids: list[str] = []
        required_doc_ids: set[str] = set()
        for qid in sorted(queries_by_id):
            if len(selected_qids) >= max_queries:
                break
            candidate_docs = qrels[qid]
            if len(required_doc_ids | set(candidate_docs)) <= max_docs:
                selected_qids.append(qid)
                required_doc_ids.update(candidate_docs)

        exported_doc_ids: set[str] = set()
        extra_docs: list[tuple[str, str]] = []
        with zf.open(corpus_member) as corpus_file:
            for raw_line in corpus_file:
                record = loads(raw_line.decode("utf-8"))
                doc_id = _safe_filename(str(record["_id"]))
                title = str(record.get("title", "")).strip()
                text = str(record.get("text", "")).strip()
                content = f"{title}\n\n{text}".strip() if title else text
                if doc_id in required_doc_ids:
                    (docs_dir / f"{doc_id}.txt").write_text(content, encoding="utf-8")
                    exported_doc_ids.add(doc_id)
                elif len(exported_doc_ids) + len(extra_docs) < max_docs:
                    extra_docs.append((doc_id, content))

        for doc_id, content in extra_docs:
            if len(exported_doc_ids) >= max_docs:
                break
            (docs_dir / f"{doc_id}.txt").write_text(content, encoding="utf-8")
            exported_doc_ids.add(doc_id)

    golden_items: list[dict[str, object]] = []
    for qid in selected_qids:
        expected = [
            _safe_filename(doc_id)
            for doc_id in qrels[qid]
            if _safe_filename(doc_id) in exported_doc_ids
        ]
        if expected:
            golden_items.append(
                {"query": queries_by_id[qid], "expected_doc_ids": expected}
            )

    golden_path: Final[Path] = output_dir / "golden_dataset.json"
    golden_path.write_text(dumps(golden_items, indent=2), encoding="utf-8")

    return BeirExportSummary(
        dataset_name=dataset_name,
        output_dir=output_dir,
        docs_dir=docs_dir,
        golden_dataset_path=golden_path,
        docs_exported=len(exported_doc_ids),
        queries_exported=len(golden_items),
    )


def main() -> None:
    parser = ArgumentParser(description="Prepare a public BEIR dataset for VectorGate.")
    parser.add_argument(
        "--dataset",
        choices=sorted(BEIR_DATASET_URLS),
        default="scifact",
        help="Public BEIR benchmark dataset to download and export.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(".datasets/scifact"),
        help="Local git-ignored directory where raw docs and golden_dataset.json are written.",
    )
    parser.add_argument(
        "--max-docs",
        type=int,
        default=1000,
        help="Maximum number of raw text documents to export.",
    )
    parser.add_argument(
        "--max-queries",
        type=int,
        default=50,
        help="Maximum number of golden evaluation queries to export.",
    )
    args = parser.parse_args()
    summary = prepare_beir_dataset(
        dataset_name=args.dataset,
        output_dir=args.output_dir,
        max_docs=args.max_docs,
        max_queries=args.max_queries,
    )
    print(
        f"Exported {summary.docs_exported} docs and {summary.queries_exported} queries "
        f"for '{summary.dataset_name}' -> {summary.output_dir}"
    )


if __name__ == "__main__":
    main()
