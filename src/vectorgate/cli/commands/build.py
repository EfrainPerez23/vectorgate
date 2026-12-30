from pathlib import Path
from select import select
from sys import stdin
from typing import Annotated, Final

from typer import Exit, Option, echo

from vectorgate.cli.presenter import CliPresenter
from vectorgate.config import load_config
from vectorgate.embeddings.services.hardware_service import inspect_hardware
from vectorgate.indexing import DEFAULT_INDEXER_CONFIG, BuildSummary, IndexingService
from vectorgate.parsers import DocumentParseError


def _confirm_low_vram_cli(utilization: float, timeout_seconds: int) -> bool:
    if not stdin.isatty():
        return False
    pct = utilization * 100.0
    echo(
        f"\nGPU VRAM is almost full ({pct:.0f}% used). Choose an option "
        f"(auto-aborts in {timeout_seconds}s):\n"
        "  • Press [g] -> Continue using GPU (CUDA)\n"
        "  • Press [c] -> Fall back to CPU (default)\n"
        "  • Press [a] (or any other key) -> Abort build\n"
        "Tip: pass --allow-low-vram to skip this prompt."
    )
    echo("Your choice [c]: ", nl=False)
    ready, _, _ = select([stdin], [], [], timeout_seconds)
    if not ready:
        echo("")
        raise RuntimeError(
            f"Build aborted after {timeout_seconds}s with no response "
            f"(GPU VRAM at {pct:.0f}% utilization)."
        )
    raw = stdin.readline()
    choice = (raw.strip() or "c").lower()
    if choice in {"g", "gpu"}:
        return True
    if choice in {"c", "cpu"}:
        return False
    raise RuntimeError(
        f"Build aborted by user because GPU VRAM is at {pct:.0f}% utilization."
    )


def build_command(
    docs: Annotated[
        Path,
        Option(
            "--docs",
            help=(
                "Path to the directory containing supported documents "
                "(.md, .txt, .pdf, .docx, .html, .htm, .csv, .json, .jsonl, .xlsx, .pptx, .xml, "
                ".png, .jpg, .jpeg, .webp)."
            ),
        ),
    ],
    version: Annotated[
        str,
        Option(
            "--version",
            help="Version identifier for the target collection (docs_<version>).",
        ),
    ],
    chunk_size: Annotated[
        int,
        Option("--chunk-size", help="Maximum number of characters per chunk."),
    ] = DEFAULT_INDEXER_CONFIG.chunk_size,
    overlap: Annotated[
        int,
        Option(
            "--overlap",
            help="Number of overlapping characters between consecutive chunks.",
        ),
    ] = DEFAULT_INDEXER_CONFIG.overlap,
    overwrite: Annotated[
        bool,
        Option(
            "--overwrite",
            help="Rebuild an existing non-production collection (blocked if aliased).",
        ),
    ] = False,
    allow_low_vram: Annotated[
        bool,
        Option(
            "--allow-low-vram",
            help="Continue using GPU even when VRAM utilization exceeds the configured threshold.",
        ),
    ] = False,
    multimodal: Annotated[
        bool | None,
        Option(
            "--multimodal/--no-multimodal",
            help=(
                "Enable CLIP multimodal named-vector indexing for images alongside text "
                "(defaults to config multimodal.enabled)."
            ),
        ),
    ] = None,
) -> None:
    """Build a new versioned Qdrant collection from local documents."""
    presenter: Final[CliPresenter] = CliPresenter()
    base_cfg = load_config()
    cfg = (
        base_cfg.model_copy(
            update={
                "embedding": base_cfg.embedding.model_copy(
                    update={"allow_low_vram": True}
                )
            }
        )
        if allow_low_vram
        else base_cfg
    )
    presenter.render_hardware_info(inspect_hardware(cfg), title="Execution Environment")
    try:
        with presenter.status(f"Building collection 'docs_{version}'...") as status:

            def _confirm_with_paused_status(utilization: float) -> bool:
                status.stop()
                try:
                    return _confirm_low_vram_cli(
                        utilization,
                        timeout_seconds=cfg.embedding.prompt_timeout_seconds,
                    )
                finally:
                    status.start()

            summary: Final[BuildSummary] = IndexingService(
                config=cfg,
                confirm_low_vram=_confirm_with_paused_status,
                on_info=presenter.render_info,
            ).build(
                docs_dir=docs,
                version=version,
                chunk_size=chunk_size,
                overlap=overlap,
                overwrite=overwrite,
                on_progress=status.update,
                multimodal=multimodal,
            )
    except (DocumentParseError, FileNotFoundError, RuntimeError, ValueError) as exc:
        presenter.render_error("Build Failed", str(exc))
        raise Exit(code=1) from exc

    presenter.render_build_summary(summary)
