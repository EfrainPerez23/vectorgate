from typing import Annotated, Final

from typer import Exit, Option

from vectorgate.cli.presenter import CliPresenter
from vectorgate.config import load_config
from vectorgate.evaluation import DEFAULT_MIN_RECALL, DEFAULT_TOP_K, EvaluationService


def eval_command(
    collection: Annotated[
        str,
        Option("--collection", help="Name of the Qdrant collection to evaluate."),
    ],
    dataset: Annotated[
        str,
        Option(
            "--dataset",
            help=(
                "Local path or remote URI (s3://, gs://, az://, sftp://) "
                "to the golden dataset JSON file."
            ),
        ),
    ],
    k: Annotated[
        int,
        Option("--k", help="Number of top retrieved chunks per query (Recall@K)."),
    ] = DEFAULT_TOP_K,
    min_recall: Annotated[
        float,
        Option(
            "--min-recall",
            help="Minimum Recall@K threshold (0.0 to 1.0) required to pass.",
        ),
    ] = DEFAULT_MIN_RECALL,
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
                "Enable CLIP multimodal named-vector evaluation across text and image vectors "
                "(defaults to config multimodal.enabled)."
            ),
        ),
    ] = None,
) -> None:
    """Evaluate retrieval quality of a collection against a golden dataset."""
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
    try:
        report, record = EvaluationService(
            config=cfg,
            on_info=presenter.render_info,
        ).run_eval_gate(
            collection_name=collection,
            dataset_path=dataset,
            k=k,
            min_recall=min_recall,
            multimodal=multimodal,
        )
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        presenter.render_error("Eval Failed", str(exc))
        raise Exit(code=1) from exc

    presenter.render_eval_result(report=report, record=record, min_recall=min_recall)
    if not record.passed:
        raise Exit(code=1)
