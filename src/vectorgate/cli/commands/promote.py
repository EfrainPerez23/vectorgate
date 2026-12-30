from typing import Annotated, Final

from typer import Exit, Option

from vectorgate.cli.presenter import CliPresenter
from vectorgate.deployment import DeploymentService, PromotionResult


def promote_command(
    alias: Annotated[
        str,
        Option("--alias", help="Production Qdrant alias to update."),
    ],
    to: Annotated[
        str,
        Option("--to", help="Target Qdrant collection name to promote."),
    ],
    force: Annotated[
        bool,
        Option("--force", help="Bypass the persisted Eval Gate check."),
    ] = False,
) -> None:
    """Atomically promote a verified collection to a production Qdrant alias."""
    presenter: Final[CliPresenter] = CliPresenter()
    try:
        result: Final[PromotionResult] = DeploymentService().promote(
            alias_name=alias,
            target_collection=to,
            force=force,
        )
    except ValueError as exc:
        presenter.render_error("Promotion Failed", str(exc))
        raise Exit(code=1) from exc

    presenter.render_promotion_result(result)
