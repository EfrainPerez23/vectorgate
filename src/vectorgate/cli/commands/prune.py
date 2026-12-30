from typing import Annotated, Final

from typer import Exit, Option

from vectorgate.cli.presenter import CliPresenter
from vectorgate.deployment import DEFAULT_PRUNE_KEEP, DeploymentService, PruneResult


def prune_command(
    alias: Annotated[
        str,
        Option(
            "--alias",
            help="Production Qdrant alias whose active/rollback targets are protected.",
        ),
    ],
    keep: Annotated[
        int,
        Option(
            "--keep",
            help="Total number of collections to retain (protected targets always kept).",
        ),
    ] = DEFAULT_PRUNE_KEEP,
) -> None:
    """Safely delete old inactive collections while protecting active and rollback targets."""
    presenter: Final[CliPresenter] = CliPresenter()
    try:
        result: Final[PruneResult] = DeploymentService().prune(
            alias_name=alias, keep=keep
        )
    except ValueError as exc:
        presenter.render_error("Prune Failed", str(exc))
        raise Exit(code=1) from exc

    presenter.render_prune_result(result)
