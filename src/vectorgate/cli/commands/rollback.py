from typing import Annotated, Final

from typer import Exit, Option

from vectorgate.cli.presenter import CliPresenter
from vectorgate.deployment import DeploymentService, RollbackResult


def rollback_command(
    alias: Annotated[
        str,
        Option("--alias", help="Production Qdrant alias to roll back."),
    ],
) -> None:
    """Atomically roll back a production Qdrant alias to its previous collection."""
    presenter: Final[CliPresenter] = CliPresenter()
    try:
        result: Final[RollbackResult] = DeploymentService().rollback(alias_name=alias)
    except ValueError as exc:
        presenter.render_error("Rollback Failed", str(exc))
        raise Exit(code=1) from exc

    presenter.render_rollback_result(result)
