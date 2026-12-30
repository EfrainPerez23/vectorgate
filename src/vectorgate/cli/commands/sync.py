from typing import Annotated, Final

from typer import Exit, Option

from vectorgate.cli.presenter import CliPresenter
from vectorgate.deployment import DeploymentService, DriftSyncResult


def sync_command(
    alias: Annotated[
        str,
        Option(
            "--alias",
            help="Production Qdrant alias to reconcile with local release state.",
        ),
    ],
) -> None:
    """Inspect live Qdrant alias and collection metadata and reconcile local state."""
    presenter: Final[CliPresenter] = CliPresenter()

    try:
        service: Final[DeploymentService] = DeploymentService()
        result: Final[DriftSyncResult] = service.sync_from_qdrant(alias_name=alias)
    except Exception as exc:
        presenter.render_error("Sync Failed", str(exc))
        raise Exit(code=1) from exc

    presenter.render_sync_result(result)
