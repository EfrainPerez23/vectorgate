from typing import Annotated, Final

from typer import Exit, Option

from vectorgate.cli.presenter import CliPresenter
from vectorgate.deployment import ClusterStatus, DeploymentService


def status_command(
    alias: Annotated[
        str,
        Option("--alias", help="Production Qdrant alias to inspect."),
    ],
) -> None:
    """Display active/rollback targets and evaluation status for all Qdrant collections."""
    presenter: Final[CliPresenter] = CliPresenter()
    try:
        cluster_status: Final[ClusterStatus] = DeploymentService().get_status(
            alias_name=alias
        )
    except ValueError as exc:
        presenter.render_error("Status Failed", str(exc))
        raise Exit(code=1) from exc

    presenter.render_cluster_status(cluster_status)
