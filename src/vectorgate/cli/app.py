from os import environ
from typing import Final

from typer import Option, Typer

from vectorgate.cli.commands import (
    build_command,
    eval_command,
    hardware_command,
    promote_command,
    prune_command,
    report_diff_command,
    rollback_command,
    status_command,
    sync_command,
    traffic_command,
)
from vectorgate.config.services.dotenv_loader import load_dotenv_if_present

app: Final[Typer] = Typer(
    name="vectorgate",
    help="VectorGate: zero-downtime Blue/Green deployment pipeline for RAG vector databases.",
    no_args_is_help=True,
)


@app.callback()
def main(
    local: bool = Option(
        False,
        "--local",
        help="Ignore .env and force local Qdrant defaults.",
    ),
) -> None:
    """VectorGate CLI root entrypoint."""
    if local:
        environ.pop("QDRANT_URL", None)
        environ.pop("QDRANT_API_KEY", None)
    elif "PYTEST_CURRENT_TEST" not in environ:
        load_dotenv_if_present()


app.command("build")(build_command)
app.command("eval")(eval_command)
app.command("promote")(promote_command)
app.command("rollback")(rollback_command)
app.command("status")(status_command)
app.command("prune")(prune_command)
app.command("hardware")(hardware_command)
app.command("report-diff")(report_diff_command)
app.command("traffic")(traffic_command)
app.command("sync")(sync_command)
