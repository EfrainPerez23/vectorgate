from typing import Annotated, Final

from typer import Exit, Option

from vectorgate.cli.presenter import CliPresenter
from vectorgate.deployment import DeploymentService, TrafficUpdateResult


def _parse_weights(raw_weights: str) -> dict[str, int]:
    entries: Final[list[str]] = [
        part.strip() for part in raw_weights.split(",") if part.strip()
    ]
    if not entries:
        raise ValueError(
            "Invalid --weights format. Expected comma-separated '<collection>=<weight>' pairs."
        )

    parsed: dict[str, int] = {}
    for entry in entries:
        if "=" not in entry:
            raise ValueError(
                f"Invalid weight entry '{entry}'. Expected '<collection>=<integer>'."
            )
        col_name, raw_value = entry.split("=", 1)
        col_name = col_name.strip()
        raw_value = raw_value.strip()
        if not col_name:
            raise ValueError(
                f"Invalid weight entry '{entry}': collection name is empty."
            )
        if col_name in parsed:
            raise ValueError(
                f"Duplicate collection '{col_name}' in --weights specification."
            )
        try:
            weight = int(raw_value)
        except ValueError as exc:
            raise ValueError(
                f"Invalid weight '{raw_value}' for collection '{col_name}'. Must be an integer."
            ) from exc
        parsed[col_name] = weight
    return parsed


def traffic_command(
    alias: Annotated[
        str,
        Option(
            "--alias",
            help="Production Qdrant alias to configure traffic splitting for.",
        ),
    ],
    weights: Annotated[
        str | None,
        Option(
            "--weights",
            help="Comma-separated collection weights summing to 100 (e.g. docs_v1=80,docs_v2=20).",
        ),
    ] = None,
    clear: Annotated[
        bool,
        Option(
            "--clear",
            help="Clear traffic weights and revert to 100% pure alias routing.",
        ),
    ] = False,
    force: Annotated[
        bool,
        Option("--force", help="Bypass the persisted Eval Gate check."),
    ] = False,
) -> None:
    """Configure or clear Eval-Gated percentage traffic splitting for an alias."""
    presenter: Final[CliPresenter] = CliPresenter()

    if clear and weights is not None:
        presenter.render_error(
            "Traffic Update Failed",
            "Cannot specify both --weights and --clear. Choose one.",
        )
        raise Exit(code=1)

    if not clear and weights is None:
        presenter.render_error(
            "Traffic Update Failed",
            "Specify either --weights <colA=80,colB=20> or --clear.",
        )
        raise Exit(code=1)

    try:
        service: Final[DeploymentService] = DeploymentService()
        if clear:
            result: TrafficUpdateResult = service.clear_traffic(alias_name=alias)
        else:
            assert weights is not None
            parsed_weights: Final[dict[str, int]] = _parse_weights(weights)
            result = service.set_traffic(
                alias_name=alias,
                weights=parsed_weights,
                force=force,
            )
    except ValueError as exc:
        presenter.render_error("Traffic Update Failed", str(exc))
        raise Exit(code=1) from exc

    presenter.render_traffic_result(result)
