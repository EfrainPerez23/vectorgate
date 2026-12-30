from logging import INFO, StreamHandler, getLogger
from pathlib import Path
from typing import Any, Final

from fastapi import FastAPI, HTTPException, Query, Response
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from examples.rag_api.models import (
    CompareRequest,
    CompareResponse,
    ControlPromoteRequest,
    ControlRollbackRequest,
    ControlSyncRequest,
    ControlTrafficRequest,
    QueryRequest,
    QueryResponse,
    RagStatusResponse,
)
from examples.rag_api.services import RagNotFoundError, RagQueryService
from vectorgate.config.services.dotenv_loader import load_dotenv_if_present
from vectorgate.deployment import (
    DRIFT_LOGGER_NAME,
    TRAFFIC_LOGGER_NAME,
    DriftSyncResult,
    PromotionResult,
    RollbackResult,
    TrafficUpdateResult,
)

DASHBOARD_HTML_PATH: Final[Path] = Path(__file__).parent / "static" / "index.html"
DEFAULT_ALIAS: Final[str] = "prod_rag"


def _configure_traffic_logging() -> None:
    for logger_name in (TRAFFIC_LOGGER_NAME, DRIFT_LOGGER_NAME):
        logger = getLogger(logger_name)
        if not logger.handlers:
            logger.addHandler(StreamHandler())
        logger.setLevel(INFO)


def create_app(
    rag_service: RagQueryService | None = None,
    default_alias: str = DEFAULT_ALIAS,
) -> FastAPI:
    _configure_traffic_logging()
    if rag_service is None:
        load_dotenv_if_present()
    service: Final[RagQueryService] = (
        rag_service if rag_service is not None else RagQueryService()
    )
    app: Final[FastAPI] = FastAPI(
        title="VectorGate Live RAG Example",
        description="Standalone live RAG backend & interactive Blue/Green version-diff dashboard.",
    )

    @app.get("/", response_class=HTMLResponse)
    def dashboard() -> HTMLResponse:
        return HTMLResponse(content=DASHBOARD_HTML_PATH.read_text(encoding="utf-8"))

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    class _SwitchProviderRequest(BaseModel):
        provider: str = Field(min_length=1)

    @app.get("/providers")
    def list_providers() -> dict[str, Any]:
        return service.list_providers()

    @app.post("/control/provider")
    def switch_provider(request: _SwitchProviderRequest) -> dict[str, Any]:
        try:
            return service.switch_provider(request.provider)
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @app.get("/aliases")
    def aliases() -> dict[str, str]:
        return service.list_aliases()

    @app.get("/status", response_model=RagStatusResponse)
    def status(
        alias: str = Query(default=default_alias, min_length=1)
    ) -> RagStatusResponse:
        return service.get_status(alias=alias)

    @app.post("/query", response_model=QueryResponse)
    def query(payload: QueryRequest, response: Response) -> QueryResponse:
        target_alias: Final[str] = (
            payload.alias if payload.alias is not None else default_alias
        )
        try:
            result: Final[QueryResponse] = service.query_alias(
                alias=target_alias,
                query=payload.query,
                top_k=payload.top_k,
                routing_key=payload.routing_key,
            )
        except RagNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        response.headers["X-VectorGate-Collection"] = result.collection
        response.headers["X-VectorGate-Routing-Mode"] = result.routing_mode
        return result

    @app.post("/compare", response_model=CompareResponse)
    def compare(payload: CompareRequest) -> CompareResponse:
        try:
            return service.compare_collections(
                query=payload.query,
                left_collection=payload.left_collection,
                right_collection=payload.right_collection,
                top_k=payload.top_k,
            )
        except RagNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/control/sync", response_model=DriftSyncResult)
    def control_sync(payload: ControlSyncRequest | None = None) -> DriftSyncResult:
        target_alias: Final[str] = (
            payload.alias
            if payload is not None and payload.alias is not None
            else default_alias
        )
        try:
            return service.sync_alias(alias=target_alias)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/control/promote", response_model=PromotionResult)
    def control_promote(payload: ControlPromoteRequest) -> PromotionResult:
        target_alias: Final[str] = (
            payload.alias if payload.alias is not None else default_alias
        )
        try:
            return service.promote_alias(
                alias=target_alias,
                target_collection=payload.target_collection,
                force=payload.force,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/control/rollback", response_model=RollbackResult)
    def control_rollback(
        payload: ControlRollbackRequest | None = None,
    ) -> RollbackResult:
        target_alias: Final[str] = (
            payload.alias
            if payload is not None and payload.alias is not None
            else default_alias
        )
        try:
            return service.rollback_alias(alias=target_alias)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/control/traffic", response_model=TrafficUpdateResult)
    def control_set_traffic(payload: ControlTrafficRequest) -> TrafficUpdateResult:
        target_alias: Final[str] = (
            payload.alias if payload.alias is not None else default_alias
        )
        try:
            return service.set_traffic(
                alias=target_alias,
                weights=payload.weights,
                force=payload.force,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.delete("/control/traffic", response_model=TrafficUpdateResult)
    def control_clear_traffic(
        alias: str = Query(default=default_alias, min_length=1),
    ) -> TrafficUpdateResult:
        try:
            return service.clear_traffic(alias=alias)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return app


app: Final[FastAPI] = create_app()
