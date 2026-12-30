from collections.abc import Callable
from importlib.util import find_spec
from time import monotonic
from typing import Any, Final

from qdrant_client import QdrantClient

from examples.rag_api.models import (
    CompareDiff,
    CompareResponse,
    QueryResponse,
    RagStatusResponse,
    RetrievedChunk,
)
from vectorgate.config import VectorGateConfig, load_config
from vectorgate.deployment import (
    ClusterStatus,
    DeploymentService,
    DriftSyncResult,
    PromotionResult,
    RollbackResult,
    TrafficRouter,
    TrafficUpdateResult,
)
from vectorgate.embeddings import EmbeddingProvider, get_embedding_provider
from vectorgate.storage import create_qdrant_client
from vectorgate.vectorstores import (
    VectorSearchHit,
    VectorStoreFactory,
    VectorStoreProvider,
)
from vectorgate.vectorstores.providers.qdrant import QdrantVectorStore


class RagNotFoundError(LookupError):
    """Raised when a requested alias or collection does not exist."""


class RagQueryService:
    def __init__(
        self,
        client: QdrantClient | None = None,
        vector_store: VectorStoreProvider | None = None,
        embedding_provider: EmbeddingProvider | None = None,
        deployment_service: DeploymentService | None = None,
        traffic_router: TrafficRouter | None = None,
        config: VectorGateConfig | None = None,
        drift_refresh_ttl_seconds: float | None = None,
        clock: Callable[[], float] = monotonic,
    ) -> None:
        self._config: Final[VectorGateConfig] = (
            config if config is not None else load_config()
        )
        self._client: QdrantClient | None = client
        self._vector_store: VectorStoreProvider | None = vector_store
        self._embedding_provider: EmbeddingProvider | None = embedding_provider
        self._deployment_service: DeploymentService | None = deployment_service
        self._traffic_router: Final[TrafficRouter] = (
            traffic_router if traffic_router is not None else TrafficRouter()
        )
        self._drift_refresh_ttl_seconds: Final[float] = (
            drift_refresh_ttl_seconds
            if drift_refresh_ttl_seconds is not None
            else self._config.deployment.drift_refresh_ttl_seconds
        )
        self._clock: Final[Callable[[], float]] = clock
        self._last_sync_ts: dict[str, float] = {}
        self._last_drift_sync: dict[str, DriftSyncResult] = {}

    def _get_client(self) -> QdrantClient:
        if self._client is None:
            self._client = create_qdrant_client(self._config)
        return self._client

    def _get_vector_store(self) -> VectorStoreProvider:
        if self._vector_store is not None:
            return self._vector_store
        if self._client is not None:
            self._vector_store = QdrantVectorStore(client=self._client)
            return self._vector_store
        self._vector_store = VectorStoreFactory(config=self._config).create()
        return self._vector_store

    def _get_provider(self) -> EmbeddingProvider:
        if self._embedding_provider is None:
            self._embedding_provider = get_embedding_provider(self._config)
        return self._embedding_provider

    def _get_deployment_service(self) -> DeploymentService:
        if self._deployment_service is None:
            self._deployment_service = DeploymentService(
                vector_store=self._get_vector_store(),
                config=self._config,
            )
        return self._deployment_service

    def get_status(self, alias: str) -> RagStatusResponse:
        cluster_status: Final[ClusterStatus] = (
            self._get_deployment_service().get_status(alias_name=alias)
        )
        metrics = self._traffic_router.get_metrics(
            alias_name=alias,
            configured_weights=cluster_status.traffic_weights,
        )
        recent = self._traffic_router.get_recent_decisions(alias_name=alias)
        return RagStatusResponse(
            alias_name=cluster_status.alias_name,
            active_collection=cluster_status.active_collection,
            rollback_collection=cluster_status.rollback_collection,
            traffic_weights=cluster_status.traffic_weights,
            collections=cluster_status.collections,
            traffic_metrics=metrics,
            recent_routing_decisions=recent,
            last_drift_sync=self._last_drift_sync.get(alias),
        )

    def _maybe_sync_drift(self, alias: str) -> None:
        now: Final[float] = self._clock()
        last_ts: Final[float | None] = self._last_sync_ts.get(alias)
        if last_ts is not None and (now - last_ts) < self._drift_refresh_ttl_seconds:
            return
        self._last_sync_ts[alias] = now
        try:
            sync_result: Final[DriftSyncResult] = (
                self._get_deployment_service().sync_from_qdrant(alias_name=alias)
            )
            if isinstance(sync_result, DriftSyncResult):
                self._last_drift_sync[alias] = sync_result
        except ValueError:
            return

    def sync_alias(self, alias: str) -> DriftSyncResult:
        result: Final[DriftSyncResult] = (
            self._get_deployment_service().sync_from_qdrant(alias_name=alias)
        )
        self._last_sync_ts[alias] = self._clock()
        self._last_drift_sync[alias] = result
        return result

    def promote_alias(
        self,
        alias: str,
        target_collection: str,
        force: bool = False,
    ) -> PromotionResult:
        result: Final[PromotionResult] = self._get_deployment_service().promote(
            alias_name=alias,
            target_collection=target_collection,
            force=force,
        )
        self._last_sync_ts.pop(alias, None)
        return result

    def rollback_alias(self, alias: str) -> RollbackResult:
        result: Final[RollbackResult] = self._get_deployment_service().rollback(
            alias_name=alias
        )
        self._last_sync_ts.pop(alias, None)
        return result

    def set_traffic(
        self,
        alias: str,
        weights: dict[str, int],
        force: bool = False,
    ) -> TrafficUpdateResult:
        result: Final[TrafficUpdateResult] = self._get_deployment_service().set_traffic(
            alias_name=alias,
            weights=weights,
            force=force,
        )
        self._last_sync_ts.pop(alias, None)
        return result

    def clear_traffic(self, alias: str) -> TrafficUpdateResult:
        result: Final[TrafficUpdateResult] = (
            self._get_deployment_service().clear_traffic(alias_name=alias)
        )
        self._last_sync_ts.pop(alias, None)
        return result

    def list_aliases(self) -> dict[str, str]:
        vector_store: Final[VectorStoreProvider] = self._get_vector_store()
        if vector_store.capabilities.native_aliases:
            return dict(sorted(vector_store.list_aliases().items()))
        return {}

    def _search_collection(
        self,
        collection_name: str,
        query_vector: list[float],
        top_k: int,
    ) -> list[RetrievedChunk]:
        vector_store: Final[VectorStoreProvider] = self._get_vector_store()
        if not vector_store.collection_exists(collection_name):
            raise RagNotFoundError(
                f"Collection '{collection_name}' does not exist in vector store."
            )

        hits: Final[list[VectorSearchHit]] = vector_store.search(
            collection_name=collection_name,
            query_vector=query_vector,
            limit=top_k,
        )
        chunks: list[RetrievedChunk] = []
        for hit in hits:
            payload = hit.payload or {}
            chunks.append(
                RetrievedChunk(
                    doc_id=str(payload.get("doc_id", "")),
                    source=str(payload.get("source", "")),
                    chunk_index=int(payload.get("chunk_index", 0)),
                    score=float(hit.score),
                    text=str(payload.get("text", "")),
                )
            )
        return chunks

    def query_alias(
        self,
        alias: str,
        query: str,
        top_k: int,
        routing_key: str | None = None,
    ) -> QueryResponse:
        self._maybe_sync_drift(alias)
        cluster_status: Final[ClusterStatus] = (
            self._get_deployment_service().get_status(alias_name=alias)
        )
        if (
            cluster_status.active_collection is None
            and not cluster_status.traffic_weights
        ):
            raise RagNotFoundError(
                f"Alias '{alias}' is not currently assigned to any Qdrant collection."
            )

        decision = self._traffic_router.select_collection(
            alias_name=alias,
            active_collection=cluster_status.active_collection,
            traffic_weights=cluster_status.traffic_weights,
            routing_key=routing_key,
        )
        query_vector: Final[list[float]] = self._get_provider().embed_queries([query])[
            0
        ]
        results: Final[list[RetrievedChunk]] = self._search_collection(
            collection_name=decision.selected_collection,
            query_vector=query_vector,
            top_k=top_k,
        )
        return QueryResponse(
            alias=alias,
            collection=decision.selected_collection,
            query=query,
            top_k=top_k,
            routing_mode=decision.routing_mode,
            bucket=decision.bucket,
            configured_weights=decision.configured_weights,
            results=results,
        )

    def compare_collections(
        self,
        query: str,
        left_collection: str,
        right_collection: str,
        top_k: int,
    ) -> CompareResponse:
        query_vector: Final[list[float]] = self._get_provider().embed_queries([query])[
            0
        ]
        left_results: Final[list[RetrievedChunk]] = self._search_collection(
            collection_name=left_collection,
            query_vector=query_vector,
            top_k=top_k,
        )
        right_results: Final[list[RetrievedChunk]] = self._search_collection(
            collection_name=right_collection,
            query_vector=query_vector,
            top_k=top_k,
        )

        left_ids: Final[list[str]] = list(dict.fromkeys(r.doc_id for r in left_results))
        right_ids: Final[list[str]] = list(
            dict.fromkeys(r.doc_id for r in right_results)
        )
        left_set: Final[set[str]] = set(left_ids)
        right_set: Final[set[str]] = set(right_ids)

        left_top1: Final[str | None] = left_results[0].doc_id if left_results else None
        right_top1: Final[str | None] = (
            right_results[0].doc_id if right_results else None
        )

        diff: Final[CompareDiff] = CompareDiff(
            top1_changed=(left_top1 != right_top1),
            shared_doc_ids=[doc_id for doc_id in left_ids if doc_id in right_set],
            left_only_doc_ids=[
                doc_id for doc_id in left_ids if doc_id not in right_set
            ],
            right_only_doc_ids=[
                doc_id for doc_id in right_ids if doc_id not in left_set
            ],
        )
        return CompareResponse(
            query=query,
            top_k=top_k,
            left_collection=left_collection,
            right_collection=right_collection,
            left_results=left_results,
            right_results=right_results,
            diff=diff,
        )

    def list_providers(self) -> dict[str, Any]:
        sdk_modules: Final[dict[str, str]] = {
            "qdrant": "qdrant_client",
            "pgvector": "psycopg",
            "milvus": "pymilvus",
            "opensearch": "opensearchpy",
            "chroma": "chromadb",
            "pinecone": "pinecone",
        }
        factory: Final[VectorStoreFactory] = VectorStoreFactory(config=self._config)
        active_name: Final[str] = (
            self._vector_store.provider_name
            if self._vector_store is not None
            else self._config.vector_store.provider
        )
        providers: list[dict[str, Any]] = []
        for name in factory.available_providers:
            module_name = sdk_modules.get(name)
            sdk_installed = module_name is None or find_spec(module_name) is not None
            reachable = False
            error: str | None = None
            if sdk_installed:
                try:
                    probe_store = (
                        self._vector_store
                        if self._vector_store is not None
                        and self._vector_store.provider_name == name
                        else factory.create(name)
                    )
                    probe_store.list_collections()
                    reachable = True
                except Exception as exc:
                    error = str(exc)
            else:
                error = f"SDK not installed (uv sync --extra {name})"
            providers.append(
                {
                    "name": name,
                    "active": name == active_name,
                    "sdk_installed": sdk_installed,
                    "reachable": reachable,
                    "error": error,
                }
            )
        return {"active_provider": active_name, "providers": providers}

    def switch_provider(self, provider_name: str) -> dict[str, Any]:
        factory: Final[VectorStoreFactory] = VectorStoreFactory(config=self._config)
        new_store = factory.create(provider_name)
        new_store.list_collections()
        self._vector_store = new_store
        self._client = None
        self._deployment_service = None
        self._last_sync_ts.clear()
        self._last_drift_sync.clear()
        return self.list_providers()
