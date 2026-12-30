from collections.abc import Callable, Sequence
from datetime import datetime
from json import JSONDecodeError, loads
from math import isfinite
from pathlib import Path
from time import perf_counter
from typing import Final

from pydantic import ValidationError
from qdrant_client import QdrantClient

from vectorgate.config import VectorGateConfig, load_config
from vectorgate.embeddings import (
    ClipMultimodalEmbeddingProvider,
    EmbeddingProvider,
    MultimodalEmbeddingProvider,
    get_embedding_provider,
)
from vectorgate.evaluation.constants import (
    DEFAULT_MIN_RECALL,
    DEFAULT_TOP_K,
    EVALUATIONS_STATE_KEY,
)
from vectorgate.evaluation.models.eval_report import EvalReport
from vectorgate.evaluation.models.golden_dataset_item import GoldenDatasetItem
from vectorgate.evaluation.models.query_eval_result import QueryEvalResult
from vectorgate.reporting import (
    ExecutionReport,
    ExecutionReportWriter,
    HardwareSnapshotService,
    PhaseTimings,
)
from vectorgate.shared.constants import DEFAULT_TIMEZONE
from vectorgate.shared.models.eval_record import EvalRecord
from vectorgate.storage import (
    JsonStateStore,
    StorageBackendFactory,
    create_qdrant_client,
)
from vectorgate.storage.constants import DEFAULT_ENCODING
from vectorgate.vectorstores import VectorStoreFactory, VectorStoreProvider
from vectorgate.vectorstores.providers import QdrantVectorStore


class EvaluationService:
    def __init__(
        self,
        client: QdrantClient | None = None,
        embedding_provider: EmbeddingProvider | None = None,
        state_store: JsonStateStore | None = None,
        config: VectorGateConfig | None = None,
        on_info: Callable[[str], None] | None = None,
        multimodal_provider: MultimodalEmbeddingProvider | None = None,
        storage_factory: StorageBackendFactory | None = None,
        vector_store: VectorStoreProvider | None = None,
    ) -> None:
        self._config: Final[VectorGateConfig] = (
            config if config is not None else load_config()
        )
        self._client: QdrantClient | None = client
        self._vector_store: VectorStoreProvider | None = vector_store
        self._embedding_provider: EmbeddingProvider | None = embedding_provider
        self._multimodal_provider: MultimodalEmbeddingProvider | None = (
            multimodal_provider
        )
        self._on_info: Final[Callable[[str], None] | None] = on_info
        self._storage_factory: Final[StorageBackendFactory] = (
            storage_factory
            if storage_factory is not None
            else StorageBackendFactory(config=self._config)
        )
        self._state_store: Final[JsonStateStore] = (
            state_store
            if state_store is not None
            else JsonStateStore(
                self._config.state_path,
                storage_config=self._config,
            )
        )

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
            self._embedding_provider = get_embedding_provider(
                self._config,
                on_info=self._on_info,
            )
        return self._embedding_provider

    def _get_multimodal_provider(self) -> MultimodalEmbeddingProvider:
        if self._multimodal_provider is None:
            self._multimodal_provider = ClipMultimodalEmbeddingProvider(
                vision_model=self._config.multimodal.vision_model,
                text_model=self._config.multimodal.text_model,
                device=self._config.embedding.device,
                cuda_device_ids=self._config.embedding.cuda_device_ids,
            )
        return self._multimodal_provider

    @staticmethod
    def load_golden_dataset(
        dataset_path: Path | str,
        storage_factory: StorageBackendFactory | None = None,
    ) -> list[GoldenDatasetItem]:
        location = str(dataset_path)
        factory = (
            storage_factory if storage_factory is not None else StorageBackendFactory()
        )
        backend = factory.resolve(location)
        if not backend.exists(location):
            raise FileNotFoundError(f"Golden dataset not found: {dataset_path}")

        try:
            raw_data: Final[object] = loads(
                backend.read_text(location, encoding=DEFAULT_ENCODING)
            )
        except JSONDecodeError as exc:
            raise ValueError(
                f"Malformed JSON in golden dataset '{dataset_path}': {exc.msg}"
            ) from exc

        if not isinstance(raw_data, list) or not raw_data:
            raise ValueError(
                f"Golden dataset '{dataset_path}' must be a non-empty JSON list of items."
            )

        items: list[GoldenDatasetItem] = []
        for index, raw_item in enumerate(raw_data):
            try:
                items.append(GoldenDatasetItem.model_validate(raw_item))
            except ValidationError as exc:
                raise ValueError(
                    f"Invalid golden dataset entry at index {index} in '{dataset_path}': {exc}"
                ) from exc

        return items

    @staticmethod
    def compute_retrieval_metrics(
        collection_name: str,
        k: int,
        items: Sequence[GoldenDatasetItem],
        retrieved_doc_ids_per_query: Sequence[Sequence[str]],
    ) -> EvalReport:
        if k <= 0:
            raise ValueError(f"k must be a positive integer, got {k}.")

        results: list[QueryEvalResult] = []
        hits = 0
        total_rr = 0.0

        for item, retrieved in zip(items, retrieved_doc_ids_per_query, strict=True):
            expected_set: Final[set[str]] = set(item.expected_doc_ids)
            retrieved_tuple: Final[tuple[str, ...]] = tuple(
                dict.fromkeys(retrieved[:k])
            )
            reciprocal_rank = 0.0
            for rank, doc_id in enumerate(retrieved_tuple, start=1):
                if doc_id in expected_set:
                    reciprocal_rank = 1.0 / rank
                    break

            hit: Final[bool] = reciprocal_rank > 0.0
            if hit:
                hits += 1
            total_rr += reciprocal_rank

            results.append(
                QueryEvalResult(
                    query=item.query,
                    expected_doc_ids=item.expected_doc_ids,
                    retrieved_doc_ids=retrieved_tuple,
                    hit=hit,
                    reciprocal_rank=reciprocal_rank,
                )
            )

        total_queries: Final[int] = len(results)
        recall_at_k: Final[float] = hits / total_queries if total_queries else 0.0
        mrr: Final[float] = total_rr / total_queries if total_queries else 0.0

        return EvalReport(
            collection_name=collection_name,
            k=k,
            results=tuple(results),
            recall_at_k=recall_at_k,
            mrr=mrr,
        )

    def _evaluate_collection_with_timings(
        self,
        collection_name: str,
        dataset_path: Path | str,
        k: int = DEFAULT_TOP_K,
        multimodal: bool | None = None,
    ) -> tuple[EvalReport, str, dict[str, float]]:
        if k <= 0:
            raise ValueError(f"k must be a positive integer, got {k}.")
        if not collection_name.strip():
            raise ValueError("collection_name must be a non-empty string.")

        is_multimodal: Final[bool] = (
            self._config.multimodal.enabled if multimodal is None else multimodal
        )
        items: Final[list[GoldenDatasetItem]] = self.load_golden_dataset(
            dataset_path,
            storage_factory=self._storage_factory,
        )
        store: Final[VectorStoreProvider] = self._get_vector_store()

        if not store.collection_exists(collection_name):
            raise ValueError(f"Collection '{collection_name}' does not exist.")

        provider: Final[EmbeddingProvider] = self._get_provider()
        exec_device: Final[str] = str(getattr(provider, "execution_device", "CPU"))
        queries: Final[list[str]] = [item.query for item in items]

        embed_started: Final[float] = perf_counter()
        query_vectors: Final[list[list[float]]] = provider.embed_queries(queries)
        clip_query_vectors: list[list[float]] = []
        if is_multimodal:
            clip_query_vectors = self._get_multimodal_provider().embed_text_queries(
                queries
            )
        embed_seconds: Final[float] = perf_counter() - embed_started

        search_started: Final[float] = perf_counter()
        retrieved_doc_ids_per_query: list[list[str]] = []
        if is_multimodal:
            text_vec_name: Final[str] = self._config.multimodal.text_vector_name
            image_vec_name: Final[str] = self._config.multimodal.image_vector_name
            for text_vec, clip_vec in zip(
                query_vectors, clip_query_vectors, strict=True
            ):
                text_hits = store.search(
                    collection_name=collection_name,
                    query_vector=text_vec,
                    limit=k,
                    vector_name=text_vec_name,
                )
                image_hits = store.search(
                    collection_name=collection_name,
                    query_vector=clip_vec,
                    limit=k,
                    vector_name=image_vec_name,
                )
                rrf_k: Final[int] = 60
                rrf_scores: dict[str, float] = {}
                for ranked_hits in (text_hits, image_hits):
                    seen_in_space: set[str] = set()
                    rank = 0
                    for hit in ranked_hits:
                        doc_id = hit.payload.get("doc_id")
                        if not isinstance(doc_id, str) or doc_id in seen_in_space:
                            continue
                        seen_in_space.add(doc_id)
                        rank += 1
                        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + (
                            1.0 / (rrf_k + rank)
                        )
                ranked_doc_ids = [
                    doc_id
                    for doc_id, _ in sorted(
                        rrf_scores.items(), key=lambda pair: pair[1], reverse=True
                    )
                ][:k]
                retrieved_doc_ids_per_query.append(ranked_doc_ids)
        else:
            for vector in query_vectors:
                hits = store.search(
                    collection_name=collection_name,
                    query_vector=vector,
                    limit=k,
                )
                doc_ids: list[str] = []
                for hit in hits:
                    doc_id = hit.payload.get("doc_id")
                    if isinstance(doc_id, str):
                        doc_ids.append(doc_id)
                retrieved_doc_ids_per_query.append(doc_ids)
        search_seconds: Final[float] = perf_counter() - search_started

        eval_report: Final[EvalReport] = self.compute_retrieval_metrics(
            collection_name=collection_name,
            k=k,
            items=items,
            retrieved_doc_ids_per_query=retrieved_doc_ids_per_query,
        )
        return (
            eval_report,
            exec_device,
            {
                "embedding": round(embed_seconds, 6),
                "search": round(search_seconds, 6),
            },
        )

    def evaluate_collection(
        self,
        collection_name: str,
        dataset_path: Path | str,
        k: int = DEFAULT_TOP_K,
        multimodal: bool | None = None,
    ) -> EvalReport:
        report, _, _ = self._evaluate_collection_with_timings(
            collection_name=collection_name,
            dataset_path=dataset_path,
            k=k,
            multimodal=multimodal,
        )
        return report

    def save_eval_record(self, collection_name: str, record: EvalRecord) -> None:
        state = self._state_store.load()
        raw_evaluations: Final[object] = state.get(EVALUATIONS_STATE_KEY)
        if raw_evaluations is None:
            evaluations: dict[str, object] = {}
        elif isinstance(raw_evaluations, dict):
            evaluations = dict(raw_evaluations)
        else:
            raise ValueError(
                f"State file '{self._state_store.path}' field "
                f"'{EVALUATIONS_STATE_KEY}' must be a JSON object."
            )

        evaluations[collection_name] = record.model_dump(mode="json")
        state[EVALUATIONS_STATE_KEY] = evaluations
        self._state_store.save(state)

    def run_eval_gate(
        self,
        collection_name: str,
        dataset_path: Path | str,
        k: int = DEFAULT_TOP_K,
        min_recall: float = DEFAULT_MIN_RECALL,
        multimodal: bool | None = None,
    ) -> tuple[EvalReport, EvalRecord]:
        if not isfinite(min_recall) or not 0.0 <= min_recall <= 1.0:
            raise ValueError(
                f"min_recall must be between 0.0 and 1.0, got {min_recall}."
            )

        started_at: Final[float] = perf_counter()
        snapshot_service: Final[HardwareSnapshotService | None] = (
            HardwareSnapshotService(self._config)
            if self._config.reports.enabled
            else None
        )
        pre_hardware = (
            snapshot_service.capture() if snapshot_service is not None else None
        )

        report, exec_device, phase_timings = self._evaluate_collection_with_timings(
            collection_name=collection_name,
            dataset_path=dataset_path,
            k=k,
            multimodal=multimodal,
        )
        passed: Final[bool] = report.recall_at_k >= min_recall
        record: Final[EvalRecord] = EvalRecord(
            passed=passed,
            recall=report.recall_at_k,
            mrr=report.mrr,
        )
        self.save_eval_record(collection_name=collection_name, record=record)
        store: Final[VectorStoreProvider] = self._get_vector_store()
        if isinstance(store, QdrantVectorStore):
            qdrant_client: Final[QdrantClient] = store.client
            existing_meta: dict[str, object] = {}
            try:
                info = qdrant_client.get_collection(collection_name=collection_name)
                raw_meta = getattr(getattr(info, "config", None), "metadata", None)
                if isinstance(raw_meta, dict) and isinstance(
                    raw_meta.get("vectorgate"), dict
                ):
                    existing_meta = dict(raw_meta["vectorgate"])
            except Exception:
                existing_meta = {}
            existing_meta.update(
                {
                    "eval_passed": record.passed,
                    "eval_recall": record.recall,
                    "eval_mrr": record.mrr,
                    "updated_at": datetime.now(DEFAULT_TIMEZONE).isoformat(),
                }
            )
            existing_meta.setdefault("alias", None)
            existing_meta.setdefault("slot", "staging")
            existing_meta.setdefault("role", "unassigned")
            existing_meta.setdefault("weight", 0)
            existing_meta.setdefault("configured_weights", {})
            qdrant_client.update_collection(
                collection_name=collection_name,
                metadata={"vectorgate": existing_meta},
            )

        if snapshot_service is not None and pre_hardware is not None:
            total_seconds: Final[float] = perf_counter() - started_at
            post_hardware = snapshot_service.capture()
            execution_report = ExecutionReport(
                command="eval",
                timestamp=post_hardware.timestamp,
                device=exec_device,
                pre_hardware=pre_hardware,
                post_hardware=post_hardware,
                timings=PhaseTimings(
                    total_seconds=round(total_seconds, 6),
                    phases=phase_timings,
                ),
                metrics={
                    "collection": collection_name,
                    "k": k,
                    "recall_at_k": report.recall_at_k,
                    "mrr": report.mrr,
                    "passed": passed,
                },
            )
            saved_path = ExecutionReportWriter(
                self._config.reports,
                encoding=self._config.encoding,
            ).write(execution_report)
            report = report.model_copy(update={"report_path": saved_path})

        return report, record
