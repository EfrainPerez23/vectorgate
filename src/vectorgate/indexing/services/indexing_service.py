from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Final

from qdrant_client import QdrantClient

from vectorgate.config import VectorGateConfig, load_config
from vectorgate.embeddings import (
    ClipMultimodalEmbeddingProvider,
    EmbeddingProvider,
    MultimodalEmbeddingProvider,
    get_embedding_provider,
)
from vectorgate.indexing.constants import (
    COLLECTION_PREFIX,
    DEFAULT_INDEXER_CONFIG,
    VERSION_PATTERN,
)
from vectorgate.indexing.models.build_summary import BuildSummary
from vectorgate.indexing.models.document_chunk import DocumentChunk
from vectorgate.indexing.services.chunker import ChonkieTextChunker
from vectorgate.parsers import (
    IMAGE_EXTENSIONS,
    DocumentParseError,
    DocumentParserFactory,
)
from vectorgate.reporting import (
    ExecutionReport,
    ExecutionReportWriter,
    HardwareSnapshotService,
    PhaseTimings,
)
from vectorgate.shared.constants import DEFAULT_TIMEZONE
from vectorgate.storage import create_qdrant_client
from vectorgate.vectorstores import VectorPoint, VectorStoreFactory, VectorStoreProvider
from vectorgate.vectorstores.providers import QdrantVectorStore


class IndexingService:
    def __init__(
        self,
        client: QdrantClient | None = None,
        embedding_provider: EmbeddingProvider | None = None,
        config: VectorGateConfig | None = None,
        confirm_low_vram: Callable[[float], bool] | None = None,
        on_info: Callable[[str], None] | None = None,
        parser_factory: DocumentParserFactory | None = None,
        multimodal_provider: MultimodalEmbeddingProvider | None = None,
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
        self._confirm_low_vram: Final[Callable[[float], bool] | None] = confirm_low_vram
        self._on_info: Final[Callable[[str], None] | None] = on_info
        self._parser_factory: Final[DocumentParserFactory] = (
            parser_factory
            if parser_factory is not None
            else DocumentParserFactory.create_default()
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
                confirm_low_vram=self._confirm_low_vram,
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
    def load_documents(
        docs_dir: Path,
        supported_extensions: tuple[str, ...] | None = None,
    ) -> list[Path]:
        if not docs_dir.exists() or not docs_dir.is_dir():
            raise FileNotFoundError(f"Documents directory not found: {docs_dir}")
        allowed: Final[frozenset[str]] = frozenset(
            ext.lower()
            for ext in (
                supported_extensions
                if supported_extensions is not None
                else DEFAULT_INDEXER_CONFIG.supported_extensions
            )
        )
        files: Final[list[Path]] = sorted(
            path
            for path in docs_dir.iterdir()
            if path.is_file() and path.suffix.lower() in allowed
        )
        if not files:
            raise ValueError(f"No supported documents found in: {docs_dir}")
        return files

    @classmethod
    def load_and_chunk_directory(
        cls,
        docs_dir: Path,
        chunk_size: int = DEFAULT_INDEXER_CONFIG.chunk_size,
        overlap: int = DEFAULT_INDEXER_CONFIG.overlap,
        parser_factory: DocumentParserFactory | None = None,
        supported_extensions: tuple[str, ...] | None = None,
    ) -> list[DocumentChunk]:
        factory: Final[DocumentParserFactory] = (
            parser_factory
            if parser_factory is not None
            else DocumentParserFactory.create_default()
        )
        chunker: Final[ChonkieTextChunker] = ChonkieTextChunker(
            chunk_size=chunk_size,
            overlap=overlap,
        )
        extensions: Final[tuple[str, ...]] = (
            supported_extensions
            if supported_extensions is not None
            else tuple(
                sorted(
                    set(DEFAULT_INDEXER_CONFIG.supported_extensions)
                    | set(factory.supported_extensions)
                )
            )
        )
        files: Final[list[Path]] = cls.load_documents(
            docs_dir,
            supported_extensions=extensions,
        )
        chunks: list[DocumentChunk] = []
        for path in files:
            chunks.extend(
                chunker.chunk(
                    doc_id=path.stem,
                    source=path.name,
                    text=factory.parse(path),
                )
            )
        return chunks

    def build(
        self,
        docs_dir: Path,
        version: str,
        chunk_size: int = DEFAULT_INDEXER_CONFIG.chunk_size,
        overlap: int = DEFAULT_INDEXER_CONFIG.overlap,
        overwrite: bool = False,
        on_progress: Callable[[str], None] | None = None,
        multimodal: bool | None = None,
    ) -> BuildSummary:
        started_at: Final[float] = perf_counter()
        is_multimodal: Final[bool] = (
            self._config.multimodal.enabled if multimodal is None else multimodal
        )
        report = on_progress if on_progress is not None else (lambda _msg: None)
        snapshot_service: Final[HardwareSnapshotService | None] = (
            HardwareSnapshotService(self._config)
            if self._config.reports.enabled
            else None
        )
        pre_hardware = (
            snapshot_service.capture() if snapshot_service is not None else None
        )
        if not VERSION_PATTERN.fullmatch(version):
            raise ValueError(
                f"Invalid version '{version}'. "
                "Version must start with an alphanumeric character and contain only "
                "letters, digits, '.', '_', or '-'."
            )
        collection_name: Final[str] = f"{COLLECTION_PREFIX}{version}"
        extensions: Final[tuple[str, ...]] = tuple(
            sorted(
                set(self._config.indexer.supported_extensions)
                | set(self._parser_factory.supported_extensions)
            )
        )
        documents: Final[list[Path]] = self.load_documents(
            docs_dir,
            supported_extensions=extensions,
        )
        report(f"Chunking {len(documents)} documents...")
        chunk_started: Final[float] = perf_counter()
        image_files: list[Path] = []
        chunks: list[DocumentChunk] = []
        if is_multimodal:
            chunker: Final[ChonkieTextChunker] = ChonkieTextChunker(
                chunk_size=chunk_size,
                overlap=overlap,
            )
            for path in documents:
                if path.suffix.lower() in IMAGE_EXTENSIONS:
                    image_files.append(path)
                    try:
                        ocr_text = self._parser_factory.parse(path)
                    except DocumentParseError:
                        continue
                    chunks.extend(
                        chunker.chunk(
                            doc_id=path.stem,
                            source=path.name,
                            text=ocr_text,
                        )
                    )
                else:
                    chunks.extend(
                        chunker.chunk(
                            doc_id=path.stem,
                            source=path.name,
                            text=self._parser_factory.parse(path),
                        )
                    )
        else:
            chunks = self.load_and_chunk_directory(
                docs_dir=docs_dir,
                chunk_size=chunk_size,
                overlap=overlap,
                parser_factory=self._parser_factory,
                supported_extensions=extensions,
            )
        chunk_seconds: Final[float] = perf_counter() - chunk_started

        store: Final[VectorStoreProvider] = self._get_vector_store()
        if is_multimodal and not store.capabilities.named_vectors:
            raise ValueError(
                f"Vector store provider '{store.provider_name}' does not support "
                "named multimodal vectors."
            )
        provider: Final[EmbeddingProvider] = self._get_provider()
        mm_provider: MultimodalEmbeddingProvider | None = (
            self._get_multimodal_provider() if is_multimodal else None
        )

        if store.collection_exists(collection_name):
            if not overwrite:
                raise ValueError(
                    f"Collection '{collection_name}' already exists. "
                    "Use --overwrite to rebuild a non-production collection."
                )
            active_aliases: Final[list[str]] = [
                alias_name
                for alias_name, target in store.list_aliases().items()
                if target == collection_name
            ]
            if active_aliases:
                aliases_display: Final[str] = ", ".join(active_aliases)
                raise ValueError(
                    f"Cannot overwrite collection '{collection_name}' because it is targeted by "
                    f"active alias(es): {aliases_display}."
                )
            store.delete_collection(collection_name)

        report(f"Creating collection '{collection_name}'...")
        if is_multimodal and mm_provider is not None:
            text_vec_name: Final[str] = self._config.multimodal.text_vector_name
            image_vec_name: Final[str] = self._config.multimodal.image_vector_name
            store.create_collection(
                collection_name=collection_name,
                vector_size=provider.dimension,
                named_vectors={
                    text_vec_name: provider.dimension,
                    image_vec_name: mm_provider.image_dimension,
                },
            )
        else:
            store.create_collection(
                collection_name=collection_name,
                vector_size=provider.dimension,
            )

        if isinstance(store, QdrantVectorStore):
            store.client.update_collection(
                collection_name=collection_name,
                metadata={
                    "vectorgate": {
                        "alias": None,
                        "slot": "staging",
                        "role": "unassigned",
                        "weight": 0,
                        "configured_weights": {},
                        "version": version,
                        "eval_passed": None,
                        "eval_recall": None,
                        "eval_mrr": None,
                        "updated_at": datetime.now(DEFAULT_TIMEZONE).isoformat(),
                    }
                },
            )

        exec_device: Final[str] = str(getattr(provider, "execution_device", "CPU"))
        report(f"Embedding {len(chunks)} chunks on {exec_device}...")
        embed_started: Final[float] = perf_counter()
        points: list[VectorPoint] = []
        if is_multimodal and mm_provider is not None:
            text_vec_key: Final[str] = self._config.multimodal.text_vector_name
            image_vec_key: Final[str] = self._config.multimodal.image_vector_name
            next_point_id = 0
            if chunks:
                text_vectors = provider.embed_documents(
                    [chunk.text for chunk in chunks]
                )
                for chunk, vector in zip(chunks, text_vectors, strict=True):
                    points.append(
                        VectorPoint(
                            id=str(next_point_id),
                            vector={text_vec_key: vector},
                            payload={
                                "doc_id": chunk.doc_id,
                                "source": chunk.source,
                                "chunk_index": chunk.chunk_index,
                                "text": chunk.text,
                            },
                        )
                    )
                    next_point_id += 1
            if image_files:
                image_vectors = mm_provider.embed_images(image_files)
                for img_path, img_vector in zip(
                    image_files, image_vectors, strict=True
                ):
                    points.append(
                        VectorPoint(
                            id=str(next_point_id),
                            vector={image_vec_key: img_vector},
                            payload={
                                "doc_id": img_path.stem,
                                "source": img_path.name,
                                "chunk_index": 0,
                                "text": "",
                                "modality": "image",
                            },
                        )
                    )
                    next_point_id += 1
        else:
            vectors: Final[list[list[float]]] = provider.embed_documents(
                [chunk.text for chunk in chunks]
            )
            points = [
                VectorPoint(
                    id=str(index),
                    vector=vector,
                    payload={
                        "doc_id": chunk.doc_id,
                        "source": chunk.source,
                        "chunk_index": chunk.chunk_index,
                        "text": chunk.text,
                    },
                )
                for index, (chunk, vector) in enumerate(
                    zip(chunks, vectors, strict=True)
                )
            ]
        embed_seconds: Final[float] = perf_counter() - embed_started
        total_indexed_chunks: Final[int] = len(points)
        batch_size: Final[int] = self._config.indexer.upsert_batch_size
        total_batches: Final[int] = max(1, (len(points) + batch_size - 1) // batch_size)
        upsert_started: Final[float] = perf_counter()
        for batch_index, start in enumerate(range(0, len(points), batch_size), start=1):
            report(
                f"Upserting batch {batch_index}/{total_batches} into '{collection_name}'..."
            )
            store.upsert_points(
                collection_name=collection_name,
                points=points[start : start + batch_size],
            )
        upsert_seconds: Final[float] = perf_counter() - upsert_started

        duration_seconds: Final[float] = perf_counter() - started_at
        report_path: Path | None = None
        if snapshot_service is not None and pre_hardware is not None:
            post_hardware = snapshot_service.capture()
            execution_report = ExecutionReport(
                command="build",
                timestamp=post_hardware.timestamp,
                device=exec_device,
                pre_hardware=pre_hardware,
                post_hardware=post_hardware,
                timings=PhaseTimings(
                    total_seconds=round(duration_seconds, 6),
                    phases={
                        "chunking": round(chunk_seconds, 6),
                        "embedding": round(embed_seconds, 6),
                        "upsert": round(upsert_seconds, 6),
                    },
                ),
                metrics={
                    "collection": collection_name,
                    "documents": len(documents),
                    "chunks": total_indexed_chunks,
                },
            )
            report_path = ExecutionReportWriter(
                self._config.reports,
                encoding=self._config.encoding,
            ).write(execution_report)

        return BuildSummary(
            collection_name=collection_name,
            documents_processed=len(documents),
            total_chunks=total_indexed_chunks,
            duration_seconds=duration_seconds,
            execution_device=exec_device,
            report_path=report_path,
        )
