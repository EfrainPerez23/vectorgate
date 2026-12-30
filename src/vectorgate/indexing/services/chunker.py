from typing import Final

from chonkie import TokenChunker

from vectorgate.config.models.indexer_config import IndexerConfig
from vectorgate.indexing.constants import DEFAULT_INDEXER_CONFIG
from vectorgate.indexing.models.document_chunk import DocumentChunk


class ChonkieTextChunker:
    def __init__(
        self,
        chunk_size: int = DEFAULT_INDEXER_CONFIG.chunk_size,
        overlap: int = DEFAULT_INDEXER_CONFIG.overlap,
    ) -> None:
        self._config: Final[IndexerConfig] = IndexerConfig(
            chunk_size=chunk_size,
            overlap=overlap,
        )
        self._chunker: Final[TokenChunker] = TokenChunker(
            tokenizer="character",
            chunk_size=self._config.chunk_size,
            chunk_overlap=self._config.overlap,
        )

    @property
    def chunk_size(self) -> int:
        return self._config.chunk_size

    @property
    def overlap(self) -> int:
        return self._config.overlap

    def chunk(self, doc_id: str, source: str, text: str) -> list[DocumentChunk]:
        if not text:
            return []
        raw_chunks = self._chunker.chunk(text)
        return [
            DocumentChunk(
                doc_id=doc_id,
                source=source,
                chunk_index=index,
                text=raw_chunk.text,
            )
            for index, raw_chunk in enumerate(raw_chunks)
        ]
