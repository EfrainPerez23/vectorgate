from pydantic import BaseModel, ConfigDict, Field

from vectorgate.config.models.chroma_config import ChromaConfig
from vectorgate.config.models.milvus_config import MilvusConfig
from vectorgate.config.models.opensearch_config import OpenSearchConfig
from vectorgate.config.models.pgvector_config import PgVectorConfig
from vectorgate.config.models.pinecone_config import PineconeConfig


class VectorStoreConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    provider: str = Field(
        default="qdrant",
        min_length=1,
        description=(
            "Active vector database provider: qdrant, pgvector, milvus, opensearch, chroma, "
            "pinecone, or a custom-registered provider "
            "(override via VECTORGATE_VECTOR_STORE_PROVIDER)."
        ),
    )
    pgvector: PgVectorConfig = Field(
        default_factory=PgVectorConfig,
        description="PostgreSQL pgvector connection and schema settings.",
    )
    milvus: MilvusConfig = Field(
        default_factory=MilvusConfig,
        description="Milvus / Zilliz Cloud connection settings.",
    )
    opensearch: OpenSearchConfig = Field(
        default_factory=OpenSearchConfig,
        description="OpenSearch / Elasticsearch k-NN connection settings.",
    )
    chroma: ChromaConfig = Field(
        default_factory=ChromaConfig,
        description="ChromaDB local or HTTP client settings.",
    )
    pinecone: PineconeConfig = Field(
        default_factory=PineconeConfig,
        description="Pinecone serverless index and namespace settings.",
    )
