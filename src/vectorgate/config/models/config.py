from functools import lru_cache
from json import JSONDecodeError, loads
from os import environ
from pathlib import Path
from typing import Final, TypeAlias

from pydantic import BaseModel, Field, model_validator
from pydantic.fields import FieldInfo
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)

from vectorgate.config.constants.defaults import (
    CONFIG_FILES_ENV_VAR,
    DEFAULT_CONFIG_PATH,
)
from vectorgate.config.models.deployment_config import DeploymentConfig
from vectorgate.config.models.embedding_config import EmbeddingConfig
from vectorgate.config.models.evaluation_config import EvaluationConfig
from vectorgate.config.models.indexer_config import IndexerConfig
from vectorgate.config.models.multimodal_config import MultimodalConfig
from vectorgate.config.models.qdrant_config import QdrantConfig
from vectorgate.config.models.reports_config import ReportsConfig
from vectorgate.config.models.storage_config import StorageConfig
from vectorgate.config.models.vector_store_config import VectorStoreConfig

YamlScalar: TypeAlias = str | int | float | bool | None
YamlValue: TypeAlias = YamlScalar | list["YamlValue"] | dict[str, "YamlValue"]
ConfigDictData: TypeAlias = dict[
    str,
    YamlValue
    | EmbeddingConfig
    | MultimodalConfig
    | QdrantConfig
    | ReportsConfig
    | StorageConfig
    | VectorStoreConfig,
]


def resolve_config_files(extra_files: tuple[Path, ...] = ()) -> tuple[Path, ...]:
    env_raw = environ.get(CONFIG_FILES_ENV_VAR, "").strip()
    env_files = tuple(Path(part.strip()) for part in env_raw.split(",") if part.strip())
    return (DEFAULT_CONFIG_PATH, *env_files, *extra_files)


@lru_cache(maxsize=16)
def _load_cached_yaml_data(
    settings_cls: type[BaseSettings],
    yaml_files: tuple[Path, ...],
) -> dict[str, YamlValue]:
    return dict(YamlConfigSettingsSource(settings_cls, yaml_file=yaml_files)())


class _CachedYamlConfigSettingsSource(YamlConfigSettingsSource):
    def __init__(
        self,
        settings_cls: type[BaseSettings],
        yaml_files: tuple[Path, ...] | None = None,
    ) -> None:
        PydanticBaseSettingsSource.__init__(self, settings_cls)
        self._yaml_files: Final[tuple[Path, ...]] = (
            yaml_files if yaml_files is not None else resolve_config_files()
        )

    def get_field_value(
        self, field: FieldInfo, field_name: str
    ) -> tuple[YamlValue, str, bool]:
        data = _load_cached_yaml_data(self.settings_cls, self._yaml_files)
        return data.get(field_name), field_name, False

    def __call__(self) -> dict[str, YamlValue]:
        return _load_cached_yaml_data(self.settings_cls, self._yaml_files)


def _merge_nested_env_overrides(
    data: ConfigDictData,
    section_key: str,
    env_map: dict[str, str],
) -> ConfigDictData:
    overrides: dict[str, YamlValue] = {}
    for env_key, field_name in env_map.items():
        raw_value = environ.get(env_key)
        if raw_value is None:
            continue
        if section_key == "embedding" and field_name == "cuda_device_ids":
            stripped = raw_value.strip()
            if not stripped:
                overrides[field_name] = None
            else:
                try:
                    parsed = loads(stripped)
                    overrides[field_name] = (
                        [parsed] if isinstance(parsed, int) else parsed
                    )
                except JSONDecodeError:
                    overrides[field_name] = [
                        int(part.strip())
                        for part in stripped.split(",")
                        if part.strip()
                    ]
        else:
            overrides[field_name] = raw_value

    if not overrides:
        return data

    existing = data.get(section_key)
    if isinstance(existing, BaseModel):
        merged = existing.model_dump()
    elif isinstance(existing, dict):
        merged = dict(existing)
    else:
        merged = {}
    merged.update(overrides)
    updated = dict(data)
    updated[section_key] = merged
    return updated


class VectorGateConfig(BaseSettings):
    model_config = SettingsConfigDict(
        frozen=True,
        populate_by_name=True,
        yaml_file=DEFAULT_CONFIG_PATH,
    )

    encoding: str = Field(
        min_length=1,
        validation_alias="VECTORGATE_ENCODING",
        description=(
            "Default text encoding used for reading/writing documents, datasets, and state "
            "(override via VECTORGATE_ENCODING)."
        ),
    )
    timezone: str = Field(
        min_length=1,
        validation_alias="VECTORGATE_TIMEZONE",
        description=(
            "Default IANA timezone name for timestamps, e.g. 'UTC' or 'America/Bogota' "
            "(override via VECTORGATE_TIMEZONE)."
        ),
    )
    qdrant: QdrantConfig = Field(
        description="Qdrant vector database connection settings.",
    )
    indexer: IndexerConfig = Field(
        description="Default document chunking and ingestion settings for `vectorgate build`.",
    )
    embedding: EmbeddingConfig = Field(
        default_factory=EmbeddingConfig,
        description=(
            "Embedding provider, model, execution device, batching, and VRAM guard settings."
        ),
    )
    evaluation: EvaluationConfig = Field(
        description="Default retrieval evaluation thresholds for `vectorgate eval`.",
    )
    deployment: DeploymentConfig = Field(
        description="Default Blue/Green deployment and retention settings.",
    )
    reports: ReportsConfig = Field(
        default_factory=ReportsConfig,
        description="Execution report persistence settings for build and eval.",
    )
    multimodal: MultimodalConfig = Field(
        default_factory=MultimodalConfig,
        description=(
            "Optional multimodal CLIP named-vector indexing and retrieval settings."
        ),
    )
    storage: StorageConfig = Field(
        default_factory=StorageConfig,
        description=(
            "Pluggable local or remote storage backend settings for release state and datasets."
        ),
    )
    vector_store: VectorStoreConfig = Field(
        default_factory=VectorStoreConfig,
        description=("Pluggable vector database provider settings (default: qdrant)."),
    )

    @property
    def state_path(self) -> str | Path:
        return self.storage.state_path

    @model_validator(mode="before")
    @classmethod
    def _apply_nested_env_overrides(cls, data: ConfigDictData) -> ConfigDictData:
        if not isinstance(data, dict):
            return data

        qdrant_env_map: Final[dict[str, str]] = {
            "QDRANT_URL": "url",
            "QDRANT_API_KEY": "api_key",
            "QDRANT_TIMEOUT": "timeout",
        }
        embedding_env_map: Final[dict[str, str]] = {
            "VECTORGATE_EMBEDDING_PROVIDER": "provider",
            "VECTORGATE_EMBEDDING_MODEL": "model",
            "VECTORGATE_EMBEDDING_DEVICE": "device",
            "VECTORGATE_EMBEDDING_BATCH_SIZE": "batch_size",
            "VECTORGATE_EMBEDDING_CUDA_DEVICE_IDS": "cuda_device_ids",
            "VECTORGATE_EMBEDDING_GPU_MAX_MEMORY": "gpu_max_memory",
            "VECTORGATE_EMBEDDING_ALLOW_LOW_VRAM": "allow_low_vram",
            "VECTORGATE_EMBEDDING_PROMPT_TIMEOUT_SECONDS": "prompt_timeout_seconds",
            "OLLAMA_BASE_URL": "ollama_base_url",
            "OPENAI_API_KEY": "openai_api_key",
            "GOOGLE_API_KEY": "google_api_key",
            "GEMINI_API_KEY": "google_api_key",
            "VOYAGE_API_KEY": "voyage_api_key",
        }
        reports_env_map: Final[dict[str, str]] = {
            "VECTORGATE_REPORTS_ENABLED": "enabled",
            "VECTORGATE_REPORTS_DIR": "output_dir",
        }
        multimodal_env_map: Final[dict[str, str]] = {
            "VECTORGATE_MULTIMODAL_ENABLED": "enabled",
            "VECTORGATE_MULTIMODAL_VISION_MODEL": "vision_model",
            "VECTORGATE_MULTIMODAL_TEXT_MODEL": "text_model",
            "VECTORGATE_MULTIMODAL_TEXT_VECTOR_NAME": "text_vector_name",
            "VECTORGATE_MULTIMODAL_IMAGE_VECTOR_NAME": "image_vector_name",
        }
        storage_env_map: Final[dict[str, str]] = {
            "VECTORGATE_STORAGE_BACKEND": "backend",
            "VECTORGATE_STATE_PATH": "state_path",
            "VECTORGATE_STORAGE_STATE_PATH": "state_path",
        }
        storage_sub_env_maps: Final[dict[str, dict[str, str]]] = {
            "s3": {
                "VECTORGATE_STORAGE_S3_ENDPOINT_URL": "endpoint_url",
                "VECTORGATE_STORAGE_S3_REGION": "region",
            },
            "gcp": {
                "VECTORGATE_STORAGE_GCP_PROJECT": "project",
            },
            "azure": {
                "VECTORGATE_STORAGE_AZURE_ACCOUNT_URL": "account_url",
                "AZURE_STORAGE_CONNECTION_STRING": "connection_string",
                "VECTORGATE_STORAGE_AZURE_CONNECTION_STRING": "connection_string",
            },
            "sftp": {
                "VECTORGATE_STORAGE_SFTP_HOST": "host",
                "VECTORGATE_STORAGE_SFTP_PORT": "port",
                "VECTORGATE_STORAGE_SFTP_USERNAME": "username",
                "VECTORGATE_STORAGE_SFTP_PASSWORD": "password",
                "VECTORGATE_STORAGE_SFTP_KEY_PATH": "key_path",
                "VECTORGATE_STORAGE_SFTP_KEY_PASSPHRASE": "key_passphrase",
                "VECTORGATE_STORAGE_SFTP_KNOWN_HOSTS_PATH": "known_hosts_path",
                "VECTORGATE_STORAGE_SFTP_TRUST_UNKNOWN_HOST": "trust_unknown_host",
            },
        }
        updated = _merge_nested_env_overrides(data, "qdrant", qdrant_env_map)
        updated = _merge_nested_env_overrides(updated, "embedding", embedding_env_map)
        updated = _merge_nested_env_overrides(updated, "reports", reports_env_map)
        updated = _merge_nested_env_overrides(updated, "multimodal", multimodal_env_map)
        if "state_path" in updated:
            legacy_state_path = updated["state_path"]
            updated = {k: v for k, v in updated.items() if k != "state_path"}
            existing_s = updated.get("storage")
            s_dict: ConfigDictData = (
                existing_s.model_dump()
                if isinstance(existing_s, BaseModel)
                else dict(existing_s) if isinstance(existing_s, dict) else {}
            )
            s_dict["state_path"] = legacy_state_path
            updated["storage"] = s_dict
        updated = _merge_nested_env_overrides(updated, "storage", storage_env_map)

        existing_storage = updated.get("storage")
        storage_dict: ConfigDictData = (
            existing_storage.model_dump()
            if isinstance(existing_storage, BaseModel)
            else dict(existing_storage) if isinstance(existing_storage, dict) else {}
        )
        storage_changed = False
        for sub_key, sub_env_map in storage_sub_env_maps.items():
            merged_sub = _merge_nested_env_overrides(storage_dict, sub_key, sub_env_map)
            if merged_sub is not storage_dict:
                storage_dict = merged_sub
                storage_changed = True
        if storage_changed:
            updated = dict(updated)
            updated["storage"] = storage_dict

        vector_store_env_map: Final[dict[str, str]] = {
            "VECTORGATE_VECTOR_STORE_PROVIDER": "provider",
        }
        vector_store_sub_env_maps: Final[dict[str, dict[str, str]]] = {
            "pgvector": {
                "PGVECTOR_DSN": "dsn",
                "VECTORGATE_PGVECTOR_DSN": "dsn",
                "VECTORGATE_PGVECTOR_SCHEMA": "schema_name",
                "VECTORGATE_PGVECTOR_TABLE_PREFIX": "table_prefix",
                "VECTORGATE_PGVECTOR_TIMEOUT": "timeout",
            },
            "milvus": {
                "MILVUS_URI": "uri",
                "VECTORGATE_MILVUS_URI": "uri",
                "MILVUS_TOKEN": "token",
                "VECTORGATE_MILVUS_TOKEN": "token",
                "VECTORGATE_MILVUS_DB_NAME": "db_name",
                "VECTORGATE_MILVUS_TIMEOUT": "timeout",
            },
            "opensearch": {
                "VECTORGATE_OPENSEARCH_USERNAME": "username",
                "VECTORGATE_OPENSEARCH_PASSWORD": "password",
                "VECTORGATE_OPENSEARCH_API_KEY": "api_key",
                "VECTORGATE_OPENSEARCH_VERIFY_CERTS": "verify_certs",
                "VECTORGATE_OPENSEARCH_TIMEOUT": "timeout",
            },
            "chroma": {
                "VECTORGATE_CHROMA_MODE": "mode",
                "VECTORGATE_CHROMA_PERSIST_DIRECTORY": "persist_directory",
                "VECTORGATE_CHROMA_HOST": "host",
                "VECTORGATE_CHROMA_PORT": "port",
                "VECTORGATE_CHROMA_SSL": "ssl",
                "VECTORGATE_CHROMA_AUTH_TOKEN": "auth_token",
                "VECTORGATE_CHROMA_TENANT": "tenant",
                "VECTORGATE_CHROMA_DATABASE": "database",
            },
            "pinecone": {
                "PINECONE_API_KEY": "api_key",
                "VECTORGATE_PINECONE_API_KEY": "api_key",
                "VECTORGATE_PINECONE_INDEX_NAME": "index_name",
                "VECTORGATE_PINECONE_HOST": "host",
                "VECTORGATE_PINECONE_CLOUD": "cloud",
                "VECTORGATE_PINECONE_REGION": "region",
                "VECTORGATE_PINECONE_TIMEOUT": "timeout",
            },
        }
        updated = _merge_nested_env_overrides(
            updated, "vector_store", vector_store_env_map
        )
        existing_vs = updated.get("vector_store")
        vs_dict: ConfigDictData = (
            existing_vs.model_dump()
            if isinstance(existing_vs, BaseModel)
            else dict(existing_vs) if isinstance(existing_vs, dict) else {}
        )
        vs_changed = False
        for sub_key, sub_env_map in vector_store_sub_env_maps.items():
            merged_sub = _merge_nested_env_overrides(vs_dict, sub_key, sub_env_map)
            if merged_sub is not vs_dict:
                vs_dict = merged_sub
                vs_changed = True
        opensearch_hosts_raw = environ.get("VECTORGATE_OPENSEARCH_HOSTS")
        if opensearch_hosts_raw is not None and opensearch_hosts_raw.strip():
            os_existing = vs_dict.get("opensearch")
            os_dict = (
                os_existing.model_dump()
                if isinstance(os_existing, BaseModel)
                else dict(os_existing) if isinstance(os_existing, dict) else {}
            )
            os_dict["hosts"] = [
                part.strip() for part in opensearch_hosts_raw.split(",") if part.strip()
            ]
            vs_dict = dict(vs_dict)
            vs_dict["opensearch"] = os_dict
            vs_changed = True
        if vs_changed:
            updated = dict(updated)
            updated["vector_store"] = vs_dict
        return updated

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (
            init_settings,
            env_settings,
            dotenv_settings,
            _CachedYamlConfigSettingsSource(settings_cls),
            file_secret_settings,
        )
