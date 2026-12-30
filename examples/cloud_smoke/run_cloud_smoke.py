from collections.abc import Mapping
from os import environ
from pathlib import Path
from sys import exit as sys_exit
from tempfile import TemporaryDirectory
from typing import Final
from urllib.parse import urlparse
from uuid import uuid4

from qdrant_client import QdrantClient
from qdrant_client.models import DeleteAlias, DeleteAliasOperation
from rich.console import Console

from vectorgate.config import VectorGateConfig, load_config
from vectorgate.config.services.dotenv_loader import load_dotenv_if_present
from vectorgate.deployment.services.deployment_service import DeploymentService
from vectorgate.embeddings import EmbeddingProvider, get_embedding_provider
from vectorgate.evaluation.services.evaluation_service import EvaluationService
from vectorgate.indexing.services.indexing_service import IndexingService
from vectorgate.storage import JsonStateStore, create_qdrant_client

LOCAL_HOSTNAMES: Final[frozenset[str]] = frozenset(
    {"localhost", "127.0.0.1", "::1", "0.0.0.0"}
)
DEFAULT_DOCS_DIR: Final[Path] = Path("docs")
DEFAULT_DATASET_PATH: Final[Path] = Path("evals/golden_dataset.json")


class CloudSmokeConfigError(ValueError):
    """Raised when Qdrant Cloud smoke configuration is missing or unsafe."""


def _is_local_host(hostname: str | None) -> bool:
    if not hostname:
        return True
    normalized: Final[str] = hostname.strip().lower()
    return normalized in LOCAL_HOSTNAMES or normalized.endswith(".local")


def validate_cloud_target(config: VectorGateConfig) -> None:
    if (
        config.qdrant.api_key is None
        or not config.qdrant.api_key.get_secret_value().strip()
    ):
        raise CloudSmokeConfigError(
            "QDRANT_API_KEY is required for Qdrant Cloud smoke tests. "
            "Set QDRANT_URL (https://...) and QDRANT_API_KEY in your environment or .env."
        )

    parsed: Final = urlparse(config.qdrant.url.strip())
    if parsed.scheme.lower() != "https" or _is_local_host(parsed.hostname):
        scheme: Final[str] = parsed.scheme or "missing"
        host: Final[str] = parsed.hostname or "missing"
        raise CloudSmokeConfigError(
            "QDRANT_URL must be a remote HTTPS endpoint (non-localhost) for cloud smoke tests. "
            f"Received scheme='{scheme}', host='{host}'."
        )


def is_cloud_smoke_configured(env: Mapping[str, str] | None = None) -> bool:
    source: Final[Mapping[str, str]] = environ if env is None else env
    raw_url: Final[str] = source.get("QDRANT_URL", "").strip()
    raw_key: Final[str] = source.get("QDRANT_API_KEY", "").strip()
    if not raw_url or not raw_key:
        return False
    parsed: Final = urlparse(raw_url)
    return parsed.scheme.lower() == "https" and not _is_local_host(parsed.hostname)


def _redact_secret(message: str, secret: str | None) -> str:
    if not secret:
        return message
    return message.replace(secret, "[REDACTED]")


class CloudSmokeRunner:
    def __init__(
        self,
        config: VectorGateConfig | None = None,
        client: QdrantClient | None = None,
        embedding_provider: EmbeddingProvider | None = None,
        console: Console | None = None,
        docs_dir: Path = DEFAULT_DOCS_DIR,
        dataset_path: Path = DEFAULT_DATASET_PATH,
    ) -> None:
        self._config: Final[VectorGateConfig] = (
            config if config is not None else load_config()
        )
        self._client: QdrantClient | None = client
        self._embedding_provider: EmbeddingProvider | None = embedding_provider
        self._console: Final[Console] = console if console is not None else Console()
        self._docs_dir: Final[Path] = docs_dir
        self._dataset_path: Final[Path] = dataset_path

    def _get_secret_value(self) -> str | None:
        if self._config.qdrant.api_key is None:
            return None
        return self._config.qdrant.api_key.get_secret_value()

    def _cleanup(
        self,
        client: QdrantClient,
        alias_name: str,
        collections: tuple[str, ...],
    ) -> None:
        try:
            client.update_collection_aliases(
                change_aliases_operations=[
                    DeleteAliasOperation(
                        delete_alias=DeleteAlias(alias_name=alias_name)
                    )
                ]
            )
        except Exception:
            pass

        for collection_name in collections:
            try:
                if client.collection_exists(collection_name=collection_name):
                    client.delete_collection(collection_name=collection_name)
            except Exception:
                pass

    def run(self) -> int:
        secret: Final[str | None] = self._get_secret_value()
        try:
            validate_cloud_target(self._config)
        except CloudSmokeConfigError as exc:
            self._console.print(
                f"[bold red]Cloud smoke configuration error:[/bold red] {exc}"
            )
            return 1

        run_id: Final[str] = uuid4().hex[:8]
        alias_name: Final[str] = f"vg_smoke_{run_id}"
        v1_version: Final[str] = f"smoke_v1_{run_id}"
        v2_version: Final[str] = f"smoke_v2_{run_id}"
        prefix: Final[str] = self._config.indexer.collection_prefix
        v1_collection: Final[str] = f"{prefix}{v1_version}"
        v2_collection: Final[str] = f"{prefix}{v2_version}"
        smoke_collections: Final[tuple[str, str]] = (v1_collection, v2_collection)

        client: Final[QdrantClient] = (
            self._client
            if self._client is not None
            else create_qdrant_client(self._config)
        )

        try:
            self._console.print(
                f"[bold cyan]Connecting to Qdrant Cloud[/bold cyan] "
                f"(timeout={self._config.qdrant.timeout}s)..."
            )
            client.get_collections()

            with TemporaryDirectory(prefix="vectorgate-cloud-smoke-") as tmp_dir:
                state_path: Final[Path] = Path(tmp_dir) / "state.json"
                smoke_config: Final[VectorGateConfig] = self._config.model_copy(
                    update={"state_path": state_path}
                )
                state_store: Final[JsonStateStore] = JsonStateStore(state_path)
                provider: Final[EmbeddingProvider] = (
                    self._embedding_provider
                    if self._embedding_provider is not None
                    else get_embedding_provider(smoke_config)
                )

                indexing = IndexingService(
                    client=client,
                    embedding_provider=provider,
                    config=smoke_config,
                )
                evaluation = EvaluationService(
                    client=client,
                    embedding_provider=provider,
                    state_store=state_store,
                    config=smoke_config,
                )
                deployment = DeploymentService(
                    client=client,
                    state_store=state_store,
                    config=smoke_config,
                )

                self._console.print(
                    f"[cyan]1/6 build:[/cyan] {v1_collection} & {v2_collection}"
                )
                indexing.build(
                    docs_dir=self._docs_dir, version=v1_version, overwrite=True
                )
                indexing.build(
                    docs_dir=self._docs_dir, version=v2_version, overwrite=True
                )

                self._console.print(
                    f"[cyan]2/6 eval:[/cyan] {v1_collection} & {v2_collection}"
                )
                _, eval_v1 = evaluation.run_eval_gate(
                    collection_name=v1_collection,
                    dataset_path=self._dataset_path,
                )
                _, eval_v2 = evaluation.run_eval_gate(
                    collection_name=v2_collection,
                    dataset_path=self._dataset_path,
                )
                if not eval_v1.passed or not eval_v2.passed:
                    raise RuntimeError(
                        f"Eval gate failed during cloud smoke: "
                        f"v1={eval_v1.passed}, v2={eval_v2.passed}"
                    )

                self._console.print(
                    f"[cyan]3/6 promote:[/cyan] {alias_name} -> v1 -> v2"
                )
                deployment.promote(
                    alias_name=alias_name, target_collection=v1_collection
                )
                deployment.promote(
                    alias_name=alias_name, target_collection=v2_collection
                )

                self._console.print(f"[cyan]4/6 status:[/cyan] {alias_name}")
                deployment.get_status(alias_name=alias_name)

                self._console.print(
                    f"[cyan]5/6 rollback:[/cyan] {alias_name} -> {v1_collection}"
                )
                deployment.rollback(alias_name=alias_name)

                self._console.print(f"[cyan]6/6 prune:[/cyan] {alias_name}")
                deployment.prune(alias_name=alias_name, keep=2)

            self._console.print(
                "[bold green]Qdrant Cloud smoke test passed.[/bold green]"
            )
            return 0
        except Exception as exc:
            safe_error: Final[str] = _redact_secret(str(exc), secret)
            self._console.print(
                f"[bold red]Cloud smoke failed:[/bold red] {safe_error}"
            )
            return 1
        finally:
            self._cleanup(
                client=client, alias_name=alias_name, collections=smoke_collections
            )


def main() -> int:
    load_dotenv_if_present()
    runner: Final[CloudSmokeRunner] = CloudSmokeRunner()
    return runner.run()


if __name__ == "__main__":
    sys_exit(main())
