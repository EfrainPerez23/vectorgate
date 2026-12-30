from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Final
from unittest import TestCase
from urllib.error import URLError
from urllib.request import urlopen
from uuid import uuid4

from fastapi.testclient import TestClient
from qdrant_client import QdrantClient
from qdrant_client.models import DeleteAlias, DeleteAliasOperation

from examples.rag_api.app import create_app
from examples.rag_api.services import RagQueryService
from vectorgate.config import load_config
from vectorgate.deployment import DeploymentService
from vectorgate.indexing import IndexingService


class TestRagApiIntegration(TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        config = load_config()
        health_url = f"{config.qdrant.url.rstrip('/')}/healthz"
        try:
            with urlopen(health_url, timeout=2.0) as response:
                if response.status != 200:
                    raise RuntimeError(f"Qdrant unhealthy: HTTP {response.status}")
        except (URLError, OSError, RuntimeError) as exc:
            raise cls.skipTest(
                cls, f"Local Qdrant is not running at {health_url}: {exc}"
            ) from exc

    def test_query_switches_collection_live_across_promote_and_rollback_without_restart(
        self,
    ) -> None:
        suffix: Final[str] = uuid4().hex[:8]
        alias_name: Final[str] = f"rag_api_it_{suffix}"
        v1_version: Final[str] = f"rag_v1_{suffix}"
        v2_version: Final[str] = f"rag_v2_{suffix}"
        v1_collection: Final[str] = f"docs_{v1_version}"
        v2_collection: Final[str] = f"docs_{v2_version}"

        base_config = load_config()
        qdrant_client: Final[QdrantClient] = QdrantClient(url=base_config.qdrant.url)

        with TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            config = base_config.model_copy(
                update={"state_path": tmp_path / "state.json"}
            )
            v1_docs = tmp_path / "v1_docs"
            v2_docs = tmp_path / "v2_docs"
            v1_docs.mkdir()
            v2_docs.mkdir()

            (v1_docs / "policy.txt").write_text(
                "Blue version policy: rotate database credentials every 30 days.",
                encoding="utf-8",
            )
            (v2_docs / "policy.txt").write_text(
                "Green version policy: rotate database credentials every 7 days automatically.",
                encoding="utf-8",
            )

            indexer: Final[IndexingService] = IndexingService(
                client=qdrant_client, config=config
            )
            deployment: Final[DeploymentService] = DeploymentService(
                client=qdrant_client,
                config=config,
            )
            rag_service: Final[RagQueryService] = RagQueryService(
                client=qdrant_client,
                deployment_service=deployment,
                config=config,
            )
            api_client: Final[TestClient] = TestClient(
                create_app(rag_service=rag_service, default_alias=alias_name)
            )

            try:
                indexer.build(docs_dir=v1_docs, version=v1_version)
                indexer.build(docs_dir=v2_docs, version=v2_version)

                deployment.promote(
                    alias_name=alias_name,
                    target_collection=v1_collection,
                    force=True,
                )
                res_v1 = api_client.post(
                    "/query",
                    json={
                        "query": "how often rotate database credentials?",
                        "top_k": 1,
                    },
                )
                self.assertEqual(res_v1.status_code, 200)
                self.assertEqual(res_v1.json()["collection"], v1_collection)
                self.assertIn("30 days", res_v1.json()["results"][0]["text"])

                deployment.promote(
                    alias_name=alias_name,
                    target_collection=v2_collection,
                    force=True,
                )
                res_v2 = api_client.post(
                    "/query",
                    json={
                        "query": "how often rotate database credentials?",
                        "top_k": 1,
                    },
                )
                self.assertEqual(res_v2.status_code, 200)
                self.assertEqual(res_v2.json()["collection"], v2_collection)
                self.assertIn("7 days", res_v2.json()["results"][0]["text"])

                deployment.rollback(alias_name=alias_name)
                res_rb = api_client.post(
                    "/query",
                    json={
                        "query": "how often rotate database credentials?",
                        "top_k": 1,
                    },
                )
                self.assertEqual(res_rb.status_code, 200)
                self.assertEqual(res_rb.json()["collection"], v1_collection)
                self.assertIn("30 days", res_rb.json()["results"][0]["text"])
            finally:
                try:
                    qdrant_client.update_collection_aliases(
                        change_aliases_operations=[
                            DeleteAliasOperation(
                                delete_alias=DeleteAlias(alias_name=alias_name)
                            )
                        ]
                    )
                except Exception:
                    pass
                for col in (v1_collection, v2_collection):
                    if qdrant_client.collection_exists(collection_name=col):
                        qdrant_client.delete_collection(collection_name=col)
