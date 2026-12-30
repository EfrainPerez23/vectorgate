from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Final
from unittest import TestCase, skipUnless
from uuid import uuid4

from fastapi.testclient import TestClient
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from examples.rag_api.app import create_app
from examples.rag_api.services.rag_query_service import RagQueryService
from vectorgate.deployment import DeploymentService
from vectorgate.storage import JsonStateStore

LOCAL_QDRANT_URL: Final[str] = "http://localhost:6333"


def _qdrant_reachable() -> bool:
    try:
        client = QdrantClient(url=LOCAL_QDRANT_URL, timeout=2)
        client.get_collections()
        return True
    except Exception:
        return False


class _StubEmbeddingProvider:
    @property
    def dimension(self) -> int:
        return 4

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [[0.5, 0.5, 0.5, 0.5] for _ in texts]

    def embed_queries(self, texts: Sequence[str]) -> list[list[float]]:
        return [[0.5, 0.5, 0.5, 0.5] for _ in texts]


@skipUnless(
    _qdrant_reachable(), "Local Qdrant instance is not reachable at localhost:6333"
)
class TestTrafficIntegration(TestCase):
    def test_traffic_split_clear_and_api_routing_telemetry_end_to_end(self) -> None:
        client: Final[QdrantClient] = QdrantClient(url=LOCAL_QDRANT_URL)
        suffix: Final[str] = uuid4().hex[:8]
        col_blue: Final[str] = f"docs_traffic_blue_{suffix}"
        col_green: Final[str] = f"docs_traffic_green_{suffix}"
        alias_name: Final[str] = f"prod_traffic_{suffix}"

        try:
            for col_name, doc_id in ((col_blue, "doc-blue"), (col_green, "doc-green")):
                client.create_collection(
                    collection_name=col_name,
                    vectors_config=VectorParams(size=4, distance=Distance.COSINE),
                )
                client.upsert(
                    collection_name=col_name,
                    points=[
                        PointStruct(
                            id=1,
                            vector=[0.5, 0.5, 0.5, 0.5],
                            payload={
                                "doc_id": doc_id,
                                "source": f"{doc_id}.md",
                                "chunk_index": 0,
                                "text": f"Content from {doc_id}",
                            },
                        )
                    ],
                )

            with TemporaryDirectory() as tmp_dir:
                state_store = JsonStateStore(Path(tmp_dir) / "state.json")
                state_store.save(
                    {
                        "evaluations": {
                            col_blue: {"passed": True, "recall": 1.0, "mrr": 1.0},
                            col_green: {"passed": True, "recall": 1.0, "mrr": 1.0},
                        }
                    }
                )
                dep_service: Final[DeploymentService] = DeploymentService(
                    client=client,
                    state_store=state_store,
                )
                dep_service.promote(alias_name=alias_name, target_collection=col_blue)

                split_res = dep_service.set_traffic(
                    alias_name=alias_name,
                    weights={col_blue: 80, col_green: 20},
                )
                self.assertEqual(
                    split_res.traffic_weights, {col_blue: 80, col_green: 20}
                )

                rag_service: Final[RagQueryService] = RagQueryService(
                    client=client,
                    embedding_provider=_StubEmbeddingProvider(),
                    deployment_service=dep_service,
                )
                api_client: Final[TestClient] = TestClient(
                    create_app(rag_service=rag_service, default_alias=alias_name)
                )

                for i in range(10):
                    res = api_client.post(
                        "/query",
                        json={"query": "hello", "top_k": 1, "routing_key": f"req-{i}"},
                    )
                    self.assertEqual(res.status_code, 200)
                    self.assertIn(
                        res.headers["X-VectorGate-Collection"], {col_blue, col_green}
                    )
                    self.assertEqual(res.headers["X-VectorGate-Routing-Mode"], "sticky")

                status_body = api_client.get(f"/status?alias={alias_name}").json()
                self.assertEqual(
                    status_body["traffic_weights"], {col_blue: 80, col_green: 20}
                )
                self.assertEqual(status_body["traffic_metrics"]["total_requests"], 10)
                self.assertEqual(len(status_body["recent_routing_decisions"]), 10)

                clear_res = dep_service.clear_traffic(alias_name=alias_name)
                self.assertTrue(clear_res.cleared)
                after_clear = api_client.post(
                    "/query", json={"query": "hello", "top_k": 1}
                )
                self.assertEqual(after_clear.status_code, 200)
                self.assertEqual(
                    after_clear.headers["X-VectorGate-Collection"], col_blue
                )
                self.assertEqual(
                    after_clear.headers["X-VectorGate-Routing-Mode"], "alias"
                )
        finally:
            for col_name in (col_blue, col_green):
                if client.collection_exists(collection_name=col_name):
                    client.delete_collection(collection_name=col_name)
