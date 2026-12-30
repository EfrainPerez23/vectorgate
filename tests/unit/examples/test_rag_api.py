from collections.abc import Sequence
from typing import Final
from unittest import TestCase
from unittest.mock import MagicMock

from fastapi.testclient import TestClient

from examples.rag_api.app import create_app
from examples.rag_api.services.rag_query_service import RagQueryService
from vectorgate.deployment import DeploymentService
from vectorgate.deployment.models.cluster_status import ClusterStatus
from vectorgate.deployment.models.collection_status_entry import CollectionStatusEntry


class _FakeEmbeddingProvider:
    @property
    def dimension(self) -> int:
        return 4

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [[0.1, 0.2, 0.3, 0.4] for _ in texts]

    def embed_queries(self, texts: Sequence[str]) -> list[list[float]]:
        return [[0.1, 0.2, 0.3, 0.4] for _ in texts]


def _make_point(
    doc_id: str,
    source: str,
    chunk_index: int,
    score: float,
    text: str,
) -> MagicMock:
    point = MagicMock()
    point.score = score
    point.payload = {
        "doc_id": doc_id,
        "source": source,
        "chunk_index": chunk_index,
        "text": text,
    }
    return point


class TestRagApi(TestCase):
    def _build_client(
        self,
        *,
        active_collection: str | None = "docs_v1",
        previous_collection: str | None = None,
        traffic_weights: dict[str, int] | None = None,
        existing_collections: set[str] | None = None,
        query_points_by_collection: dict[str, list[MagicMock]] | None = None,
    ) -> TestClient:
        qdrant_client = MagicMock()
        collections = (
            existing_collections if existing_collections is not None else {"docs_v1"}
        )
        qdrant_client.collection_exists.side_effect = lambda collection_name: (
            collection_name in collections
        )

        points_map = query_points_by_collection or {}

        def _query_points(
            collection_name: str, query: list[float], limit: int
        ) -> MagicMock:
            response = MagicMock()
            response.points = points_map.get(collection_name, [])[:limit]
            return response

        qdrant_client.query_points.side_effect = _query_points

        deployment_service = MagicMock(spec=DeploymentService)
        deployment_service.get_status.return_value = ClusterStatus(
            alias_name="prod_rag",
            active_collection=active_collection,
            rollback_collection=previous_collection,
            traffic_weights=traffic_weights or {},
            collections=tuple(
                CollectionStatusEntry(
                    name=name,
                    eval_status="PASS",
                    recall=0.95,
                    mrr=0.9,
                )
                for name in sorted(collections)
            ),
        )

        rag_service: Final[RagQueryService] = RagQueryService(
            client=qdrant_client,
            embedding_provider=_FakeEmbeddingProvider(),
            deployment_service=deployment_service,
        )
        return TestClient(create_app(rag_service=rag_service))

    def test_health_endpoint_returns_ok(self) -> None:
        client = self._build_client()
        response = client.get("/health")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "ok"})

    def test_dashboard_root_serves_html(self) -> None:
        client = self._build_client()
        response = client.get("/")

        self.assertEqual(response.status_code, 200)
        self.assertIn("text/html", response.headers["content-type"])
        self.assertIn("VectorGate", response.text)

    def test_status_endpoint_returns_active_previous_and_collections(self) -> None:
        client = self._build_client(
            active_collection="docs_v2",
            previous_collection="docs_v1",
            existing_collections={"docs_v1", "docs_v2"},
        )
        response = client.get("/status", params={"alias": "prod_rag"})

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["alias_name"], "prod_rag")
        self.assertEqual(body["active_collection"], "docs_v2")
        self.assertEqual(body["rollback_collection"], "docs_v1")
        self.assertEqual(
            [c["name"] for c in body["collections"]], ["docs_v1", "docs_v2"]
        )

    def test_query_endpoint_returns_active_collection_and_top_k_chunks(self) -> None:
        client = self._build_client(
            active_collection="docs_v1",
            existing_collections={"docs_v1"},
            query_points_by_collection={
                "docs_v1": [
                    _make_point(
                        "doc-1", "doc-1.txt", 0, 0.91, "Rotate DB credentials weekly."
                    ),
                    _make_point(
                        "doc-2", "doc-2.txt", 1, 0.77, "Secondary backup procedure."
                    ),
                ]
            },
        )
        response = client.post(
            "/query", json={"query": "rotate db credentials", "top_k": 2}
        )

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["alias"], "prod_rag")
        self.assertEqual(body["collection"], "docs_v1")
        self.assertEqual(len(body["results"]), 2)
        self.assertEqual(body["results"][0]["doc_id"], "doc-1")
        self.assertEqual(body["results"][0]["source"], "doc-1.txt")
        self.assertEqual(body["results"][0]["chunk_index"], 0)
        self.assertAlmostEqual(body["results"][0]["score"], 0.91)
        self.assertEqual(body["results"][0]["text"], "Rotate DB credentials weekly.")

    def test_query_endpoint_returns_404_when_alias_is_unassigned(self) -> None:
        client = self._build_client(active_collection=None, existing_collections=set())
        response = client.post(
            "/query", json={"query": "rotate db credentials", "top_k": 3}
        )

        self.assertEqual(response.status_code, 404)
        self.assertIn("detail", response.json())

    def test_query_endpoint_returns_422_on_invalid_payload(self) -> None:
        client = self._build_client()
        response = client.post("/query", json={"query": "", "top_k": 0})

        self.assertEqual(response.status_code, 422)

    def test_compare_endpoint_returns_side_by_side_results_and_diff_summary(
        self,
    ) -> None:
        client = self._build_client(
            active_collection="docs_v1",
            existing_collections={"docs_v1", "docs_v2"},
            query_points_by_collection={
                "docs_v1": [
                    _make_point("doc-a", "doc-a.txt", 0, 0.92, "Version 1 top hit"),
                    _make_point("doc-shared", "doc-shared.txt", 0, 0.80, "Shared hit"),
                ],
                "docs_v2": [
                    _make_point("doc-b", "doc-b.txt", 0, 0.95, "Version 2 top hit"),
                    _make_point("doc-shared", "doc-shared.txt", 0, 0.85, "Shared hit"),
                ],
            },
        )
        response = client.post(
            "/compare",
            json={
                "query": "compare retrieval",
                "left_collection": "docs_v1",
                "right_collection": "docs_v2",
                "top_k": 2,
            },
        )

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["left_collection"], "docs_v1")
        self.assertEqual(body["right_collection"], "docs_v2")
        self.assertEqual(len(body["left_results"]), 2)
        self.assertEqual(len(body["right_results"]), 2)
        self.assertTrue(body["diff"]["top1_changed"])
        self.assertEqual(body["diff"]["shared_doc_ids"], ["doc-shared"])
        self.assertEqual(body["diff"]["left_only_doc_ids"], ["doc-a"])
        self.assertEqual(body["diff"]["right_only_doc_ids"], ["doc-b"])

    def test_compare_endpoint_returns_404_when_collection_is_missing(self) -> None:
        client = self._build_client(existing_collections={"docs_v1"})
        response = client.post(
            "/compare",
            json={
                "query": "compare retrieval",
                "left_collection": "docs_v1",
                "right_collection": "docs_missing",
                "top_k": 2,
            },
        )

        self.assertEqual(response.status_code, 404)
        self.assertIn("detail", response.json())

    def test_query_endpoint_routes_with_headers_and_sticky_key(self) -> None:
        client = self._build_client(
            active_collection="docs_v1",
            traffic_weights={"docs_v1": 80, "docs_v2": 20},
            existing_collections={"docs_v1", "docs_v2"},
            query_points_by_collection={
                "docs_v1": [_make_point("doc-v1", "v1.md", 0, 0.9, "v1 text")],
                "docs_v2": [_make_point("doc-v2", "v2.md", 0, 0.95, "v2 text")],
            },
        )

        first = client.post(
            "/query",
            json={"query": "rotate db", "top_k": 1, "routing_key": "tenant-123"},
        )
        second = client.post(
            "/query",
            json={"query": "rotate db", "top_k": 1, "routing_key": "tenant-123"},
        )

        self.assertEqual(first.status_code, 200)
        self.assertEqual(second.status_code, 200)
        self.assertEqual(first.json()["collection"], second.json()["collection"])
        self.assertEqual(
            first.headers["X-VectorGate-Collection"],
            first.json()["collection"],
        )
        self.assertEqual(first.headers["X-VectorGate-Routing-Mode"], "sticky")
        self.assertEqual(first.json()["routing_mode"], "sticky")

    def test_status_endpoint_exposes_configured_vs_observed_traffic_and_recent_logs(
        self,
    ) -> None:
        client = self._build_client(
            active_collection="docs_v1",
            traffic_weights={"docs_v1": 80, "docs_v2": 20},
            existing_collections={"docs_v1", "docs_v2"},
            query_points_by_collection={
                "docs_v1": [_make_point("doc-v1", "v1.md", 0, 0.9, "v1 text")],
                "docs_v2": [_make_point("doc-v2", "v2.md", 0, 0.95, "v2 text")],
            },
        )

        for i in range(5):
            res = client.post(
                "/query",
                json={"query": "rotate db", "top_k": 1, "routing_key": f"user-{i}"},
            )
            self.assertEqual(res.status_code, 200)

        status_res = client.get("/status?alias=prod_rag")
        self.assertEqual(status_res.status_code, 200)
        body = status_res.json()
        self.assertEqual(body["traffic_weights"], {"docs_v1": 80, "docs_v2": 20})
        self.assertEqual(body["traffic_metrics"]["total_requests"], 5)
        self.assertEqual(sum(body["traffic_metrics"]["observed_counts"].values()), 5)
        self.assertEqual(len(body["recent_routing_decisions"]), 5)
