from typing import Final
from unittest import TestCase
from unittest.mock import MagicMock, patch

from pydantic import SecretStr

from examples.rag_api.services.rag_query_service import RagQueryService
from vectorgate.config import load_config
from vectorgate.config.models import QdrantConfig
from vectorgate.deployment.services.deployment_service import DeploymentService
from vectorgate.evaluation.services.evaluation_service import EvaluationService
from vectorgate.indexing.services.indexing_service import IndexingService
from vectorgate.storage import create_qdrant_client


class TestQdrantClientFactory(TestCase):
    def test_creates_client_with_url_api_key_and_timeout(self) -> None:
        cfg: Final = load_config().model_copy(
            update={
                "qdrant": QdrantConfig(
                    url="https://cluster.example.cloud.qdrant.io",
                    api_key=SecretStr("top-secret-key"),
                    timeout=45,
                ),
            }
        )
        fake_client: Final[MagicMock] = MagicMock()

        with patch(
            "vectorgate.storage.services.qdrant_client_factory.QdrantClient",
            return_value=fake_client,
        ) as client_cls:
            client = create_qdrant_client(cfg)

        self.assertIs(client, fake_client)
        client_cls.assert_called_once_with(
            url="https://cluster.example.cloud.qdrant.io",
            api_key="top-secret-key",
            timeout=45,
        )

    def test_creates_client_without_api_key_when_unset(self) -> None:
        cfg: Final = load_config().model_copy(
            update={
                "qdrant": QdrantConfig(
                    url="http://localhost:6333",
                    api_key=None,
                    timeout=30,
                ),
            }
        )
        fake_client: Final[MagicMock] = MagicMock()

        with patch(
            "vectorgate.storage.services.qdrant_client_factory.QdrantClient",
            return_value=fake_client,
        ) as client_cls:
            client = create_qdrant_client(cfg)

        self.assertIs(client, fake_client)
        client_cls.assert_called_once_with(
            url="http://localhost:6333",
            api_key=None,
            timeout=30,
        )

    def test_services_use_shared_qdrant_client_factory(self) -> None:
        cfg: Final = load_config().model_copy(
            update={
                "qdrant": QdrantConfig(
                    url="https://cluster.example.cloud.qdrant.io",
                    api_key=SecretStr("top-secret-key"),
                    timeout=45,
                ),
            }
        )
        fake_client: Final[MagicMock] = MagicMock()

        with (
            patch(
                "vectorgate.indexing.services.indexing_service.create_qdrant_client",
                return_value=fake_client,
            ) as indexing_factory,
            patch(
                "vectorgate.evaluation.services.evaluation_service.create_qdrant_client",
                return_value=fake_client,
            ) as eval_factory,
            patch(
                "vectorgate.deployment.services.deployment_service.create_qdrant_client",
                return_value=fake_client,
            ) as deploy_factory,
            patch(
                "examples.rag_api.services.rag_query_service.create_qdrant_client",
                return_value=fake_client,
            ) as rag_factory,
        ):
            self.assertIs(IndexingService(config=cfg)._get_client(), fake_client)
            self.assertIs(EvaluationService(config=cfg)._get_client(), fake_client)
            self.assertIs(DeploymentService(config=cfg)._get_client(), fake_client)
            self.assertIs(RagQueryService(config=cfg)._get_client(), fake_client)

        indexing_factory.assert_called_once_with(cfg)
        eval_factory.assert_called_once_with(cfg)
        deploy_factory.assert_called_once_with(cfg)
        rag_factory.assert_called_once_with(cfg)
