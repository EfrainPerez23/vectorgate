from os import environ
from unittest import TestCase
from unittest.mock import patch

from vectorgate.config import VectorGateConfig, load_config


class TestStorageConfig(TestCase):
    def test_storage_config_defaults_to_local_and_preserves_remote_state_uri(
        self,
    ) -> None:
        cfg = load_config()
        self.assertEqual(cfg.storage.backend, "local")
        self.assertEqual(str(cfg.state_path), ".vectorgate/state.json")

        env_overrides = {
            "VECTORGATE_STATE_PATH": "s3://ml-bucket/vectorgate/state.json",
            "VECTORGATE_STORAGE_BACKEND": "s3",
            "VECTORGATE_STORAGE_S3_ENDPOINT_URL": "http://localhost:9000",
            "VECTORGATE_STORAGE_S3_REGION": "us-east-1",
            "VECTORGATE_STORAGE_GCP_PROJECT": "demo-gcp-project",
            "VECTORGATE_STORAGE_SFTP_HOST": "sftp.internal",
            "VECTORGATE_STORAGE_SFTP_PORT": "2222",
            "VECTORGATE_STORAGE_SFTP_USERNAME": "deploy",
            "VECTORGATE_STORAGE_SFTP_PASSWORD": "super-secret-password",
            "VECTORGATE_STORAGE_AZURE_CONNECTION_STRING": (
                "DefaultEndpointsProtocol=https;AccountKey=secret"
            ),
        }
        with patch.dict(environ, env_overrides, clear=False):
            remote_cfg = VectorGateConfig()

        self.assertEqual(remote_cfg.state_path, "s3://ml-bucket/vectorgate/state.json")
        self.assertEqual(remote_cfg.storage.backend, "s3")
        self.assertEqual(remote_cfg.storage.s3.endpoint_url, "http://localhost:9000")
        self.assertEqual(remote_cfg.storage.s3.region, "us-east-1")
        self.assertEqual(remote_cfg.storage.gcp.project, "demo-gcp-project")
        self.assertEqual(remote_cfg.storage.sftp.host, "sftp.internal")
        self.assertEqual(remote_cfg.storage.sftp.port, 2222)
        self.assertEqual(remote_cfg.storage.sftp.username, "deploy")
        self.assertIsNotNone(remote_cfg.storage.sftp.password)
        self.assertNotIn("super-secret-password", repr(remote_cfg.storage))
        self.assertNotIn("AccountKey=secret", repr(remote_cfg.storage))
