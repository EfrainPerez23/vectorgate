from typing import Final
from unittest import TestCase

from vectorgate.config import VectorGateConfig
from vectorgate.storage import (
    AzureStorageBackend,
    GcsStorageBackend,
    LocalStorageBackend,
    S3StorageBackend,
    SftpStorageBackend,
    StorageBackendFactory,
)


class _DummyMemoryBackend:
    def __init__(self) -> None:
        self._data: dict[str, str] = {}

    def read_text(self, location: str, encoding: str = "utf-8") -> str:
        if location not in self._data:
            raise FileNotFoundError(f"Not found: {location}")
        return self._data[location]

    def write_text(self, location: str, content: str, encoding: str = "utf-8") -> None:
        self._data[location] = content

    def exists(self, location: str) -> bool:
        return location in self._data


class TestStorageBackendFactory(TestCase):
    def test_factory_auto_detects_local_and_remote_uri_schemes(self) -> None:
        cfg: Final[VectorGateConfig] = VectorGateConfig()
        factory = StorageBackendFactory(config=cfg)

        self.assertIsInstance(
            factory.resolve(".vectorgate/state.json"), LocalStorageBackend
        )
        self.assertIsInstance(
            factory.resolve("s3://bucket/state.json"), S3StorageBackend
        )
        self.assertIsInstance(
            factory.resolve("gs://bucket/state.json"), GcsStorageBackend
        )
        self.assertIsInstance(
            factory.resolve("az://container/state.json"), AzureStorageBackend
        )
        self.assertIsInstance(
            factory.resolve("sftp://user@host:2222/var/state.json"),
            SftpStorageBackend,
        )

        sftp_cfg = cfg.model_copy(
            update={"storage": cfg.storage.model_copy(update={"backend": "sftp"})}
        )
        sftp_factory = StorageBackendFactory(config=sftp_cfg)
        self.assertIsInstance(
            sftp_factory.resolve("./evals/golden_dataset.json"),
            LocalStorageBackend,
        )

    def test_factory_supports_custom_registered_backend(self) -> None:
        factory = StorageBackendFactory()
        dummy = _DummyMemoryBackend()
        factory.register("memory", lambda _cfg: dummy, schemes=("mem",))

        resolved_by_scheme = factory.resolve("mem://team/state.json")
        resolved_by_name = factory.create("memory")

        self.assertIs(resolved_by_scheme, dummy)
        self.assertIs(resolved_by_name, dummy)

    def test_factory_rejects_unknown_backend_with_clear_error(self) -> None:
        factory = StorageBackendFactory()
        with self.assertRaises(ValueError) as ctx:
            factory.create("unknown-cloud")
        self.assertIn("unknown-cloud", str(ctx.exception))
        self.assertIn("local", str(ctx.exception))

    def test_factory_rejects_unregistered_uri_scheme_with_clear_error(self) -> None:
        factory = StorageBackendFactory()
        with self.assertRaises(ValueError) as ctx:
            factory.resolve("ftp://host/state.json")
        self.assertIn("ftp", str(ctx.exception))
        self.assertIn("s3", str(ctx.exception))
