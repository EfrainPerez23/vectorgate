from errno import EACCES
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Any
from unittest import TestCase
from unittest.mock import MagicMock, patch

from pydantic import SecretStr

from vectorgate.config.models.azure_storage_config import AzureStorageConfig
from vectorgate.config.models.gcp_storage_config import GcpStorageConfig
from vectorgate.config.models.s3_storage_config import S3StorageConfig
from vectorgate.config.models.sftp_storage_config import SftpStorageConfig
from vectorgate.config.models.storage_config import StorageConfig
from vectorgate.storage import (
    AzureStorageBackend,
    GcsStorageBackend,
    LocalStorageBackend,
    S3StorageBackend,
    SftpStorageBackend,
)


class TestStorageBackends(TestCase):
    def test_local_backend_atomic_write_and_read_round_trip(self) -> None:
        backend = LocalStorageBackend()
        with TemporaryDirectory() as tmp_dir:
            target = str(Path(tmp_dir) / "nested" / "state.json")
            self.assertFalse(backend.exists(target))
            backend.write_text(target, '{"ok": true}')
            self.assertTrue(backend.exists(target))
            self.assertEqual(backend.read_text(target), '{"ok": true}')
            self.assertEqual(list(Path(target).parent.glob("*.tmp")), [])

    def test_s3_backend_read_write_custom_endpoint_and_missing_sdk_error(self) -> None:
        stored: dict[tuple[str, str], bytes] = {}

        class _FakeS3Client:
            def put_object(self, Bucket: str, Key: str, Body: bytes) -> None:
                stored[(Bucket, Key)] = Body

            def get_object(self, Bucket: str, Key: str) -> dict[str, Any]:
                if (Bucket, Key) not in stored:
                    raise KeyError("NoSuchKey")
                return {"Body": BytesIO(stored[(Bucket, Key)])}

            def head_object(self, Bucket: str, Key: str) -> dict[str, Any]:
                if (Bucket, Key) not in stored:
                    raise KeyError("404")
                return {"ContentLength": len(stored[(Bucket, Key)])}

        captured_kwargs: dict[str, Any] = {}

        def _fake_client(service_name: str, **kwargs: Any) -> _FakeS3Client:
            captured_kwargs["service_name"] = service_name
            captured_kwargs.update(kwargs)
            return _FakeS3Client()

        fake_boto3 = SimpleNamespace(client=_fake_client)
        cfg = StorageConfig(
            s3=S3StorageConfig(endpoint_url="http://localhost:9000", region="us-west-2")
        )
        backend = S3StorageBackend(config=cfg)

        with patch(
            "vectorgate.storage.providers.s3.import_module", return_value=fake_boto3
        ):
            uri = "s3://my-bucket/path/state.json"
            self.assertFalse(backend.exists(uri))
            backend.write_text(uri, '{"v": 1}')
            self.assertTrue(backend.exists(uri))
            self.assertEqual(backend.read_text(uri), '{"v": 1}')

        self.assertEqual(captured_kwargs["service_name"], "s3")
        self.assertEqual(captured_kwargs["endpoint_url"], "http://localhost:9000")
        self.assertEqual(captured_kwargs["region_name"], "us-west-2")

        with patch(
            "vectorgate.storage.providers.s3.import_module",
            side_effect=ModuleNotFoundError("No module named 'boto3'"),
        ):
            with self.assertRaises(RuntimeError) as ctx:
                S3StorageBackend(config=cfg).read_text("s3://my-bucket/state.json")
            self.assertIn("vectorgate[s3]", str(ctx.exception))

    def test_gcs_backend_read_write_and_missing_sdk_error(self) -> None:
        stored: dict[tuple[str, str], bytes] = {}

        class _FakeBlob:
            def __init__(self, bucket: str, name: str) -> None:
                self._key = (bucket, name)

            def exists(self) -> bool:
                return self._key in stored

            def upload_from_string(
                self,
                data: bytes,
                content_type: str = "application/octet-stream",
            ) -> None:
                stored[self._key] = data

            def download_as_bytes(self) -> bytes:
                if self._key not in stored:
                    raise FileNotFoundError("not found")
                return stored[self._key]

        class _FakeBucket:
            def __init__(self, name: str) -> None:
                self._name = name

            def blob(self, blob_name: str) -> _FakeBlob:
                return _FakeBlob(self._name, blob_name)

        class _FakeClient:
            def __init__(self, project: str | None = None) -> None:
                self.project = project

            def bucket(self, bucket_name: str) -> _FakeBucket:
                return _FakeBucket(bucket_name)

        fake_gcs = SimpleNamespace(Client=_FakeClient)
        backend = GcsStorageBackend(
            config=StorageConfig(gcp=GcpStorageConfig(project="demo-proj"))
        )

        with patch(
            "vectorgate.storage.providers.gcs.import_module", return_value=fake_gcs
        ):
            uri = "gs://ml-bucket/state.json"
            self.assertFalse(backend.exists(uri))
            backend.write_text(uri, '{"gcs": true}')
            self.assertTrue(backend.exists(uri))
            self.assertEqual(backend.read_text(uri), '{"gcs": true}')

        with patch(
            "vectorgate.storage.providers.gcs.import_module",
            side_effect=ModuleNotFoundError("No module named 'google'"),
        ):
            with self.assertRaises(RuntimeError) as ctx:
                GcsStorageBackend().read_text("gs://ml-bucket/state.json")
            self.assertIn("vectorgate[gcs]", str(ctx.exception))

    def test_azure_backend_read_write_and_missing_sdk_error(self) -> None:
        stored: dict[tuple[str, str], bytes] = {}

        class _FakeBlobClient:
            def __init__(self, container: str, blob: str) -> None:
                self._key = (container, blob)

            def exists(self) -> bool:
                return self._key in stored

            def upload_blob(self, data: bytes, overwrite: bool = False) -> None:
                stored[self._key] = data

            def download_blob(self) -> Any:
                return SimpleNamespace(readall=lambda: stored[self._key])

        class _FakeServiceClient:
            @classmethod
            def from_connection_string(cls, conn_str: str) -> "_FakeServiceClient":
                return cls()

            def get_blob_client(self, container: str, blob: str) -> _FakeBlobClient:
                return _FakeBlobClient(container, blob)

        fake_azure_blob = SimpleNamespace(BlobServiceClient=_FakeServiceClient)
        cfg = StorageConfig(
            azure=AzureStorageConfig(
                connection_string=SecretStr(
                    "DefaultEndpointsProtocol=https;AccountKey=topsecret"
                )
            )
        )
        backend = AzureStorageBackend(config=cfg)

        with patch(
            "vectorgate.storage.providers.azure.import_module",
            return_value=fake_azure_blob,
        ):
            uri = "az://rag-container/state.json"
            self.assertFalse(backend.exists(uri))
            backend.write_text(uri, '{"azure": true}')
            self.assertTrue(backend.exists(uri))
            self.assertEqual(backend.read_text(uri), '{"azure": true}')

        with patch(
            "vectorgate.storage.providers.azure.import_module",
            side_effect=ModuleNotFoundError("No module named 'azure'"),
        ):
            with self.assertRaises(RuntimeError) as ctx:
                AzureStorageBackend(config=cfg).read_text(
                    "az://rag-container/state.json"
                )
            self.assertIn("vectorgate[azure]", str(ctx.exception))
            self.assertNotIn("topsecret", str(ctx.exception))

    def test_sftp_backend_atomic_temp_upload_rename_and_secret_safe_errors(
        self,
    ) -> None:
        files: dict[str, bytes] = {}
        renamed: list[tuple[str, str]] = []

        class _FakeRemoteFile:
            def __init__(self, path: str, mode: str) -> None:
                self._path = path
                self._mode = mode
                self._buf = BytesIO(files.get(path, b""))

            def __enter__(self) -> "_FakeRemoteFile":
                return self

            def __exit__(self, *args: object) -> None:
                if "w" in self._mode:
                    files[self._path] = self._buf.getvalue()

            def read(self) -> bytes:
                return self._buf.read()

            def write(self, data: bytes) -> int:
                return self._buf.write(data)

        class _FakeSftp:
            def stat(self, path: str) -> object:
                if path not in files:
                    raise FileNotFoundError(path)
                return object()

            def open(self, path: str, mode: str = "rb") -> _FakeRemoteFile:
                if "r" in mode and path not in files:
                    raise FileNotFoundError(path)
                return _FakeRemoteFile(path, mode)

            def posix_rename(self, oldpath: str, newpath: str) -> None:
                renamed.append((oldpath, newpath))
                files[newpath] = files.pop(oldpath)

            def mkdir(self, path: str) -> None:
                return None

            def close(self) -> None:
                return None

        fake_ssh_client = MagicMock()
        fake_ssh_client.open_sftp.return_value = _FakeSftp()
        fake_paramiko = SimpleNamespace(
            SSHClient=lambda: fake_ssh_client,
            AutoAddPolicy=lambda: object(),
            RejectPolicy=lambda: object(),
        )
        cfg = StorageConfig(
            sftp=SftpStorageConfig(
                username="deploy",
                password=SecretStr("ultra-secret-pass"),
                trust_unknown_host=True,
            )
        )
        backend = SftpStorageBackend(config=cfg)

        with patch(
            "vectorgate.storage.providers.sftp.import_module",
            return_value=fake_paramiko,
        ):
            uri = "sftp://deploy@sftp.internal:2222/srv/vectorgate/state.json"
            self.assertFalse(backend.exists(uri))
            backend.write_text(uri, '{"sftp": true}')
            self.assertTrue(backend.exists(uri))
            self.assertEqual(backend.read_text(uri), '{"sftp": true}')

        self.assertEqual(len(renamed), 1)
        self.assertTrue(renamed[0][0].endswith(".tmp"))
        self.assertEqual(renamed[0][1], "/srv/vectorgate/state.json")

        with patch(
            "vectorgate.storage.providers.sftp.import_module",
            side_effect=ModuleNotFoundError("No module named 'paramiko'"),
        ):
            with self.assertRaises(RuntimeError) as ctx:
                SftpStorageBackend(config=cfg).read_text(
                    "sftp://sftp.internal/state.json"
                )
            self.assertIn("vectorgate[sftp]", str(ctx.exception))
            self.assertNotIn("ultra-secret-pass", str(ctx.exception))

    def test_sftp_read_text_raises_runtime_error_on_non_enoent_oserror(self) -> None:
        class _DeniedSftp:
            def open(self, path: str, mode: str = "rb") -> object:
                raise OSError(EACCES, "Permission denied")

            def close(self) -> None:
                return None

        fake_ssh_client = MagicMock()
        fake_ssh_client.open_sftp.return_value = _DeniedSftp()
        fake_paramiko = SimpleNamespace(
            SSHClient=lambda: fake_ssh_client,
            AutoAddPolicy=lambda: object(),
            RejectPolicy=lambda: object(),
        )
        cfg = StorageConfig(
            sftp=SftpStorageConfig(
                username="deploy",
                password=SecretStr("ultra-secret-pass"),
                trust_unknown_host=True,
            )
        )
        with patch(
            "vectorgate.storage.providers.sftp.import_module",
            return_value=fake_paramiko,
        ):
            with self.assertRaises(RuntimeError) as ctx:
                SftpStorageBackend(config=cfg).read_text(
                    "sftp://deploy@sftp.internal:2222/srv/state.json"
                )
            self.assertIn("Permission denied", str(ctx.exception))
