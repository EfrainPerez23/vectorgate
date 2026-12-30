from json import dumps
from os import (
    O_APPEND,
    O_CREAT,
    O_RDWR,
    O_TRUNC,
    O_WRONLY,
    close,
    fdopen,
    makedirs,
    replace,
    stat,
)
from os import open as os_open
from pathlib import Path
from socket import AF_INET, SO_REUSEADDR, SOCK_STREAM, SOL_SOCKET, socket
from tempfile import TemporaryDirectory
from threading import Event, Thread
from typing import Final
from unittest import TestCase

from paramiko import (
    AUTH_FAILED,
    AUTH_SUCCESSFUL,
    OPEN_SUCCEEDED,
    SFTP_OK,
    RSAKey,
    ServerInterface,
    SFTPAttributes,
    SFTPHandle,
    SFTPServer,
    SFTPServerInterface,
    Transport,
)
from pydantic import SecretStr

from vectorgate.config import VectorGateConfig
from vectorgate.config.models.sftp_storage_config import SftpStorageConfig
from vectorgate.config.models.storage_config import StorageConfig
from vectorgate.evaluation import EvaluationService
from vectorgate.storage import JsonStateStore, StorageBackendFactory


class _LocalRootSftpHandle(SFTPHandle):
    def __init__(self, flags: int, file_obj: object) -> None:
        super().__init__(flags)
        self.readfile = file_obj
        self.writefile = file_obj


class _LocalRootSftpInterface(SFTPServerInterface):
    def __init__(self, server: ServerInterface, root_dir: Path) -> None:
        super().__init__(server)
        self._root: Final[Path] = root_dir.resolve()

    def _realpath(self, path: str) -> Path:
        relative = path.lstrip("/")
        resolved = (self._root / relative).resolve()
        if resolved != self._root and self._root not in resolved.parents:
            raise PermissionError("Path escapes SFTP root")
        return resolved

    def stat(self, path: str) -> SFTPAttributes | int:
        try:
            return SFTPAttributes.from_stat(stat(self._realpath(path)))
        except OSError as exc:
            return SFTPServer.convert_errno(exc.errno or 2)

    def lstat(self, path: str) -> SFTPAttributes | int:
        return self.stat(path)

    def mkdir(self, path: str, attr: SFTPAttributes) -> int:
        try:
            makedirs(self._realpath(path), exist_ok=True)
            return SFTP_OK
        except OSError as exc:
            return SFTPServer.convert_errno(exc.errno or 13)

    def open(self, path: str, flags: int, attr: SFTPAttributes) -> SFTPHandle | int:
        try:
            real = self._realpath(path)
            real.parent.mkdir(parents=True, exist_ok=True)
            if (flags & O_WRONLY) or (flags & O_RDWR):
                mode = "r+b" if real.exists() and not (flags & O_TRUNC) else "wb"
                if flags & O_APPEND:
                    mode = "ab"
            else:
                mode = "rb"
            fd = os_open(
                real, flags | O_CREAT if "w" in mode or "a" in mode else flags, 0o600
            )
            try:
                file_obj = fdopen(fd, mode)
            except Exception:
                close(fd)
                raise
            return _LocalRootSftpHandle(flags, file_obj)
        except OSError as exc:
            return SFTPServer.convert_errno(exc.errno or 2)

    def posix_rename(self, oldpath: str, newpath: str) -> int:
        try:
            replace(self._realpath(oldpath), self._realpath(newpath))
            return SFTP_OK
        except OSError as exc:
            return SFTPServer.convert_errno(exc.errno or 2)

    def rename(self, oldpath: str, newpath: str) -> int:
        return self.posix_rename(oldpath, newpath)


class _LoopbackSshServer(ServerInterface):
    def __init__(self, username: str, password: str) -> None:
        self._username: Final[str] = username
        self._password: Final[str] = password

    def check_channel_request(self, kind: str, chanid: int) -> int:
        return OPEN_SUCCEEDED if kind == "session" else 1

    def check_auth_password(self, username: str, password: str) -> int:
        if username == self._username and password == self._password:
            return AUTH_SUCCESSFUL
        return AUTH_FAILED

    def get_allowed_auths(self, username: str) -> str:
        return "password"


class _LoopbackSftpServerThread:
    def __init__(self, root_dir: Path, username: str, password: str) -> None:
        self._root_dir: Final[Path] = root_dir
        self._username: Final[str] = username
        self._password: Final[str] = password
        self._host_key: Final[RSAKey] = RSAKey.generate(2048)
        self._stop_event: Final[Event] = Event()
        self._sock: Final[socket] = socket(AF_INET, SOCK_STREAM)
        self._sock.setsockopt(SOL_SOCKET, SO_REUSEADDR, 1)
        self._sock.bind(("127.0.0.1", 0))
        self._sock.listen(5)
        self._sock.settimeout(0.2)
        self.port: Final[int] = int(self._sock.getsockname()[1])
        self._thread: Final[Thread] = Thread(target=self._serve, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._sock.close()
        self._thread.join(timeout=2.0)

    def _serve(self) -> None:
        while not self._stop_event.is_set():
            try:
                client_sock, _ = self._sock.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            Thread(target=self._handle_client, args=(client_sock,), daemon=True).start()

    def _handle_client(self, client_sock: socket) -> None:
        transport = Transport(client_sock)
        transport.add_server_key(self._host_key)
        transport.set_subsystem_handler(
            "sftp",
            SFTPServer,
            _LocalRootSftpInterface,
            root_dir=self._root_dir,
        )
        server = _LoopbackSshServer(self._username, self._password)
        try:
            transport.start_server(server=server)
            channel = transport.accept(5.0)
            if channel is not None:
                while transport.is_active() and not self._stop_event.is_set():
                    self._stop_event.wait(0.05)
        finally:
            transport.close()


class TestSftpLoopbackIntegration(TestCase):
    def test_sftp_loopback_server_state_persistence_and_golden_dataset_load(
        self,
    ) -> None:
        username: Final[str] = "vg-test"
        password: Final[str] = "ephemeral-loopback-pass"

        with TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            server = _LoopbackSftpServerThread(
                root, username=username, password=password
            )
            server.start()
            try:
                storage_cfg = StorageConfig(
                    backend="sftp",
                    sftp=SftpStorageConfig(
                        username=username,
                        password=SecretStr(password),
                        trust_unknown_host=True,
                    ),
                )
                cfg = VectorGateConfig().model_copy(update={"storage": storage_cfg})

                state_uri = (
                    f"sftp://{username}@127.0.0.1:{server.port}/state/release.json"
                )
                store = JsonStateStore(state_uri, storage_config=cfg)
                self.assertEqual(store.load(), {})

                payload: Final[dict[str, object]] = {
                    "aliases": {"prod_rag": {"previous_collection": "docs_v1"}}
                }
                store.save(payload)
                self.assertEqual(store.load(), payload)
                self.assertTrue((root / "state" / "release.json").is_file())
                self.assertEqual(list((root / "state").glob("*.tmp")), [])

                dataset_file = root / "evals" / "golden.json"
                dataset_file.parent.mkdir(parents=True, exist_ok=True)
                dataset_file.write_text(
                    dumps(
                        [
                            {
                                "query": "How do I rollback production?",
                                "expected_doc_ids": ["runbook-rollback"],
                            }
                        ]
                    ),
                    encoding="utf-8",
                )
                dataset_uri = (
                    f"sftp://{username}@127.0.0.1:{server.port}/evals/golden.json"
                )
                items = EvaluationService.load_golden_dataset(
                    dataset_uri,
                    storage_factory=StorageBackendFactory(config=cfg),
                )
                self.assertEqual(len(items), 1)
                self.assertEqual(items[0].expected_doc_ids, ("runbook-rollback",))
            finally:
                server.stop()
