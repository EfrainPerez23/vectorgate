from collections.abc import Iterator
from contextlib import contextmanager
from errno import ENOENT
from importlib import import_module
from posixpath import basename, dirname
from posixpath import join as posix_join
from typing import Any, Final
from urllib.parse import urlparse
from uuid import uuid4

from vectorgate.config.models.storage_config import StorageConfig
from vectorgate.storage.constants import DEFAULT_ENCODING


def _parse_sftp_uri(
    location: str,
    config: StorageConfig,
) -> tuple[str, int, str | None, str]:
    parsed = urlparse(location)
    if parsed.scheme != "sftp":
        raise ValueError(
            f"Invalid SFTP URI '{location}'. Expected format: sftp://[user@]host[:port]/path"
        )
    host = parsed.hostname or config.sftp.host
    if not host:
        raise ValueError(
            f"SFTP host is missing in URI '{location}' and VECTORGATE_STORAGE_SFTP_HOST is unset."
        )
    port = parsed.port or config.sftp.port
    username = parsed.username or config.sftp.username
    remote_path = parsed.path
    if not remote_path:
        raise ValueError(
            f"SFTP remote path is missing in URI '{location}'. "
            "Expected format: sftp://[user@]host[:port]/path"
        )
    return host, port, username, remote_path


def _ensure_remote_parent_dirs(sftp: Any, remote_dir: str) -> None:
    if not remote_dir or remote_dir == "/":
        return
    parts = [part for part in remote_dir.split("/") if part]
    current = "/" if remote_dir.startswith("/") else ""
    for part in parts:
        current = posix_join(current, part) if current else part
        try:
            sftp.stat(current)
        except OSError:
            try:
                sftp.mkdir(current)
            except OSError:
                pass


class SftpStorageBackend:
    def __init__(self, config: StorageConfig | None = None) -> None:
        self._config: Final[StorageConfig] = (
            config if config is not None else StorageConfig()
        )

    @contextmanager
    def _open_sftp(self, location: str) -> Iterator[tuple[Any, str]]:
        host, port, username, remote_path = _parse_sftp_uri(location, self._config)
        try:
            paramiko = import_module("paramiko")
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "SFTP storage backend requires the 'sftp' optional extra. "
                "Install it with: pip install 'vectorgate[sftp]' (or uv sync --extra sftp)."
            ) from exc

        ssh = paramiko.SSHClient()
        if self._config.sftp.known_hosts_path:
            ssh.load_host_keys(self._config.sftp.known_hosts_path)
        else:
            ssh.load_system_host_keys()

        if self._config.sftp.trust_unknown_host:
            ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        else:
            ssh.set_missing_host_key_policy(paramiko.RejectPolicy())

        use_password_only = (
            self._config.sftp.password is not None
            and self._config.sftp.key_path is None
        )
        connect_kwargs: dict[str, Any] = {
            "hostname": host,
            "port": port,
            "look_for_keys": not use_password_only
            and self._config.sftp.key_path is None,
            "allow_agent": not use_password_only and self._config.sftp.key_path is None,
        }
        if username:
            connect_kwargs["username"] = username
        if self._config.sftp.password is not None:
            connect_kwargs["password"] = self._config.sftp.password.get_secret_value()
        if self._config.sftp.key_path:
            connect_kwargs["key_filename"] = self._config.sftp.key_path
        if self._config.sftp.key_passphrase is not None:
            connect_kwargs["passphrase"] = (
                self._config.sftp.key_passphrase.get_secret_value()
            )

        try:
            ssh.connect(**connect_kwargs)
        except Exception as exc:
            detail = str(exc)
            for secret in (
                self._config.sftp.password,
                self._config.sftp.key_passphrase,
            ):
                if secret is not None:
                    val = secret.get_secret_value()
                    if val:
                        detail = detail.replace(val, "***")
            raise RuntimeError(
                f"Failed to connect to SFTP server '{host}:{port}': "
                f"{exc.__class__.__name__} ({detail})"
            ) from exc

        sftp = ssh.open_sftp()
        try:
            yield sftp, remote_path
        finally:
            try:
                sftp.close()
            finally:
                ssh.close()

    def read_text(self, location: str, encoding: str = DEFAULT_ENCODING) -> str:
        with self._open_sftp(location) as (sftp, remote_path):
            try:
                with sftp.open(remote_path, "rb") as remote_file:
                    data: bytes = remote_file.read()
                return data.decode(encoding)
            except FileNotFoundError as exc:
                raise FileNotFoundError(f"SFTP file not found: {location}") from exc
            except OSError as exc:
                if exc.errno == ENOENT:
                    raise FileNotFoundError(f"SFTP file not found: {location}") from exc
                raise RuntimeError(
                    f"Failed to read SFTP file '{location}': {exc}"
                ) from exc

    def write_text(
        self,
        location: str,
        content: str,
        encoding: str = DEFAULT_ENCODING,
    ) -> None:
        with self._open_sftp(location) as (sftp, remote_path):
            parent = dirname(remote_path)
            _ensure_remote_parent_dirs(sftp, parent)
            tmp_name = f".{basename(remote_path)}.{uuid4().hex}.tmp"
            tmp_path = posix_join(parent, tmp_name) if parent else tmp_name
            try:
                with sftp.open(tmp_path, "wb") as remote_file:
                    remote_file.write(content.encode(encoding))
                if hasattr(sftp, "posix_rename"):
                    sftp.posix_rename(tmp_path, remote_path)
                else:
                    sftp.rename(tmp_path, remote_path)
            except Exception as exc:
                raise RuntimeError(
                    f"Failed to write SFTP file '{location}': {exc}"
                ) from exc

    def exists(self, location: str) -> bool:
        with self._open_sftp(location) as (sftp, remote_path):
            try:
                sftp.stat(remote_path)
                return True
            except OSError:
                return False
