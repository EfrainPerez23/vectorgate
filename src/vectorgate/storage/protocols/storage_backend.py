from typing import Protocol, runtime_checkable

from vectorgate.storage.constants import DEFAULT_ENCODING


@runtime_checkable
class StorageBackend(Protocol):
    def read_text(self, location: str, encoding: str = DEFAULT_ENCODING) -> str:
        """Read UTF-8 (or specified encoding) text content from a local path or remote URI."""

    def write_text(
        self,
        location: str,
        content: str,
        encoding: str = DEFAULT_ENCODING,
    ) -> None:
        """Write text content to a local path or remote URI (atomically where supported)."""

    def exists(self, location: str) -> bool:
        """Return True if the object or file exists at the given location."""
