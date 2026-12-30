from os import replace
from pathlib import Path
from tempfile import NamedTemporaryFile

from vectorgate.storage.constants import DEFAULT_ENCODING


class LocalStorageBackend:
    def read_text(self, location: str, encoding: str = DEFAULT_ENCODING) -> str:
        path = Path(location)
        if not path.exists() or not path.is_file():
            raise FileNotFoundError(f"Local storage file not found: {path}")
        return path.read_text(encoding=encoding)

    def write_text(
        self,
        location: str,
        content: str,
        encoding: str = DEFAULT_ENCODING,
    ) -> None:
        path = Path(location)
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(
            mode="w",
            encoding=encoding,
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_file.write(content)
            tmp_path = Path(tmp_file.name)
        replace(tmp_path, path)

    def exists(self, location: str) -> bool:
        return Path(location).is_file()
