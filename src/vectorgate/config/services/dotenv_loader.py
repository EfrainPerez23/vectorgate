from os import environ
from pathlib import Path
from typing import Final

DEFAULT_DOTENV_PATH: Final[Path] = Path(".env")


def load_dotenv_if_present(dotenv_path: Path = DEFAULT_DOTENV_PATH) -> None:
    if not dotenv_path.is_file():
        return
    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        clean_key = key.strip()
        clean_value = value.strip().strip('"').strip("'")
        if clean_key and clean_key not in environ:
            environ[clean_key] = clean_value
