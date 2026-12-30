from typing import Final

from vectorgate.config import load_config

DEFAULT_ENCODING: Final[str] = load_config().encoding
