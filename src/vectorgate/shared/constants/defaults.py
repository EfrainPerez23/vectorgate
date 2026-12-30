from typing import Final
from zoneinfo import ZoneInfo

from vectorgate.config import load_config

DEFAULT_TIMEZONE: Final[ZoneInfo] = ZoneInfo(load_config().timezone)
