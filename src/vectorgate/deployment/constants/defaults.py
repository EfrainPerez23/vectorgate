from typing import Final

from vectorgate.config import load_config

_DEFAULT_DEPLOYMENT_CONFIG: Final = load_config().deployment
DEFAULT_PRUNE_KEEP: Final[int] = _DEFAULT_DEPLOYMENT_CONFIG.prune_keep
ALIASES_STATE_KEY: Final[str] = _DEFAULT_DEPLOYMENT_CONFIG.state_key
DEFAULT_DRIFT_REFRESH_TTL_SECONDS: Final[float] = (
    _DEFAULT_DEPLOYMENT_CONFIG.drift_refresh_ttl_seconds
)
