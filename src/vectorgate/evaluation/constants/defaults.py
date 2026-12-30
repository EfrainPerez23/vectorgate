from typing import Final

from vectorgate.config import load_config

_DEFAULT_EVAL_CONFIG: Final = load_config().evaluation
DEFAULT_TOP_K: Final[int] = _DEFAULT_EVAL_CONFIG.top_k
DEFAULT_MIN_RECALL: Final[float] = _DEFAULT_EVAL_CONFIG.min_recall
EVALUATIONS_STATE_KEY: Final[str] = _DEFAULT_EVAL_CONFIG.state_key
