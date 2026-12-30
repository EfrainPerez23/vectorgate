from os import environ
from pathlib import Path
from typing import Final

CONFIG_FILES_ENV_VAR: Final[str] = "VECTORGATE_CONFIG_FILES"
DEFAULT_CONFIG_ENV_VAR: Final[str] = "VECTORGATE_DEFAULT_CONFIG"
_PACKAGE_ROOT: Final[Path] = Path(__file__).resolve().parents[2]


def _resolve_default_config_path() -> Path:
    override = environ.get(DEFAULT_CONFIG_ENV_VAR, "").strip()
    if override:
        return Path(override)
    yaml_candidates = sorted(
        path
        for pattern in ("*.yaml", "*.yml")
        for path in _PACKAGE_ROOT.glob(pattern)
        if path.is_file()
    )
    if not yaml_candidates:
        raise FileNotFoundError(
            f"No default YAML configuration file found in {_PACKAGE_ROOT}. "
            f"Place a .yaml/.yml file there or set {DEFAULT_CONFIG_ENV_VAR}."
        )
    return yaml_candidates[0]


DEFAULT_CONFIG_PATH: Final[Path] = _resolve_default_config_path()
