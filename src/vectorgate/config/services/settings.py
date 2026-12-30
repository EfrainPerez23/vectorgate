from collections.abc import Sequence
from pathlib import Path

from vectorgate.config.models.config import (
    DEFAULT_CONFIG_PATH,
    VectorGateConfig,
    _CachedYamlConfigSettingsSource,
    resolve_config_files,
)


def load_config(config_files: Path | Sequence[Path] | None = None) -> VectorGateConfig:
    if config_files is None:
        return VectorGateConfig()

    extra: tuple[Path, ...] = (
        (config_files,) if isinstance(config_files, Path) else tuple(config_files)
    )
    resolved = resolve_config_files(extra)

    class _CustomYamlVectorGateConfig(VectorGateConfig):
        @classmethod
        def settings_customise_sources(
            cls,
            settings_cls,
            init_settings,
            env_settings,
            dotenv_settings,
            file_secret_settings,
        ):
            return (
                init_settings,
                env_settings,
                dotenv_settings,
                _CachedYamlConfigSettingsSource(settings_cls, yaml_files=resolved),
                file_secret_settings,
            )

    loaded = _CustomYamlVectorGateConfig()
    return VectorGateConfig.model_validate(loaded.model_dump())


__all__ = ["DEFAULT_CONFIG_PATH", "VectorGateConfig", "load_config"]
