from typing import Final

from vectorgate.cli.presenter import CliPresenter
from vectorgate.embeddings.services.hardware_service import inspect_hardware


def hardware_command() -> None:
    """Inspect available CPU/GPU hardware, VRAM capacity, and ONNX Runtime CUDA support."""
    presenter: Final[CliPresenter] = CliPresenter()
    info = inspect_hardware()
    presenter.render_hardware_info(info)
