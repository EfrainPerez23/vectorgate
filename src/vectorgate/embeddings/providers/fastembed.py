from collections.abc import Callable, Iterable, Sequence
from subprocess import CalledProcessError, run
from typing import Any, Final, Literal, Protocol


def get_available_onnx_providers() -> list[str]:
    try:
        from onnxruntime import get_available_providers
    except ImportError:
        return []
    return list(get_available_providers())


def get_gpu_memory_utilization(device_ids: Sequence[int] | None = None) -> float | None:
    try:
        result = run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
    except (FileNotFoundError, CalledProcessError, TimeoutError, OSError):
        return None

    ratios: list[float] = []
    for line in result.stdout.strip().splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 2:
            continue
        try:
            used = float(parts[0])
            total = float(parts[1])
        except ValueError:
            continue
        if total > 0:
            ratios.append(used / total)

    if not ratios:
        return None

    target_ids = list(device_ids) if device_ids else [0]
    selected = [ratios[idx] for idx in target_ids if 0 <= idx < len(ratios)]
    return max(selected) if selected else max(ratios)


class _FastEmbedBackend(Protocol):
    def embed(
        self,
        documents: Sequence[str],
        batch_size: int = 256,
    ) -> Iterable[Sequence[float]]: ...

    def query_embed(
        self,
        query: str | Sequence[str],
        batch_size: int = 256,
    ) -> Iterable[Sequence[float]]: ...


class FastEmbedProvider:
    def __init__(
        self,
        model_name: str,
        device: Literal["auto", "cpu", "gpu"] = "auto",
        batch_size: int = 256,
        cuda_device_ids: Sequence[int] | None = None,
        gpu_max_memory: float = 0.85,
        allow_low_vram: bool = False,
        confirm_low_vram: Callable[[float], bool] | None = None,
        on_info: Callable[[str], None] | None = None,
        backend: _FastEmbedBackend | None = None,
    ) -> None:
        self.model_name: Final[str] = model_name
        self.device: Final[Literal["auto", "cpu", "gpu"]] = device
        self.batch_size: Final[int] = batch_size
        self.cuda_device_ids: Final[list[int] | None] = (
            list(cuda_device_ids) if cuda_device_ids is not None else None
        )
        self.gpu_max_memory: Final[float] = gpu_max_memory
        self.allow_low_vram: Final[bool] = allow_low_vram
        self._confirm_low_vram: Final[Callable[[float], bool] | None] = confirm_low_vram
        self._on_info: Final[Callable[[str], None] | None] = on_info
        self._backend: _FastEmbedBackend | None = backend
        self._dimension: int | None = None
        self._execution_device: str | None = "CPU" if backend is not None else None

    def _resolve_providers(self) -> list[str]:
        from vectorgate.embeddings.constants.defaults import (
            CPU_EXECUTION_PROVIDER,
            CUDA_EXECUTION_PROVIDER,
        )

        if self.device == "cpu":
            self._execution_device = "CPU"
            return [CPU_EXECUTION_PROVIDER]

        available: Final[list[str]] = get_available_onnx_providers()
        has_cuda: Final[bool] = CUDA_EXECUTION_PROVIDER in available

        if not has_cuda:
            if self.device == "gpu":
                raise RuntimeError(
                    "GPU execution requested (device='gpu'), but ONNX Runtime "
                    f"'{CUDA_EXECUTION_PROVIDER}' is not available "
                    f"(found: {available or ['none']}). "
                    "Install the GPU extra (e.g. `uv sync --extra gpu`) on an NVIDIA CUDA host "
                    "or set `embedding.device: auto` / `cpu`."
                )
            self._execution_device = "CPU"
            return [CPU_EXECUTION_PROVIDER]

        if not self.allow_low_vram:
            utilization = get_gpu_memory_utilization(self.cuda_device_ids)
            if utilization is not None and utilization >= self.gpu_max_memory:
                pct = utilization * 100.0
                if self._confirm_low_vram is not None and self._confirm_low_vram(
                    utilization
                ):
                    if self._on_info is not None:
                        self._on_info(
                            f"Continuing on GPU (CUDA) with VRAM at {pct:.0f}% used."
                        )
                    self._execution_device = "CUDA"
                    return [CUDA_EXECUTION_PROVIDER]

                if self.device == "gpu":
                    raise RuntimeError(
                        f"GPU VRAM is almost full ({pct:.0f}% used, threshold "
                        f"{self.gpu_max_memory * 100:.0f}%). "
                        "Pass `--allow-low-vram` (or set `embedding.allow_low_vram: true`) "
                        "to force GPU execution, or switch to `auto` / `cpu`."
                    )

                if self._on_info is not None:
                    self._on_info(
                        f"GPU VRAM is almost full ({pct:.0f}% used). Falling back to CPU. "
                        "Pass `--allow-low-vram` to continue using GPU anyway."
                    )
                self._execution_device = "CPU"
                return [CPU_EXECUTION_PROVIDER]

        self._execution_device = "CUDA"
        return [CUDA_EXECUTION_PROVIDER]

    def _get_backend(self) -> _FastEmbedBackend:
        if self._backend is None:
            from fastembed import TextEmbedding

            from vectorgate.embeddings.constants.defaults import CUDA_EXECUTION_PROVIDER

            providers: Final[list[str]] = self._resolve_providers()
            if CUDA_EXECUTION_PROVIDER in providers:
                try:
                    from onnxruntime import preload_dlls, set_default_logger_severity

                    set_default_logger_severity(3)
                    preload_dlls()
                except (ImportError, OSError):
                    pass
            kwargs: dict[str, Any] = {
                "model_name": self.model_name,
                "providers": providers,
            }
            if (
                CUDA_EXECUTION_PROVIDER in providers
                and self.cuda_device_ids is not None
            ):
                kwargs["device_ids"] = self.cuda_device_ids
            self._backend = TextEmbedding(**kwargs)
        return self._backend

    @property
    def execution_device(self) -> str:
        if self._execution_device is None:
            self._resolve_providers()
        return self._execution_device or "CPU"

    @property
    def dimension(self) -> int:
        if self._dimension is None:
            probe: Final[list[float]] = self.embed_query("dimension_probe")
            self._dimension = len(probe)
        return self._dimension

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors: Final[list[list[float]]] = [
            [float(value) for value in vector]
            for vector in self._get_backend().embed(
                list(texts), batch_size=self.batch_size
            )
        ]
        if vectors and self._dimension is None:
            self._dimension = len(vectors[0])
        return vectors

    def embed_query(self, query: str) -> list[float]:
        vectors: Final[list[list[float]]] = self.embed_queries([query])
        return vectors[0]

    def embed_queries(self, queries: Sequence[str]) -> list[list[float]]:
        if not queries:
            return []
        vectors: Final[list[list[float]]] = [
            [float(value) for value in vector]
            for vector in self._get_backend().query_embed(
                list(queries),
                batch_size=self.batch_size,
            )
        ]
        if vectors and self._dimension is None:
            self._dimension = len(vectors[0])
        return vectors
