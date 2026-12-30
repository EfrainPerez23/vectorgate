from collections.abc import Iterable, Sequence
from typing import Any, Final
from unittest import TestCase
from unittest.mock import patch

from vectorgate.config import VectorGateConfig
from vectorgate.config.models.embedding_config import EmbeddingConfig
from vectorgate.embeddings import (
    EmbeddingProvider,
    EmbeddingService,
    FastEmbedProvider,
    get_embedding_provider,
)


class _StubProvider:
    @property
    def dimension(self) -> int:
        return 3

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [[float(len(t)), 0.0, 1.0] for t in texts]

    def embed_queries(self, texts: Sequence[str]) -> list[list[float]]:
        return [[0.0, float(len(t)), 1.0] for t in texts]


class _CapturingFastEmbedBackend:
    def __init__(self) -> None:
        self.embed_calls: list[tuple[list[str], int | None]] = []
        self.query_calls: list[tuple[list[str], int | None]] = []

    def embed(
        self,
        documents: Sequence[str],
        batch_size: int = 256,
    ) -> Iterable[Sequence[float]]:
        self.embed_calls.append((list(documents), batch_size))
        return [[1.0, 0.0] for _ in documents]

    def query_embed(
        self,
        query: str | Sequence[str],
        batch_size: int = 256,
    ) -> Iterable[Sequence[float]]:
        items = [query] if isinstance(query, str) else list(query)
        self.query_calls.append((items, batch_size))
        return [[0.0, 1.0] for _ in items]


class TestEmbeddingService(TestCase):
    def test_embedding_service_delegates_to_provider_and_validates_inputs(self) -> None:
        provider: Final[EmbeddingProvider] = _StubProvider()
        service: Final[EmbeddingService] = EmbeddingService(provider=provider)

        self.assertEqual(service.dimension, 3)
        self.assertEqual(
            service.embed_documents(["ab", "abcd"]),
            [[2.0, 0.0, 1.0], [4.0, 0.0, 1.0]],
        )
        self.assertEqual(service.embed_queries(["xyz"]), [[0.0, 3.0, 1.0]])

        with self.assertRaisesRegex(ValueError, "Unknown embedding provider"):
            EmbeddingService.from_config(
                VectorGateConfig(
                    embedding=EmbeddingConfig(provider="nonexistent-provider")
                )
            )

    def test_fastembed_auto_mode_selects_cuda_when_available(self) -> None:
        captured_kwargs: dict[str, Any] = {}

        def _fake_text_embedding(**kwargs: Any) -> _CapturingFastEmbedBackend:
            captured_kwargs.update(kwargs)
            return _CapturingFastEmbedBackend()

        with (
            patch(
                "vectorgate.embeddings.providers.fastembed.get_available_onnx_providers",
                return_value=["CUDAExecutionProvider", "CPUExecutionProvider"],
            ),
            patch(
                "vectorgate.embeddings.providers.fastembed.get_gpu_memory_utilization",
                return_value=0.25,
            ),
            patch("fastembed.TextEmbedding", side_effect=_fake_text_embedding),
        ):
            provider = FastEmbedProvider(
                model_name="BAAI/bge-small-en-v1.5", device="auto"
            )
            provider.embed_documents(["hello"])

        self.assertEqual(provider.execution_device, "CUDA")
        self.assertEqual(captured_kwargs.get("providers"), ["CUDAExecutionProvider"])

    def test_fastembed_auto_mode_falls_back_to_cpu_when_cuda_unavailable(self) -> None:
        captured_kwargs: dict[str, Any] = {}

        def _fake_text_embedding(**kwargs: Any) -> _CapturingFastEmbedBackend:
            captured_kwargs.update(kwargs)
            return _CapturingFastEmbedBackend()

        with (
            patch(
                "vectorgate.embeddings.providers.fastembed.get_available_onnx_providers",
                return_value=["CPUExecutionProvider"],
            ),
            patch("fastembed.TextEmbedding", side_effect=_fake_text_embedding),
        ):
            provider = FastEmbedProvider(
                model_name="BAAI/bge-small-en-v1.5", device="auto"
            )
            provider.embed_documents(["hello"])

        self.assertEqual(provider.execution_device, "CPU")
        self.assertEqual(captured_kwargs.get("providers"), ["CPUExecutionProvider"])

    def test_fastembed_cpu_mode_forces_cpu_even_when_cuda_available(self) -> None:
        captured_kwargs: dict[str, Any] = {}

        def _fake_text_embedding(**kwargs: Any) -> _CapturingFastEmbedBackend:
            captured_kwargs.update(kwargs)
            return _CapturingFastEmbedBackend()

        with (
            patch(
                "vectorgate.embeddings.providers.fastembed.get_available_onnx_providers",
                return_value=["CUDAExecutionProvider", "CPUExecutionProvider"],
            ),
            patch("fastembed.TextEmbedding", side_effect=_fake_text_embedding),
        ):
            provider = FastEmbedProvider(
                model_name="BAAI/bge-small-en-v1.5", device="cpu"
            )
            provider.embed_documents(["hello"])

        self.assertEqual(provider.execution_device, "CPU")
        self.assertEqual(captured_kwargs.get("providers"), ["CPUExecutionProvider"])

    def test_fastembed_gpu_mode_uses_cuda_and_device_ids_when_available(self) -> None:
        captured_kwargs: dict[str, Any] = {}

        def _fake_text_embedding(**kwargs: Any) -> _CapturingFastEmbedBackend:
            captured_kwargs.update(kwargs)
            return _CapturingFastEmbedBackend()

        with (
            patch(
                "vectorgate.embeddings.providers.fastembed.get_available_onnx_providers",
                return_value=["CUDAExecutionProvider", "CPUExecutionProvider"],
            ),
            patch(
                "vectorgate.embeddings.providers.fastembed.get_gpu_memory_utilization",
                return_value=0.30,
            ),
            patch("fastembed.TextEmbedding", side_effect=_fake_text_embedding),
        ):
            provider = FastEmbedProvider(
                model_name="BAAI/bge-small-en-v1.5",
                device="gpu",
                cuda_device_ids=[0],
            )
            provider.embed_documents(["hello"])

        self.assertEqual(provider.execution_device, "CUDA")
        self.assertEqual(captured_kwargs.get("providers"), ["CUDAExecutionProvider"])
        self.assertEqual(captured_kwargs.get("device_ids"), [0])

    def test_fastembed_gpu_mode_raises_actionable_error_when_cuda_unavailable(
        self,
    ) -> None:
        with patch(
            "vectorgate.embeddings.providers.fastembed.get_available_onnx_providers",
            return_value=["CPUExecutionProvider"],
        ):
            provider = FastEmbedProvider(
                model_name="BAAI/bge-small-en-v1.5", device="gpu"
            )
            with self.assertRaises(RuntimeError) as ctx:
                provider.embed_documents(["hello"])

        self.assertIn("CUDAExecutionProvider", str(ctx.exception))
        self.assertIn("gpu", str(ctx.exception).lower())

    def test_fastembed_auto_mode_falls_back_to_cpu_with_info_when_gpu_memory_almost_full(
        self,
    ) -> None:
        captured_kwargs: dict[str, Any] = {}
        info_messages: list[str] = []

        def _fake_text_embedding(**kwargs: Any) -> _CapturingFastEmbedBackend:
            captured_kwargs.update(kwargs)
            return _CapturingFastEmbedBackend()

        with (
            patch(
                "vectorgate.embeddings.providers.fastembed.get_available_onnx_providers",
                return_value=["CUDAExecutionProvider", "CPUExecutionProvider"],
            ),
            patch(
                "vectorgate.embeddings.providers.fastembed.get_gpu_memory_utilization",
                return_value=0.92,
            ),
            patch("fastembed.TextEmbedding", side_effect=_fake_text_embedding),
        ):
            provider = FastEmbedProvider(
                model_name="BAAI/bge-small-en-v1.5",
                device="auto",
                gpu_max_memory=0.85,
                allow_low_vram=False,
                on_info=info_messages.append,
            )
            provider.embed_documents(["hello"])

        self.assertEqual(provider.execution_device, "CPU")
        self.assertEqual(captured_kwargs.get("providers"), ["CPUExecutionProvider"])
        self.assertEqual(len(info_messages), 1)
        self.assertIn("CPU", info_messages[0])
        self.assertIn("--allow-low-vram", info_messages[0])

    def test_fastembed_auto_mode_uses_gpu_when_allow_low_vram_enabled(self) -> None:
        captured_kwargs: dict[str, Any] = {}

        def _fake_text_embedding(**kwargs: Any) -> _CapturingFastEmbedBackend:
            captured_kwargs.update(kwargs)
            return _CapturingFastEmbedBackend()

        with (
            patch(
                "vectorgate.embeddings.providers.fastembed.get_available_onnx_providers",
                return_value=["CUDAExecutionProvider", "CPUExecutionProvider"],
            ),
            patch(
                "vectorgate.embeddings.providers.fastembed.get_gpu_memory_utilization",
                return_value=0.95,
            ),
            patch("fastembed.TextEmbedding", side_effect=_fake_text_embedding),
        ):
            provider = FastEmbedProvider(
                model_name="BAAI/bge-small-en-v1.5",
                device="auto",
                gpu_max_memory=0.85,
                allow_low_vram=True,
            )
            provider.embed_documents(["hello"])

        self.assertEqual(provider.execution_device, "CUDA")
        self.assertEqual(captured_kwargs.get("providers"), ["CUDAExecutionProvider"])

    def test_fastembed_gpu_mode_raises_on_high_vram_when_allow_low_vram_false(
        self,
    ) -> None:
        with (
            patch(
                "vectorgate.embeddings.providers.fastembed.get_available_onnx_providers",
                return_value=["CUDAExecutionProvider", "CPUExecutionProvider"],
            ),
            patch(
                "vectorgate.embeddings.providers.fastembed.get_gpu_memory_utilization",
                return_value=0.92,
            ),
        ):
            provider = FastEmbedProvider(
                model_name="BAAI/bge-small-en-v1.5",
                device="gpu",
                gpu_max_memory=0.85,
                allow_low_vram=False,
            )
            with self.assertRaises(RuntimeError) as ctx:
                provider.embed_documents(["hello"])

        self.assertIn("--allow-low-vram", str(ctx.exception))

    def test_fastembed_confirm_low_vram_true_continues_on_cuda_with_info(self) -> None:
        captured_kwargs: dict[str, Any] = {}
        info_messages: list[str] = []

        def _fake_text_embedding(**kwargs: Any) -> _CapturingFastEmbedBackend:
            captured_kwargs.update(kwargs)
            return _CapturingFastEmbedBackend()

        with (
            patch(
                "vectorgate.embeddings.providers.fastembed.get_available_onnx_providers",
                return_value=["CUDAExecutionProvider", "CPUExecutionProvider"],
            ),
            patch(
                "vectorgate.embeddings.providers.fastembed.get_gpu_memory_utilization",
                return_value=0.91,
            ),
            patch("fastembed.TextEmbedding", side_effect=_fake_text_embedding),
        ):
            provider = FastEmbedProvider(
                model_name="BAAI/bge-small-en-v1.5",
                device="auto",
                gpu_max_memory=0.85,
                allow_low_vram=False,
                confirm_low_vram=lambda _util: True,
                on_info=info_messages.append,
            )
            provider.embed_documents(["hello"])

        self.assertEqual(provider.execution_device, "CUDA")
        self.assertEqual(captured_kwargs.get("providers"), ["CUDAExecutionProvider"])
        self.assertEqual(len(info_messages), 1)
        self.assertIn("CUDA", info_messages[0])

    def test_fastembed_forwards_batch_size_to_embed_and_query_embed(self) -> None:
        backend = _CapturingFastEmbedBackend()
        provider = FastEmbedProvider(
            model_name="BAAI/bge-small-en-v1.5",
            batch_size=32,
            backend=backend,
        )

        provider.embed_documents(["doc-1", "doc-2"])
        provider.embed_queries(["q-1"])

        self.assertEqual(backend.embed_calls, [(["doc-1", "doc-2"], 32)])
        self.assertEqual(backend.query_calls, [(["q-1"], 32)])

    def test_get_embedding_provider_passes_execution_config_to_fastembed(self) -> None:
        cfg = VectorGateConfig(
            embedding=EmbeddingConfig(
                device="gpu",
                batch_size=64,
                cuda_device_ids=[0],
                gpu_max_memory=0.9,
                allow_low_vram=True,
            )
        )
        provider = get_embedding_provider(cfg)

        self.assertIsInstance(provider, FastEmbedProvider)
        assert isinstance(provider, FastEmbedProvider)
        self.assertEqual(provider.device, "gpu")
        self.assertEqual(provider.batch_size, 64)
        self.assertEqual(provider.cuda_device_ids, [0])
        self.assertEqual(provider.gpu_max_memory, 0.9)
        self.assertTrue(provider.allow_low_vram)

    def test_inspect_hardware_reports_cuda_and_gpu_details(self) -> None:
        from vectorgate.embeddings.services.hardware_service import inspect_hardware

        with (
            patch(
                "vectorgate.embeddings.services.hardware_service.get_available_onnx_providers",
                return_value=["CUDAExecutionProvider", "CPUExecutionProvider"],
            ),
            patch(
                "vectorgate.embeddings.services.hardware_service.query_nvidia_gpus",
                return_value=[
                    (0, "NVIDIA GeForce RTX 3060", 12288, 1024, 11264),
                ],
            ),
        ):
            info = inspect_hardware(VectorGateConfig())

        self.assertTrue(info.cuda_available)
        self.assertEqual(info.resolved_device, "CUDA")
        self.assertEqual(len(info.gpus), 1)
        self.assertEqual(info.gpus[0].name, "NVIDIA GeForce RTX 3060")
        self.assertEqual(info.gpus[0].memory_free_mb, 11264)

    def test_clip_multimodal_adapter_embeds_images_and_text_queries(self) -> None:
        from pathlib import Path

        from vectorgate.embeddings import ClipMultimodalEmbeddingProvider

        class _FakeClipBackend:
            def __init__(self, prefix: float) -> None:
                self._prefix = prefix

            def embed(self, items: list[str]) -> list[list[float]]:
                return [[self._prefix, float(len(item)), 1.0] for item in items]

        adapter = ClipMultimodalEmbeddingProvider(
            vision_backend=_FakeClipBackend(1.0),
            text_backend=_FakeClipBackend(2.0),
        )
        image_vecs = adapter.embed_images([Path("arch.png"), Path("photo.jpg")])
        query_vecs = adapter.embed_text_queries(["architecture diagram"])

        self.assertEqual(len(image_vecs), 2)
        self.assertEqual(image_vecs[0][0], 1.0)
        self.assertEqual(len(query_vecs), 1)
        self.assertEqual(query_vecs[0][0], 2.0)
        self.assertEqual(adapter.image_dimension, 3)
        self.assertEqual(adapter.text_dimension, 3)

    def test_clip_multimodal_adapter_raises_clear_error_when_extra_missing(
        self,
    ) -> None:
        from pathlib import Path

        from vectorgate.embeddings import ClipMultimodalEmbeddingProvider

        adapter = ClipMultimodalEmbeddingProvider()
        with patch(
            "vectorgate.embeddings.providers.clip_multimodal.import_module",
            side_effect=ImportError("No module named 'PIL'"),
        ):
            with self.assertRaises(RuntimeError) as ctx:
                adapter.embed_images([Path("diagram.png")])
        self.assertIn("vision", str(ctx.exception).lower())

    def test_clip_multimodal_adapter_propagates_embedding_gpu_device(self) -> None:
        from pathlib import Path
        from types import SimpleNamespace

        from vectorgate.embeddings import ClipMultimodalEmbeddingProvider

        captured_vision: dict[str, Any] = {}
        captured_text: dict[str, Any] = {}

        class _FakeBackend:
            def embed(self, items: list[str]) -> list[list[float]]:
                return [[1.0, 0.0, 0.0] for _ in items]

        def _fake_image_cls(**kwargs: Any) -> _FakeBackend:
            captured_vision.update(kwargs)
            return _FakeBackend()

        def _fake_text_cls(**kwargs: Any) -> _FakeBackend:
            captured_text.update(kwargs)
            return _FakeBackend()

        fake_fastembed = SimpleNamespace(
            ImageEmbedding=_fake_image_cls,
            TextEmbedding=_fake_text_cls,
        )

        def _fake_import(name: str) -> Any:
            if name == "fastembed":
                return fake_fastembed
            return SimpleNamespace()

        adapter = ClipMultimodalEmbeddingProvider(device="gpu", cuda_device_ids=[0])
        with (
            patch(
                "vectorgate.embeddings.providers.clip_multimodal.get_available_onnx_providers",
                return_value=["CUDAExecutionProvider", "CPUExecutionProvider"],
            ),
            patch(
                "vectorgate.embeddings.providers.clip_multimodal.import_module",
                side_effect=_fake_import,
            ),
        ):
            adapter.embed_images([Path("diagram.png")])
            adapter.embed_text_queries(["diagram"])

        self.assertEqual(captured_vision.get("providers"), ["CUDAExecutionProvider"])
        self.assertEqual(captured_vision.get("device_ids"), [0])
        self.assertEqual(captured_text.get("providers"), ["CUDAExecutionProvider"])
        self.assertEqual(captured_text.get("device_ids"), [0])

    def test_factory_resolves_providers_with_default_models_and_anthropic_guidance(
        self,
    ) -> None:
        from os import environ

        from vectorgate.config import load_config
        from vectorgate.embeddings import (
            GoogleEmbeddingProvider,
            OllamaEmbeddingProvider,
            OpenAIEmbeddingProvider,
            VoyageEmbeddingProvider,
        )

        expected = [
            ("openai", OpenAIEmbeddingProvider, "text-embedding-3-small", "OPENAI"),
            ("google", GoogleEmbeddingProvider, "gemini-embedding-001", "GOOGLE"),
            ("voyage", VoyageEmbeddingProvider, "voyage-3-lite", "VOYAGE"),
            ("ollama", OllamaEmbeddingProvider, "nomic-embed-text", "OLLAMA"),
        ]
        for provider_name, expected_cls, expected_model, expected_device in expected:
            with patch.dict(
                environ,
                {"VECTORGATE_EMBEDDING_PROVIDER": provider_name},
                clear=True,
            ):
                cfg = load_config()
                provider = get_embedding_provider(cfg)
            self.assertIsInstance(provider, expected_cls)
            self.assertEqual(getattr(provider, "_model_name", None), expected_model)
            self.assertEqual(
                EmbeddingService(provider).execution_device, expected_device
            )

        with patch.dict(
            environ,
            {
                "VECTORGATE_EMBEDDING_PROVIDER": "google",
                "VECTORGATE_EMBEDDING_MODEL": "gemini-embedding-2",
            },
            clear=True,
        ):
            custom_cfg = load_config()
            custom_provider = get_embedding_provider(custom_cfg)
        self.assertIsInstance(custom_provider, GoogleEmbeddingProvider)
        self.assertEqual(
            getattr(custom_provider, "_model_name", None), "gemini-embedding-2"
        )

        for unsupported_name in ("claude", "anthropic"):
            with patch.dict(
                environ,
                {"VECTORGATE_EMBEDDING_PROVIDER": unsupported_name},
                clear=True,
            ):
                cfg = load_config()
                with self.assertRaises(ValueError) as ctx:
                    get_embedding_provider(cfg)
            msg = str(ctx.exception)
            self.assertIn("voyage", msg.lower())
            self.assertIn("VOYAGE_API_KEY", msg)
