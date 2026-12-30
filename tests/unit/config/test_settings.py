from json import loads
from os import environ
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Final
from unittest import TestCase
from unittest.mock import patch

from pydantic import ValidationError

from vectorgate.config import DEFAULT_CONFIG_PATH, VectorGateConfig, load_config

EXPECTED_QDRANT_URL: Final[str] = "http://localhost:6333"
EXPECTED_PROVIDER: Final[str] = "fastembed"
EXPECTED_MODEL: Final[str] = "BAAI/bge-small-en-v1.5"
EXPECTED_STATE_PATH: Final[Path] = Path(".vectorgate/state.json")


class TestConfigSettings(TestCase):
    def test_loads_nested_qdrant_and_embedding_defaults_from_packaged_yaml(
        self,
    ) -> None:
        self.assertTrue(DEFAULT_CONFIG_PATH.is_file())
        self.assertEqual(DEFAULT_CONFIG_PATH.name, "defaults.yaml")

        with patch.dict(environ, {}, clear=True):
            cfg = load_config()

        self.assertEqual(cfg.qdrant.url, EXPECTED_QDRANT_URL)
        self.assertIsNone(cfg.qdrant.api_key)
        self.assertEqual(cfg.qdrant.timeout, 30)
        self.assertEqual(cfg.embedding.provider, EXPECTED_PROVIDER)
        self.assertEqual(cfg.embedding.model, EXPECTED_MODEL)
        self.assertEqual(cfg.state_path, EXPECTED_STATE_PATH)

        field_names = set(type(cfg).model_fields.keys())
        for legacy_field in (
            "qdrant_url",
            "qdrant_api_key",
            "qdrant_timeout",
            "embedding_provider",
            "embedding_model",
        ):
            self.assertNotIn(legacy_field, field_names)

    def test_defaults_schema_matches_nested_config_model(self) -> None:
        schema_path = DEFAULT_CONFIG_PATH.with_name("defaults.schema.json")
        self.assertTrue(schema_path.is_file())

        schema = loads(schema_path.read_text(encoding="utf-8"))
        expected_schema = VectorGateConfig.model_json_schema(by_alias=False)

        self.assertEqual(schema, expected_schema)
        for expected_field in (
            "encoding",
            "timezone",
            "qdrant",
            "embedding",
            "storage",
        ):
            self.assertIn(expected_field, schema["properties"])
        for legacy_field in (
            "qdrant_url",
            "qdrant_api_key",
            "qdrant_timeout",
            "embedding_provider",
            "embedding_model",
        ):
            self.assertNotIn(legacy_field, schema["properties"])

    def test_indexer_config_loads_default_upsert_batch_size(self) -> None:
        with patch.dict(environ, {}, clear=True):
            cfg = load_config()

        self.assertEqual(cfg.indexer.upsert_batch_size, 256)

    def test_load_config_embedding_execution_defaults(self) -> None:
        with patch.dict(environ, {}, clear=True):
            cfg = load_config()

        self.assertEqual(cfg.embedding.device, "auto")
        self.assertEqual(cfg.embedding.batch_size, 256)
        self.assertIsNone(cfg.embedding.cuda_device_ids)
        self.assertEqual(cfg.embedding.gpu_max_memory, 0.85)
        self.assertFalse(cfg.embedding.allow_low_vram)

    def test_load_config_embedding_execution_env_overrides(self) -> None:
        env_overrides: Final[dict[str, str]] = {
            "VECTORGATE_EMBEDDING_DEVICE": "gpu",
            "VECTORGATE_EMBEDDING_BATCH_SIZE": "64",
            "VECTORGATE_EMBEDDING_CUDA_DEVICE_IDS": "[0, 1]",
            "VECTORGATE_EMBEDDING_GPU_MAX_MEMORY": "0.9",
            "VECTORGATE_EMBEDDING_ALLOW_LOW_VRAM": "true",
        }

        with patch.dict(environ, env_overrides, clear=True):
            cfg = load_config()

        self.assertEqual(cfg.embedding.device, "gpu")
        self.assertEqual(cfg.embedding.batch_size, 64)
        self.assertEqual(cfg.embedding.cuda_device_ids, [0, 1])
        self.assertEqual(cfg.embedding.gpu_max_memory, 0.9)
        self.assertTrue(cfg.embedding.allow_low_vram)

        with patch.dict(
            environ, {"VECTORGATE_EMBEDDING_CUDA_DEVICE_IDS": "0"}, clear=True
        ):
            single_gpu_cfg = load_config()
        self.assertEqual(single_gpu_cfg.embedding.cuda_device_ids, [0])

    def test_load_config_rejects_invalid_embedding_device_and_batch_size(self) -> None:
        with patch.dict(environ, {"VECTORGATE_EMBEDDING_DEVICE": "tpu"}, clear=True):
            with self.assertRaises(ValidationError):
                load_config()

        with patch.dict(environ, {"VECTORGATE_EMBEDDING_BATCH_SIZE": "0"}, clear=True):
            with self.assertRaises(ValidationError):
                load_config()

        with patch.dict(
            environ, {"VECTORGATE_EMBEDDING_GPU_MAX_MEMORY": "1.5"}, clear=True
        ):
            with self.assertRaises(ValidationError):
                load_config()

    def test_nested_qdrant_and_embedding_env_vars_override_yaml_defaults(self) -> None:
        env_overrides: Final[dict[str, str]] = {
            "QDRANT_URL": "http://qdrant.internal:6333",
            "QDRANT_API_KEY": "secret-cloud-key",
            "QDRANT_TIMEOUT": "60",
            "VECTORGATE_EMBEDDING_PROVIDER": "custom-provider",
            "VECTORGATE_EMBEDDING_MODEL": "custom/model-v2",
            "VECTORGATE_STATE_PATH": "/tmp/custom-state.json",
        }

        with patch.dict(environ, env_overrides, clear=True):
            cfg = load_config()

        self.assertEqual(cfg.qdrant.url, "http://qdrant.internal:6333")
        assert cfg.qdrant.api_key is not None
        self.assertEqual(cfg.qdrant.api_key.get_secret_value(), "secret-cloud-key")
        self.assertNotIn("secret-cloud-key", str(cfg.qdrant.api_key))
        self.assertEqual(cfg.qdrant.timeout, 60)
        self.assertEqual(cfg.embedding.provider, "custom-provider")
        self.assertEqual(cfg.embedding.model, "custom/model-v2")
        self.assertEqual(cfg.state_path, Path("/tmp/custom-state.json"))

    def test_nested_qdrant_rejects_empty_url_and_non_positive_timeout(self) -> None:
        with patch.dict(environ, {"QDRANT_URL": ""}, clear=True):
            with self.assertRaises(ValidationError):
                load_config()

        for invalid_value in ("0", "-5"):
            with patch.dict(environ, {"QDRANT_TIMEOUT": invalid_value}, clear=True):
                with self.assertRaises(ValidationError):
                    load_config()

    def test_supports_nested_yaml_file_layering(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            base_yaml = Path(tmp_dir) / "base.yaml"
            override_yaml = Path(tmp_dir) / "prod.yaml"
            base_yaml.write_text(
                "qdrant:\n  url: http://base:6333\n  timeout: 45\nencoding: latin-1\n",
                encoding="utf-8",
            )
            override_yaml.write_text(
                "qdrant:\n  url: http://prod:6333\n  timeout: 60\n",
                encoding="utf-8",
            )

            with patch.dict(
                environ,
                {"VECTORGATE_CONFIG_FILES": f"{base_yaml},{override_yaml}"},
                clear=True,
            ):
                cfg = load_config()

            self.assertEqual(cfg.qdrant.url, "http://prod:6333")
            self.assertEqual(cfg.qdrant.timeout, 60)
            self.assertEqual(cfg.encoding, "latin-1")
            self.assertEqual(cfg.embedding.provider, EXPECTED_PROVIDER)

            with patch.dict(environ, {}, clear=True):
                direct_cfg = load_config(config_files=[base_yaml, override_yaml])

            self.assertEqual(direct_cfg.qdrant.url, "http://prod:6333")
            self.assertEqual(direct_cfg.qdrant.timeout, 60)
            self.assertEqual(direct_cfg.indexer.chunk_size, 500)
            self.assertEqual(direct_cfg.evaluation.top_k, 3)
            self.assertEqual(direct_cfg.deployment.prune_keep, 2)

    def test_reports_defaults_from_yaml(self) -> None:
        with patch.dict(environ, {}, clear=True):
            cfg = load_config()

        self.assertTrue(cfg.reports.enabled)
        self.assertEqual(cfg.reports.output_dir, Path(".vectorgate/reports"))

    def test_reports_env_overrides(self) -> None:
        env_overrides: Final[dict[str, str]] = {
            "VECTORGATE_REPORTS_ENABLED": "false",
            "VECTORGATE_REPORTS_DIR": "/tmp/custom-reports",
        }

        with patch.dict(environ, env_overrides, clear=True):
            cfg = load_config()

        self.assertFalse(cfg.reports.enabled)
        self.assertEqual(cfg.reports.output_dir, Path("/tmp/custom-reports"))

    def test_defaults_include_image_extensions_and_multimodal_settings(self) -> None:
        with patch.dict(environ, {}, clear=True):
            cfg = load_config()

        for ext in (".png", ".jpg", ".jpeg", ".webp"):
            self.assertIn(ext, cfg.indexer.supported_extensions)
        self.assertFalse(cfg.multimodal.enabled)
        self.assertEqual(cfg.multimodal.vision_model, "Qdrant/clip-ViT-B-32-vision")
        self.assertEqual(cfg.multimodal.text_model, "Qdrant/clip-ViT-B-32-text")
        self.assertEqual(cfg.multimodal.text_vector_name, "text")
        self.assertEqual(cfg.multimodal.image_vector_name, "image")

    def test_multimodal_settings_override_via_env(self) -> None:
        env_overrides: Final[dict[str, str]] = {
            "VECTORGATE_MULTIMODAL_ENABLED": "true",
            "VECTORGATE_MULTIMODAL_VISION_MODEL": "custom/clip-vision",
            "VECTORGATE_MULTIMODAL_TEXT_MODEL": "custom/clip-text",
            "VECTORGATE_MULTIMODAL_TEXT_VECTOR_NAME": "doc_text",
            "VECTORGATE_MULTIMODAL_IMAGE_VECTOR_NAME": "doc_image",
        }

        with patch.dict(environ, env_overrides, clear=True):
            cfg = load_config()

        self.assertTrue(cfg.multimodal.enabled)
        self.assertEqual(cfg.multimodal.vision_model, "custom/clip-vision")
        self.assertEqual(cfg.multimodal.text_model, "custom/clip-text")
        self.assertEqual(cfg.multimodal.text_vector_name, "doc_text")
        self.assertEqual(cfg.multimodal.image_vector_name, "doc_image")

    def test_embedding_config_defaults_and_secret_masking(self) -> None:
        with patch.dict(environ, {}, clear=True):
            default_cfg = load_config()

        self.assertEqual(default_cfg.embedding.provider, "fastembed")
        self.assertEqual(
            default_cfg.embedding.ollama_base_url, "http://localhost:11434"
        )
        self.assertIsNone(default_cfg.embedding.openai_api_key)
        self.assertIsNone(default_cfg.embedding.google_api_key)
        self.assertIsNone(default_cfg.embedding.voyage_api_key)

        secret_env: Final[dict[str, str]] = {
            "OPENAI_API_KEY": "sk-test-openai-secret",
            "GEMINI_API_KEY": "gm-test-gemini-secret",
            "VOYAGE_API_KEY": "vg-test-voyage-secret",
            "OLLAMA_BASE_URL": "http://127.0.0.1:11435",
        }
        with patch.dict(environ, secret_env, clear=True):
            cfg = load_config()

        self.assertEqual(cfg.embedding.ollama_base_url, "http://127.0.0.1:11435")
        self.assertIsNotNone(cfg.embedding.openai_api_key)
        self.assertIsNotNone(cfg.embedding.google_api_key)
        self.assertIsNotNone(cfg.embedding.voyage_api_key)
        assert cfg.embedding.openai_api_key is not None
        assert cfg.embedding.google_api_key is not None
        assert cfg.embedding.voyage_api_key is not None
        self.assertEqual(
            cfg.embedding.openai_api_key.get_secret_value(), "sk-test-openai-secret"
        )
        self.assertEqual(
            cfg.embedding.google_api_key.get_secret_value(), "gm-test-gemini-secret"
        )
        self.assertEqual(
            cfg.embedding.voyage_api_key.get_secret_value(), "vg-test-voyage-secret"
        )

        rendered = f"{cfg.embedding!r} {cfg.embedding}"
        self.assertNotIn("sk-test-openai-secret", rendered)
        self.assertNotIn("gm-test-gemini-secret", rendered)
        self.assertNotIn("vg-test-voyage-secret", rendered)

        with patch.dict(environ, {"GOOGLE_API_KEY": "gg-fallback-secret"}, clear=True):
            fallback_cfg = load_config()
        assert fallback_cfg.embedding.google_api_key is not None
        self.assertEqual(
            fallback_cfg.embedding.google_api_key.get_secret_value(),
            "gg-fallback-secret",
        )
