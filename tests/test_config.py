"""Configuration file creation and loading tests."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from babel.config import Config


class TestConfigFileCreation(unittest.TestCase):
    def test_create_default_file_can_be_loaded(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "nested" / "config.yaml"
            created = Config.create_default_file(str(path))
            cfg = Config.load(str(path))

            self.assertTrue(created)
            self.assertTrue(path.is_file())
            self.assertEqual(cfg.llm.provider, "deepseek")
            self.assertEqual(cfg.llm.base_url, "https://api.deepseek.com")
            self.assertEqual(cfg.llm.api_key_env, "DEEPSEEK_API_KEY")
            self.assertEqual(set(cfg.llm.tiers), {"strong", "cheap", "fast"})
            self.assertEqual(cfg.llm.tiers["strong"].model, "deepseek-v4-pro")
            self.assertEqual(cfg.llm.tiers["cheap"].model, "deepseek-v4-flash")
            self.assertEqual(cfg.llm.tiers["fast"].model, "deepseek-v4-flash")
            self.assertTrue(cfg.llm.tiers["fast"].options["thinking"])
            self.assertFalse(hasattr(cfg.llm, "api_key"))
            generated = path.read_text(encoding="utf-8")
            self.assertIn("# Babel Configuration", generated)
            self.assertIn("  base_url: https://api.deepseek.com", generated)
            self.assertIn("  api_key_env: DEEPSEEK_API_KEY", generated)
            self.assertIn("  tiers:\n", generated)
            self.assertIn("output:\n", generated)
            self.assertTrue(cfg.output.mono)
            self.assertFalse(cfg.output.bilingual)
            self.assertEqual(cfg.output.bilingual_order, "target_first")
            self.assertFalse(cfg.output.bilingual_preserve_source_style)
            self.assertEqual(cfg.pipeline.align_retry_limit, 2)
            self.assertEqual(cfg.pipeline.rolling_context_segments, 6)
            self.assertTrue(cfg.pipeline.book_understanding)
            self.assertEqual(cfg.pipeline.prescan_concurrency, 4)
            self.assertEqual(cfg.pipeline.glossary_scope, "chapter")

    def test_load_never_overwrites_existing_config(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "config.yaml"
            path.write_text("language:\n  source: en\n  target: zh\n", encoding="utf-8")

            cfg = Config.load(str(path))

            self.assertEqual(cfg.source_lang, "en")
            self.assertEqual(
                path.read_text(encoding="utf-8"),
                "language:\n  source: en\n  target: zh\n",
            )

    def test_partial_config_uses_yaml_pipeline_defaults(self):
        """Missing pipeline fields must match defaults."""
        cfg = Config.from_dict({"pipeline": {"book_understanding": False}})

        self.assertFalse(cfg.pipeline.book_understanding)
        self.assertEqual(cfg.pipeline.align_retry_limit, 2)
        self.assertEqual(cfg.pipeline.rolling_context_segments, 6)
        self.assertEqual(cfg.pipeline.prescan_concurrency, 4)
        self.assertEqual(cfg.pipeline.glossary_scope, "chapter")

    def test_compatible_reasoning_style_is_loaded(self):
        cfg = Config.from_dict(
            {
                "llm": {
                    "provider": "openai-compatible",
                    "reasoning_style": "deepseek",
                }
            }
        )

        self.assertEqual(cfg.llm.reasoning_style, "deepseek")


if __name__ == "__main__":
    unittest.main()
