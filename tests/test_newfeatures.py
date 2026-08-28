"""新功能测试（离线）：模型语言检测、标点规范化、术语 AI 审计统一、连续全流程。"""

from __future__ import annotations

import json
import os
import tempfile
import unittest
import zipfile

from tests.fake_llm import routing_handler
from tests.sample_data import write_sample_txt
from babel.agents.langprofile import honorific_rule
from babel.config import Config
from babel.llm.providers.fake import FakeClient
from babel.pipeline.orchestrator import Orchestrator
from babel.postprocess.punct import (
    normalize_segments,
    normalize_text,
    normalize_vi,
    normalize_vi_segments,
    normalize_zh,
    normalize_zh_segments,
)


class TestModelLanguageDetection(unittest.TestCase):
    def _cfg(self, state: str) -> Config:
        return Config.from_dict(
            {
                "language": {"source": "auto", "target": "zh"},
                "llm": {
                    "provider": "fake",
                    "tiers": {"strong": {"model": "p"}, "cheap": {"model": "f"}},
                },
                "pipeline": {"book_understanding": False},
                "paths": {"state_dir": state},
            }
        )

    def test_auto_uses_model_detection(self):
        with tempfile.TemporaryDirectory() as d:
            txt = os.path.join(d, "novel.txt")
            write_sample_txt(txt)
            cfg = self._cfg(os.path.join(d, "state"))

            def handler(messages, tier, json_mode):
                if "语言识别器" in messages[0]["content"]:
                    return json.dumps({"language": "russian"}, ensure_ascii=False)
                return routing_handler(messages, tier, json_mode)

            store = Orchestrator(cfg, client=FakeClient(handler=handler)).prepare(txt)
            self.assertEqual(cfg.source_lang, "ru")
            self.assertEqual(store.load_manifest()["source_lang"], "ru")

    def test_auto_detection_failure_requires_user_source(self):
        with tempfile.TemporaryDirectory() as d:
            txt = os.path.join(d, "novel.txt")
            write_sample_txt(txt)
            cfg = self._cfg(os.path.join(d, "state"))

            def handler(messages, tier, json_mode):
                if "语言识别器" in messages[0]["content"]:
                    return json.dumps({"language": ""}, ensure_ascii=False)
                return routing_handler(messages, tier, json_mode)

            with self.assertRaisesRegex(RuntimeError, "language.source"):
                Orchestrator(cfg, client=FakeClient(handler=handler)).prepare(txt)

    def test_explicit_same_source_and_target_stops_before_model_calls(self):
        with tempfile.TemporaryDirectory() as d:
            txt = os.path.join(d, "novel.txt")
            write_sample_txt(txt)
            cfg = Config.from_dict(
                {
                    "language": {"source": "ja", "target": "ja-JP"},
                    "llm": {"provider": "fake"},
                    "paths": {"state_dir": os.path.join(d, "state")},
                }
            )
            client = FakeClient(handler=routing_handler)

            with self.assertRaisesRegex(ValueError, r"Source and target languages are identical \(ja\)"):
                Orchestrator(cfg, client=client).prepare(txt)

            self.assertEqual(client.calls, [])

    def test_auto_detected_source_matching_target_stops_before_analysis(self):
        with tempfile.TemporaryDirectory() as d:
            txt = os.path.join(d, "novel.txt")
            write_sample_txt(txt)
            cfg = self._cfg(os.path.join(d, "state"))

            def handler(messages, tier, json_mode):
                if "语言识别器" in messages[0]["content"]:
                    return json.dumps({"language": "chinese"}, ensure_ascii=False)
                raise AssertionError("相同语言不应继续进入分析或翻译")

            with self.assertRaisesRegex(ValueError, r"Source and target languages are identical \(zh\)"):
                Orchestrator(cfg, client=FakeClient(handler=handler)).prepare(txt)


class TestPunct(unittest.TestCase):
    def test_japanese_quotes(self):
        self.assertEqual(normalize_zh("「你好」"), "“你好”")
        self.assertEqual(normalize_zh("『书名』"), "‘书名’")

    def test_halfwidth_to_full_in_cjk(self):
        self.assertEqual(normalize_zh("他说,真的吗?"), "他说，真的吗？")

    def test_no_harm_to_english_numbers(self):
        self.assertEqual(normalize_zh("9.11 vs 9.8"), "9.11 vs 9.8")
        self.assertEqual(normalize_zh("Mr.王"), "Mr.王")

    def test_ellipsis_and_dash(self):
        self.assertEqual(normalize_zh("等等...走了--他笑了"), "等等……走了——他笑了")

    def test_word_final_apostrophe_is_a_right_apostrophe(self):
        self.assertEqual(normalize_zh("James' book"), "James’ book")

    def test_quotes_are_paired_across_split_continuations(self):
        self.assertEqual(
            normalize_zh_segments(
                ['"第一段', '第二段"', '"下一句"'],
                [False, True, False],
            ),
            ["“第一段", "第二段”", "“下一句”"],
        )

    def test_unmatched_quote_does_not_leak_into_next_paragraph(self):
        self.assertEqual(
            normalize_zh_segments(
                ['"缺少右引号', '"新的完整对话"'],
                [False, False],
            ),
            ["“缺少右引号", "“新的完整对话”"],
        )

    def test_continuation_flags_must_align_with_texts(self):
        with self.assertRaisesRegex(ValueError, "same length"):
            normalize_zh_segments(["第一段"], [])

    def test_vietnamese_continuation_flags_must_align_with_texts(self):
        with self.assertRaisesRegex(ValueError, "same length"):
            normalize_vi_segments(["Đoạn một"], [])

    def test_vietnamese_cjk_and_foreign_quotes_conversion(self):
        self.assertEqual(normalize_vi("Hắn nói:「Ngươi là ai?」"), "Hắn nói: “Ngươi là ai?”")
        self.assertEqual(normalize_vi("Đọc cuốn『Tiểu Thuyết』này."), "Đọc cuốn ‘Tiểu Thuyết’ này.")
        self.assertEqual(normalize_vi("«Xin chào thế giới»"), "“Xin chào thế giới”")

    def test_vietnamese_cjk_fullwidth_punctuation_conversion(self):
        self.assertEqual(normalize_vi("Trời mưa，tôi ở nhà。"), "Trời mưa, tôi ở nhà.")
        self.assertEqual(normalize_vi("Thật sao！？Anh đi đâu vậy？"), "Thật sao!? Anh đi đâu vậy?")
        self.assertEqual(normalize_vi("Danh sách：táo、lê、cam；hết。"), "Danh sách: táo, lê, cam; hết.")

    def test_vietnamese_spacing_rules_and_preservation(self):
        self.assertEqual(
            normalize_vi("Chào bạn , tôi là Nam . Bạn khỏe không ?"),
            "Chào bạn, tôi là Nam. Bạn khỏe không?",
        )
        self.assertEqual(
            normalize_vi("Chào bạn,tôi là Nam.Bạn khỏe không?Tốt!"),
            "Chào bạn, tôi là Nam. Bạn khỏe không? Tốt!",
        )
        self.assertEqual(
            normalize_vi("Giá là 3.14 đô, tỷ lệ 1,500. Lúc 10:30 tại TP.HCM với Mr. Smith."),
            "Giá là 3.14 đô, tỷ lệ 1,500. Lúc 10:30 tại TP.HCM với Mr. Smith.",
        )
        self.assertEqual(
            normalize_vi("Anh ấy nói ( rất khẽ ) : “ Tôi không biết ! ”"),
            "Anh ấy nói (rất khẽ): “Tôi không biết!”",
        )
        self.assertEqual(
            normalize_vi("—— Ngươi... ngươi dám?"),
            "— Ngươi... ngươi dám?",
        )
        self.assertEqual(
            normalize_vi("It's John's book and d'Artagnan's sword."),
            "It’s John’s book and d’Artagnan’s sword.",
        )
        self.assertEqual(
            normalize_vi("— Chào anh, — cô nói, — hôm nay trời đẹp nhỉ?"),
            "— Chào anh, — cô nói, — hôm nay trời đẹp nhỉ?",
        )
        self.assertEqual(
            normalize_vi("“Hắn nói: ‘Hãy đợi đấy!’ rồi bỏ đi.”"),
            "“Hắn nói: ‘Hãy đợi đấy!’ rồi bỏ đi.”",
        )
        self.assertEqual(
            normalize_vi("Tôi... “Không thể nào!”"),
            "Tôi... “Không thể nào!”",
        )
        self.assertEqual(
            normalize_vi("Đoạn 1.\nĐoạn 2 (ghi chú  ) .\n— Lời thoại."),
            "Đoạn 1.\nĐoạn 2 (ghi chú).\n— Lời thoại.",
        )

    def test_vietnamese_quotes_paired_across_continuations(self):
        self.assertEqual(
            normalize_vi_segments(
                ['"Đoạn một chưa đóng', 'đoạn hai tiếp tục"', '"Câu mới"'],
                [False, True, False],
            ),
            ["“Đoạn một chưa đóng", "đoạn hai tiếp tục”", "“Câu mới”"],
        )

    def test_target_language_dispatcher(self):
        self.assertEqual(normalize_text("「你好」", "zh"), "“你好”")
        self.assertEqual(normalize_text("「Xin chào」", "vi"), "“Xin chào”")
        self.assertEqual(normalize_text("Hello, world!", "en"), "Hello, world!")

        self.assertEqual(
            normalize_segments(['"Đoạn một', 'đoạn hai"'], "vi", [False, True]),
            ["“Đoạn một", "đoạn hai”"],
        )

    def test_non_supported_target_does_not_enable_normalization(self):
        with tempfile.TemporaryDirectory() as directory:
            cfg = Config.from_dict(
                {
                    "language": {"source": "zh", "target": "en"},
                    "llm": {"provider": "fake"},
                    "paths": {"state_dir": os.path.join(directory, "state")},
                }
            )
            orchestrator = Orchestrator(cfg, client=FakeClient())

        self.assertFalse(orchestrator._runtime.punctuation_enabled())

    def test_vietnamese_target_enables_punctuation_normalization(self):
        with tempfile.TemporaryDirectory() as directory:
            cfg = Config.from_dict(
                {
                    "language": {"source": "ja", "target": "vi"},
                    "llm": {"provider": "fake"},
                    "paths": {"state_dir": os.path.join(directory, "state")},
                }
            )
            orchestrator = Orchestrator(cfg, client=FakeClient())

        self.assertTrue(orchestrator._runtime.punctuation_enabled())



class TestLanguageProfile(unittest.TestCase):
    def test_keep_style_requires_stable_honorific_choice(self):
        rule_zh = honorific_rule("keep_style", tgt="zh")
        self.assertIn("确定后同一关系全书沿用", rule_zh)
        self.assertNotIn("可酌情保留", rule_zh)

        rule_vi = honorific_rule("keep_style", tgt="vi")
        self.assertIn("toàn bộ tác phẩm", rule_vi)

    def test_vietnamese_labels_and_honorifics(self):
        from babel.agents import langprofile

        self.assertEqual(langprofile.label("ja", tgt="vi"), "Japanese")
        self.assertEqual(langprofile.label("zh", tgt="vi"), "Chinese")
        self.assertEqual(langprofile.label("en", tgt="vi"), "English")
        self.assertEqual(langprofile.label("ko", tgt="vi"), "Korean")
        self.assertEqual(langprofile.label("ja", tgt="zh"), "日文")

        rule_vi = langprofile.honorific_rule("keep_style", tgt="vi")
        self.assertIn("Tên-san, Tên-kun, Tên-chan", rule_vi)
        self.assertIn("Senpai", rule_vi)

    def test_vietnamese_translation_guidance_all_source_languages(self):
        from babel.agents import langprofile

        ja_vi = langprofile.translate_guidance("ja", tgt="vi")
        self.assertIn("Kính ngữ & Hậu tố xưng hô", ja_vi)
        self.assertIn("Watashi, Boku, Ore", ja_vi)
        self.assertIn("Furigana", ja_vi)

        zh_vi = langprofile.translate_guidance("zh", tgt="vi")
        self.assertIn("Tiên hiệp, Kiếm hiệp", zh_vi)
        self.assertIn("Hán-Việt", zh_vi)
        self.assertIn("Thành ngữ 4 chữ", zh_vi)

        en_vi = langprofile.translate_guidance("en", tgt="vi")
        self.assertIn("Đại từ nhân xưng", en_vi)
        self.assertIn("Tái cấu trúc câu", en_vi)
        self.assertIn("Tước hiệu phương Tây", en_vi)

        ko_vi = langprofile.translate_guidance("ko", tgt="vi")
        self.assertIn("Oppa, Hyung, Noona", ko_vi)
        self.assertIn("Hunter / Dungeon", ko_vi)

    def test_vietnamese_punct_and_term_guidance(self):
        from babel.agents import langprofile

        punct_vi = langprofile.punct_rule(tgt="vi")
        self.assertIn("ngoặc kép cong “ và ”", punct_vi)
        self.assertIn("3.14, 1,500", punct_vi)

        term_ja = langprofile.term_guidance("ja", tgt="vi")
        self.assertIn("kana", term_ja)

        term_zh = langprofile.term_guidance("zh", tgt="vi")
        self.assertIn("Hán-Việt", term_zh)


class TestRunAll(unittest.TestCase):
    def test_continuous_pipeline_outputs_epub(self):
        with tempfile.TemporaryDirectory() as d:
            txt = os.path.join(d, "novel.txt")
            write_sample_txt(txt)
            state = os.path.join(d, "state")
            cfg = Config.from_dict(
                {
                    "language": {"source": "auto", "target": "zh"},
                    "llm": {
                        "provider": "fake",
                        "tiers": {"strong": {"model": "p"}, "cheap": {"model": "f"}},
                    },
                    "pipeline": {
                        "review": True,
                        "polish": True,
                        "backtranslate_sample": 0.0,
                    },
                    "paths": {"state_dir": state},
                }
            )
            seen = []
            orch = Orchestrator(cfg, client=FakeClient(handler=routing_handler))
            result = orch.run_all(
                txt,
                progress=lambda done, total, label: seen.append((done, total)),
                out_format="epub",
            )
            self.assertTrue(result["output"].endswith(".epub"))
            self.assertTrue(zipfile.is_zipfile(result["output"]))
            # 进度回调被触发，且最终 done==total
            self.assertTrue(seen)
            self.assertEqual(seen[-1][0], seen[-1][1])
            # auto 通过模型检测把源语言定为 ja
            self.assertEqual(cfg.source_lang, "ja")
            with open(result["store"].event_log_path, "r", encoding="utf-8") as f:
                events = [json.loads(line) for line in f if line.strip()]
            event_names = [e["event"] for e in events]
            self.assertIn("run_initialized", event_names)
            self.assertIn("batch_translated", event_names)
            self.assertIn("report_saved", event_names)
            self.assertIn("assembled", event_names)
            translated = next(e for e in events if e["event"] == "batch_translated")
            self.assertTrue(translated["segments"])
            self.assertIn("source", translated["segments"][0])
            self.assertIn("target", translated["segments"][0])


if __name__ == "__main__":
    unittest.main()
