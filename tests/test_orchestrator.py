"""编排器端到端 + 断点续跑测试（离线 FakeClient）。"""

from __future__ import annotations

import json
import os
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tests.fake_llm import routing_handler
from tests.sample_data import write_sample_epub, write_sample_txt
from babel.config import Config
from babel.glossary.store import GlossaryStore
from babel.ingest.models import Chapter, Segment
from babel.llm.providers.fake import FakeClient
from babel.llm.usage import UsageSample
from babel.pipeline.annotations import AnnotationService
from babel.pipeline.context import RollingContext
from babel.pipeline.orchestrator import Orchestrator
from babel.pipeline.runstore import (
    STATUS_DONE,
    STATUS_PENDING,
    RunStore,
    slugify,
    source_sha256,
)
from babel.pipeline.translation import TranslationService, _BatchResult


def _is_translator(system: str) -> bool:
    s = (system or "").lower()
    return "literary translator" in s or "文学翻译" in system


def _is_extractor(system: str) -> bool:
    s = (system or "").lower()
    return "terminology and naming extractor" in s or "extractor" in s or ("术语" in system and "抽取器" in system)


def _is_calibrator(system: str) -> bool:
    s = (system or "").lower()
    return "glossary consistency calibrator" in s or "术语一致性校准器" in system


def _translated_para_count(calls) -> int:
    """统计送进翻译模型的源段总数（按编号行计）。"""
    n = 0
    for c in calls:
        if _is_translator(c["messages"][0]["content"]):
            n += len(re.findall(r"^\[(\d+)\]", c["messages"][-1]["content"], re.MULTILINE))
    return n


def _config(state_dir: str):
    return Config.from_dict(
        {
            "language": {"source": "ja", "target": "zh"},
            "llm": {
                "provider": "fake",
                "tiers": {"strong": {"model": "p"}, "cheap": {"model": "f"}},
            },
            "segment": {"max_chars_per_batch": 1800},
            "paths": {"state_dir": state_dir},
        }
    )


class TestOrchestrator(unittest.TestCase):
    def test_annotation_contexts_follow_continuation_offsets_and_deduplicate(self):
        segments = [
            Segment(
                index=0,
                source="abc",
                anchor="tn0_0",
                meta={
                    "epub_annotations": {
                        "version": 1,
                        "source_length": 6,
                        "items": [
                            {
                                "id": "point-boundary",
                                "mode": "point",
                                "source_start": 3,
                                "source_end": 3,
                                "source_text": "",
                                "marker_text": "1",
                                "target_key": "notes.xhtml#n1",
                                "relation": "noteref",
                            },
                            {
                                "id": "point-duplicate",
                                "mode": "point",
                                "source_start": 1,
                                "source_end": 1,
                                "source_text": "",
                                "marker_text": "1",
                                "target_key": "notes.xhtml#n1",
                                "relation": "noteref",
                            },
                            {
                                "id": "range-across-pieces",
                                "mode": "range",
                                "source_start": 2,
                                "source_end": 5,
                                "source_text": "cde",
                                "marker_text": "",
                                "target_key": "notes.xhtml#n2",
                                "relation": "noteref",
                            },
                            {
                                "id": "ordinary-link",
                                "mode": "range",
                                "source_start": 0,
                                "source_end": 3,
                                "source_text": "abc",
                                "marker_text": "",
                                "target_key": "chapter.xhtml#part-2",
                                "relation": "internal_link",
                            },
                        ],
                    }
                },
            ),
            Segment(index=1, source="def", cont=True),
        ]
        registry = {
            "version": 1,
            "contexts": {
                "notes.xhtml#n1": {"source_blocks": ["First note."]},
                "notes.xhtml#n2": {"source_blocks": ["Second", "note."]},
                "chapter.xhtml#part-2": {"source_blocks": ["Not a note."]},
            },
        }

        contexts = AnnotationService.annotation_contexts_for_segments(segments, registry)

        self.assertEqual(
            [item["target_key"] for item in contexts[0]],
            ["notes.xhtml#n1", "notes.xhtml#n2"],
        )
        self.assertEqual(
            [item["target_key"] for item in contexts[1]],
            ["notes.xhtml#n2"],
        )
        self.assertEqual(contexts[0][1]["source"], "Second\n\nnote.")

    def test_annotation_context_points_cover_logical_ends_and_reject_stale_length(self):
        metadata = {
            "version": 1,
            "source_length": 4,
            "items": [
                {
                    "id": "at-start",
                    "mode": "point",
                    "source_start": 0,
                    "source_end": 0,
                    "target_key": "notes.xhtml#start",
                    "relation": "noteref",
                },
                {
                    "id": "at-end",
                    "mode": "point",
                    "source_start": 4,
                    "source_end": 4,
                    "target_key": "notes.xhtml#end",
                    "relation": "noteref",
                },
            ],
        }
        segments = [
            Segment(
                index=0,
                source="ab",
                anchor="tn0_0",
                meta={"epub_annotations": metadata},
            ),
            Segment(index=1, source="cd", cont=True),
        ]
        registry = {
            "version": 1,
            "contexts": {
                "notes.xhtml#start": {"source_blocks": ["Start note"]},
                "notes.xhtml#end": {"source_blocks": ["End note"]},
            },
        }

        contexts = AnnotationService.annotation_contexts_for_segments(segments, registry)

        self.assertEqual(
            [[item["target_key"] for item in piece] for piece in contexts],
            [["notes.xhtml#start"], ["notes.xhtml#end"]],
        )
        metadata["source_length"] = 5
        self.assertEqual(
            AnnotationService.annotation_contexts_for_segments(segments, registry),
            [[], []],
        )

    def test_resume_batch_from_continuation_receives_absolute_annotation_slice(self):
        with tempfile.TemporaryDirectory() as directory:
            cfg = _config(os.path.join(directory, "state"))
            cfg.segment.max_chars_per_batch = 6
            chapter = Chapter(
                index=0,
                segments=[
                    Segment(
                        index=0,
                        source="aa",
                        target="既译",
                        anchor="tn0_0",
                        meta={
                            "epub_annotations": {
                                "version": 1,
                                "source_length": 6,
                                "items": [
                                    {
                                        "id": "second-piece",
                                        "mode": "point",
                                        "source_start": 3,
                                        "source_end": 3,
                                        "target_key": "notes.xhtml#n2",
                                        "relation": "noteref",
                                    },
                                    {
                                        "id": "third-piece",
                                        "mode": "point",
                                        "source_start": 5,
                                        "source_end": 5,
                                        "target_key": "notes.xhtml#n3",
                                        "relation": "noteref",
                                    },
                                ],
                            }
                        },
                    ),
                    Segment(index=1, source="bb", cont=True),
                    Segment(index=2, source="cc", cont=True),
                ],
            )
            registry = {
                "version": 1,
                "contexts": {
                    "notes.xhtml#n2": {"source_blocks": ["Note two"]},
                    "notes.xhtml#n3": {"source_blocks": ["Note three"]},
                },
            }
            store = RunStore(os.path.join(directory, "state", "book"))
            store.save_chapter(chapter)
            store.save_manifest(
                {
                    "title": "Book",
                    "fmt": "epub",
                    "source_lang": "en",
                    "target_lang": "zh",
                    "chapters": [{"index": 0, "title": "", "status": "pending"}],
                }
            )
            glossary = GlossaryStore(store.glossary_path)
            orch = Orchestrator(cfg, client=FakeClient(handler=routing_handler))
            captured: list[list[list[dict[str, str]]]] = []

            def process(batch, *args, annotation_contexts=None, **kwargs):
                captured.append(annotation_contexts or [])
                return _BatchResult(targets=[f"译{segment.source}" for segment in batch])

            try:
                with (
                    patch.object(orch._translation, "process_batch", side_effect=process),
                    patch.object(
                        orch._translation,
                        "extract_batch_glossary",
                        return_value={
                            "inserted": 0,
                            "conflict": 0,
                            "unchanged": 0,
                            "updated": 0,
                        },
                    ),
                    patch.object(
                        orch._runtime.extractor,
                        "extract_and_store",
                        return_value={
                            "inserted": 0,
                            "conflict": 0,
                            "unchanged": 0,
                            "updated": 0,
                        },
                    ),
                ):
                    orch._translation.translate_chapter(
                        0,
                        store,
                        glossary,
                        RollingContext(),
                        "",
                        translation_history={},
                        source_corpus="aabbcc",
                        annotation_context_registry=registry,
                    )
            finally:
                glossary.close()

            self.assertEqual(
                captured,
                [
                    [
                        [{"target_key": "notes.xhtml#n2", "source": "Note two"}],
                        [{"target_key": "notes.xhtml#n3", "source": "Note three"}],
                    ]
                ],
            )

    def test_prepare_retries_after_analysis_failure(self):
        with tempfile.TemporaryDirectory() as d:
            txt = os.path.join(d, "novel.txt")
            write_sample_txt(txt)
            cfg = _config(os.path.join(d, "state"))

            def fail_analysis(messages, tier, json_mode):
                raise RuntimeError("temporary model failure")

            with self.assertRaisesRegex(RuntimeError, "temporary model failure"):
                Orchestrator(cfg, client=FakeClient(handler=fail_analysis)).prepare(txt)

            run_dirs = [os.path.join(cfg.state_dir, name) for name in os.listdir(cfg.state_dir)]
            self.assertEqual(len(run_dirs), 1)
            self.assertFalse(os.path.isfile(os.path.join(run_dirs[0], "manifest.json")))

            store = Orchestrator(cfg, client=FakeClient(handler=routing_handler)).prepare(txt)
            self.assertTrue(store.exists())
            self.assertTrue(store.load_manifest()["initialized"])
            self.assertIsNotNone(store.load_analysis())

    def test_full_run_and_resume(self):
        with tempfile.TemporaryDirectory() as d:
            txt = os.path.join(d, "novel.txt")
            write_sample_txt(txt)
            state = os.path.join(d, "state")
            cfg = _config(state)

            client = FakeClient(handler=routing_handler)
            orch = Orchestrator(cfg, client=client)
            store = orch.run(txt)

            # 全部章节标记 done
            m = store.load_manifest()
            self.assertEqual(len(m["chapters"]), 2)
            self.assertTrue(all(c["status"] == STATUS_DONE for c in m["chapters"]))

            # 每段都有译文（润色后为 "润{i}"）
            ch0 = store.load_chapter(0)
            self.assertTrue(all(s.target for s in ch0.text_segments))

            # 术语抽取写入了「堀北」；分析器种入了「绫小路」
            from babel.glossary.store import GlossaryStore

            g = GlossaryStore(store.glossary_path)
            self.assertIsNotNone(g.get_term("綾小路"))
            self.assertIsNotNone(g.get_term("堀北"))
            g.close()

            # ── 续跑：所有章已 done，不应再产生翻译调用 ──
            client2 = FakeClient(handler=routing_handler)
            orch2 = Orchestrator(cfg, client=client2)
            orch2.run(txt)  # resume 语义
            translate_calls = [
                c for c in client2.calls if _is_translator(c["messages"][0]["content"])
            ]
            self.assertEqual(len(translate_calls), 0)

    def test_resume_after_partial(self):
        with tempfile.TemporaryDirectory() as d:
            txt = os.path.join(d, "novel.txt")
            write_sample_txt(txt)
            state = os.path.join(d, "state")
            cfg = _config(state)

            client = FakeClient(handler=routing_handler)
            orch = Orchestrator(cfg, client=client)
            # 只翻第 0 章
            store = orch.run(txt, only_chapter=0)
            m = store.load_manifest()
            self.assertEqual(m["chapters"][0]["status"], STATUS_DONE)
            self.assertNotEqual(m["chapters"][1]["status"], STATUS_DONE)

            # 续跑应只补翻第 1 章
            client2 = FakeClient(handler=routing_handler)
            orch2 = Orchestrator(cfg, client=client2)
            chapter_indices = [chapter["index"] for chapter in m["chapters"]]
            expected_total, expected_done = orch2._translation.progress_counts(
                store, chapter_indices
            )
            progress_events: list[tuple[int, int, str]] = []
            store2 = orch2.run(
                txt,
                progress=lambda done, total, label: progress_events.append((done, total, label)),
            )
            m2 = store2.load_manifest()
            self.assertTrue(all(c["status"] == STATUS_DONE for c in m2["chapters"]))
            chapter_label = TranslationService.chapter_progress_label(
                store.load_chapter(1).title, 1
            )
            first_chapter_progress = next(
                event for event in progress_events if event[2] == chapter_label
            )
            self.assertEqual(
                first_chapter_progress,
                (expected_done, expected_total, chapter_label),
            )


class TestSegmentLevelResume(unittest.TestCase):
    def _tr_handler(self, tag):
        """返回带标记的翻译 handler（译文形如 {tag}译{i}），其余走默认路由。"""

        def handler(messages, tier, json_mode):
            if _is_translator(messages[0]["content"]):
                n = len(re.findall(r"^\[(\d+)\]", messages[-1]["content"], re.MULTILINE))
                return json.dumps(
                    {"translations": [f"{tag}译{i}" for i in range(n)]},
                    ensure_ascii=False,
                )
            return routing_handler(messages, tier, json_mode)

        return handler

    def test_resume_skips_done_segments_keeps_their_text(self):
        """中断后续跑：已译完的段原样保留、不重翻；只补译未完成的段。"""
        with tempfile.TemporaryDirectory() as d:
            txt = os.path.join(d, "novel.txt")
            write_sample_txt(txt)
            cfg = _config(os.path.join(d, "state"))
            cfg.segment.max_chars_per_batch = 8  # 每段≈独立批，便于精确续跑

            # 第一次：用 R1 译完第 0 章
            c1 = FakeClient(handler=self._tr_handler("R1"))
            store = Orchestrator(cfg, client=c1).run(txt, only_chapter=0)
            ch = store.load_chapter(0)
            self.assertTrue(all(s.target and s.target.startswith("R1") for s in ch.text_segments))

            # 模拟中断：清空最后一段译文、章状态改回 pending
            ch.segments[-1].target = ""
            store.save_chapter(ch)
            store.set_chapter_status(0, STATUS_PENDING)

            # 第二次：用 R2 续跑——只应补译被清空的那 1 段
            c2 = FakeClient(handler=self._tr_handler("R2"))
            Orchestrator(cfg, client=c2).run(txt, only_chapter=0)
            self.assertEqual(_translated_para_count(c2.calls), 1)  # 仅 1 段被重翻

            ch2 = store.load_chapter(0)
            # 之前已译的段仍是 R1（未被跨位置复用、也未重翻），补译段是 R2
            first_target = ch2.text_segments[0].target
            last_target = ch2.text_segments[-1].target
            self.assertIsNotNone(first_target)
            self.assertIsNotNone(last_target)
            assert first_target is not None
            assert last_target is not None
            self.assertTrue(first_target.startswith("R1"))
            self.assertTrue(last_target.startswith("R2"))

    def test_resume_splits_mixed_batch_after_budget_change(self):
        """大批次内只缺一段时，也不能覆盖同批已有译文。"""
        with tempfile.TemporaryDirectory() as d:
            txt = os.path.join(d, "novel.txt")
            write_sample_txt(txt)
            cfg = _config(os.path.join(d, "state"))
            cfg.segment.max_chars_per_batch = 100_000

            first_client = FakeClient(handler=self._tr_handler("R1"))
            store = Orchestrator(cfg, client=first_client).run(txt, only_chapter=0)
            chapter = store.load_chapter(0)
            chapter.text_segments[-1].target = ""
            store.save_chapter(chapter)
            store.set_chapter_status(0, STATUS_PENDING)

            # 改变预算后，新分批仍可能把已完成段与空段放在一起。
            cfg.segment.max_chars_per_batch = 50_000
            second_client = FakeClient(handler=self._tr_handler("R2"))
            Orchestrator(cfg, client=second_client).run(txt, only_chapter=0)

            self.assertEqual(_translated_para_count(second_client.calls), 1)
            resumed = store.load_chapter(0).text_segments
            self.assertTrue(
                all((segment.target or "").startswith("R1") for segment in resumed[:-1])
            )
            self.assertTrue((resumed[-1].target or "").startswith("R2"))

    def test_resume_skips_do_not_refresh_term_snapshot_each_batch(self):
        """续跑纯 skip 不反复刷术语快照；缺 checkpoint 时仍补抽并在真译前刷新。"""
        with tempfile.TemporaryDirectory() as d:
            txt = os.path.join(d, "novel.txt")
            write_sample_txt(txt)
            cfg = _config(os.path.join(d, "state"))
            cfg.pipeline.book_understanding = False
            cfg.segment.max_chars_per_batch = 8

            store = Orchestrator(cfg, client=FakeClient(handler=self._tr_handler("R1"))).run(
                txt, only_chapter=0
            )
            chapter = store.load_chapter(0)
            segments = chapter.text_segments
            self.assertGreater(len(segments), 2)
            # 中断：末段待补译；首批术语 checkpoint 丢失（events 截断），其余已译批 checkpoint 仍在。
            segments[-1].target = ""
            store.save_chapter(chapter)
            store.set_chapter_status(0, STATUS_PENDING)
            first_key = store.batch_glossary_key(0, 1)
            self.assertIn(first_key, store.completed_batch_glossary_keys(0))
            kept_lines: list[str] = []
            for line in Path(store.event_log_path).read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                event = json.loads(line)
                if (
                    event.get("event") == "batch_glossary_extracted"
                    and event.get("chapter") == 0
                    and event.get("start_index") == 0
                    and event.get("count") == 1
                ):
                    continue
                kept_lines.append(line)
            Path(store.event_log_path).write_text("\n".join(kept_lines) + "\n", encoding="utf-8")
            store._batch_glossary_event_cache = None
            self.assertNotIn(first_key, store.completed_batch_glossary_keys(0))

            snapshot_calls = {"n": 0}
            extract_batch_calls = {"n": 0}
            orch = Orchestrator(cfg, client=FakeClient(handler=self._tr_handler("R2")))
            real_snapshot = orch._translation.chapter_term_snapshot
            real_extract = orch._translation.extract_batch_glossary

            def counting_snapshot(glossary, text_segs):
                snapshot_calls["n"] += 1
                return real_snapshot(glossary, text_segs)

            def counting_extract(*args, **kwargs):
                extract_batch_calls["n"] += 1
                return real_extract(*args, **kwargs)

            with (
                patch.object(
                    orch._translation,
                    "chapter_term_snapshot",
                    side_effect=counting_snapshot,
                ),
                patch.object(
                    orch._translation,
                    "extract_batch_glossary",
                    side_effect=counting_extract,
                ),
            ):
                orch.run(txt, only_chapter=0)

            # skip 首批缺 checkpoint → 补抽 1；真译末批后再抽 1（章末 chapter extract 不经此方法）。
            self.assertEqual(extract_batch_calls["n"], 2)
            # 章首 1 + 补抽后首次真译前惰性刷新 1；中间有 checkpoint 的 skip 不刷。
            self.assertEqual(snapshot_calls["n"], 2)
            resumed = store.load_chapter(0).text_segments
            self.assertTrue((resumed[-1].target or "").startswith("R2"))
            self.assertTrue(
                all((segment.target or "").startswith("R1") for segment in resumed[:-1])
            )


class TestBookUnderstanding(unittest.TestCase):
    def _translate_user(self, calls) -> str:
        """返回最后一次翻译调用送进模型的 user 文本。"""
        for c in reversed(calls):
            if _is_translator(c["messages"][0]["content"]):
                return c["messages"][-1]["content"]
        return ""

    def test_prepass_builds_and_injects(self):
        """预扫产出逐章梗概+全书概览，并注入翻译 prompt。"""
        with tempfile.TemporaryDirectory() as d:
            txt = os.path.join(d, "novel.txt")
            write_sample_txt(txt)
            cfg = _config(os.path.join(d, "state"))

            client = FakeClient(handler=routing_handler)
            store = Orchestrator(cfg, client=client).run(txt)

            # 逐章梗概落盘到 chapter.meta
            self.assertTrue(store.load_chapter(0).meta.get("source_digest"))
            # 全书概览落盘到 analysis
            self.assertTrue((store.load_analysis() or {}).get("book_synopsis"))

            # 翻译 prompt 注入了全书概览 / 本章梗概块（且非「（无）」占位）
            user = self._translate_user(client.calls)
            self.assertIn("[Book Synopsis]", user)
            self.assertIn("[Chapter Digest]", user)
            self.assertIn("Tóm tắt toàn sách", user)  # fake 概览正文
            self.assertIn("Tóm tắt chương", user)  # fake 逐章梗概正文

    def test_prepare_for_translation_builds_understanding_without_targets(self):
        """准备模式落盘分析、初始术语和全书概览，但不翻译正文。"""
        with tempfile.TemporaryDirectory() as d:
            txt = os.path.join(d, "novel.txt")
            write_sample_txt(txt)
            cfg = _config(os.path.join(d, "state"))
            client = FakeClient(handler=routing_handler)

            store = Orchestrator(
                cfg,
                client=client,
            ).prepare_for_translation(txt)

            manifest = store.load_manifest()
            self.assertTrue(store.load_analysis())
            self.assertTrue((store.load_analysis() or {}).get("book_synopsis"))
            glossary = GlossaryStore(store.glossary_path)
            try:
                self.assertGreater(glossary.stats()["terms"], 0)
            finally:
                glossary.close()
            for item in manifest["chapters"]:
                chapter = store.load_chapter(item["index"])
                self.assertTrue(chapter.meta.get("source_digest"))
                self.assertTrue(all(segment.target is None for segment in chapter.segments))
            translate_calls = [
                call for call in client.calls if _is_translator(call["messages"][0]["content"])
            ]
            self.assertEqual(translate_calls, [])

    def test_prescan_parallel(self):
        """并行预扫：多线程 digest 后各章梗概按章序落盘，翻译注入正常。"""
        with tempfile.TemporaryDirectory() as d:
            txt = os.path.join(d, "novel.txt")
            write_sample_txt(txt)
            cfg = _config(os.path.join(d, "state"))
            cfg.pipeline.prescan_concurrency = 3

            client = FakeClient(handler=routing_handler)
            store = Orchestrator(cfg, client=client).run(txt)

            m = store.load_manifest()
            for c in m["chapters"]:
                self.assertTrue(store.load_chapter(c["index"]).meta.get("source_digest"))
            self.assertTrue((store.load_analysis() or {}).get("book_synopsis"))
            user = self._translate_user(client.calls)
            self.assertIn("[Chapter Digest]", user)

    def test_resume_skips_prepass(self):
        """续跑：梗概/概览已落盘，不再产生预扫调用。"""
        with tempfile.TemporaryDirectory() as d:
            txt = os.path.join(d, "novel.txt")
            write_sample_txt(txt)
            cfg = _config(os.path.join(d, "state"))
            Orchestrator(cfg, client=FakeClient(handler=routing_handler)).run(txt)

            c2 = FakeClient(handler=routing_handler)
            Orchestrator(cfg, client=c2).run(txt)
            prepass = [
                c
                for c in c2.calls
                if "chapter summarizer" in c["messages"][0]["content"].lower()
                or "梗概员" in c["messages"][0]["content"]
                or "full-book synopsis" in c["messages"][0]["content"].lower()
                or "概览员" in c["messages"][0]["content"]
            ]
            self.assertEqual(len(prepass), 0)

    def test_toggle_off(self):
        """关闭 book_understanding：不预扫，prompt 用「（无）」占位。"""
        with tempfile.TemporaryDirectory() as d:
            txt = os.path.join(d, "novel.txt")
            write_sample_txt(txt)
            cfg = _config(os.path.join(d, "state"))
            cfg.pipeline.book_understanding = False

            client = FakeClient(handler=routing_handler)
            store = Orchestrator(cfg, client=client).run(txt)

            self.assertFalse(store.load_chapter(0).meta.get("source_digest"))
            self.assertFalse((store.load_analysis() or {}).get("book_synopsis"))
            prepass = [
                c
                for c in client.calls
                if "chapter summarizer" in c["messages"][0]["content"].lower()
                or "梗概员" in c["messages"][0]["content"]
                or "full-book synopsis" in c["messages"][0]["content"].lower()
                or "概览员" in c["messages"][0]["content"]
            ]
            self.assertEqual(len(prepass), 0)


class TestRunSteps(unittest.TestCase):
    def test_subset_only_assemble(self):
        """run_steps 步骤子集：仅回填时不应再产生翻译调用（幂等）。"""
        with tempfile.TemporaryDirectory() as d:
            txt = os.path.join(d, "novel.txt")
            write_sample_txt(txt)
            cfg = _config(os.path.join(d, "state"))
            orch = Orchestrator(cfg, client=FakeClient(handler=routing_handler))
            orch.run_steps(txt, {"translate"})
            # 仅回填，不应再翻译
            client2 = FakeClient(handler=routing_handler)
            res = Orchestrator(cfg, client=client2).run_steps(txt, {"assemble"})
            self.assertTrue(res["output"].endswith(".epub"))
            self.assertTrue(os.path.isfile(res["output"]))
            translate_calls = [
                c for c in client2.calls if _is_translator(c["messages"][0]["content"])
            ]
            self.assertEqual(len(translate_calls), 0)


class TestStyleAnalysis(unittest.TestCase):
    def test_style_brief_new_fields(self):
        """style_brief 渲染新风格维度；旧 analysis（缺新字段）不报错不输出。"""
        from babel.agents.analyzer import Analyzer
        from babel.llm.providers.fake import FakeClient as FC

        cfg = _config("state")
        ana = Analyzer(FC(), cfg)
        brief = ana.style_brief(
            {
                "genre": "校园",
                "pacing": "短句为主",
                "register": "口语",
                "dialogue_style": "语气词丰富",
                "narration": "第一人称",
            }
        )
        self.assertIn("Pacing: 短句为主", brief)
        self.assertIn("Register: 口语", brief)
        self.assertIn("Dialogue Style: 语气词丰富", brief)
        self.assertIn("Narration: 第一人称", brief)
        # 旧格式：只有老字段
        old = ana.style_brief({"genre": "校园", "tone": "冷峻"})
        self.assertIn("Genre: 校园", old)
        self.assertNotIn("Pacing", old)


class TestGlossaryScope(unittest.TestCase):
    def _run_with_terms(self, d, scope):
        from babel.glossary.store import GlossaryStore, GlossaryTerm

        txt = os.path.join(d, "novel.txt")
        write_sample_txt(txt)
        cfg = _config(os.path.join(d, "state"))
        cfg.pipeline.glossary_scope = scope

        orch = Orchestrator(cfg, client=FakeClient(handler=routing_handler))
        store = orch.prepare(txt)
        g = GlossaryStore(store.glossary_path)
        # ①Outside character ②Irrelevant term (neither source nor alias in text) ③Alias present in text
        g.upsert_term(GlossaryTerm(source="外部人物X", target="外部译名", type="person"))
        g.upsert_term(GlossaryTerm(source="無関係用語", target="无关术语", type="term"))
        g.upsert_term(
            GlossaryTerm(source="ホリキタ", target="堀北译名", aliases=["堀北"], type="term")
        )
        g.close()

        client = FakeClient(handler=routing_handler)
        Orchestrator(cfg, client=client).run(txt)
        return [
            "\n".join(m["content"] for m in c["messages"])
            for c in client.calls
            if _is_translator(c["messages"][0]["content"])
        ]

    def test_chapter_scope_prunes(self):
        """chapter: prune terms not in text, keep terms where alias matches."""
        with tempfile.TemporaryDirectory() as d:
            translate_prompts = self._run_with_terms(d, "chapter")
            self.assertTrue(translate_prompts)
            for p in translate_prompts:
                self.assertNotIn("外部人物X", p)
                self.assertNotIn("無関係用語", p)
                self.assertIn("ホリキタ", p)

    def test_full_scope_keeps_all(self):
        with tempfile.TemporaryDirectory() as d:
            translate_prompts = self._run_with_terms(d, "full")
            self.assertTrue(translate_prompts)
            for p in translate_prompts:
                self.assertIn("外部人物X", p)
                self.assertIn("無関係用語", p)
                self.assertIn("ホリキタ", p)

    def test_batch_glossary_refreshes_following_prompts(self):
        """Glossary extraction updates subsequent prompts immediately."""

        def handler(messages, tier, json_mode):
            system = messages[0]["content"]
            user = messages[-1]["content"]
            if _is_translator(system):
                n = len(re.findall(r"^\[(\d+)\]", user, re.MULTILINE))
                return json.dumps(
                    {"translations": ["Xiaofan" for _ in range(n)]}, ensure_ascii=False
                )
            if (
                _is_extractor(system)
                and "Kaho-chan" in user
                and "Xiaofan" in user
            ):
                return json.dumps(
                    {
                        "terms": [
                            {
                                "source": "Kaho-chan",
                                "target": "Xiaofan",
                                "type": "honorific",
                                "aliases": ["Kaho"],
                                "note": "affectionate",
                            }
                        ]
                    },
                    ensure_ascii=False,
                )
            return routing_handler(messages, tier, json_mode)

        with tempfile.TemporaryDirectory() as d:
            txt = os.path.join(d, "novel.txt")
            with open(txt, "w", encoding="utf-8") as f:
                f.write(
                    "# Chapter 1\n\n「Kaho-chan」, said the mother.\n\nKaho-chan looked out the window.\n"
                )
            cfg = _config(os.path.join(d, "state"))
            cfg.pipeline.book_understanding = False
            cfg.segment.max_chars_per_batch = 10

            client = FakeClient(handler=handler)
            Orchestrator(cfg, client=client).run(txt)

            translate_prompts = [
                "\n".join(m["content"] for m in c["messages"])
                for c in client.calls
                if _is_translator(c["messages"][0]["content"])
            ]
            self.assertGreaterEqual(len(translate_prompts), 3)
            self.assertIn("Kaho-chan -> Xiaofan", translate_prompts[-1])

    def test_resume_recovers_batch_glossary_checkpoints_from_events(self):
        """Resume reuses extraction events, avoiding redundant calls."""
        with tempfile.TemporaryDirectory() as d:
            txt = os.path.join(d, "novel.txt")
            write_sample_txt(txt)
            cfg = _config(os.path.join(d, "state"))
            cfg.pipeline.book_understanding = False
            cfg.segment.max_chars_per_batch = 8

            store = Orchestrator(cfg, client=FakeClient(handler=routing_handler)).run(
                txt, only_chapter=0
            )
            checkpoints = store.completed_batch_glossary_keys(0)
            self.assertGreater(len(checkpoints), 1)

            # 章已完成但状态被恢复为 pending：续跑应从事件日志识别已抽取批次。
            store.set_chapter_status(0, STATUS_PENDING)

            labels: list[str] = []
            glossary_labels: list[str] = []

            def handler(messages, tier, json_mode):
                system = messages[0]["content"]
                if _is_extractor(system):
                    glossary_labels.append(labels[-1])
                return routing_handler(messages, tier, json_mode)

            client = FakeClient(handler=handler)
            Orchestrator(cfg, client=client).run(
                txt,
                only_chapter=0,
                progress=lambda _done, _total, label: labels.append(label),
            )

            glossary_calls = [
                call
                for call in client.calls
                if _is_extractor(call["messages"][0]["content"])
            ]
            # All translated batches skipped; no redundant extraction calls made.
            self.assertEqual(len(glossary_calls), 0)

class TestTierRouting(unittest.TestCase):
    def test_task_tiers(self):
        with tempfile.TemporaryDirectory() as d:
            txt = os.path.join(d, "novel.txt")
            write_sample_txt(txt)
            cfg = _config(os.path.join(d, "state"))

            client = FakeClient(handler=routing_handler)
            orch = Orchestrator(cfg, client=client)
            orch.run(txt)

            expect = {
                "chapter summarizer": "fast",
                "full-book synopsis synthesizer": "fast",
                "terminology and naming extractor": "fast",
                "literary translator": "strong",
            }
            seen = set()
            for c in client.calls:
                system = c["messages"][0]["content"].lower()
                for marker, tier in expect.items():
                    if marker in system:
                        self.assertEqual(c["tier"], tier, f"{marker} should use {tier}")
                        seen.add(marker)
            self.assertTrue(len(seen) >= 3, f"Observed calls: {seen}")


class TestProgressLabels(unittest.TestCase):
    def test_progress_label_prefers_real_title(self):
        self.assertEqual(TranslationService.chapter_progress_label("引言", 0), "引言")
        self.assertEqual(TranslationService.chapter_progress_label("第一章", 1), "第一章")
        self.assertEqual(TranslationService.chapter_progress_label("", 1), "Chapter 2")

    def test_progress_covers_preparation_and_output_stages(self):
        with tempfile.TemporaryDirectory() as d:
            txt = os.path.join(d, "novel.txt")
            write_sample_txt(txt)
            cfg = _config(os.path.join(d, "state"))
            events: list[tuple[int, int, str]] = []
            orch = Orchestrator(cfg, client=FakeClient(handler=routing_handler))

            orch.run_steps(
                txt,
                {"translate", "assemble"},
                progress=lambda done, total, label: events.append((done, total, label)),
            )

            labels = [label for _, _, label in events]
            expected = [
                "Parsing document...",
                "Analyzing style and characters...",
                "Pre-scanning chapter digests",
                "Generating book synopsis...",
                "Translating chapter titles...",
                "Translation complete",
                "Assembling outputs...",
            ]
            positions = [labels.index(label) for label in expected]
            self.assertEqual(positions, sorted(positions), labels)
            self.assertIn((0, 0, "Generating book synopsis..."), events)


class TestLocateExistingStore(unittest.TestCase):
    def test_epub_locate_uses_peek_title_without_load_document(self):
        """EPUB 定位既有 state 只读 OPF 书名，不得再全本 load_document（避免双重 annotate）。"""
        with tempfile.TemporaryDirectory() as directory:
            epub = os.path.join(directory, "sample.epub")
            write_sample_epub(epub)
            digest = source_sha256(epub)
            # write_sample_epub OPF 书名「サンプル小説」；与 prepare 使用同一 slug 规则
            store = RunStore(
                os.path.join(directory, "state", slugify("サンプル小説")),
            )
            store.save_manifest(
                {
                    "title": "サンプル小説",
                    "fmt": "epub",
                    "source_path": epub,
                    "source_sha256": digest,
                    "source_lang": "ja",
                    "target_lang": "zh",
                    "chapters": [],
                }
            )
            cfg = _config(os.path.join(directory, "state"))
            orch = Orchestrator(cfg, client=FakeClient())

            with patch(
                "babel.pipeline.preparation.load_document",
                side_effect=AssertionError("locate 不应调用 load_document"),
            ):
                located = orch._preparation.locate_existing(epub)

            self.assertEqual(located.run_dir, store.run_dir)
            self.assertTrue(located.exists())


if __name__ == "__main__":
    unittest.main()
