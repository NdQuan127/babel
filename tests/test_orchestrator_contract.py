"""Orchestrator façade contract tests using spy services."""

from __future__ import annotations

import unittest
from contextlib import contextmanager
from unittest.mock import MagicMock, Mock

from babel.config import Config
from babel.pipeline.orchestrator import Orchestrator


class _RecordingStore:
    """Fake run store recording lock scopes and events."""

    def __init__(self):
        self.lock_events: list[str] = []
        self.assemble_lock_events: list[str] = []
        self.events: list[tuple[str, dict]] = []

    @contextmanager
    def lock(self):
        self.lock_events.append("lock:enter")
        try:
            yield
        finally:
            self.lock_events.append("lock:exit")

    @contextmanager
    def assemble_lock(self):
        self.assemble_lock_events.append("assemble_lock:enter")
        try:
            yield
        finally:
            self.assemble_lock_events.append("assemble_lock:exit")

    def log_event(self, event, **payload):
        self.events.append((event, payload))

    def load_usage(self):
        return None

    def save_usage(self, data):
        self.events.append(("usage_saved", {"usage": data}))


class TestOrchestratorContract(unittest.TestCase):
    """Façade contract tests under spy services."""

    def _orchestrator(self):
        cfg = Config.from_dict(
            {
                "llm": {"provider": "fake"},
            }
        )
        orch = Orchestrator(cfg)
        orch._preparation = MagicMock()
        orch._translation = MagicMock()
        orch._assembly = MagicMock()
        return orch

    def _manifest(self):
        return {"chapters": [{"index": 0}, {"index": 1}]}

    def test_run_routes_prepare_then_translation_under_lock(self):
        orch = self._orchestrator()
        store = _RecordingStore()
        orch._preparation.prepare.return_value = store
        orch._preparation.activate.return_value = self._manifest()
        orch._preparation.ensure_understanding.return_value = "synopsis"
        orch._translation.run.return_value = store
        progress = Mock()

        result = orch.run("novel.txt", only_chapter=1, progress=progress)

        self.assertIs(result, store)
        orch._preparation.prepare.assert_called_once_with("novel.txt", progress=progress)
        orch._preparation.activate.assert_called_once_with(store)
        orch._preparation.ensure_understanding.assert_called_once_with(store, progress=progress)
        orch._translation.run.assert_called_once_with(
            store,
            book_synopsis="synopsis",
            only_chapter=1,
            progress=progress,
        )
        self.assertEqual(store.lock_events, ["lock:enter", "lock:exit"])

    def test_run_rejects_unknown_chapter_before_translation(self):
        orch = self._orchestrator()
        store = _RecordingStore()
        orch._preparation.prepare.return_value = store
        orch._preparation.activate.return_value = {"chapters": [{"index": 0}]}

        with self.assertRaisesRegex(ValueError, "Chapter index 7 does not exist"):
            orch.run("novel.txt", only_chapter=7)

        orch._preparation.ensure_understanding.assert_not_called()
        orch._translation.run.assert_not_called()

    def test_run_propagates_translation_exception_and_short_circuits(self):
        orch = self._orchestrator()
        store = _RecordingStore()
        orch._preparation.prepare.return_value = store
        orch._preparation.activate.return_value = self._manifest()
        orch._preparation.ensure_understanding.return_value = ""
        boom = RuntimeError("translation failure")

        orch._translation.run.side_effect = boom
        with self.assertRaises(RuntimeError) as ctx:
            orch.run("novel.txt")
        self.assertIs(ctx.exception, boom)
        orch._translation.run.assert_called_once()

    def test_run_assemble_uses_snapshot_fast_path_without_run_lock(self):
        orch = self._orchestrator()
        store = _RecordingStore()
        orch._preparation.locate_existing.return_value = store
        orch._assembly.assemble_snapshot.return_value = ["out.epub"]
        progress = Mock()

        result = orch.run_assemble(
            "novel.txt",
            out_format="epub",
            out_path="out.epub",
            progress=progress,
        )

        orch._preparation.locate_existing.assert_called_once_with("novel.txt", progress=progress)
        orch._assembly.assemble_snapshot.assert_called_once_with(
            store,
            input_path="novel.txt",
            progress=progress,
            out_format="epub",
            out_path="out.epub",
        )
        self.assertEqual(store.lock_events, [])
        self.assertEqual(store.assemble_lock_events, [])
        self.assertEqual(result["output"], "out.epub")
        self.assertEqual(result["outputs"], ["out.epub"])

    def test_run_steps_assemble_only_uses_snapshot_fast_path(self):
        orch = self._orchestrator()
        store = _RecordingStore()
        orch._preparation.locate_existing.return_value = store
        orch._assembly.assemble_snapshot.return_value = ["out.epub"]

        result = orch.run_steps("novel.txt", {"assemble"}, out_format="txt")

        orch._preparation.prepare.assert_not_called()
        orch._assembly.assemble_snapshot.assert_called_once_with(
            store,
            input_path="novel.txt",
            progress=None,
            out_format="txt",
            out_path=None,
        )
        self.assertEqual(result["output"], "out.epub")

    def test_full_pipeline_steps_order_and_result_assembly(self):
        orch = self._orchestrator()
        store = _RecordingStore()
        orch._preparation.prepare.return_value = store
        orch._preparation.activate.return_value = self._manifest()
        orch._preparation.ensure_understanding.return_value = ""
        orch._translation.run.return_value = store
        orch._assembly.assemble_live.return_value = ["out.epub"]

        calls: list[str] = []
        orch._assembly.assemble_live.side_effect = lambda *a, **k: (
            calls.append("assemble") or ["out.epub"]
        )
        orch._translation.run.side_effect = lambda *a, **k: calls.append("translate") or store

        result = orch.run_steps("novel.txt", {"translate", "assemble"})

        self.assertEqual(calls, ["translate", "assemble"])
        self.assertEqual(
            store.lock_events,
            ["lock:enter", "lock:exit", "lock:enter", "lock:exit"],
        )
        self.assertEqual(
            result,
            {
                "store": store,
                "output": "out.epub",
                "outputs": ["out.epub"],
            },
        )

    def test_run_all_requests_all_steps(self):
        orch = self._orchestrator()
        with unittest.mock.patch.object(orch, "run_steps", return_value={"sentinel": True}) as spy:
            result = orch.run_all("novel.txt")
        spy.assert_called_once()
        steps = spy.call_args.args[1]
        self.assertEqual(steps, {"translate", "assemble"})
        self.assertEqual(result, {"sentinel": True})

    def test_prepare_delegates_thinly(self):
        orch = self._orchestrator()
        store = _RecordingStore()
        orch._preparation.prepare.return_value = store
        progress = Mock()

        result = orch.prepare("novel.txt", progress=progress)

        self.assertIs(result, store)
        orch._preparation.prepare.assert_called_once_with("novel.txt", progress=progress)

    def test_facade_still_exposes_config_and_client(self):
        cfg = Config.from_dict({"llm": {"provider": "fake"}})
        orch = Orchestrator(cfg)
        self.assertIs(orch.config, cfg)
        self.assertIsNotNone(orch.client)


if __name__ == "__main__":
    unittest.main()
