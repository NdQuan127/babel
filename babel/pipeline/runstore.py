"""Runtime persistence: supports breakpoint resumption.

Directory layout (state_dir/<book-slug>/):
  manifest.json             Book metadata + per-chapter status
  chapters/ch{n}.json       Chapters (Segments containing source/target)
  source/                   Input preprocessing cache (e.g. HTML from PDF conversion)
  annotation_contexts.json  Deduplicated source context index for EPUB annotations
  context.json              Rolling context (synopsis + trailing context)
  analysis.json             Global style analysis results
  usage.json                Cumulative LLM token usage across translate/resume runs
  run_metrics/              Independent duration, usage, and version ledger per top-level run
  glossary.db               Terminology database + translation conflict records
  report.json               Translation quality report
  events.jsonl              Append-only event / rewrite / translation result log
  reviews/                  Official results and round records of read-only whole-book reviews
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime
from typing import Any

from ..ingest.models import Chapter, Document

STATUS_PENDING = "pending"
STATUS_DONE = "done"


def slugify(name: str) -> str:
    """Convert book title into a stable directory-safe slug."""
    s = re.sub(r"[^\w一-鿿぀-ヿ-]+", "_", name).strip("_")
    return s or "book"


def source_sha256(path: str) -> str:
    """Stream source file SHA-256 calculation to avoid loading full book into memory."""
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


class RunStore:
    def __init__(self, run_dir: str, *, create: bool = True):
        """Bind book state directory, creating chapter directories on demand."""
        self.run_dir = run_dir
        self.chapters_dir = os.path.join(run_dir, "chapters")
        self._batch_glossary_event_cache: dict[int, set[str]] | None = None
        if create:
            self.ensure_dirs()

    def ensure_dirs(self) -> None:
        """Create run directory and chapter subdirectories."""
        os.makedirs(self.chapters_dir, exist_ok=True)

    @contextmanager
    def _file_lock(self, filename: str) -> Iterator[None]:
        """Serialize cross-process operations with specified lock file in state directory."""
        self.ensure_dirs()
        lock_path = os.path.join(self.run_dir, filename)
        with open(lock_path, "a+b") as lock_file:
            if os.name == "nt":  # pragma: no cover - Windows-specific
                import msvcrt

                lock_file.seek(0, os.SEEK_END)
                if lock_file.tell() == 0:
                    lock_file.write(b"\0")
                    lock_file.flush()
                lock_file.seek(0)
                msvcrt.locking(lock_file.fileno(), msvcrt.LK_LOCK, 1)
                try:
                    yield
                finally:
                    lock_file.seek(0)
                    msvcrt.locking(lock_file.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    @contextmanager
    def lock(self) -> Iterator[None]:
        """Serialize long-running operations (translation, review, report) on the same book."""
        with self._file_lock(".run.lock"):
            yield

    @contextmanager
    def state_lock(self) -> Iterator[None]:
        """Briefly freeze manifest and chapter files for atomic persistence or consistent snapshots."""
        with self._file_lock(".state.lock"):
            yield

    @contextmanager
    def event_lock(self) -> Iterator[None]:
        """Serialize JSONL event appends to avoid interleaved concurrent writes."""
        with self._file_lock(".events.lock"):
            yield

    @contextmanager
    def assemble_lock(self) -> Iterator[None]:
        """Serialize artifact writing for the same book without blocking ongoing translation."""
        with self._file_lock(".assemble.lock"):
            yield

    # ── Paths ─────────────────────────────────────────────────────────────
    @property
    def manifest_path(self) -> str:
        """Return book manifest file path."""
        return os.path.join(self.run_dir, "manifest.json")

    @property
    def initialization_path(self) -> str:
        """Return temporary source identity marker file for incomplete initialization."""
        return os.path.join(self.run_dir, ".initializing.json")

    @property
    def context_path(self) -> str:
        """Return rolling context file path."""
        return os.path.join(self.run_dir, "context.json")

    @property
    def annotation_contexts_path(self) -> str:
        """Return EPUB annotation helper context index path."""
        return os.path.join(self.run_dir, "annotation_contexts.json")

    @property
    def analysis_path(self) -> str:
        """Return style analysis file path."""
        return os.path.join(self.run_dir, "analysis.json")

    @property
    def glossary_path(self) -> str:
        """Return glossary and conflict database path."""
        return os.path.join(self.run_dir, "glossary.db")

    @property
    def report_path(self) -> str:
        """Return quality report file path."""
        return os.path.join(self.run_dir, "report.json")

    @property
    def usage_path(self) -> str:
        """Return cumulative token usage file path."""
        return os.path.join(self.run_dir, "usage.json")

    @property
    def run_metrics_dir(self) -> str:
        """Return run metrics ledger directory."""
        return os.path.join(self.run_dir, "run_metrics")

    @property
    def event_log_path(self) -> str:
        """Return append-only JSONL event log path."""
        return os.path.join(self.run_dir, "events.jsonl")

    def chapter_path(self, ci: int) -> str:
        """Return chapter state file path for specified chapter index."""
        return os.path.join(self.chapters_dir, f"ch{ci}.json")

    @property
    def source_dir(self) -> str:
        """Return input preprocessing cache directory."""
        return os.path.join(self.run_dir, "source")

    @property
    def reviews_dir(self) -> str:
        """Return directory of read-only review runs."""
        return os.path.join(self.run_dir, "reviews")

    # ── Generic JSON ──────────────────────────────────────────────────────
    @staticmethod
    def _write_json(path: str, data) -> None:
        """Atomically write formatted JSON via temporary file in same directory."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        os.replace(tmp, path)

    @staticmethod
    def _read_json(path: str):
        """Read and parse UTF-8 JSON file."""
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    def exists(self) -> bool:
        """Check if run state is initialized with a completed manifest."""
        return os.path.isfile(self.manifest_path)

    def begin_initialization(self, source_hash: str) -> None:
        """Clean derived state from incomplete initialization and record source content identity.

        PDF conversion cache is hash-isolated and expensive, so ``source/`` is retained;
        failed run metrics and events for the same source file are also retained.
        Chapters, glossary, and analysis are rebuilt to prevent stale data contamination.
        """
        if not re.fullmatch(r"[0-9a-f]{64}", source_hash):
            raise ValueError("Invalid source file SHA-256 format")

        previous_hash: str | None = None
        if os.path.isfile(self.initialization_path):
            try:
                marker = self._read_json(self.initialization_path)
            except (OSError, json.JSONDecodeError, TypeError):
                marker = None
            if isinstance(marker, dict) and isinstance(marker.get("source_sha256"), str):
                previous_hash = marker["source_sha256"]

        shutil.rmtree(self.chapters_dir, ignore_errors=True)
        os.makedirs(self.chapters_dir, exist_ok=True)
        for path in (
            self.analysis_path,
            self.annotation_contexts_path,
            self.context_path,
            self.glossary_path,
            f"{self.glossary_path}-wal",
            f"{self.glossary_path}-shm",
            f"{self.glossary_path}-journal",
            self.report_path,
            self.usage_path,
            f"{self.manifest_path}.tmp",
        ):
            try:
                os.remove(path)
            except FileNotFoundError:
                pass

        if previous_hash != source_hash:
            shutil.rmtree(self.reviews_dir, ignore_errors=True)
            shutil.rmtree(self.run_metrics_dir, ignore_errors=True)
            try:
                os.remove(self.event_log_path)
            except FileNotFoundError:
                pass

        self._batch_glossary_event_cache = None
        self._write_json(
            self.initialization_path,
            {"source_sha256": source_hash},
        )

    def finish_initialization(self) -> None:
        """Remove temporary initialization marker after manifest is committed."""
        try:
            os.remove(self.initialization_path)
        except FileNotFoundError:
            pass

    # ── Manifest ──────────────────────────────────────────────────────────
    def stage_document(
        self,
        doc: Document,
        *,
        source_hash: str | None = None,
    ) -> dict:
        """Write initial chapter files and return manifest dictionary without committing manifest yet.

        Manifest is the completion indicator of initialization, saved after analysis,
        glossary, and context are written.
        """
        digest = source_hash or source_sha256(doc.source_path)
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError("Invalid source file SHA-256 format")
        document_meta = dict(doc.meta)
        annotation_contexts = document_meta.pop("epub_annotation_contexts", None)
        if isinstance(annotation_contexts, dict) and annotation_contexts:
            self.save_annotation_contexts(annotation_contexts)
        else:
            try:
                os.remove(self.annotation_contexts_path)
            except FileNotFoundError:
                pass

        manifest = {
            "title": doc.title,
            "fmt": doc.fmt,
            "source_sha256": digest,
            "source_lang": doc.source_lang,
            "target_lang": doc.target_lang,
            "meta": document_meta,
            "chapters": [
                {
                    "index": c.index,
                    "title": c.title,
                    "href": c.href,
                    "toc_entry_id": c.meta.get("toc_entry_id"),
                    "status": STATUS_PENDING,
                }
                for c in doc.chapters
            ],
        }
        for c in doc.chapters:
            self.save_chapter(c)
        return manifest

    def ensure_source_identity(
        self,
        input_path: str,
        *,
        actual_sha256: str | None = None,
    ) -> str:
        """Validate input matches current state; reject stale state missing content identity."""
        actual = actual_sha256 or source_sha256(input_path)
        with self.state_lock():
            self._validate_source_identity(self.load_manifest(), actual)
        return actual

    @staticmethod
    def _validate_source_identity(manifest: dict, actual: str) -> None:
        """Validate source content identity against loaded manifest."""
        if not re.fullmatch(r"[0-9a-f]{64}", actual):
            raise ValueError("Invalid source file SHA-256 format")

        expected = manifest.get("source_sha256")
        if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected):
            raise ValueError(
                "Existing translation state is missing a valid source_sha256; please delete this state directory and restart."
            )
        if expected != actual:
            raise ValueError(
                "Input file content does not match existing translation state (state directory conflict); please use original source file or remove state directory."
            )

    def create_export_snapshot(self, *, actual_sha256: str) -> ExportSnapshotStore:
        """Freeze manifest and all chapters needed for export under short state lock."""
        with self.state_lock():
            manifest = self.load_manifest()
            self._validate_source_identity(manifest, actual_sha256)
            chapter_entries = manifest.get("chapters")
            if not isinstance(chapter_entries, list):
                raise ValueError("Invalid chapter list format in translation state")

            chapters: dict[int, Chapter] = {}
            for entry in chapter_entries:
                if not isinstance(entry, dict):
                    raise ValueError("Invalid chapter entry format in translation state")
                chapter_index = entry.get("index")
                if not isinstance(chapter_index, int) or isinstance(chapter_index, bool):
                    raise ValueError("Invalid chapter index in translation state")
                if chapter_index in chapters:
                    raise ValueError(
                        f"Translation state contains duplicate chapter index: {chapter_index}"
                    )
                chapter = self.load_chapter(chapter_index)
                if chapter.index != chapter_index:
                    raise ValueError(f"Chapter file index mismatch: {chapter_index}")
                chapters[chapter_index] = chapter

        return ExportSnapshotStore(self.run_dir, manifest, chapters)

    def save_manifest(self, manifest: dict) -> None:
        """Atomically persist book manifest and chapter statuses."""
        with self.state_lock():
            self._write_json(self.manifest_path, manifest)

    def load_manifest(self) -> dict:
        """Load book manifest and chapter statuses."""
        return self._read_json(self.manifest_path)

    def set_chapter_status(self, ci: int, status: str) -> None:
        """Update chapter status and atomically save manifest."""
        with self.state_lock():
            manifest = self.load_manifest()
            for c in manifest["chapters"]:
                if c["index"] == ci:
                    c["status"] = status
                    break
            self._write_json(self.manifest_path, manifest)

    def pending_chapters(self) -> list[int]:
        """Return indices of incomplete chapters."""
        manifest = self.load_manifest()
        return [c["index"] for c in manifest["chapters"] if c["status"] != STATUS_DONE]

    # ── Chapters ──────────────────────────────────────────────────────────
    def save_chapter(self, chapter: Chapter) -> None:
        """Atomically persist chapter source, target, and metadata."""
        with self.state_lock():
            self._write_json(self.chapter_path(chapter.index), chapter.to_dict())

    def save_chapter_with_status(self, chapter: Chapter, status: str) -> None:
        """Publish final chapter contents and its manifest status within same state lock."""
        with self.state_lock():
            self._write_json(self.chapter_path(chapter.index), chapter.to_dict())
            manifest = self.load_manifest()
            for entry in manifest["chapters"]:
                if entry["index"] == chapter.index:
                    entry["status"] = status
                    break
            self._write_json(self.manifest_path, manifest)

    def load_chapter(self, ci: int) -> Chapter:
        """Read and parse specified chapter state."""
        return Chapter.from_dict(self._read_json(self.chapter_path(ci)))

    # ── Context / Analysis / Report ───────────────────────────────────────
    def save_context(self, data: dict) -> None:
        """Atomically save rolling context snapshot."""
        self._write_json(self.context_path, data)

    def load_context(self) -> dict | None:
        """Read rolling context snapshot; returns None if not present."""
        return self._read_json(self.context_path) if os.path.isfile(self.context_path) else None

    def save_annotation_contexts(self, data: dict) -> None:
        """Atomically save deduplicated EPUB annotation context index."""
        self._write_json(self.annotation_contexts_path, data)

    def load_annotation_contexts(self) -> dict | None:
        """Read EPUB annotation helper contexts; returns None if not present."""
        return (
            self._read_json(self.annotation_contexts_path)
            if os.path.isfile(self.annotation_contexts_path)
            else None
        )

    def save_analysis(self, data: dict) -> None:
        """Atomically save style analysis and synopsis data."""
        self._write_json(self.analysis_path, data)

    def load_analysis(self) -> dict | None:
        """Read style analysis; returns None if not present."""
        return self._read_json(self.analysis_path) if os.path.isfile(self.analysis_path) else None

    def save_report(self, data: dict) -> None:
        """Atomically save quality report."""
        self._write_json(self.report_path, data)

    def save_usage(self, data: dict) -> None:
        """Atomically save cumulative token usage."""
        self._write_json(self.usage_path, data)

    def load_usage(self) -> dict | None:
        """Read cumulative token usage; returns None if not present."""
        return self._read_json(self.usage_path) if os.path.isfile(self.usage_path) else None

    def load_latest_review_result(self) -> dict[str, Any] | None:
        """Read the latest review result chronologically by directory timestamp."""
        if not os.path.isdir(self.reviews_dir):
            return None
        for name in sorted(os.listdir(self.reviews_dir), reverse=True):
            if not name.startswith("review-"):
                continue
            path = os.path.join(self.reviews_dir, name, "result.json")
            if not os.path.isfile(path):
                continue
            try:
                result = self._read_json(path)
            except (OSError, json.JSONDecodeError, TypeError):
                continue
            if isinstance(result, dict):
                return result
        return None

    def save_run_metric(self, record: dict[str, Any]) -> str:
        """Atomically save a single run metric ledger by run_id and return path."""
        run_id = record.get("run_id")
        if not isinstance(run_id, str) or not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9._+-]{0,127}", run_id
        ):
            raise ValueError(
                "run_id can only contain alphanumeric characters, dots, underscores, pluses, and hyphens"
            )
        path = os.path.join(self.run_metrics_dir, f"{run_id}.json")
        self._write_json(path, record)
        return path

    def load_run_metrics(self) -> list[dict[str, Any]]:
        """Read all single-run metric ledgers in filename order."""
        if not os.path.isdir(self.run_metrics_dir):
            return []
        return [
            self._read_json(os.path.join(self.run_metrics_dir, name))
            for name in sorted(os.listdir(self.run_metrics_dir))
            if name.endswith(".json")
        ]

    # ── Batch Recovery Checkpoints ────────────────────────────────────────
    @staticmethod
    def batch_glossary_key(start_index: int, count: int) -> str:
        """Return batch glossary extraction checkpoint key."""
        return f"{start_index}:{count}"

    def completed_batch_glossary_keys(self, chapter: int) -> set[str]:
        """Recover completed batch glossary extractions from event log."""
        if self._batch_glossary_event_cache is None:
            completed: dict[int, set[str]] = {}
            if os.path.isfile(self.event_log_path):
                with open(self.event_log_path, "r", encoding="utf-8") as f:
                    for line in f:
                        try:
                            row = json.loads(line)
                        except (json.JSONDecodeError, TypeError):
                            continue
                        if row.get("event") != "batch_glossary_extracted":
                            continue
                        ci = row.get("chapter")
                        start = row.get("start_index")
                        count = row.get("count")
                        if not (
                            isinstance(ci, int)
                            and isinstance(start, int)
                            and isinstance(count, int)
                        ):
                            continue
                        completed.setdefault(ci, set()).add(self.batch_glossary_key(start, count))
            self._batch_glossary_event_cache = completed
        return set(self._batch_glossary_event_cache.get(chapter, set()))

    # ── Append-Only Event Log ─────────────────────────────────────────────
    def log_event(self, event: str, **data: Any) -> None:
        """Append a JSONL event for translation behavior, rewrites, and reconciliation."""
        self.ensure_dirs()
        row = {
            "ts": datetime.now().astimezone().isoformat(timespec="seconds"),
            "event": event,
            **data,
        }
        with self.event_lock():
            with open(self.event_log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        if event == "batch_glossary_extracted" and self._batch_glossary_event_cache is not None:
            chapter = data.get("chapter")
            start = data.get("start_index")
            count = data.get("count")
            if isinstance(chapter, int) and isinstance(start, int) and isinstance(count, int):
                self._batch_glossary_event_cache.setdefault(chapter, set()).add(
                    self.batch_glossary_key(start, count)
                )


class ExportSnapshotStore(RunStore):
    """In-memory read-only state dedicated for export; sources still reference formal run directory."""

    def __init__(
        self,
        run_dir: str,
        manifest: dict,
        chapters: dict[int, Chapter],
    ) -> None:
        super().__init__(run_dir, create=False)
        self._snapshot_manifest = deepcopy(manifest)
        self._snapshot_chapters = {
            index: Chapter.from_dict(chapter.to_dict()) for index, chapter in chapters.items()
        }

    def load_manifest(self) -> dict:
        """Return independent copy of frozen manifest."""
        return deepcopy(self._snapshot_manifest)

    def load_chapter(self, ci: int) -> Chapter:
        """Return independent copy of frozen chapter."""
        try:
            chapter = self._snapshot_chapters[ci]
        except KeyError as error:
            raise FileNotFoundError(f"Chapter does not exist in snapshot: {ci}") from error
        return Chapter.from_dict(chapter.to_dict())
