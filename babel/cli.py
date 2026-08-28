"""Command-line interface (Typer + Rich).

`translate` runs the end-to-end pipeline with resumption support; `prepare`,
`review`, `report`, and `assemble` provide entry points for individual stages.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Sequence
from importlib.metadata import version as package_version
from typing import Any, Protocol

import typer
from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
)
from rich.table import Table
from typer.core import TyperGroup

from .config import Config
from .ingest.errors import IngestError
from .ingest.segmenter import load_document
from .pipeline.runstore import STATUS_DONE, RunStore, slugify


def _configure_windows_console(
    streams: tuple[object, ...] | None = None,
    *,
    is_windows: bool | None = None,
) -> None:
    """Configure Windows console for UTF-8 encoding."""
    if is_windows is None:
        is_windows = os.name == "nt"
    if not is_windows:
        return
    for stream in streams or (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass


_configure_windows_console()

_CONFIG: dict[str, Any] = {"path": "config.yaml", "skip_api_check": False}
_API_CHECK_EXEMPT_COMMANDS = {
    "assemble",
    "glossary",
    "report",
    "status",
}


def _config_path_from_args(args: Sequence[str]) -> str:
    """Extract global config path before Click argument parsing."""
    for index, arg in enumerate(args):
        if arg in {"--config", "-c"}:
            if index + 1 < len(args):
                return args[index + 1]
            break
        if arg.startswith("--config="):
            return arg.partition("=")[2]
        if arg.startswith("-c") and len(arg) > 2:
            return arg[2:]
    return "config.yaml"


class _ConfigInitializingGroup(TyperGroup):
    """Ensure default config exists before Click dispatches any command."""

    def main(
        self,
        args: Sequence[str] | None = None,
        *main_args: Any,
        **main_kwargs: Any,
    ) -> Any:
        """Locate and create missing default config before Click parses commands."""
        cli_args = list(args) if args is not None else sys.argv[1:]
        config_path = _config_path_from_args(cli_args)
        _CONFIG["path"] = config_path
        _CONFIG["skip_api_check"] = any(arg in {"--help", "-h"} for arg in cli_args)
        Config.create_default_file(config_path)
        return super().main(*main_args, args=args, **main_kwargs)


app = typer.Typer(
    cls=_ConfigInitializingGroup,
    add_completion=False,
    no_args_is_help=True,
    help="Babel: Long-form book translation system with whole-book context.",
)
glossary_app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Inspect terms, check conflicts, and resolve translations.",
)
console = Console()


class _RichProgressBridge:
    """Map pipeline stage progress updates to a single Rich progress task."""

    def __init__(self, progress: Progress, initial_description: str) -> None:
        self.progress = progress
        self.task = progress.add_task(initial_description, total=None)

    def __call__(self, done: int, total: int, label: str) -> None:
        """Update current stage title and counts without creating multi-line clutter."""
        if total > 0:
            self.progress.update(
                self.task,
                completed=done,
                total=total,
                description=label,
            )
            return
        self.progress.remove_task(self.task)
        self.task = self.progress.add_task(label, total=None)


def _version_callback(value: bool) -> None:
    """Print package version and exit."""
    if value:
        try:
            console.print(package_version("babel-book"))
        except Exception:
            console.print(package_version("trans-novel"))
        raise typer.Exit()


class _ManifestStore(Protocol):
    def load_manifest(self) -> dict[str, Any]:
        """Return manifest dictionary from run directory."""
        ...


@app.callback()
def _root(
    ctx: typer.Context,
    config: str = typer.Option(
        "config.yaml",
        "--config",
        "-c",
        help="Path to configuration file; created automatically if missing.",
    ),
    version: bool = typer.Option(
        False,
        "--version",
        callback=_version_callback,
        is_eager=True,
        help="Show version and exit.",
    ),
):
    """Record global config path and validate credentials before subcommands run."""
    del version
    _CONFIG["path"] = config
    command = ctx.invoked_subcommand
    should_validate = (
        not _CONFIG.get("skip_api_check")
        and command is not None
        and command not in _API_CHECK_EXEMPT_COMMANDS
    )
    if should_validate:
        try:
            _validate_api_configuration()
        except (OSError, RuntimeError, ValueError) as error:
            console.print(f"[red]Error: {error}[/]")
            raise typer.Exit(1) from None


def _load_config() -> Config:
    """Load configuration chosen for current CLI invocation."""
    return Config.load(str(_CONFIG["path"]))


def _validate_api_configuration() -> None:
    """Build client and validate required API credentials."""
    from .llm.factory import build_client

    build_client(_load_config()).validate_credentials()


def _require_input_file(input_path: str) -> None:
    """Verify input path is an existing file; exit with code 1 otherwise."""
    if not os.path.isfile(input_path):
        console.print(f"[red]Input file does not exist: {input_path}[/]")
        raise typer.Exit(1)


def _validate_output_format(fmt: str) -> str:
    """Validate and normalize requested output format."""
    normalized = fmt.strip().lower()
    allowed = {"epub", "txt", "html", "markdown", "pdf"}
    if normalized not in allowed:
        console.print(f"[red]Unsupported output format: {fmt} (allowed: epub / txt / html / markdown / pdf)[/]")
        raise typer.Exit(2)
    return normalized


def _validate_pdf_engine(engine: str) -> str:
    """Validate and normalize PDF rendering engine."""
    normalized = engine.strip().lower()
    if normalized not in {"weasyprint", "fpdf2"}:
        console.print(f"[red]Unsupported PDF engine: {engine} (allowed: weasyprint / fpdf2)[/]")
        raise typer.Exit(2)
    return normalized


def _runstore_for(config: Config, input_path: str) -> RunStore:
    """Locate existing RunStore for input file without creating it."""
    _require_input_file(input_path)
    if os.path.splitext(input_path)[1].lower() == ".pdf":
        title = os.path.splitext(os.path.basename(input_path))[0]
        run_dir = os.path.join(config.state_dir, slugify(title))
        store = RunStore(run_dir, create=False)
    else:
        doc = load_document(input_path, config.source_lang, config.target_lang)
        run_dir = os.path.join(config.state_dir, slugify(doc.title))
        store = RunStore(run_dir, create=False)
    if store.exists():
        with store.lock():
            store.ensure_source_identity(input_path)
    return store


def _runstore_for_cli(config: Config, input_path: str) -> RunStore:
    """Locate RunStore for CLI commands, catching errors with user-facing messages."""
    try:
        return _runstore_for(config, input_path)
    except (IngestError, OSError, ValueError) as error:
        console.print(f"[red]Error: {error}[/]")
        raise typer.Exit(1) from None


def _apply_store_languages(config: Config, store: _ManifestStore) -> None:
    """Restore manifest source and target languages for standalone commands."""
    manifest = store.load_manifest()
    source_lang = manifest.get("source_lang")
    target_lang = manifest.get("target_lang")
    if isinstance(source_lang, str) and source_lang:
        config.source_lang = source_lang
    if isinstance(target_lang, str) and target_lang:
        config.target_lang = target_lang


def _translate_impl(
    input_path: str,
    *,
    chapter: int | None = None,
    fmt: str = "epub",
    out: str | None = None,
    pdf_engine: str = "weasyprint",
    polish: bool | None = None,
    review: bool | None = None,
    mono: bool | None = None,
    bilingual: bool | None = None,
) -> None:
    """Execute end-to-end translation pipeline with concise error formatting."""
    try:
        _translate_impl_or_raise(
            input_path,
            chapter=chapter,
            fmt=fmt,
            out=out,
            pdf_engine=pdf_engine,
            polish=polish,
            review=review,
            mono=mono,
            bilingual=bilingual,
        )
    except (IngestError, ImportError, OSError, ValueError) as error:
        console.print(f"[red]Error: {error}[/]")
        raise typer.Exit(1) from None


def _translate_impl_or_raise(
    input_path: str,
    *,
    chapter: int | None = None,
    fmt: str = "epub",
    out: str | None = None,
    pdf_engine: str = "weasyprint",
    polish: bool | None = None,
    review: bool | None = None,
    mono: bool | None = None,
    bilingual: bool | None = None,
) -> None:
    """Execute translation without swallowing exceptions."""
    from .pipeline.orchestrator import Orchestrator

    _require_input_file(input_path)
    fmt = _validate_output_format(fmt)
    pdf_engine = _validate_pdf_engine(pdf_engine)
    config = _load_config()
    if polish is not None:
        config.pipeline.polish = polish
    if review is not None:
        config.pipeline.review = review
    if mono is not None:
        config.output.mono = mono
    if bilingual is not None:
        config.output.bilingual = bilingual
    if chapter is not None:
        ignored: list[str] = []
        if fmt != "epub":
            ignored.append("--format")
        if out is not None:
            ignored.append("--out")
        if review is not None:
            ignored.append("--review/--no-review")
        if mono is not None:
            ignored.append("--mono/--no-mono")
        if bilingual is not None:
            ignored.append("--bilingual/--no-bilingual")
        if ignored:
            raise ValueError(
                "--chapter only translates and saves the specified chapter; do not specify finalize options: "
                + ", ".join(ignored)
            )

    orch = Orchestrator(config)

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=console,
    ) as prog:
        cb = _RichProgressBridge(prog, "Preparing...")

        if chapter is not None:
            try:
                store = orch.run(input_path, only_chapter=chapter, progress=cb)
            except ValueError as error:
                console.print(f"[red]{error}[/]")
                raise typer.Exit(2) from error
            console.print(f"[green]Translated chapter {chapter}[/], state directory: {store.run_dir}")
            _print_usage({"usage": store.load_usage() or {}})
            return

        result = orch.run_all(
            input_path,
            progress=cb,
            out_format=fmt,
            out_path=out,
            pdf_engine=pdf_engine,
        )

    s = result["report"]["summary"]
    console.print(
        f"[bold green]Complete[/]: {s['chapters_done']}/{s['chapters_total']} chapters, {s['terms']} terms."
    )
    _print_usage({"usage": result["store"].load_usage() or {}})
    for path in result.get("outputs") or [result["output"]]:
        console.print(f"Translation: [bold]{path}[/]")
    if result.get("review_dir"):
        review_result = result.get("review_result") or {}
        review_summary = review_result.get("summary") or {}
        console.print(
            f"Review result: {review_result.get('termination', 'unknown')}, "
            f"{review_summary.get('issue_count', 0)} issues, "
            f"{review_summary.get('change_count', 0)} change suggestions."
        )
        console.print(f"Review directory: {result['review_dir']}")


def _prepare_impl(input_path: str) -> None:
    """Run pre-translation preparation without translating body text or exporting."""
    from .pipeline.orchestrator import Orchestrator

    try:
        _require_input_file(input_path)
        config = _load_config()
        orch = Orchestrator(config)
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            console=console,
        ) as prog:
            task = prog.add_task("Preparing...", total=None)

            def cb(done: int, total: int, label: str) -> None:
                """Sync preparation progress to Rich task."""
                nonlocal task
                if total > 0:
                    prog.update(task, completed=done, total=total, description=label)
                    return
                prog.remove_task(task)
                task = prog.add_task(label, total=None)

            store = orch.prepare_for_translation(input_path, progress=cb)
    except (IngestError, ImportError, OSError, ValueError) as error:
        console.print(f"[red]Error: {error}[/]")
        raise typer.Exit(1) from None

    manifest = store.load_manifest()
    chapters = manifest.get("chapters", [])
    analysis = store.load_analysis() or {}
    digests = sum(
        bool(store.load_chapter(item["index"]).meta.get("source_digest")) for item in chapters
    )
    console.print(
        f"[bold green]Preparation complete[/]: parsed {len(chapters)} chapters, "
        f"pre-scanned {digests}/{len(chapters)} chapters, "
        f"book synopsis {'generated' if analysis.get('book_synopsis') else 'not generated'}."
    )
    console.print(f"State directory: [bold]{store.run_dir}[/]")
    console.print("Run `translate` with the same source file to continue translation.")
    _print_usage({"usage": store.load_usage() or {}})


def _print_usage(report: dict) -> None:
    """Print cumulative token usage and cache hit rates."""
    usage = report.get("usage") or {}
    totals = usage.get("totals") or {}
    if not totals.get("total_tokens"):
        return
    console.print(
        f"Usage (Cumulative): {totals['total_tokens']:,} tok "
        f"(Prompt {totals['prompt_tokens']:,} / Completion {totals['completion_tokens']:,}), "
        f"Cache Hit Rate {totals.get('cache_hit_rate', 0.0):.1%} "
        f"(Hit {totals['cache_hit_tokens']:,} / Miss {totals['cache_miss_tokens']:,} tok)"
    )
    for tier, v in sorted(usage.get("by_tier", {}).items()):
        console.print(
            f"  · {tier}: {v['total_tokens']:,} tok, {v['calls']} calls, "
            f"Cache Hit Rate {v['cache_hit_rate']:.1%}"
        )
    for stage, v in sorted(
        (usage.get("by_stage") or {}).items(),
        key=lambda item: -item[1]["total_tokens"],
    ):
        console.print(
            f"  · Stage {stage}: {v['total_tokens']:,} tok "
            f"(Prompt {v['prompt_tokens']:,} / Completion {v['completion_tokens']:,}), "
            f"{v['calls']} calls, Cache Hit Rate {v['cache_hit_rate']:.1%}"
        )


# ── CLI Commands ────────────────────────────────────────────────────────────
# ── CLI Commands ────────────────────────────────────────────────────────────
@app.command(rich_help_panel="Main Workflow")
def translate(
    input: str = typer.Argument(
        ...,
        help="Book to translate (EPUB / FB2 / TXT / Markdown / HTML / PDF)",
    ),
    chapter: int | None = typer.Option(
        None,
        "--chapter",
        min=0,
        help="Translate and save only specified chapter (0-based); skips review, report, and export",
    ),
    fmt: str = typer.Option(
        "epub",
        "--format",
        help="Final export format: epub / txt / html / markdown / pdf",
    ),
    out: str | None = typer.Option(
        None,
        "--out",
        help="Monolingual output path (default: output/ next to source file)",
    ),
    pdf_engine: str = typer.Option(
        "weasyprint",
        "--pdf-engine",
        help="PDF rendering engine: weasyprint (default) / fpdf2",
    ),
    polish: bool | None = typer.Option(
        None,
        "--polish/--no-polish",
        help="Override pipeline.polish: whether to polish translation",
    ),
    review: bool | None = typer.Option(
        None,
        "--review/--no-review",
        help="Override pipeline.review: whether to review full book",
    ),
    mono: bool | None = typer.Option(
        None,
        "--mono/--no-mono",
        help="Override output.mono: whether to generate monolingual output",
    ),
    bilingual: bool | None = typer.Option(
        None,
        "--bilingual/--no-bilingual",
        help="Override output.bilingual: whether to generate bilingual edition",
    ),
):
    """Run full translation pipeline with automatic continuation support."""
    _translate_impl(
        input,
        chapter=chapter,
        fmt=fmt,
        out=out,
        pdf_engine=pdf_engine,
        polish=polish,
        review=review,
        mono=mono,
        bilingual=bilingual,
    )


@app.command(rich_help_panel="Main Workflow")
def prepare(
    input: str = typer.Argument(
        ...,
        help="Book to prepare (EPUB / FB2 / TXT / Markdown / HTML / PDF)",
    ),
) -> None:
    """Run book analysis, language detection, and summary pre-scan without translation."""
    _prepare_impl(input)


@app.command(rich_help_panel="Quality Assurance")
def review(
    input: str = typer.Argument(..., help="Source file whose chapters have all been translated"),
):
    """Run full evidence gathering, shadow fixes, and blind review without modifying text."""
    from .pipeline.orchestrator import Orchestrator

    _require_input_file(input)
    config = _load_config()
    orch = Orchestrator(config)

    try:
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            console=console,
        ) as prog:
            cb = _RichProgressBridge(prog, "Preparing review...")
            result = orch.run_review(input, progress=cb)
    except (IngestError, ImportError, OSError, ValueError) as error:
        console.print(f"[red]Error: {error}[/]")
        raise typer.Exit(1) from None

    review_result = result["review_result"]
    summary = review_result["summary"]
    console.print(
        f"[bold green]Full-book Agent review complete[/]: {review_result['termination']}, "
        f"{summary['issue_count']} issues remaining, "
        f"{summary['change_count']} change suggestions generated."
    )
    console.print("Review suggestions are read-only advisory; chapter translations were not modified.")
    console.print(f"Review directory: {result['review_dir']}")


# ── Query / Subcommands ─────────────────────────────────────────────────────
@app.command(rich_help_panel="Status & Output")
def status(
    input: str = typer.Argument(..., help="Source file with established translation state"),
) -> None:
    """Inspect chapter translation progress and glossary stats."""
    from .glossary.store import GlossaryStore

    config = _load_config()
    store = _runstore_for_cli(config, input)
    if not store.exists():
        console.print("[yellow]No translation progress found. Run `prepare` or `translate` first.[/]")
        raise typer.Exit(1)
    m = store.load_manifest()
    console.print(f"《{m['title']}》（{m['fmt']}）  {m['source_lang']}→{m['target_lang']}")
    table = Table("", "#", "Chapter", "Status")
    for c in m["chapters"]:
        mark = "✓" if c["status"] == STATUS_DONE else "·"
        table.add_row(
            mark,
            str(c["index"]),
            c["title"],
            c["status"],
        )
    console.print(table)
    g = GlossaryStore(store.glossary_path)
    console.print("Glossary stats: ", g.stats())
    g.close()


@glossary_app.command("list")
def glossary_list(
    input: str = typer.Argument(..., help="Source file with established translation state"),
) -> None:
    """List glossary terms and their status."""
    from .glossary.store import GlossaryStore

    config = _load_config()
    store = _runstore_for_cli(config, input)
    if not store.exists():
        console.print("[yellow]No translation progress found. Run `prepare` or `translate` first.[/]")
        raise typer.Exit(1)
    g = GlossaryStore(store.glossary_path)
    try:
        table = Table("Source", "Target", "Type", "Status")
        for term in sorted(g.all_terms(), key=lambda t: (t.type, t.source)):
            table.add_row(
                term.source,
                term.target,
                f"{term.type}{'/' + term.gender if term.gender else ''}",
                term.status,
            )
        console.print(table)
    finally:
        g.close()


@glossary_app.command("conflicts")
def glossary_conflicts(
    input: str = typer.Argument(..., help="Source file with established translation state"),
) -> None:
    """List unresolved glossary translation conflicts."""
    from .glossary.store import GlossaryStore

    config = _load_config()
    store = _runstore_for_cli(config, input)
    if not store.exists():
        console.print("[yellow]No translation progress found. Run `translate` or `prepare` first.[/]")
        raise typer.Exit(1)
    glossary = GlossaryStore(store.glossary_path)
    try:
        conflicts = glossary.open_conflicts()
        if not conflicts:
            console.print("No pending glossary conflicts.")
            return
        for conflict in conflicts:
            console.print(
                f"  {conflict['source']}: existing \"{conflict['existing_target']}\" vs "
                f"proposed \"{conflict['proposed_target']}\" "
                f"(Chapter {conflict['chapter']})"
            )
    finally:
        glossary.close()


@glossary_app.command("resolve")
def glossary_resolve(
    input: str = typer.Argument(..., help="Source file with established translation state"),
    source: str = typer.Argument(..., help="Source term to resolve"),
    target: str = typer.Argument(..., help="Target translation to standardize on"),
) -> None:
    """Resolve glossary term conflict to specified target translation."""
    from .glossary import resolver
    from .glossary.store import GlossaryStore

    config = _load_config()
    store = _runstore_for_cli(config, input)
    if not store.exists():
        console.print("[yellow]No translation progress found. Run `translate` or `prepare` first.[/]")
        raise typer.Exit(1)
    glossary = GlossaryStore(store.glossary_path)
    try:
        if not resolver.resolve(glossary, source, target):
            console.print(f"[red]Term does not exist: {source}[/]")
            raise typer.Exit(1)
        console.print(f"Resolved {source} → {target}")
    finally:
        glossary.close()


@app.command(rich_help_panel="Status & Output")
def assemble(
    input: str = typer.Argument(..., help="Source file with existing translation state"),
    out: str | None = typer.Option(
        None,
        "--out",
        help="Monolingual output path (default: output/ next to source file)",
    ),
    fmt: str = typer.Option(
        "epub",
        "--format",
        help="Export format: epub / txt / html / markdown / pdf",
    ),
    pdf_engine: str = typer.Option(
        "weasyprint",
        "--pdf-engine",
        help="PDF rendering engine: weasyprint (default) / fpdf2",
    ),
    mono: bool | None = typer.Option(
        None,
        "--mono/--no-mono",
        help="Override output.mono: whether to generate monolingual output",
    ),
    bilingual: bool | None = typer.Option(
        None,
        "--bilingual/--no-bilingual",
        help="Override output.bilingual: whether to generate bilingual edition",
    ),
):
    """Reassemble output files from existing translation state without calling LLM."""
    from .llm.providers.fake import FakeClient
    from .pipeline.orchestrator import Orchestrator

    config = _load_config()
    fmt = _validate_output_format(fmt)
    pdf_engine = _validate_pdf_engine(pdf_engine)
    _require_input_file(input)
    if mono is not None:
        config.output.mono = mono
    if bilingual is not None:
        config.output.bilingual = bilingual
    try:
        result = Orchestrator(config, client=FakeClient()).run_assemble(
            input,
            out_format=fmt,
            out_path=out,
            pdf_engine=pdf_engine,
        )
    except (IngestError, OSError, ValueError) as error:
        console.print(f"[red]Error: {error}[/]")
        raise typer.Exit(1) from None
    paths = result["outputs"]
    for path in paths:
        console.print(f"Generated translation: [bold]{path}[/]")


@app.command(rich_help_panel="Status & Output")
def report(
    input: str = typer.Argument(..., help="Source file with established translation state"),
) -> None:
    """Generate translation quality report from existing state without calling LLM."""
    from .llm.providers.fake import FakeClient
    from .pipeline.orchestrator import Orchestrator

    config = _load_config()
    _require_input_file(input)
    try:
        result = Orchestrator(config, client=FakeClient()).run_report(input)
    except (IngestError, OSError, ValueError) as error:
        console.print(f"[red]Error: {error}[/]")
        raise typer.Exit(1) from None
    store = result["store"]
    rep = result["report"]
    s = rep["summary"]
    console.print(f"Translation report saved to {store.report_path}")
    console.print(
        f"  Chapters {s['chapters_done']}/{s['chapters_total']}  Terms {s['terms']}  "
        f"Open conflicts {s['open_conflicts']}  Back-translation issues {s['backtranslation_issues']}"
    )


app.add_typer(glossary_app, name="glossary", rich_help_panel="Glossary")


def main() -> None:
    """Launch Typer CLI application."""
    app()


if __name__ == "__main__":
    main()
