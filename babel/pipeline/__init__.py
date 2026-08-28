"""Pipeline: Orchestration façade, shared runtime, and domain services.

Module responsibilities (dependency direction is fixed; lower layers must not import orchestrator.py):

  orchestrator.py     Pure flow-control façade: step routing, stage ordering, lock scopes, error short-circuiting.
  runtime.py          Shared runtime: uniquely instantiates and holds Config/LLMClient/Agents; unifies
                      language recovery, event sink, usage checkpoint/flush, metrics sessions,
                      stage timing, state snapshots, and source file hash validation.
  preparation.py      Preparation service: state location, input parsing, language detection, initialization
                      transactions, style analysis, initial terminology, RollingContext, whole-book understanding prescan.
  annotations.py      Annotation service: annotation context mapping, continuation reassembly, batched alignment, and fallback degradation.
  translation.py      Translation service: batch resumption, chapter/batch translation, polishing, terminology snapshot & extraction,
                      backtranslation sampling, title & TOC translation.
  review_workflow.py  Review service: concurrent chunk review, evidence Agent Loop, conflict arbitration, Fixer,
                      shadow translation, and blind re-review state machine.
  finalization.py     ReportService (glossary lifecycle, report generation) and AssemblyService
                      (live state export / read-only snapshot export).
  language.py         Stage-independent language normalization utility functions.
  runstore.py         Runtime persistence: manifest/chapters/usage/events/reviews, etc.
  context.py          Rolling context.
  metrics.py          Per-run metrics ledger.
  checks.py           Result consistency validation.

Review evidence index and run store are located in the top-level ``babel.review``.
"""
