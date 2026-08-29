"""Architecture boundary tests for babel pipeline and agents."""

from __future__ import annotations

import ast
import pathlib
import unittest

BABEL_DIR = pathlib.Path(__file__).resolve().parent.parent / "babel"
PIPELINE_DIR = BABEL_DIR / "pipeline"
AGENTS_DIR = BABEL_DIR / "agents"

SERVICE_MODULES = (
    "runtime",
    "preparation",
    "annotations",
    "translation",
    "finalization",
)

LOWER_MODULES = SERVICE_MODULES + ("language",)

FORBIDDEN_TOP_LEVEL = (
    "agents",
    "ingest",
    "glossary",
    "assemble",
    "postprocess",
    "llm",
)

FORBIDDEN_PIPELINE_MODULES_FOR_AGENTS = (
    "orchestrator",
    "runtime",
    "preparation",
    "annotations",
    "translation",
    "finalization",
    "runstore",
    "context",
    "language",
    "checks",
)


def _module_source(name: str) -> str:
    return (PIPELINE_DIR / f"{name}.py").read_text(encoding="utf-8")


def _agent_sources() -> list[tuple[str, str]]:
    return [
        (path.name, path.read_text(encoding="utf-8"))
        for path in sorted(AGENTS_DIR.glob("*.py"))
        if path.name != "__init__.py"
    ]


class TestArchitectureBoundaries(unittest.TestCase):
    def test_orchestrator_has_no_domain_imports(self):
        source = _module_source("orchestrator")
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom) or node.level != 2:
                continue
            parts = (node.module or "").split(".")
            self.assertNotIn(
                parts[0],
                FORBIDDEN_TOP_LEVEL,
                f"orchestrator.py must not import ..{parts[0]}",
            )

    def test_orchestrator_has_no_thread_pool(self):
        source = _module_source("orchestrator")
        self.assertNotIn("concurrent.futures", source)
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id == "ThreadPoolExecutor":
                self.fail("orchestrator.py must not use ThreadPoolExecutor")
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                for alias in node.names:
                    self.assertNotIn("futures", alias.name)

    def test_orchestrator_does_not_call_domain_functions(self):
        source = _module_source("orchestrator")
        for forbidden in ("load_document(", "complete_json("):
            self.assertNotIn(forbidden, source)
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                self.assertNotEqual(node.func.id, "assemble")
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                self.assertNotIn(node.func.attr, ("load_document", "complete_json"))

    def test_orchestrator_does_not_touch_glossary_store_directly(self):
        source = _module_source("orchestrator")
        self.assertNotIn("GlossaryStore", source)

    def test_orchestrator_wires_all_services(self):
        source = _module_source("orchestrator")
        for name in SERVICE_MODULES:
            self.assertIn(f"from .{name} import", source, f"Missing wiring for {name}")

    def test_no_lower_module_imports_orchestrator(self):
        for name in LOWER_MODULES:
            tree = ast.parse(_module_source(name))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertNotIn(
                            "orchestrator",
                            alias.name.split("."),
                            f"{name}.py must not import orchestrator",
                        )
                if isinstance(node, ast.ImportFrom):
                    module_parts = (node.module or "").split(".")
                    self.assertNotIn(
                        "orchestrator",
                        module_parts,
                        f"{name}.py must not import orchestrator",
                    )
                    for alias in node.names:
                        self.assertNotEqual(
                            alias.name,
                            "orchestrator",
                            f"{name}.py must not import orchestrator",
                        )

    def test_runtime_uses_neutral_language_module(self):
        tree = ast.parse(_module_source("runtime"))
        relative_imports = {
            node.module
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom) and node.level == 1
        }
        self.assertIn("language", relative_imports)
        self.assertNotIn("preparation", relative_imports)

    def test_services_exist_as_pure_modules(self):
        import importlib

        classes = {
            "runtime": "PipelineRuntime",
            "preparation": "PreparationService",
            "annotations": "AnnotationService",
            "translation": "TranslationService",
            "finalization": "AssemblyService",
        }
        for module_name, class_name in classes.items():
            module = importlib.import_module(f"babel.pipeline.{module_name}")
            self.assertTrue(hasattr(module, class_name), f"{module_name}.{class_name} missing")

    def test_agents_do_not_import_pipeline_orchestration(self):
        for filename, source in _agent_sources():
            tree = ast.parse(source)
            for node in ast.walk(tree):
                if not isinstance(node, ast.ImportFrom):
                    continue
                module = node.module or ""
                parts = module.split(".")
                if node.level == 2 and parts and parts[0] == "pipeline":
                    rest = parts[1:] if len(parts) > 1 else []
                    if not rest:
                        self.fail(f"{filename} must not import ..pipeline")
                    self.assertNotIn(
                        rest[0],
                        FORBIDDEN_PIPELINE_MODULES_FOR_AGENTS,
                        f"{filename} must not depend on pipeline.{rest[0]}",
                    )
                if node.level == 0 and module.startswith("babel.pipeline"):
                    parts = module.split(".")
                    if len(parts) >= 3:
                        self.assertNotIn(
                            parts[2],
                            FORBIDDEN_PIPELINE_MODULES_FOR_AGENTS,
                            f"{filename} must not depend on {module}",
                        )


if __name__ == "__main__":
    unittest.main()
