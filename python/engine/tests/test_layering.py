"""Layering guard: ``engine/phases/`` is the work layer.

The only sanctioned direction is job → phases: composition roots
(``engine/jobs/``, the runner) construct jobs and envs and drive
``Job.run``; phase and segment code receives kernel execution through
the injected ``StageRunContext.run_phases`` capability. A phase module
importing ``engine.jobs`` is the inversion this repo already had to
delete twice (stage-as-job wrappers, then per-stage entry functions) —
this test keeps it deleted.

Test directories under ``engine/phases/`` are exempt: they are
harnesses and build slice jobs directly.
"""
from __future__ import annotations

import ast
from pathlib import Path

_PHASES_DIR = Path(__file__).resolve().parents[1] / "phases"


def _imports_engine_jobs(tree: ast.AST) -> list[int]:
    lines = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "engine.jobs" or alias.name.startswith("engine.jobs."):
                    lines.append(node.lineno)
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if module == "engine.jobs" or module.startswith("engine.jobs."):
                lines.append(node.lineno)
            elif module == "engine" and any(a.name == "jobs" for a in node.names):
                lines.append(node.lineno)
    return lines


def _defines_job_subclass(tree: ast.AST) -> list[tuple[int, str]]:
    """Class definitions whose bases include a name ending in ``Job`` —
    the relocation dodge: a stage-as-job wrapper defined locally needs no
    ``engine.jobs`` import, so the import rule alone can't see it."""
    hits = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.ClassDef):
            continue
        for base in node.bases:
            name = base.id if isinstance(base, ast.Name) else (
                base.attr if isinstance(base, ast.Attribute) else ""
            )
            if name == "Job" or name.endswith("Job"):
                hits.append((node.lineno, node.name))
    return hits


def test_phases_never_import_engine_jobs():
    offenders = []
    for path in sorted(_PHASES_DIR.rglob("*.py")):
        rel = path.relative_to(_PHASES_DIR)
        if "tests" in rel.parts:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for lineno in _imports_engine_jobs(tree):
            offenders.append(f"engine/phases/{rel}:{lineno}")
    assert not offenders, (
        "engine/phases/ must never import engine.jobs (jobs compose phases, "
        "never the reverse — run slices via the injected ctx.run_phases):\n  "
        + "\n  ".join(offenders)
    )


_JOBS_DIR = Path(__file__).resolve().parents[1] / "jobs"


def _imports_engine_env(tree: ast.AST) -> list[int]:
    lines = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "engine.env":
                    lines.append(node.lineno)
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if module == "engine.env":
                lines.append(node.lineno)
            elif module == "engine" and any(a.name == "env" for a in node.names):
                lines.append(node.lineno)
    return lines


def test_jobs_and_phases_never_build_envs():
    """Env creation belongs to the runner/sidecar (the process
    composition roots): neither engine/jobs/ nor engine/phases/ may
    import engine.env — jobs receive the env (or the runner-injected
    ``make_env``), phases receive ``ctx.run_phases``."""
    offenders = []
    for root, label in ((_JOBS_DIR, "engine/jobs"), (_PHASES_DIR, "engine/phases")):
        for path in sorted(root.rglob("*.py")):
            rel = path.relative_to(root)
            if "tests" in rel.parts:
                continue
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for lineno in _imports_engine_env(tree):
                offenders.append(f"{label}/{rel}:{lineno}")
    assert not offenders, (
        "jobs/phases must never build envs — the runner injects them "
        "(engine.env.build_env is composition-root-only):\n  "
        + "\n  ".join(offenders)
    )


def test_phases_never_define_job_subclasses():
    offenders = []
    for path in sorted(_PHASES_DIR.rglob("*.py")):
        rel = path.relative_to(_PHASES_DIR)
        if "tests" in rel.parts:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for lineno, name in _defines_job_subclass(tree):
            offenders.append(f"engine/phases/{rel}:{lineno} ({name})")
    assert not offenders, (
        "engine/phases/ must never define a kernel Job subclass — stages "
        "are not jobs; job types live in engine/jobs/:\n  "
        + "\n  ".join(offenders)
    )
