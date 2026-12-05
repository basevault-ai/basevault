"""The runner ↔ stage-segment seam for the kernel jobs.

``StageRunContext`` is the slim, explicit bundle of composition-root
facilities a stage segment needs when it runs inside a full pipeline
run: where to persist (``run_dir`` / ``dump``), how to narrate
(``log_write`` / ``log_stage``), how to drive the progress surface
(``reemit_total`` / ``emit``), the live-telemetry hook, and the
fresh-vs-resume decision (``resume_from``). Segments moved out of
``runner.run()`` take this instead of closing over a dozen runner
locals — the seam is one dataclass, greppable, and each field names
the coupling it carries.

Callables are injected (not imported from the runner) so jobs stay
import-clean of the composition root and evals/tests can drive a
segment with no runner at all: every field has a no-op default.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable


def _noop(*_a, **_k) -> None:
    return None


@dataclass
class StageRunContext:
    """Composition-root facilities for one stage segment of a run."""
    run_dir: Path | None = None
    mode: Any = None
    # Fresh-vs-resume fork: the marker-derived resume point label
    # ("start", "entities", "patterns", ...). Segments compare against
    # it exactly as the runner's if-ladder did.
    resume_from: str = "start"
    # Persistence: dump(rel_path, payload) writes JSON under run_dir.
    dump: Callable[..., Any] = _noop
    # Narration: run.log line writer + stage-banner transition.
    log_write: Callable[[str], Any] = _noop
    log_stage: Callable[[str], Any] = _noop
    # Progress surface: re-estimate the bar's total + emit a tick.
    reemit_total: Callable[[int], Any] = _noop
    emit: Callable[..., Any] = _noop
    # Live per-call telemetry hook (run-details tree fill-in); appended
    # to each stage env's hooks when present.
    live_hook: Any = None
    # Cross-segment run facilities (promoted from extras the moment a
    # second segment needed them): pipeline-wide progress re-totaling,
    # the ETA tracker, and the terminal-failure marker.
    emit_total: Callable[[int], Any] = _noop
    progress_tracker: Any = None
    mark_run_terminal: Callable[..., Any] = _noop
    # A completed embeddings pass and the records it could not embed:
    # the run's `embeddings_result` event, read into its warnings.
    record_embeddings_result: Callable[[list], Any] = _noop
    # THE env, created by the runner (the process composition root) —
    # job-agnostic: every known phase and spec registered, any job runs
    # on it (engine.env.build_env). Jobs and phases only ever RECEIVE
    # it; they never build one.
    env: Any = None
    # Free-form extras a specific segment needs (kept explicit at the
    # call site rather than growing this dataclass per one-off).
    extras: dict = field(default_factory=dict)

    def stage_hooks(self) -> list:
        return [self.live_hook] if self.live_hook is not None else []


def fire_stage_done(state: dict, phase_name, out_state: dict) -> None:
    """Fire the composition root's phase-boundary hook, if provided:
    ``state["on_stage_done"]`` is a ``{PhaseName: callable(out_state)}``
    dict carried in the job's initial input. Persistence code lives at
    the root; phases only signal the boundary with their output state.
    NOT guarded: marker/store writes are load-bearing, so a raising
    hook fails the run exactly as the in-segment write did."""
    hooks = state.get("on_stage_done")
    cb = hooks.get(phase_name) if isinstance(hooks, dict) else None
    if cb is not None:
        cb(out_state)


class RunTerminal:
    """Named sentinel a segment returns when it marked the run terminal
    (failed) and the caller must stop — distinct from an empty result."""
    __slots__ = ()


RUN_TERMINAL = RunTerminal()
