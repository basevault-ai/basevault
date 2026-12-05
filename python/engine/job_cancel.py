"""Cooperative cancel for hosted jobs (#1043 follow-up).

In the spawn world a job was its own subprocess, so Pause/Cancel was a
SIGTERM→SIGKILL of that process. In the one-process world (#1055) every
job runs on a thread inside the shared sidecar — killing the process
would take chat and every other in-flight job down with it. So a hosted
job must stop COOPERATIVELY.

The kernel already gives us the primitive: the run's ``Job`` owns a
``CancellationManager`` whose ``abort()`` drops queued calls, closes the
in-flight TEE stream, and makes every subsequent ``Phase.run`` a no-op.
What the kernel does NOT give us is a handle reachable from the host's
cancel thread. ``CancelToken`` is that handle: the pipeline driver binds
the job's manager to it for the duration of ``Job.run``, and a cancel
request aborts the live phase. The driver checks the token after the run
and unwinds with ``RunCancelled`` (and the driver's on_stage_done guard
suppresses the interrupted phase's marker so resume re-runs it).

Local generation is the one gap the kernel primitive doesn't cover on
its own: an mlx call already dispatched to the generation owner isn't in
any queue and has no HTTP stream, so ``abort()`` can't reach it. The
owner polls the bound manager (``aborted()``/``is_skipped``) per token
step and stops itself — see engine.mlx_provider. TEE needs nothing
extra; its stream close already breaks the read loop.
"""
from __future__ import annotations

import threading
from contextlib import contextmanager


class RunCancelled(Exception):
    """Raised inside a run once its ``CancelToken`` has been fired, to
    unwind the segment sequence at the next boundary. The runner catches
    it and closes the run out as stopped (resumable) rather than errored."""


class CancelToken:
    """Run-scoped cooperative-cancel handle. One per hosted job.

    Thread model: ``request()`` runs on the sidecar's request thread;
    ``bind``/``unbind``/``cancelled`` run on the job thread. The lock
    guards only the current-manager slot; the event is already atomic."""

    def __init__(self) -> None:
        self._event = threading.Event()
        self._lock = threading.Lock()
        # The kernel CancellationManager of the slice job currently
        # executing, or None between slices.
        self._current = None
        # Why the run is being stopped: "cancelled" (user Stop → terminal,
        # no resume) or "paused" (app shutdown → resumable). Drives the
        # ledger state the runner stamps when it unwinds; the run-status
        # side already distinguishes these via Rust's terminal_override.
        self._reason = "cancelled"

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    @property
    def reason(self) -> str:
        return self._reason

    def request(self, reason: str = "cancelled") -> None:
        """Fire the cancel: record why (cancelled vs paused), latch the
        event, and abort whatever slice is live right now. Idempotent — a
        second request is a no-op on the event; the first reason wins."""
        if not self._event.is_set():
            self._reason = reason
        self._event.set()
        with self._lock:
            cm = self._current
        if cm is not None:
            try:
                cm.abort()
            except Exception:
                pass

    def bind(self, cm) -> None:
        """Register the slice job about to run as the abort target. If a
        cancel already arrived (fired between slices), abort this slice
        immediately so it no-ops instead of doing real work."""
        with self._lock:
            self._current = cm
        if self._event.is_set():
            try:
                cm.abort()
            except Exception:
                pass

    def unbind(self, cm) -> None:
        """Clear the abort target when a slice finishes (only if it's
        still the one we bound — a later slice may already have bound)."""
        with self._lock:
            if self._current is cm:
                self._current = None

    def raise_if_cancelled(self) -> None:
        """Segment-boundary checkpoint: unwind the run if cancelled."""
        if self._event.is_set():
            raise RunCancelled()


def token_for_env(env) -> "CancelToken | None":
    """The run's ``CancelToken``, carried on the per-run telemetry state
    reached through the ``KernelTelemetryHook`` on ``env``. None for CLI /
    eval runs (no hosted token) or envs without a telemetry hook. This is
    why the token rides ``LlmLogState``: every env the runner builds
    carries the run's state, so all job types (pipeline, ingestion-full,
    consolidation, fast-ingest) reach the SAME token without threading it
    through each job's own context.

    Walks BOTH hook lists: the bound per-call env exposes ``llm_hooks``,
    but the runner-built BASE ``ExecutionEnv`` (what we bind against, at
    install time, before any phase binds) keeps its hooks in the private
    ``_llm_hooks`` — reading only the public name returned the global
    state, whose token is None, so nothing ever bound. That was the bug
    behind 'pause didn't abort the in-flight stage'."""
    if env is None:
        return None
    try:
        from engine.llm_log import KernelTelemetryHook
        hooks = (
            getattr(env, "llm_hooks", None)
            or getattr(env, "_llm_hooks", None)
            or []
        )
        for hook in hooks:
            if isinstance(hook, KernelTelemetryHook):
                return getattr(hook._log_state, "cancel_token", None)
    except Exception:
        pass
    return None


@contextmanager
def bound_to(token: "CancelToken | None", cm):
    """Bind a slice job's kernel ``CancellationManager`` to the run token
    for the duration of its ``job.run(...)``, so a cancel request aborts
    it. No-op when the run has no token (CLI / eval)."""
    if token is None:
        yield
        return
    token.bind(cm)
    try:
        yield
    finally:
        token.unbind(cm)
