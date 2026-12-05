"""In-process job host (issue #1043): every app job runs INSIDE the
sidecar process, LOCAL and TEE alike.

Each job executes on its own thread through the same ``runner.run()``
entry the CLI uses — orchestration logic does not fork. Run dirs,
``llm-calls.jsonl`` and markers are written exactly as before (the Rust
run-state materializer reads files, not our channel); only the LIVE
progress ticks change transport: the job thread's ``_PROGRESS_TLS``
sink forwards to the sidecar event emitter, so hosted jobs never write
to the host's stdout protocol.

Concurrency: jobs run CONCURRENTLY, one thread each — throttling is the
schedulers' job, not the host's. In one process, N jobs share the ONE
resident local model (the double-residency hazard was per-process model
copies), the single-lane local scheduler serializes GPU calls, and TEE
specs keep their own per-spec throttles. Chat is NOT a job: turns keep
running on the sidecar's request loop, and the #1042 generation owner
arbitrates the GPU at token granularity. Progress attribution is
per-thread (runner._PROGRESS_TLS), so concurrent jobs never
cross-attribute events.

Cancellation: a hosted job stops COOPERATIVELY. The process-kill cancel
of the spawn world would take chat and every other in-flight job down
with it here, so each job carries a run-scoped ``CancelToken`` (see
engine.job_cancel); a cancel request fires it, the run's kernel
CancellationManager aborts the live phase, and the run unwinds with
``RunCancelled`` — mapped here to a cancelled (not failed) job_done.
"""
from __future__ import annotations

import threading
import time
import traceback

from engine.job_cancel import CancelToken, RunCancelled


class JobHost:
    def __init__(self, emit):
        """``emit(event: str, **payload)`` — the sidecar's stdout emitter."""
        self._emit = emit
        self._guard = threading.Lock()
        self._running: set[str] = set()
        # Per-job cancel tokens, keyed by client_job_id (only while running).
        self._cancels: dict[str, CancelToken] = {}
        # Per-job threads, keyed by client_job_id — kept so shutdown() can
        # join in-flight jobs after firing their cancel tokens.
        self._threads: dict[str, threading.Thread] = {}
        # Stray-output guards: progress ticks fired from SHARED scheduler
        # threads (no per-job TLS sink) and llm_log's live_tokens
        # heartbeats would otherwise print raw to the sidecar's stdout
        # protocol. Install process-global, protocol-safe fallbacks once.
        import engine.llm_log as llm_log
        import engine.runner as runner
        runner._PROGRESS_SINK = lambda p: emit("job_progress", **p)
        llm_log.LIVE_TOKENS_SINK = self._live_tokens_sink

    def _live_tokens_sink(self, payload: dict) -> None:
        """Route an llm_log live_tokens heartbeat to the sidecar as its OWN
        `live_tokens` event. The payload carries a reserved `event` key
        (its self-describing type) — passing it straight through as
        ``emit("job_progress", **payload)`` collided with emit()'s
        positional `event` arg (a swallowed TypeError that silently
        dropped every hosted heartbeat), and folding it into job_progress
        also lost the discriminator the Rust overlay keys on. Attribution
        rides the payload's own client_job_id (stamped by _LiveStreamEmitter
        from the run's LlmLogState.job_id); an unattributed heartbeat (a
        stray shared-thread tick with no run identity) is dropped rather
        than mis-routed."""
        p = dict(payload)
        p.pop("event", None)
        if not p.get("client_job_id"):
            return
        self._emit("live_tokens", **p)

    def submit(self, req: dict) -> None:
        """Enqueue a job request (already shape-checked by the sidecar).
        Fields mirror the runner CLI: paths, mode, job_type, subject,
        sentiment, set_id, resume_run_dir, resume_run_id — plus
        client_job_id, the Rust-side correlation id echoed on every
        event this job emits."""
        cid = req.get("client_job_id")
        token = CancelToken()
        thread = threading.Thread(
            target=self._run_one, args=(req, token), name=f"job-{cid}", daemon=True
        )
        with self._guard:
            self._running.add(cid)
            self._cancels[cid] = token
            self._threads[cid] = thread
        self._emit("job_queued", client_job_id=cid)
        thread.start()

    def shutdown(self, timeout: float = 10.0) -> None:
        """Cooperatively cancel every in-flight job and wait briefly for
        them to unwind. Called on sidecar stdin-EOF: without it, process
        exit daemon-kills live jobs mid-generation. Firing their tokens
        instead lets each run reach a phase-boundary / owner cancel-poll,
        unwind with RunCancelled, and leave RESUMABLE state behind — the
        graceful equivalent of the old process-kill. Bounded by ``timeout``
        so app-exit never hangs on a job that's between polls (a daemon
        thread still dies at process exit if it outruns the deadline, no
        worse than before)."""
        with self._guard:
            tokens = list(self._cancels.values())
            threads = list(self._threads.values())
        for token in tokens:
            token.request("paused")  # shutdown → resumable, not a user cancel
        deadline = time.monotonic() + timeout
        for t in threads:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            t.join(timeout=remaining)

    def cancel(self, client_job_id: str, reason: str = "cancelled") -> None:
        """Fire the job's cooperative-cancel token. ``reason`` carries the
        intent from Rust's terminate_run: "cancelled" (user Stop →
        terminal, the job's vault overlay is reverted) or "paused"
        (resumable — ledger PAUSED, overlay kept for resume). A cancel for
        an id that isn't in flight (already finished / never queued) is an
        honest refusal, not a silent drop."""
        with self._guard:
            token = self._cancels.get(client_job_id)
        if token is None:
            self._emit(
                "job_cancel_result",
                client_job_id=client_job_id,
                cancelled=False,
                reason="no such job in flight",
            )
            return
        token.request(reason)
        self._emit(
            "job_cancel_result", client_job_id=client_job_id, cancelled=True,
        )

    def _run_one(self, req: dict, token: CancelToken) -> None:
        import engine.runner as runner

        cid = req.get("client_job_id")

        def sink(payload: dict, _cid=cid) -> None:
            self._emit("job_progress", client_job_id=_cid, **payload)

        runner._PROGRESS_TLS.sink = sink
        try:
            from pathlib import Path

            paths = list(req.get("paths") or [])
            runner.run(
                paths,
                str(req.get("mode") or "local"),
                # No silent default: the CLI failed loud on a missing
                # subject (pre-wizard configs must refuse, not run with a
                # placeholder narrator) — run() enforces it and the error
                # maps to job_done ok=false.
                subject=req.get("subject"),
                sentiment=str(req.get("sentiment") or "neutral"),
                job_type=str(req.get("job_type") or "full-pipeline"),
                set_id=req.get("set_id"),
                resume_run_dir=(
                    Path(req["resume_run_dir"]) if req.get("resume_run_dir") else None
                ),
                resume_run_id=req.get("resume_run_id"),
                run_name=req.get("run_name"),
                cancel_token=token,
            )
            self._emit("job_done", client_job_id=cid, ok=True)
        except RunCancelled:
            # Cooperative stop — a cancel is NOT a failure (no error field;
            # the run left resumable state behind).
            self._emit("job_done", client_job_id=cid, ok=False, cancelled=True)
        except SystemExit as e:  # runner CLI-era exits map to failure codes
            self._emit("job_done", client_job_id=cid, ok=False,
                       error=f"exit {e.code}")
        except Exception as e:
            self._emit("job_done", client_job_id=cid, ok=False,
                       error=f"{type(e).__name__}: {e}",
                       trace=traceback.format_exc()[-2000:])
        finally:
            runner._PROGRESS_TLS.sink = None
            with self._guard:
                self._running.discard(cid)
                # Pop only if still ours — a rapid resubmit reusing this cid
                # (pause→resume) may already have bound a fresh token.
                if self._cancels.get(cid) is token:
                    del self._cancels[cid]
                    self._threads.pop(cid, None)
