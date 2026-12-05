"""In-process job host (#1043): jobs run CONCURRENTLY (one thread
each — throttling belongs to the schedulers), progress rides the
sidecar emitter with per-thread attribution (never stdout), live-token
heartbeats route as an attributed `live_tokens` event, and a cancel
fires the job's cooperative CancelToken (an unknown id is refused)."""
import threading
import time

import engine.runner as runner
from engine.job_host import JobHost


class _Emitted:
    def __init__(self):
        self.events = []
        self.lock = threading.Lock()

    def __call__(self, event, **payload):
        with self.lock:
            self.events.append({"event": event, **payload})

    def named(self, name):
        with self.lock:
            return [e for e in self.events if e["event"] == name]

    def wait_for(self, name, n=1, timeout=10):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if len(self.named(name)) >= n:
                return self.named(name)
            time.sleep(0.01)
        raise AssertionError(f"never saw {n}× {name}: {self.events}")


def test_job_runs_through_runner_with_sink_and_events(monkeypatch):
    emitted = _Emitted()
    seen = {}

    def fake_run(paths, mode_str, subject, sentiment, job_type, set_id,
                 resume_run_dir, resume_run_id, run_name, cancel_token=None):
        seen["args"] = (paths, mode_str, subject, job_type, run_name)
        assert cancel_token is not None  # the host threads a per-job token
        assert getattr(runner._PROGRESS_TLS, "sink", None) is not None  # bound on this job thread
        runner._progress_out({"stage": "extract"})

    import engine.llm_log as llm_log
    monkeypatch.setattr(runner, "_PROGRESS_SINK", None)
    monkeypatch.setattr(llm_log, "LIVE_TOKENS_SINK", None)
    monkeypatch.setattr(runner, "run", fake_run)
    host = JobHost(emitted)
    host.submit({"client_job_id": "j1", "paths": ["/x.png"],
                 "mode": "local", "job_type": "ingestion-fast",
                 "subject": "the author", "run_name": "j1"})
    done = emitted.wait_for("job_done")
    assert done[0]["ok"] is True and done[0]["client_job_id"] == "j1"
    assert seen["args"] == (["/x.png"], "local", "the author", "ingestion-fast", "j1")
    prog = emitted.named("job_progress")
    assert prog and prog[0]["stage"] == "extract" and prog[0]["client_job_id"] == "j1"
    # host installs a protocol-safe GLOBAL fallback (shared scheduler
    # threads have no TLS sink) — it must be set, and unattributed
    assert callable(runner._PROGRESS_SINK)


def test_jobs_run_concurrently_and_failure_maps_to_event(monkeypatch):
    emitted = _Emitted()
    started = []
    gate = threading.Event()

    def fake_run(paths, mode_str, **kw):
        started.append(mode_str)
        if mode_str == "local":
            gate.wait(timeout=5)
        else:
            raise RuntimeError("boom")

    import engine.llm_log as llm_log
    monkeypatch.setattr(runner, "_PROGRESS_SINK", None)
    monkeypatch.setattr(llm_log, "LIVE_TOKENS_SINK", None)
    monkeypatch.setattr(runner, "run", fake_run)
    host = JobHost(emitted)
    host.submit({"client_job_id": "a", "paths": ["p"], "mode": "local"})
    host.submit({"client_job_id": "b", "paths": ["p"], "mode": "tee"})
    # b does NOT wait for a: it starts (and fails) while a is still running
    done = emitted.wait_for("job_done")
    assert done[0]["client_job_id"] == "b"
    assert done[0]["ok"] is False and "boom" in done[0]["error"]
    assert sorted(started) == ["local", "tee"]  # both started concurrently
    gate.set()
    done = emitted.wait_for("job_done", n=2)
    a = [d for d in done if d["client_job_id"] == "a"][0]
    assert a["ok"] is True


def test_concurrent_progress_attribution_is_per_job(monkeypatch):
    emitted = _Emitted()
    barrier = threading.Barrier(2, timeout=5)

    def fake_run(paths, mode_str, **kw):
        barrier.wait()  # both jobs in-flight simultaneously
        runner._progress_out({"stage": mode_str})
        barrier.wait()

    import engine.llm_log as llm_log
    monkeypatch.setattr(runner, "_PROGRESS_SINK", None)
    monkeypatch.setattr(llm_log, "LIVE_TOKENS_SINK", None)
    monkeypatch.setattr(runner, "run", fake_run)
    host = JobHost(emitted)
    host.submit({"client_job_id": "L", "paths": ["p"], "mode": "local"})
    host.submit({"client_job_id": "T", "paths": ["p"], "mode": "tee"})
    emitted.wait_for("job_done", n=2)
    tags = {e["stage"]: e["client_job_id"] for e in emitted.named("job_progress")}
    assert tags == {"local": "L", "tee": "T"}  # no cross-attribution


def test_cancel_unknown_job_is_refused(monkeypatch):
    """A cancel for an id that isn't in flight (already finished / never
    queued) is an honest refusal, not a silent drop."""
    emitted = _Emitted()
    monkeypatch.setattr(runner, "run", lambda *a, **k: None)
    host = JobHost(emitted)
    host.cancel("whatever")
    res = emitted.wait_for("job_cancel_result")[0]
    assert res["cancelled"] is False and res["reason"]


def test_cancel_fires_token_and_maps_to_cancelled_done(monkeypatch):
    """A cancel for an in-flight job fires its CancelToken; the run
    observes it and unwinds with RunCancelled, which the host maps to a
    cancelled job_done (ok=False, cancelled=True) — NOT a failure."""
    from engine.job_cancel import RunCancelled

    emitted = _Emitted()
    started = threading.Event()

    def fake_run(paths, mode_str, cancel_token=None, **kw):
        started.set()
        # Cooperative stop: spin until the token fires, then unwind exactly
        # as a phase-boundary / owner cancel-poll check would.
        for _ in range(2000):
            if cancel_token is not None and cancel_token.cancelled:
                raise RunCancelled()
            time.sleep(0.005)

    import engine.llm_log as llm_log
    monkeypatch.setattr(runner, "_PROGRESS_SINK", None)
    monkeypatch.setattr(llm_log, "LIVE_TOKENS_SINK", None)
    monkeypatch.setattr(runner, "run", fake_run)
    host = JobHost(emitted)
    host.submit({"client_job_id": "jx", "paths": ["p"], "mode": "local"})
    assert started.wait(timeout=5)
    host.cancel("jx")
    res = emitted.wait_for("job_cancel_result")[0]
    assert res["cancelled"] is True and res["client_job_id"] == "jx"
    done = emitted.wait_for("job_done")[0]
    assert done["client_job_id"] == "jx"
    assert done["ok"] is False and done.get("cancelled") is True
    assert "error" not in done  # a cancel is not a failure


def test_shutdown_cooperatively_cancels_and_joins_inflight_jobs(monkeypatch):
    """On sidecar stdin-EOF, shutdown() fires every in-flight job's
    CancelToken and joins the threads, so a live job unwinds to a cancelled
    (resumable) job_done instead of being daemon-killed mid-generation. The
    bookkeeping (running / cancels / threads) is empty once it returns."""
    from engine.job_cancel import RunCancelled

    emitted = _Emitted()
    started = threading.Event()

    def fake_run(paths, mode_str, cancel_token=None, **kw):
        started.set()
        # Long-running until cancelled — exactly what shutdown must interrupt.
        for _ in range(4000):
            if cancel_token is not None and cancel_token.cancelled:
                raise RunCancelled()
            time.sleep(0.005)

    import engine.llm_log as llm_log
    monkeypatch.setattr(runner, "_PROGRESS_SINK", None)
    monkeypatch.setattr(llm_log, "LIVE_TOKENS_SINK", None)
    monkeypatch.setattr(runner, "run", fake_run)
    host = JobHost(emitted)
    host.submit({"client_job_id": "jz", "paths": ["p"], "mode": "local"})
    assert started.wait(timeout=5)
    host.shutdown(timeout=5)
    done = emitted.wait_for("job_done")[0]
    assert done["client_job_id"] == "jz"
    assert done["ok"] is False and done.get("cancelled") is True  # cooperative
    assert "error" not in done  # a shutdown cancel is not a failure
    assert not host._running and not host._cancels and not host._threads


def test_live_tokens_route_as_attributed_event(monkeypatch):
    """Regression: hosted live-token heartbeats must reach the sidecar as a
    DISTINCT `live_tokens` event carrying client_job_id — NOT folded into
    job_progress (which collided with emit()'s positional `event` arg, a
    swallowed TypeError that silently dropped every hosted heartbeat, and
    also lost the discriminator the Rust overlay keys on)."""
    import engine.llm_log as llm_log

    emitted = _Emitted()
    monkeypatch.setattr(llm_log, "LIVE_TOKENS_SINK", None)
    JobHost(emitted)  # installs the process-global live-tokens sink
    # A heartbeat shaped exactly as _LiveStreamEmitter builds it: its OWN
    # "event" key plus the run's client_job_id.
    llm_log.LIVE_TOKENS_SINK({
        "event": "live_tokens", "client_job_id": "run-A", "call_id": "c1",
        "completion_tokens": 7, "reasoning_tokens": 0, "content_tokens": 7,
        "last_token_ms": 120,
    })
    lt = emitted.named("live_tokens")
    assert len(lt) == 1
    assert lt[0]["client_job_id"] == "run-A" and lt[0]["call_id"] == "c1"
    assert lt[0]["content_tokens"] == 7
    assert not emitted.named("job_progress")  # never folded / never collided
    # An UNattributed heartbeat (no client_job_id) is dropped, not misrouted.
    llm_log.LIVE_TOKENS_SINK({"event": "live_tokens", "call_id": "c2"})
    assert len(emitted.named("live_tokens")) == 1


def test_token_for_env_reads_base_env_private_hooks():
    """Regression: the run binds its cancel token against the BASE
    ExecutionEnv, whose hooks live in the PRIVATE `_llm_hooks` — only the
    bound per-call env exposes the public `llm_hooks`. token_for_env must
    walk BOTH; reading only the public name returned the global state
    (token None) so nothing ever bound and a pause never aborted the
    in-flight stage."""
    from types import SimpleNamespace

    from engine.job_cancel import token_for_env, CancelToken
    from engine.llm_log import KernelTelemetryHook, LlmLogState

    state = LlmLogState()
    tok = CancelToken()
    state.cancel_token = tok
    hook = KernelTelemetryHook(log_state=state)
    # base-env shape (what build_env populates): private _llm_hooks
    assert token_for_env(SimpleNamespace(_llm_hooks=[hook])) is tok
    # bound per-call env shape: public llm_hooks
    assert token_for_env(SimpleNamespace(llm_hooks=[hook])) is tok
    # no telemetry hook → no token
    assert token_for_env(SimpleNamespace(_llm_hooks=[])) is None
    assert token_for_env(None) is None


def test_cancel_token_binding_aborts_live_and_next_phase():
    """CancelToken semantics: request() aborts the manager bound right now,
    and a manager that binds AFTER a cancel (the between-bind race) is
    aborted immediately on bind so it no-ops instead of doing real work."""
    from engine.job_cancel import CancelToken

    class _CM:
        def __init__(self):
            self.aborts = 0

        def abort(self):
            self.aborts += 1

    tok = CancelToken()
    live = _CM()
    tok.bind(live)
    assert not tok.cancelled
    tok.request()
    assert tok.cancelled and live.aborts == 1  # live manager aborted
    tok.unbind(live)
    nxt = _CM()
    tok.bind(nxt)  # cancel already fired
    assert nxt.aborts == 1  # aborted on bind, no real work


def test_missing_subject_fails_loud_like_the_cli(monkeypatch):
    """Parity with the spawn world: a job without a configured subject
    REFUSES (run()'s own guard) — never silently runs with a
    placeholder narrator."""
    import engine.llm_log as llm_log

    emitted = _Emitted()
    monkeypatch.setattr(runner, "_PROGRESS_SINK", None)
    monkeypatch.setattr(llm_log, "LIVE_TOKENS_SINK", None)
    host = JobHost(emitted)
    host.submit({"client_job_id": "nosubj", "paths": ["/x.md"], "mode": "local"})
    done = emitted.wait_for("job_done")[0]
    assert done["ok"] is False
    assert "subject" in done["error"].lower()
