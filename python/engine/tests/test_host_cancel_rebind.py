"""Chat Stop / corpus+convo rebind are IN-PROCESS frames on the engine host.

The engine host is the ONE live-app process: it hosts every pipeline job
alongside chat on one resident model. These tests pin the survival
contract that motivated the frames: a chat Stop (``chat_cancel``) and a
source/conversation switch (``rebind``) must leave the process — and
every hosted job — running. The pre-frame behavior (SIGKILL + respawn
from the Rust shell) killed all hosted jobs with the process.

The survival tests drive the REAL host loop end-to-end: ``host.main()``
on a background thread fed newline-framed stdin, a real ``JobHost``
hosting gated jobs on real threads, and a real kernel chat turn whose
provider blocks polling ``cancellation_manager.aborted()`` — the exact
contract the mlx generation owner honours — so the only way the turn
stops is the real abort chain (frame → CancelToken → bound
CancellationManager → provider poll).
"""
from __future__ import annotations

import json
import queue
import threading
import time

import pytest

from engine import host
from kernel.abstractions import InferenceProvider, LlmResponse
from kernel.enums import LlmStatus


# ── Harness ──────────────────────────────────────────────────────────────────


class _FeedableStdin:
    """A stdin whose lines the test feeds one at a time, so frames can be
    interleaved with assertions while the host loop runs on its thread."""

    def __init__(self):
        self._q: queue.Queue[str] = queue.Queue()

    def feed(self, obj: dict) -> None:
        self._q.put(json.dumps(obj) + "\n")

    def feed_eof(self) -> None:
        self._q.put("")

    def readline(self) -> str:
        return self._q.get()

    def isatty(self) -> bool:
        return False


class _Events:
    """Thread-safe capture of every ``host._emit`` event."""

    def __init__(self):
        self._lock = threading.Lock()
        self._items: list[dict] = []

    def __call__(self, event: str, **payload) -> None:
        with self._lock:
            self._items.append({"event": event, **payload})

    def named(self, name: str) -> list[dict]:
        with self._lock:
            return [e for e in self._items if e["event"] == name]

    def wait_for(self, name: str, n: int = 1, timeout: float = 10.0) -> list[dict]:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            got = self.named(name)
            if len(got) >= n:
                return got
            time.sleep(0.01)
        raise AssertionError(f"never saw {n}x {name}; have: {self._items}")


class _BlockingProvider(InferenceProvider):
    """Blocks inside ``run()`` polling the bound env's
    ``cancellation_manager.aborted()`` — the same per-token poll contract
    the mlx generation owner implements — so ONLY a real abort reaching
    the turn's CancellationManager can stop the in-flight generation.
    Times out (rather than hangs) so a missing cancel fails the test
    instead of wedging the suite."""

    def __init__(self):
        self.entered = threading.Event()
        self.abort_seen = threading.Event()

    def name(self):
        return "blocking-until-aborted"

    def run(self, call, execution_env) -> LlmResponse:
        self.entered.set()
        cm = execution_env.cancellation_manager
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            if cm.aborted():
                self.abort_seen.set()
                return LlmResponse.from_status(LlmStatus.ABORTED, 0.0)
            time.sleep(0.01)
        return LlmResponse(
            None, "TIMED-OUT-NEVER-CANCELLED", None, 1, 1, 0, 0, 1.0, 1.0
        )

    def inject_errors(self, phase, errors):
        pass

    def attestations(self, models):
        return []


def _install_chat_provider(monkeypatch, provider):
    """Route the host's per-turn kernel chat through ``provider`` — the
    real ``run_chat_turn`` + ChatJob + ChatPhase run unchanged; only the
    model at the bottom is substituted (same seam as the mlx/TEE
    providers)."""
    from engine import env as engine_env
    from engine.models import PipelineModelSpec
    from engine.llm_log import KernelTelemetryHook
    from kernel.enums import PhaseName
    from kernel.execution_env import ExecutionEnv

    def _fake_build_env(mode, session_id=None, payload_sink=None,
                        failure_payload_sink=None, extra_hooks=None,
                        caching=True, chat=False):
        spec = PipelineModelSpec(provider, "chat-model-x", 131_000,
                                 max_parallelism=4)
        env = ExecutionEnv()
        for pn in PhaseName:
            if pn.does_llm_call():
                env.register_spec(pn, spec, spec, False)
        env.register_llm_hook(KernelTelemetryHook(
            session_id=session_id, payload_sink=payload_sink, mode=mode))
        for hook in extra_hooks or []:
            env.register_llm_hook(hook)
        return env

    monkeypatch.setattr(engine_env, "build_env", _fake_build_env)


def _gate_job_runner(monkeypatch):
    """Replace ``runner.run`` with a gate: each hosted job's REAL thread
    blocks until the test releases it — live stand-ins for multi-minute
    ingestions."""
    import engine.runner as runner
    import engine.llm_log as llm_log

    gate = threading.Event()
    started: list[str] = []

    def fake_run(paths, mode_str, **kw):
        started.append(kw.get("run_name") or "?")
        assert gate.wait(timeout=15), "job gate never released"

    monkeypatch.setattr(runner, "run", fake_run)
    monkeypatch.setattr(runner, "_PROGRESS_SINK", None)
    monkeypatch.setattr(llm_log, "LIVE_TOKENS_SINK", None)
    return gate, started


@pytest.fixture
def host_loop(tmp_path, monkeypatch):
    """A live ``host.main()`` on a background thread with isolated roots,
    captured events, a feedable stdin, and fresh module state. Yields
    ``(stdin, events)``; teardown feeds EOF and joins the loop."""
    monkeypatch.setenv("BASEVAULT_JOBS_ROOT", str(tmp_path / "jobs"))
    monkeypatch.setenv("BASEVAULT_CHATS_ROOT", str(tmp_path / "chats"))
    monkeypatch.setenv("BASEVAULT_AGENT", "app")

    events = _Events()
    stdin = _FeedableStdin()
    monkeypatch.setattr(host, "_emit", events)
    monkeypatch.setattr(host.sys, "stdin", stdin)
    monkeypatch.setattr(host, "_read_app_config", lambda: {})
    monkeypatch.setattr(host, "_warm_client", lambda: None)
    # Fresh per-test module state (the real process holds these for life).
    monkeypatch.setattr(host, "_JOB_HOST", None)
    monkeypatch.setattr(host, "_CHAT_QUEUE", queue.Queue())
    monkeypatch.setattr(host, "_TELEMETRY_WIRED", [False])
    monkeypatch.setattr(host, "_DEFAULT_SESSION_DIR", None)
    monkeypatch.setattr(host, "_SESSION_START_PAYLOAD", [None])
    monkeypatch.setattr(host, "_SESSION_START_WRITTEN", [False])
    monkeypatch.setattr(host, "_SESSION_STORE_PATH", None)
    monkeypatch.setattr(host, "_SESSION_BOUND_RUN", None)

    thread = threading.Thread(target=host.main, daemon=True)
    thread.start()
    try:
        yield stdin, events
    finally:
        stdin.feed_eof()
        thread.join(timeout=15)
        assert not thread.is_alive(), "host loop did not shut down on EOF"


def _job_frame(cid: str) -> dict:
    return {"kind": "job", "job": {
        "client_job_id": cid, "paths": ["/x.txt"], "mode": "local",
        "job_type": "ingestion-fast", "subject": "the author",
        "run_name": cid,
    }}


# ── The survival contract ────────────────────────────────────────────────────


def test_chat_stop_cancels_turn_in_process_and_both_jobs_survive(
        host_loop, monkeypatch):
    """THE #1177 acceptance bar: with 2 jobs running, a chat Stop
    (``chat_cancel`` frame) stops the in-flight turn via the real abort
    chain — and both jobs, and the host itself, keep running."""
    stdin, events = host_loop
    provider = _BlockingProvider()
    _install_chat_provider(monkeypatch, provider)
    gate, started = _gate_job_runner(monkeypatch)

    # Two hosted jobs, live on their own threads.
    stdin.feed(_job_frame("j1"))
    stdin.feed(_job_frame("j2"))
    events.wait_for("job_queued", n=2)
    deadline = time.monotonic() + 10
    while len(started) < 2 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert len(started) == 2, "both job threads should be live"

    # A real chat turn, streaming (blocked in the provider's abort poll).
    stdin.feed({"kind": "turn", "query": "hello", "history": [],
                "turn_id": 7})
    assert provider.entered.wait(10), "turn never reached the provider"

    # Stop — the in-process frame, not a process kill.
    stdin.feed({"kind": "chat_cancel", "turn_id": 7})
    assert provider.abort_seen.wait(5), (
        "chat_cancel frame never aborted the in-flight turn's "
        "CancellationManager — the in-process Stop is not wired"
    )

    # The cancelled turn ends SILENTLY: no done (Rust already emitted
    # chatbot_stopped), and a user Stop is not an error.
    time.sleep(0.3)  # let the worker unwind through the remaining hops
    assert events.named("chatbot_done") == []
    assert events.named("chatbot_error") == []

    # THE point: both hosted jobs are untouched — still running, no
    # job_done, no cancel fired at them.
    assert events.named("job_done") == []
    assert events.named("job_cancel_result") == []

    # The host loop itself is alive and serving: a rebind round-trips.
    stdin.feed({"kind": "rebind", "store_path": "", "run_id": None,
                "selection": "user"})
    events.wait_for("chatbot_bound", n=1)

    # Release the jobs — they complete normally on the SAME process.
    gate.set()
    done = events.wait_for("job_done", n=2)
    assert all(d["ok"] is True for d in done)
    assert {d["client_job_id"] for d in done} == {"j1", "j2"}


def test_rebind_swaps_corpus_and_convo_in_process_jobs_survive(
        host_loop, monkeypatch, tmp_path):
    """A source/conversation switch is an in-place swap: the ``rebind``
    frame retargets the corpus binding + telemetry scope and re-emits
    ``chatbot_bound`` — while a hosted job runs on, untouched."""
    stdin, events = host_loop
    gate, started = _gate_job_runner(monkeypatch)

    stdin.feed(_job_frame("j1"))
    events.wait_for("job_queued", n=1)

    store = tmp_path / "logs" / "runB" / "vectors.db"
    convo = tmp_path / "chats" / "convoB"
    stdin.feed({"kind": "rebind", "store_path": str(store),
                "run_id": "set:vault", "selection": "user",
                "convo_dir": str(convo)})
    bound = events.wait_for("chatbot_bound", n=1)
    assert bound[0]["run"] == "set:vault"
    assert bound[0]["store_path"] == str(store)
    assert bound[0]["selection"] == "user"
    assert host._SESSION_STORE_PATH == store
    assert host._CONVO_DIR == convo

    # The job never noticed.
    assert events.named("job_done") == []
    assert events.named("job_cancel_result") == []
    gate.set()
    done = events.wait_for("job_done", n=1)
    assert done[0]["ok"] is True


def test_chat_cancel_for_queued_turn_skips_it_entirely(
        host_loop, monkeypatch):
    """A cancel racing a turn still queued behind another (the serial
    chat worker) marks it dead at the gate: when dequeued it runs
    nothing — no provider call, no done, no error."""
    stdin, events = host_loop
    provider = _BlockingProvider()
    _install_chat_provider(monkeypatch, provider)

    stdin.feed({"kind": "turn", "query": "first", "history": [],
                "turn_id": 21})
    assert provider.entered.wait(10)
    provider.entered.clear()

    # Turn 22 sits queued behind 21; cancel it before it ever starts,
    # then cancel 21 so the worker advances.
    stdin.feed({"kind": "turn", "query": "second", "history": [],
                "turn_id": 22})
    stdin.feed({"kind": "chat_cancel", "turn_id": 22})
    time.sleep(0.2)  # let the inline dispatch land before cancelling 21
    stdin.feed({"kind": "chat_cancel", "turn_id": 21})
    assert provider.abort_seen.wait(5)

    time.sleep(0.5)  # worker dequeues 22 → must skip it
    assert not provider.entered.is_set(), (
        "a turn cancelled while queued must never reach the provider"
    )
    assert events.named("chatbot_done") == []
    assert events.named("chatbot_error") == []


def test_stale_chat_cancel_is_a_noop(host_loop, monkeypatch):
    """A cancel for a finished/unknown turn does nothing — no error, no
    effect on the loop."""
    stdin, events = host_loop
    stdin.feed({"kind": "chat_cancel", "turn_id": 999})
    # Loop is still serving afterwards.
    stdin.feed({"kind": "rebind", "store_path": "", "run_id": None,
                "selection": "user"})
    events.wait_for("chatbot_bound", n=1)
    assert events.named("chatbot_error") == []


# ── Frame parsing ────────────────────────────────────────────────────────────


def _parse_one(monkeypatch, obj) -> tuple:
    import io
    monkeypatch.setattr(host.sys, "stdin", io.StringIO(json.dumps(obj) + "\n"))
    return host._read_one_request()


def test_read_one_request_parses_chat_cancel(monkeypatch):
    assert _parse_one(monkeypatch, {"kind": "chat_cancel", "turn_id": 5}) \
        == ("chat_cancel", 5)
    # Malformed turn_id → noop, never a crash of the read loop.
    assert _parse_one(monkeypatch, {"kind": "chat_cancel"}) == ("noop", None)
    assert _parse_one(monkeypatch, {"kind": "chat_cancel", "turn_id": "x"}) \
        == ("noop", None)


def test_rebind_ack_echoes_the_request_number(host_loop, tmp_path):
    """A corpus rebind's ``chatbot_bound`` carries the frame's ``req``, so
    the shell can match the acknowledgement to the request it answers; a
    frame without one gets an announcement without one."""
    stdin, events = host_loop
    store = tmp_path / "logs" / "runB" / "vectors.db"
    stdin.feed({"kind": "rebind", "store_path": str(store),
                "run_id": "set:vault", "selection": "user", "req": 7})
    bound = events.wait_for("chatbot_bound", n=1)
    assert bound[0]["req"] == 7
    stdin.feed({"kind": "rebind", "store_path": str(store),
                "run_id": "set:vault", "selection": "user"})
    bound = events.wait_for("chatbot_bound", n=2)
    assert "req" not in bound[1]


def test_read_one_request_parses_rebind(monkeypatch):
    kind, payload = _parse_one(monkeypatch, {
        "kind": "rebind", "store_path": "/s.db", "run_id": "set:vault",
        "selection": "user", "convo_dir": "/c",
    })
    assert kind == "rebind"
    assert payload["store_path"] == "/s.db"
    assert payload["convo_dir"] == "/c"
