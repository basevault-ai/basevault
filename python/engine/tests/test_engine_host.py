"""Sidecar event-surface guards.

Focused on #558: every ``chatbot_done`` must carry the session's bound
``run`` so the UI can PIN it onto the persisted turn. Without the stamp
a restored citation has no run identity of its own and falls back to
transient live-bind state — dead after a restart, mis-targeted across a
run switch. These exercise the pure-conversation path (no retrieval /
store) so the guard stays isolated from the LLM + vector store.
"""
from __future__ import annotations

import pytest

from engine import host as cs


@pytest.fixture(autouse=True)
def _reset_session_warm_flag():
    # #1064 one-warm-per-session flag is module-global; isolate it so a warm
    # in one test can't suppress a warm another test asserts (or vice versa).
    cs._WARMED_ONCE.clear()
    yield
    cs._WARMED_ONCE.clear()


class _FakeResult:
    def __init__(self, content: str) -> None:
        self.content = content


def _capture_emits(monkeypatch):
    events: list[dict] = []

    def fake_emit(event, **payload):
        payload["event"] = event
        events.append(payload)

    monkeypatch.setattr(cs, "_emit", fake_emit)
    monkeypatch.setattr(cs, "_read_app_config", lambda: {})
    return events


def test_chatbot_done_carries_bound_run_on_conversation_turn(monkeypatch):
    events = _capture_emits(monkeypatch)
    # Plain reply, no tool call → the conversation branch.
    monkeypatch.setattr(
        cs, "_tracked_complete",
        lambda *a, **k: _FakeResult("Sure, happy to chat."),
    )
    monkeypatch.setattr(cs, "_SESSION_BOUND_RUN", "run-A")

    cs._run("hello there", [])

    done = [e for e in events if e["event"] == "chatbot_done"]
    assert len(done) == 1
    assert done[0]["resources"] is None
    # The pin: this turn travels with the run it was answered against.
    assert done[0]["run"] == "run-A"


@pytest.mark.parametrize("selection", ["user", "default"])
def test_chatbot_done_says_whether_its_run_was_picked_by_hand(monkeypatch, selection):
    # The UI records it on the turn: reopening the conversation restores a
    # hand-picked source as a pick, and any other source as the default.
    events = _capture_emits(monkeypatch)
    monkeypatch.setattr(
        cs, "_tracked_complete",
        lambda *a, **k: _FakeResult("Sure, happy to chat."),
    )
    monkeypatch.setattr(cs, "_SESSION_BOUND_RUN", "file:notes.md")
    monkeypatch.setattr(cs, "_SESSION_BOUND_SELECTION", selection)

    cs._run("hello there", [])

    done = [e for e in events if e["event"] == "chatbot_done"]
    assert [(d["run"], d["selection"]) for d in done] == [("file:notes.md", selection)]


def test_chatbot_done_carries_bound_run_on_empty_query(monkeypatch):
    events = _capture_emits(monkeypatch)
    monkeypatch.setattr(cs, "_SESSION_BOUND_RUN", "run-B")

    cs._run("   ", [])

    done = [e for e in events if e["event"] == "chatbot_done"]
    assert len(done) == 1
    assert done[0]["run"] == "run-B"


def test_telemetry_dir_scopes_to_active_conversation(monkeypatch, tmp_path):
    # #565: when the shell scopes the active conversation (a ``rebind``
    # frame's ``convo_dir`` — the spawn-time env var is gone, #1177),
    # this thread's calls/payloads land THERE — not the shared firehose.
    convo = tmp_path / "2026-05-02T13-30-11Z-conversation-3"
    monkeypatch.setattr(cs, "_TELEMETRY_WIRED", [False])
    monkeypatch.setattr(cs, "_CONVO_DIR", None)
    cs._set_convo_dir(str(convo))
    assert cs._telemetry_dir() == convo


def test_telemetry_dir_mints_default_session_when_unscoped(
    monkeypatch, tmp_path
):
    # No conversation scope (ad-hoc host, no rebind frame carried one)
    # → a fresh <iso-z>-<short-id> session under chats_root(), never the
    # bare root. Cached per process so every turn's calls land in the
    # same session dir.
    monkeypatch.setattr(cs, "_DEFAULT_SESSION_DIR", None)
    monkeypatch.setattr(cs, "_CONVO_DIR", None)
    monkeypatch.setenv("BASEVAULT_CHATS_ROOT", str(tmp_path))
    d = cs._telemetry_dir()
    assert d.parent == tmp_path
    assert d != tmp_path              # a session subdir, not the root
    assert cs._telemetry_dir() == d   # cached, stable across calls


def test_chatbot_done_run_is_null_when_no_run_bound(monkeypatch):
    # No processed run → bound run is None; the stamp is still present
    # (the UI distinguishes "no run" from "field missing / legacy").
    events = _capture_emits(monkeypatch)
    monkeypatch.setattr(
        cs, "_tracked_complete",
        lambda *a, **k: _FakeResult("Just talking."),
    )
    monkeypatch.setattr(cs, "_SESSION_BOUND_RUN", None)

    cs._run("hi", [])

    done = [e for e in events if e["event"] == "chatbot_done"]
    assert len(done) == 1
    assert "run" in done[0]
    assert done[0]["run"] is None


def test_yaml_block_uses_explicit_indent_indicator_for_safe_first_line():
    """Per-turn ``llm-payloads.yaml`` uses ``|2-`` (literal block, strip
    trailing newlines, explicit indent indicator 2). Without the
    explicit ``2`` a body whose first content line happens to start
    with extra whitespace would mis-set YAML's auto-detected indent and
    the parser would either reject the doc or strip the wrong number
    of leading spaces from every line. Folded in here per slice-2
    reviewer feedback."""
    from engine.llm_log import _yaml_block

    # Indent 4 (the actual call-site offset for `request:` /
    # `response:` inside the `calls:` list).
    block = _yaml_block("request", "    starts with leading spaces", indent=4)
    assert "|2-\n" in block
    assert "|-\n" not in block

    # The block round-trips through any standard YAML parser without
    # auto-indent ambiguity. We don't import a YAML library here
    # (yaml.safe_load isn't in the unit-test surface); instead, pin
    # the textual shape of the body lines.
    lines = block.splitlines()
    # `    request: |2-`, then body lines indented 6 spaces.
    assert lines[0] == "    request: |2-"
    assert lines[1] == "          starts with leading spaces"


# ── Set-store binding derivations (#618: chat over live per-set DBs) ─────────


def test_set_store_label_and_run_dir():
    from pathlib import Path
    import engine.host as cs

    set_store = Path.home() / ".basevault" / "vault" / "set-vault" / "vectors.db"
    assert cs._set_id_of(set_store) == "vault"
    assert cs._bound_run_name(set_store) == "set:vault"
    # No run dir behind a set DB: telemetry derivations must get None,
    # never a parent³ walk into ~/.basevault garbage.
    assert cs._run_dir_of(set_store) is None

    run = Path("/jobs/ingestion-full/2026-07-06T00-00-00Z-ab12")
    run_store = run / "stages" / "08-embeddings" / "vectors.db"
    assert cs._set_id_of(run_store) is None
    assert cs._bound_run_name(run_store) == "2026-07-06T00-00-00Z-ab12"
    assert cs._run_dir_of(run_store) == run


def test_set_turn_none_run_dir_is_tolerated_by_telemetry_seams():
    """The set-binding None run_dir must be safe at the exact seams a
    set turn exercises: resolve_perma_id(None) → None (so the
    run-marker block's `run_pid is not None` gate skips), and the
    run-dir consumers never see a set store's parents."""
    from engine import shareable
    import engine.host as cs
    from pathlib import Path

    assert shareable.resolve_perma_id(None) is None
    assert shareable.resolve_perma_id(
        cs._run_dir_of(
            Path.home() / ".basevault" / "vault" / "set-vault" / "vectors.db")
    ) is None


# ── Prewarm the local prefill cache on entering local mode (#1060) ──────────


def test_prewarm_frame_dispatches(monkeypatch):
    """A ``{"kind":"prewarm"}`` stdin frame parses to the ``prewarm`` action
    (no payload, no turn_id) so the request loop can launch the warm."""
    import io

    monkeypatch.setattr(cs.sys, "stdin", io.StringIO('{"kind": "prewarm"}\n'))
    assert cs._read_one_request() == ("prewarm", None)


def test_prewarm_suppressed_in_cli_spawned_sidecar(monkeypatch):
    """A CLI-spawned sidecar (BASEVAULT_CHATBOT_CLI=1) must not prewarm — the
    warm writes a local-cache-warmup job record, an app-only concern that
    polluted the store when the CLI fired it. The launch is a no-op."""
    started = []
    monkeypatch.setattr(
        cs.threading, "Thread",
        lambda *a, **k: started.append((a, k)) or _NeverStart())
    monkeypatch.setenv("BASEVAULT_CHATBOT_CLI", "1")
    cs._launch_prewarm()
    assert started == []
    # Without the flag it launches as usual.
    monkeypatch.delenv("BASEVAULT_CHATBOT_CLI", raising=False)
    cs._launch_prewarm()
    assert len(started) == 1


def test_attest_suppressed_in_cli_spawned_sidecar(monkeypatch):
    """A CLI-spawned sidecar must not run attestation (app-only). A stray
    attest frame reports unsupported instead of launching a verify thread."""
    events = _capture_emits(monkeypatch)
    launched = []
    monkeypatch.setattr(
        cs.threading, "Thread",
        lambda *a, **k: launched.append((a, k)) or _NeverStart())
    monkeypatch.setenv("BASEVAULT_CHATBOT_CLI", "1")
    cs._launch_attest({"attest_id": "abc"})
    assert launched == []
    assert events and events[-1]["event"] == "attestation_result"
    assert events[-1]["attest_id"] == "abc"
    assert "error" in events[-1]["result"]


class _NeverStart:
    def start(self):
        pass


def test_prewarm_uses_real_first_turn_builder_so_prefix_is_identical(monkeypatch):
    """PROOF of the cache HIT (not merely a preloaded model): the prewarm
    prefixes the model with the EXACT persona+tools preamble the first real
    ``decision`` turn builds. Sharing ``build_chat_prompt`` guarantees the
    system (persona + tool protocol) message is byte-identical, so the first
    real turn's common-prefix trim reuses the whole preamble KV and prefills
    only its diverging user query."""
    from engine.chatbot import build_chat_prompt

    captured = {}
    monkeypatch.setattr(cs, "_read_app_config", lambda: {"mode": "local"})
    monkeypatch.setattr(cs, "_resolve_chatbot_mode", lambda cfg: cs.Mode.LOCAL)
    monkeypatch.setattr(cs, "local_backend", lambda: "mlx")
    monkeypatch.setattr(cs, "local_model_id", lambda: "mlx-community/Qwen3.5-9B-4bit")
    import engine.mlx_provider as mp
    monkeypatch.setattr(
        mp, "prewarm_chat_prefix",
        lambda model_id, messages: captured.update(model=model_id, messages=messages),
    )

    cs._prewarm_local_chat()

    assert captured["model"] == "mlx-community/Qwen3.5-9B-4bit"
    # The prewarm prompt IS the real first-turn builder with an empty
    # query, threaded with the same session knobs a real turn resolves
    # (web_search flag off for this config; today's date pinned).
    import time as _time
    today = _time.strftime("%Y-%m-%d")
    assert captured["messages"] == build_chat_prompt(
        "", None, web_search=False, today=today,
    )
    # And its persona+tools system message is byte-identical to what a real
    # first turn (any query) puts in front — the shared prefix the trim hits.
    real_first_turn = build_chat_prompt(
        "what did I log today?", None, web_search=False, today=today,
    )
    assert captured["messages"][0] == real_first_turn[0]
    assert captured["messages"][0]["role"] == "system"
    # everything before the diverging user query is identical
    assert captured["messages"][:-1] == real_first_turn[:-1]


def test_prewarm_skips_when_not_local(monkeypatch):
    """LOCAL-mode only: a TEE session never loads a local model to warm it."""
    monkeypatch.setattr(cs, "_read_app_config", lambda: {"mode": "tee"})
    monkeypatch.setattr(cs, "_resolve_chatbot_mode", lambda cfg: cs.Mode.TEE)
    called = []
    import engine.mlx_provider as mp
    monkeypatch.setattr(mp, "prewarm_chat_prefix", lambda *a, **k: called.append(a))
    cs._prewarm_local_chat()
    assert called == []


def test_prewarm_skips_when_backend_not_mlx(monkeypatch):
    """The Ollama daemon owns residency and exposes no in-process prefix
    cache, so there is nothing here to prewarm."""
    monkeypatch.setattr(cs, "_read_app_config", lambda: {"mode": "local"})
    monkeypatch.setattr(cs, "_resolve_chatbot_mode", lambda cfg: cs.Mode.LOCAL)
    monkeypatch.setattr(cs, "local_backend", lambda: "ollama")
    called = []
    import engine.mlx_provider as mp
    monkeypatch.setattr(mp, "prewarm_chat_prefix", lambda *a, **k: called.append(a))
    cs._prewarm_local_chat()
    assert called == []


def test_prewarm_dedupes_when_already_in_flight(monkeypatch):
    """A duplicate trigger while a prewarm holds the lock is dropped, not
    queued — entering local mode can fire more than once, but two concurrent
    preamble prefills are pointless."""
    monkeypatch.setattr(cs, "_read_app_config", lambda: {"mode": "local"})
    monkeypatch.setattr(cs, "_resolve_chatbot_mode", lambda cfg: cs.Mode.LOCAL)
    monkeypatch.setattr(cs, "local_backend", lambda: "mlx")
    monkeypatch.setattr(cs, "local_model_id", lambda: "M")
    called = []
    import engine.mlx_provider as mp
    monkeypatch.setattr(mp, "prewarm_chat_prefix", lambda *a, **k: called.append(a))

    # Hold the lock as if a prewarm is already running, then trigger again.
    assert cs._PREWARM_LOCK.acquire(blocking=False)
    try:
        cs._prewarm_local_chat()  # should see the lock held and bail
        assert called == []
    finally:
        cs._PREWARM_LOCK.release()
    # once free, it runs
    cs._prewarm_local_chat()
    assert len(called) == 1


# ── #1064: attestation on the host process (no per-verify subprocess) ─────────


def test_attest_frame_dispatches(monkeypatch):
    """An ``{"kind":"attest", ...}`` stdin frame parses to the ``attest``
    action carrying attest_id + provider/model, so the request loop can run
    the verify in-process and correlate the result back to Rust."""
    import io

    monkeypatch.setattr(
        cs.sys, "stdin",
        io.StringIO('{"kind": "attest", "attest_id": 7, "provider": "tinfoil", "model": "m"}\n'),
    )
    assert cs._read_one_request() == (
        "attest", {"attest_id": 7, "provider": "tinfoil", "model": "m"}
    )


def test_run_attest_tinfoil_runs_verify_and_emits_result(monkeypatch):
    """Provider tinfoil → runs the real verify wrapper (attest_and_record) and
    emits its result verbatim, correlated by attest_id."""
    events = _capture_emits(monkeypatch)
    from engine import attestation_view

    result = {"ok": True, "provider": "tinfoil", "model": "m", "fingerprint": "fp"}
    monkeypatch.setattr(attestation_view, "attest_and_record", lambda: dict(result))

    cs._run_attest({"attest_id": 3, "provider": "tinfoil", "model": "m"})

    assert len(events) == 1
    ev = events[0]
    assert ev["event"] == "attestation_result" and ev["attest_id"] == 3
    assert ev["result"] == result


def test_run_attest_non_tinfoil_fails_closed_without_calling_verify(monkeypatch):
    """A non-tinfoil provider is unattestable → an ok:false result, and the
    verify wrapper is never invoked (mirrors the old Rust script's gate)."""
    events = _capture_emits(monkeypatch)
    from engine import attestation_view

    def _boom():
        raise AssertionError("verify must not run for a non-tinfoil provider")

    monkeypatch.setattr(attestation_view, "attest_and_record", _boom)

    cs._run_attest({"attest_id": 5, "provider": "openai", "model": "gpt"})

    assert len(events) == 1
    res = events[0]["result"]
    assert res["ok"] is False and res["provider"] == "openai"
    assert "unsupported provider" in res["error"]


def test_run_attest_swallows_verify_exception_fail_closed(monkeypatch):
    """If the verify itself raises, the handler still emits an ok:false result
    (never propagates) — attestation stays fail-closed."""
    events = _capture_emits(monkeypatch)
    from engine import attestation_view

    def _raise():
        raise RuntimeError("enclave unreachable")

    monkeypatch.setattr(attestation_view, "attest_and_record", _raise)

    cs._run_attest({"attest_id": 9, "provider": "tinfoil", "model": "m"})

    res = events[0]["result"]
    assert res["ok"] is False and res["provider"] == "tinfoil"
    assert "enclave unreachable" in res["error"]


def test_warmup_runs_once_per_session(monkeypatch):
    """Entering local mode twice warms exactly once — the session flag makes
    the second (and later) prewarm a no-op (human: one warmup per session)."""
    calls = []
    monkeypatch.setattr(cs, "_read_app_config", lambda: {"mode": "local"})
    monkeypatch.setattr(cs, "_resolve_chatbot_mode", lambda cfg: cs.Mode.LOCAL)
    monkeypatch.setattr(cs, "local_backend", lambda: "mlx")
    monkeypatch.setattr(cs, "local_model_id", lambda: "m")
    monkeypatch.setattr(cs, "_start_warmup_record", lambda: None)
    import engine.mlx_provider as mp
    monkeypatch.setattr(
        mp, "prewarm_chat_prefix",
        lambda model_id, messages: calls.append(model_id),
    )

    cs._prewarm_local_chat()
    cs._prewarm_local_chat()
    cs._prewarm_local_chat()

    assert calls == ["m"]  # warmed once; re-entries no-op
    assert cs._WARMED_ONCE.is_set()


def test_emit_tool_dispatch_records_writes_web_and_retrieval_rows(monkeypatch, tmp_path):
    """#1185: each tool dispatch this turn becomes its own row in the
    conversation's llm-calls.jsonl (the same stream a chat job's Details
    modal renders), carrying the content-free diagnostics — so a missing-key
    web fail-soft is legible (success=false + reason) and retrieval drops
    are visible. A hop that didn't dispatch writes nothing."""
    import json as _json
    from engine import llm_log

    jsonl = tmp_path / "llm-calls.jsonl"
    llm_log.reset_stat_records()
    llm_log.set_calls_jsonl_path(jsonl)
    monkeypatch.setattr(cs, "_SESSION_ID", "sess-tool")
    try:
        cs._emit_tool_dispatch_records([
            {"web_results": 0, "web_error": "missing_key",
             "web_count_requested": 3, "web_query_char_len": 9,
             "dispatch_latency_ms": 12.0, "hop_outcome": "tool_call"},
            {"lookups": 2, "distinct_queries": 1, "union_size": 4,
             "junk_dropped": 3, "degenerate_dropped": 0, "tied_dropped": 0,
             "per_lookup": [{"entry_type": None, "k_returned": 4}],
             "dispatch_latency_ms": 30.0, "hop_outcome": "tool_call"},
            {"hop_outcome": "invalid_tool_call"},  # no dispatch → no row
            # #780 no-corpus refusal: carries `union_size_after` (loop-stamped
            # on EVERY hop) but NOT `union_size` (dispatch-only). Detection
            # must key on `union_size`, so this hop produces no row — guards
            # against a regression that keyed on the always-present field.
            {"union_size_after": 0, "hop_outcome": "tool_call"},
        ])
    finally:
        llm_log.set_calls_jsonl_path(None)

    events = [_json.loads(l) for l in jsonl.read_text().splitlines() if l.strip()]
    begins = [e for e in events if e.get("event") == "begin"]
    ends = {e["call_id"]: e for e in events if e.get("event") == "end"}
    # Exactly the two dispatching hops produced rows.
    assert sorted(b["stage"] for b in begins) == ["retrieval", "web_search"]

    web = next(b for b in begins if b["stage"] == "web_search")
    assert web["request_extras"]["chat_diag"]["web_error"] == "missing_key"
    # The web fail-soft is a failed row so it reads distinctly from an empty.
    assert ends[web["call_id"]]["success"] is False

    ret = next(b for b in begins if b["stage"] == "retrieval")
    assert ret["request_extras"]["chat_diag"]["junk_dropped"] == 3
    assert ends[ret["call_id"]]["success"] is True
