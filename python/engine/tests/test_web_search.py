"""
Unit tests for the Brave web-search client + its tool surface.

Covers three layers, all offline + deterministic:

  - ``web_search`` — parsing Brave Search's JSON response, the
    missing-key and HTTP failure paths, and the fail-soft error
    contract of ``search``.
  - ``chatbot_tools`` — the ``web_search`` registry entry: the opt-in
    gate, query requirement, count clamp, describe/audit shapes.
  - ``chatbot_dispatch`` — the web dispatch branch: result → web-kind
    record mapping, rank order, and the fail-soft empty return.
"""
from __future__ import annotations

import pytest

from engine import chatbot_dispatch
from engine import chatbot_tools as t
from engine import web_search as ws


# Trimmed real shape of Brave's /res/v1/web/search response: two
# organic hits (one with no description), one row with a junk scheme,
# one non-dict row — the shapes the parser tolerates.
FIXTURE = {
    "web": {
        "results": [
            {"title": "Alpha <strong>page</strong> title",
             "url": "https://example.org/alpha",
             "description": "Plain &amp; <strong>snippet</strong> text."},
            {"title": "Beta title", "url": "https://example.org/beta"},
            {"title": "Junk scheme", "url": "javascript:void(0)",
             "description": "x"},
            "not-a-dict",
        ],
    },
}


# ── parse_results ────────────────────────────────────────────────────────────


def test_parse_results_extracts_title_url_snippet():
    results = ws.parse_results(FIXTURE)
    assert [r.url for r in results] == [
        "https://example.org/alpha",
        "https://example.org/beta",
    ]
    # Brave's <strong> highlights + entities are stripped to plain text.
    assert results[0].title == "Alpha page title"
    assert results[0].snippet == "Plain & snippet text."
    assert results[1].snippet == ""


def test_parse_results_skips_non_http_and_malformed_rows():
    urls = [r.url for r in ws.parse_results(FIXTURE)]
    assert not any(u.startswith("javascript") for u in urls)


def test_parse_results_tolerates_missing_web_block():
    assert ws.parse_results({}) == []
    assert ws.parse_results({"web": {}}) == []


# ── search (kernel transport stubbed at the engine boundary) ────────────────


def test_search_without_key_raises_web_search_error(monkeypatch):
    monkeypatch.delenv(ws.BRAVE_KEY_ENV, raising=False)
    with pytest.raises(ws.WebSearchError) as exc:
        ws.search("anything", count=3)
    # #1185: a missing key carries a distinct reason so the job record can
    # tell a degraded tool apart from a genuine web outage.
    assert exc.value.reason == "missing_key"


def test_search_caps_results_to_count(monkeypatch):
    monkeypatch.setenv(ws.BRAVE_KEY_ENV, "k")
    monkeypatch.setattr(ws, "brave_web_search", lambda q, n: FIXTURE)
    assert len(ws.search("anything", count=1)) == 1


def test_search_transport_failure_raises_web_search_error(monkeypatch):
    def boom(q, n):
        raise RuntimeError("no route")
    monkeypatch.setenv(ws.BRAVE_KEY_ENV, "k")
    monkeypatch.setattr(ws, "brave_web_search", boom)
    with pytest.raises(ws.WebSearchError) as exc:
        ws.search("anything", count=3)
    # A real transport failure reads as request_failed, NOT missing_key.
    assert exc.value.reason == "request_failed"


def test_search_clamps_overlong_queries(monkeypatch):
    """Brave rejects queries past 400 chars / 50 words — the client
    clamps instead of erroring; the head carries the intent."""
    seen = {}

    def capture(q, n):
        seen["q"] = q
        return FIXTURE

    monkeypatch.setenv(ws.BRAVE_KEY_ENV, "k")
    monkeypatch.setattr(ws, "brave_web_search", capture)
    ws.search("word " * 80, count=3)
    assert len(seen["q"].split()) == ws.MAX_QUERY_WORDS
    assert len(seen["q"]) <= ws.MAX_QUERY_CHARS


# ── chatbot_tools: the web_search registry entry ────────────────────────────


def test_validate_web_search_disabled_by_default():
    with pytest.raises(t.ToolCallError):
        t.validate_tool_call({"tool": "web_search", "query": "capital of france"})


def test_validate_web_search_enabled_passes():
    call = t.validate_tool_call(
        {"tool": "web_search", "query": "capital of france"},
        web_search_enabled=True,
    )
    assert call.tool == "web_search"
    assert call.args == {"query": "capital of france", "count": t.WEB_DEFAULT_K}


def test_validate_web_search_requires_query():
    with pytest.raises(t.ToolCallError):
        t.validate_tool_call(
            {"tool": "web_search", "count": 3}, web_search_enabled=True,
        )


def test_validate_web_search_count_clamped():
    call = t.validate_tool_call(
        {"tool": "web_search", "query": "x", "count": 999},
        web_search_enabled=True,
    )
    assert call.args["count"] == t.WEB_MAX_COUNT


def test_validate_web_search_accepts_lookups_wrapped_shape():
    """Live-observed emission: the model reuses the search tool's
    lookups-array wrapper for a web call. The first lookup's query and
    count are honored instead of failing the turn."""
    call = t.validate_tool_call(
        {"tool": "web_search",
         "lookups": [{"query": "next NBA game schedule", "count": 5}]},
        web_search_enabled=True,
    )
    assert call.args == {"query": "next NBA game schedule", "count": 5}
    # Single-object (unlisted) lookup tolerated the same way; count
    # clamps against the web cap, not the vault cap.
    call = t.validate_tool_call(
        {"tool": "web_search", "lookups": {"query": "x", "count": 999}},
        web_search_enabled=True,
    )
    assert call.args == {"query": "x", "count": t.WEB_MAX_COUNT}


def test_describe_web_search_is_the_query():
    call = t.validate_tool_call(
        {"tool": "web_search", "query": "capital of france"},
        web_search_enabled=True,
    )
    assert t.describe(call) == "capital of france"


def test_audit_record_web_search_shape():
    call = t.validate_tool_call(
        {"tool": "web_search", "query": "capital of france", "count": 3},
        web_search_enabled=True,
    )
    rec = t.audit_record(call, result_count=3)
    assert rec == {
        "tool": "web_search",
        "args": {"query": "capital of france", "count": 3},
        "result_count": 3,
    }


# ── chatbot_dispatch: the web branch ────────────────────────────────────────


def _web_call(query="capital of france", count=3):
    return t.validate_tool_call(
        {"tool": "web_search", "query": query, "count": count},
        web_search_enabled=True,
    )


def test_dispatch_web_search_maps_hits_to_web_records(monkeypatch):
    hits = [
        ws.WebResult(title="A", url="https://a.example/", snippet="sa"),
        ws.WebResult(title="B", url="https://b.example/", snippet="sb"),
    ]
    monkeypatch.setattr(
        chatbot_dispatch, "brave_search", lambda q, count: hits[:count],
    )
    diags: list[dict] = []
    out = chatbot_dispatch.dispatch(
        _web_call(), store=None, diag_sink=diags.append,
    )
    assert [r.record.kind for r in out] == [t.WEB_KIND, t.WEB_KIND]
    assert [r.record.record_id for r in out] == [
        "https://a.example/", "https://b.example/",
    ]
    assert out[0].record.extra == {"url": "https://a.example/", "title": "A"}
    # Engine rank order preserved via ascending synthetic distance.
    assert out[0].distance < out[1].distance
    # Display body carries the (web) marker + title + snippet + URL.
    assert out[0].record.display_text.startswith("(web) A — sa")
    assert diags and diags[0]["web_results"] == 2


def test_dispatch_web_search_fails_soft_to_empty(monkeypatch):
    def boom(q, count):
        raise ws.WebSearchError("provider unavailable")
    monkeypatch.setattr(chatbot_dispatch, "brave_search", boom)
    diags: list[dict] = []
    out = chatbot_dispatch.dispatch(
        _web_call(), store=None, diag_sink=diags.append,
    )
    assert out == []
    # #1185: the diag records the coarse failure REASON, not the exception
    # type name — a bare WebSearchError (no explicit reason) is a transport
    # failure, distinct from a missing key.
    assert diags[0]["web_error"] == "request_failed"
    assert diags[0]["web_results"] == 0


def test_dispatch_web_search_missing_key_reads_distinctly(monkeypatch):
    # A missing-key degrade must be distinguishable from a real outage on
    # the job record (#1185): different reason, same fail-soft-to-empty.
    def no_key(q, count):
        raise ws.WebSearchError("no key", reason="missing_key")
    monkeypatch.setattr(chatbot_dispatch, "brave_search", no_key)
    diags: list[dict] = []
    out = chatbot_dispatch.dispatch(
        _web_call(), store=None, diag_sink=diags.append,
    )
    assert out == []
    assert diags[0]["web_error"] == "missing_key"
    assert diags[0]["web_results"] == 0


def test_dispatch_web_diag_is_content_free(monkeypatch):
    """The diag carries lengths/counts, never the query text — the
    query's replayable home is the tool-call audit log, not the diag."""
    monkeypatch.setattr(
        chatbot_dispatch, "brave_search", lambda q, count: [],
    )
    diags: list[dict] = []
    chatbot_dispatch.dispatch(_web_call(), store=None, diag_sink=diags.append)
    assert diags[0]["web_query_char_len"] == len("capital of france")
    assert "capital of france" not in str(diags[0].values())


# ── turn loop: web hops end-to-end (scripted model, stubbed provider) ───────


WEB_CALL_JSON = (
    '{"tool": "web_search", "query": "capital of france", "count": 2}'
)


def _run_web_turn(monkeypatch, *, replies, web_enabled=True, hits=None,
                  web_exc=None):
    """Drive ``chatbot_turn.run`` with a scripted model + a stubbed
    web provider.
    ``store_path=None`` — the corpus-free session shape a pure web
    question runs in. Captures each LLM call's prompt so tests can
    assert what the model was actually shown."""
    from engine import chatbot_turn
    from engine.chatbot_turn import TurnContext
    from engine.tests._turn_stubs import scripted_complete

    calls: list[str] = []

    def _web(q, count):
        calls.append(q)
        if web_exc is not None:
            raise web_exc
        return (hits or [])[:count]

    monkeypatch.setattr(chatbot_dispatch, "brave_search", _web)

    prompts: list[list[dict]] = []
    scripted = scripted_complete(replies)

    def _complete(messages, **kwargs):
        prompts.append(messages)
        return scripted(messages, **kwargs)

    emit_log: list[tuple] = []
    ctx = TurnContext(
        query="what is the capital of france?",
        history=[],
        turn_index=1,
        session_id="s",
        store_path=None,
        bound_run=None,
        chatbot_config={
            "model": "m", "reasoning": False, "web_search": web_enabled,
        },
        tracked_complete=_complete,
        emit=lambda event, **payload: emit_log.append((event, payload)),
    )
    return chatbot_turn.run(ctx), emit_log, calls, ctx, prompts


def test_turn_web_search_runs_without_corpus(monkeypatch):
    """A web_search call in a no-corpus session dispatches (no #780
    refusal — that carve-out is vault-search-only) and its hits are
    citable: the [1] the answer emits resolves to the web record."""
    from engine.chatbot import build_resources

    hits = [
        ws.WebResult(title="Paris page", url="https://x.example/paris",
                     snippet="Paris is the capital."),
    ]
    result, emit_log, calls, ctx, _prompts = _run_web_turn(
        monkeypatch,
        replies=[WEB_CALL_JSON, "It's Paris [1]."],
        hits=hits,
    )
    assert calls == ["capital of france"]
    assert result.refused is False
    assert result.answer == "It's Paris [1]."
    assert [r.record.kind for r in result.retrieved] == [t.WEB_KIND]
    resources = build_resources(result.answer, result.retrieved)
    assert resources[0]["url"] == "https://x.example/paris"
    assert resources[0]["title"] == "Paris page"
    # The live status event names the tool so the UI can render the
    # "Searching the web" label — the visibility half of the contract.
    retrieving = [p for (e, p) in emit_log if e == "chatbot_retrieving"]
    assert retrieving[0]["tool"] == "web_search"
    assert retrieving[0]["query"] == "capital of france"


def test_turn_web_search_disabled_never_reaches_the_web(monkeypatch):
    """With the opt-in off, an unprompted web_search call is rejected in
    validation: the provider is never contacted and the turn still ends in a
    real answer."""
    result, _emit_log, calls, ctx, _prompts = _run_web_turn(
        monkeypatch,
        replies=[WEB_CALL_JSON, "I can't check the web."],
        web_enabled=False,
    )
    assert calls == []  # no outbound call, ever
    assert result.answer == "I can't check the web."
    assert ctx.hops_diag[0]["hop_outcome"] == "invalid_tool_call"


def test_turn_web_search_fails_soft_on_provider_error(monkeypatch):
    """A provider failure (missing key, network) degrades to an empty
    hop: the loop keeps going and the model finalizes in prose."""
    result, _emit_log, calls, ctx, prompts = _run_web_turn(
        monkeypatch,
        replies=[WEB_CALL_JSON, "The web seems unavailable right now."],
        web_exc=ws.WebSearchError("provider unavailable"),
    )
    assert calls == ["capital of france"]
    assert result.answer == "The web seems unavailable right now."
    assert result.retrieved == []
    assert ctx.hops_diag[0]["web_error"] == "request_failed"
    # Provenance of the empty CONTEXT: a web-only miss is presented to
    # the model as a WEB miss, never as a vault miss.
    followup_user = prompts[1][-1]["content"]
    assert "(the web search returned no results)" in followup_user
    assert "user's data" not in followup_user.split("CONTEXT")[1]


# ── persona gating ──────────────────────────────────────────────────────────


def test_personas_split_web_tool_from_disabled_note():
    from engine import chatbot as cb

    for off, on in [
        (cb._PERSONA, cb._PERSONA_WEB),
        (cb._GROUNDED_PERSONA, cb._GROUNDED_PERSONA_WEB),
        (cb._GROUNDED_DECISION_PERSONA, cb._GROUNDED_DECISION_PERSONA_WEB),
    ]:
        # Disabled: no callable tool, no (web) CONTEXT contract — but
        # the Settings pointer IS there so the model can suggest the
        # opt-in instead of denying the feature exists.
        assert "web_search" not in off and "(web)" not in off
        assert "Settings" in off
    # Enabled tool-capable personas carry the tool + the protocol-over-
    # history rule (a conversation whose earlier turns ran disabled
    # must not keep denying web). grounded_final has no tool protocol;
    # it carries the (web) CONTEXT note instead.
    for on in (cb._PERSONA_WEB, cb._GROUNDED_DECISION_PERSONA_WEB):
        assert "web_search" in on
        assert "not by earlier statements" in on
    assert "(web)" in cb._GROUNDED_PERSONA_WEB


def test_turn_prompts_carry_todays_date(monkeypatch):
    """Every hop's system prompt states today's date (pinned once at
    turn start) — without it the model's \"now\" is its training
    cutoff and it narrates past events as upcoming."""
    import time as _time

    result, _emit_log, _calls, _ctx, prompts = _run_web_turn(
        monkeypatch,
        replies=[WEB_CALL_JSON, "It's Paris [1]."],
        hits=[ws.WebResult(title="P", url="https://x.example/p",
                           snippet="s")],
    )
    expected = f"Today's date is {_time.strftime('%Y-%m-%d')}."
    for messages in prompts:
        assert messages[0]["role"] == "system"
        assert expected in messages[0]["content"]


def test_resolve_chatbot_from_config_web_search_defaults_off():
    from engine.chatbot import resolve_chatbot_from_config

    assert resolve_chatbot_from_config({})["web_search"] is False
    assert resolve_chatbot_from_config(
        {"chatbot": {"model": "m"}}
    )["web_search"] is False
    assert resolve_chatbot_from_config(
        {"chatbot": {"model": "m", "web_search": True}}
    )["web_search"] is True
