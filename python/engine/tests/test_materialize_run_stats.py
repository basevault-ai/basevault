"""Tests for the on-demand rollup function (issue #189).

`materialize_run_stats(jsonl_path, config_path)` is the single source
of truth for the llm-stats/v1 payload — same logic running and
finished, no on-disk cache, derived from the event log + config
snapshot. These tests pin:

  - The function returns the documented schema even with no jsonl /
    no config (defensive defaults for ad-hoc readers).
  - cycles_count is read from the on-disk jsonl, not module globals,
    so eval/judge.py and ad-hoc scripts get the right value.
  - The mode field comes from config.json when no override is passed.
  - Legacy llm-stats.json on disk is NOT auto-read by this function —
    that fallback lives in the Tauri reader path. The Python rollup
    is always derived (or empty when the jsonl is missing).

Run with:
    cd engine && pytest tests/test_materialize_run_stats.py -v
"""
from __future__ import annotations

import json
from pathlib import Path


from engine.run_stats import materialize_run_stats


def _write_jsonl(p: Path, events: list[dict]) -> None:
    p.write_text("".join(json.dumps(e) + "\n" for e in events))


def _write_config(p: Path, **overrides) -> None:
    cfg = {
        "run_id": "test-run",
        "short_id": "abcd",
        "agent": "app",
        "mode": "test",
        "model": "fixture",
        "created_at": "2026-05-08T00:00:00.000Z",
    }
    cfg.update(overrides)
    p.write_text(json.dumps(cfg))


def test_empty_jsonl_returns_well_formed_payload(tmp_path):
    """A run dir with no llm-calls.jsonl still produces a usable
    payload: empty calls, all counters zeroed, schema stamped. The
    UI's modal renders 'no calls' against this rather than crashing."""
    jsonl = tmp_path / "llm-calls.jsonl"  # absent
    payload = materialize_run_stats(jsonl)

    assert payload["schema"] == "llm-stats/v1"
    assert payload["calls"] == []
    assert payload["totals"]["calls"] == 0
    assert payload["totals"]["successful"] == 0
    assert payload["per_stage"] == {}
    assert payload["by_stage"] == {}
    assert payload["cycles_count"] == 1


def test_metadata_threaded_from_config_json(tmp_path):
    """run_id / short_id / agent / mode / primary_model /
    started_at_iso are pulled from config.json when the caller doesn't
    pass overrides. (session_id / eval_id were dropped in the flat
    run-dir layout — #194.)"""
    jsonl = tmp_path / "llm-calls.jsonl"
    _write_jsonl(jsonl, [])
    config = tmp_path / "config.json"
    _write_config(config, run_id="my-run-id", short_id="zZz9",
                  agent="experiment",
                  mode="local", model="kimi-k2-6",
                  created_at="2026-05-08T01:23:45.000Z")
    payload = materialize_run_stats(jsonl, config)
    assert payload["run_id"] == "my-run-id"
    assert payload["short_id"] == "zZz9"
    assert payload["agent"] == "experiment"
    assert payload["mode"] == "local"
    assert payload["primary_model"] == "kimi-k2-6"
    assert payload["started_at_iso"] == "2026-05-08T01:23:45.000Z"


def test_metadata_kwarg_overrides_win_over_config(tmp_path):
    """End-of-run callsite passes primary_model + started_at_iso that
    may not be in config.json. Kwargs win when both are present."""
    jsonl = tmp_path / "llm-calls.jsonl"
    _write_jsonl(jsonl, [])
    config = tmp_path / "config.json"
    _write_config(config, model="config-model", created_at="2026-05-08T00:00Z")
    payload = materialize_run_stats(
        jsonl, config,
        primary_model="kwarg-model",
        started_at_iso="2026-05-08T12:34:56.000Z",
    )
    assert payload["primary_model"] == "kwarg-model"
    assert payload["started_at_iso"] == "2026-05-08T12:34:56.000Z"


def test_cycles_count_reads_from_jsonl_not_globals(tmp_path):
    """`cycles_count` is derived by counting `cycle_start` events on
    the passed jsonl path. Ad-hoc readers (eval/judge.py running
    against a foreign run dir) get the right value without setting
    module globals."""
    jsonl = tmp_path / "llm-calls.jsonl"
    _write_jsonl(jsonl, [
        {"event": "cycle_start", "ts": "2026-05-08T00:00:00Z"},
        {"event": "cycle_start", "ts": "2026-05-08T01:00:00Z"},
        {"event": "cycle_start", "ts": "2026-05-08T02:00:00Z"},
    ])
    payload = materialize_run_stats(jsonl)
    assert payload["cycles_count"] == 3


def test_warnings_block_is_leaf_aware(tmp_path):
    """Warnings counts come from leaf outcomes only — chains that
    recovered via halving don't inflate counts. Mirrors the issue's
    acceptance for chain-leaf classification inside the rollup."""
    jsonl = tmp_path / "llm-calls.jsonl"
    # Chain: timeout (parent) → success (leaf)
    _write_jsonl(jsonl, [
        {"event": "begin", "call_id": "0001", "stage": "extract",
         "category": "split_00", "model": "fixture",
         "started_at_iso": "2026-05-08T00:00:00.000Z"},
        {"event": "end", "call_id": "0001",
         "duration_ms": 1000, "success": False,
         "error": {"class": "openai.APITimeoutError", "message": "t"}},
        {"event": "begin", "call_id": "0002", "stage": "extract",
         "category": "split_00", "model": "fixture",
         "retry_of_call_id": "0001",
         "started_at_iso": "2026-05-08T00:00:01.000Z"},
        {"event": "end", "call_id": "0002",
         "duration_ms": 500, "success": True, "error": None,
         "prompt_tokens": 100, "completion_tokens": 50},
    ])
    payload = materialize_run_stats(jsonl)
    # Leaf is 0002 (success) → zero leaf timeouts.
    assert payload["warnings"]["timeouts"] == 0


def test_input_overflows_zero_without_call_warnings(tmp_path):
    """Without an in-process `call_warnings` list, the rollup carries
    `input_overflows = 0` — the warning is in-memory only and isn't
    persisted to the jsonl. Tauri / eval/judge readers see this
    behavior; only the end-of-run writer sees a non-zero value."""
    jsonl = tmp_path / "llm-calls.jsonl"
    _write_jsonl(jsonl, [])
    payload = materialize_run_stats(jsonl)
    assert payload["warnings"]["input_overflows"] == 0
    assert payload["warnings"]["empty_responses"] == 0


def test_not_embedded_reflects_the_latest_embeddings_pass(tmp_path):
    """`warnings.not_embedded` is the index's state after the latest
    completed embeddings pass (the run-row badge's number), across
    resumed cycles: recovery clears it, a repeated miss is one record, a
    resume that skips embeddings keeps the previous result."""
    jsonl = tmp_path / "llm-calls.jsonl"
    miss = {"event": "embeddings_result", "stage": "embeddings",
            "not_embedded": [{"kind": "document", "record_id": "guide.md"}]}
    clean = {"event": "embeddings_result", "stage": "embeddings",
             "not_embedded": []}
    start = {"event": "cycle_start"}

    def not_embedded(events):
        _write_jsonl(jsonl, events)
        return materialize_run_stats(jsonl)["warnings"]["not_embedded"]

    assert not_embedded([start, miss]) == 1
    assert not_embedded([start, miss, start, clean]) == 0
    assert not_embedded([start, miss, start, miss]) == 1
    assert not_embedded([start, miss, start]) == 1
    assert not_embedded([start, {"event": "embeddings_result",
                                 "not_embedded": 3}]) == 0

    # The same single pass still counts cycles.
    _write_jsonl(jsonl, [start, miss, start])
    assert materialize_run_stats(jsonl)["cycles_count"] == 2


def test_call_warnings_kwarg_filters_by_leaf_call_id(tmp_path):
    """When the end-of-run writer threads `call_warnings`, only those
    stamped with a leaf call_id contribute to `input_overflows`. A
    parent attempt that overflowed and was halved produces a non-leaf
    warning that should NOT count."""
    jsonl = tmp_path / "llm-calls.jsonl"
    # Chain: parent overflow → halved leaf success.
    _write_jsonl(jsonl, [
        {"event": "begin", "call_id": "0001", "stage": "extract",
         "category": "split_00", "model": "fixture",
         "started_at_iso": "2026-05-08T00:00:00.000Z"},
        {"event": "end", "call_id": "0001",
         "duration_ms": 1000, "success": False,
         "error": {"class": "InputOverflow", "message": "too big"}},
        {"event": "begin", "call_id": "0002", "stage": "extract",
         "category": "split_00/half-1", "model": "fixture",
         "retry_of_call_id": "0001",
         "started_at_iso": "2026-05-08T00:00:01.000Z"},
        {"event": "end", "call_id": "0002",
         "duration_ms": 500, "success": True, "error": None,
         "prompt_tokens": 100, "completion_tokens": 50},
    ])
    # Two warnings emitted at run time: one for the parent overflow
    # (call_id=0001), one for the leaf overflow (call_id=0002). Only
    # the leaf one should land in the badge.
    payload = materialize_run_stats(
        jsonl,
        call_warnings=[
            {"kind": "input_overflow", "call_id": "0001"},  # parent
            {"kind": "input_overflow", "call_id": "0002"},  # leaf
        ],
    )
    assert payload["warnings"]["input_overflows"] == 1


def test_legacy_llm_stats_json_is_NOT_read_here(tmp_path):
    """The Python rollup function does NOT auto-read a legacy
    llm-stats.json file. That fallback lives in the Tauri reader path
    (lib.rs `overlay_rollup_warnings_and_cache` / `read_run_llm_stats`)
    so on-disk files are only used when the event log is genuinely
    missing. Keeps the Python function pure + deterministic."""
    legacy = tmp_path / "llm-stats.json"
    legacy.write_text(json.dumps({"schema": "llm-stats/v1",
                                   "totals": {"calls": 99}}))
    jsonl = tmp_path / "llm-calls.jsonl"  # absent
    payload = materialize_run_stats(jsonl)
    # Fresh derivation, NOT 99 → the legacy file was correctly ignored.
    assert payload["totals"]["calls"] == 0


def test_cached_prompt_tokens_summed_and_passed_through(tmp_path):
    """Server-side prefix-cache tokens (Tinfoil glm-5-2) roll up into the
    per-run total and survive onto each materialized call."""
    jsonl = tmp_path / "llm-calls.jsonl"
    _write_jsonl(jsonl, [
        {"event": "begin", "call_id": "0001", "stage": "chat", "model": "glm-5-2",
         "started_at_iso": "2026-05-08T00:00:00.000Z"},
        {"event": "end", "call_id": "0001", "duration_ms": 100, "success": True,
         "error": None, "prompt_tokens": 4000, "completion_tokens": 100,
         "cached_prompt_tokens": 3000, "finish_reason": "stop"},
        {"event": "begin", "call_id": "0002", "stage": "chat", "model": "glm-5-2",
         "started_at_iso": "2026-05-08T00:00:01.000Z"},
        {"event": "end", "call_id": "0002", "duration_ms": 100, "success": True,
         "error": None, "prompt_tokens": 4000, "completion_tokens": 100,
         "cached_prompt_tokens": 3000, "finish_reason": "stop"},
    ])
    payload = materialize_run_stats(jsonl)
    assert payload["totals"]["cached_prompt_tokens"] == 6000
    assert payload["calls"][0]["cached_prompt_tokens"] == 3000


def test_rollup_calls_carry_outcome_field(tmp_path):
    """Every materialized call carries an `outcome` (issue #104).
    Same code path running and finished — the live banner sees the
    same outcomes the post-rollup view does."""
    jsonl = tmp_path / "llm-calls.jsonl"
    _write_jsonl(jsonl, [
        {"event": "begin", "call_id": "0001", "stage": "extract",
         "category": "doc-1", "model": "fixture",
         "started_at_iso": "2026-05-08T00:00:00.000Z"},
        {"event": "end", "call_id": "0001",
         "duration_ms": 100, "success": True, "error": None,
         "prompt_tokens": 50, "completion_tokens": 20,
         "finish_reason": "stop"},
    ])
    payload = materialize_run_stats(jsonl)
    assert payload["calls"][0]["outcome"] == "success"


def test_reading_a_finished_run_does_not_need_the_runner_store_roots(tmp_path):
    """The eval report step materializes stats for a finished run from a
    non-app process with no BASEVAULT_*_ROOT set. That must not import
    engine.runner, whose import resolves the store roots and fails loud
    (ProdStoreLeak) there. Fresh interpreter: the pytest process itself is
    self-homed by conftest, which would hide the failure."""
    import os
    import subprocess
    import sys

    jsonl = tmp_path / "llm-calls.jsonl"
    _write_jsonl(jsonl, [
        {"event": "begin", "call_id": "0001", "stage": "extract", "model": "gpt-oss-120b",
         "started_at_iso": "2026-05-08T00:00:00.000Z"},
        {"event": "end", "call_id": "0001", "duration_ms": 100, "success": True,
         "error": None, "prompt_tokens": 10, "completion_tokens": 5, "finish_reason": "stop"},
    ])
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps({"run_id": "2026-05-08T00-00-00Z-abcd", "mode": "tee"}))
    env = {k: v for k, v in os.environ.items() if not k.startswith("BASEVAULT_")}
    python_root = Path(__file__).resolve().parents[2]
    env["PYTHONPATH"] = str(python_root)
    code = (
        "import sys, json\n"
        "from engine.run_stats import materialize_run_stats\n"
        f"p = materialize_run_stats({str(jsonl)!r}, {str(cfg)!r})\n"
        "assert 'engine.runner' not in sys.modules, 'imported engine.runner'\n"
        "print(json.dumps({'calls': p['totals']['calls'], 'short_id': p.get('short_id'),"
        " 'agent': p.get('agent')}))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True,
                         text=True, timeout=120)
    assert out.returncode == 0, out.stderr[-2000:]
    got = json.loads(out.stdout.strip().splitlines()[-1])
    assert got["calls"] == 1


def test_per_stage_model_splits_a_mixed_stage_and_reports_decode_rate(tmp_path):
    """A stage whose calls run on two models (entities carries its dedupe
    calls) gets one `per_stage_model` row per model, so timings never
    average across models. Decode rate is completion tokens over the span
    from the first emitted token (reasoning or content) to the last."""
    jsonl = tmp_path / "llm-calls.jsonl"
    _write_jsonl(jsonl, [
        {"event": "begin", "call_id": "0001", "stage": "entities", "category": "batch-1",
         "model": "model-a", "started_at_iso": "2026-05-08T00:00:00.000Z"},
        {"event": "end", "call_id": "0001", "duration_ms": 3000, "success": True,
         "completion_tokens": 400, "ttfr_ms": 500, "ttft_ms": 1000, "last_token_ms": 2500},
        {"event": "begin", "call_id": "0002", "stage": "entities", "category": "dedupe",
         "model": "model-b", "attempt": 2, "started_at_iso": "2026-05-08T00:00:01.000Z"},
        {"event": "end", "call_id": "0002", "duration_ms": 1000, "success": True,
         "completion_tokens": 100, "ttft_ms": 200, "last_token_ms": 700},
    ])
    payload = materialize_run_stats(jsonl)

    assert payload["per_stage"]["entities"]["calls_total"] == 2
    rows = payload["per_stage_model"]
    a, b = rows["entities · model-a"], rows["entities · model-b"]
    assert (a["calls_total"], b["calls_total"]) == (1, 1)
    assert a["decode_tok_s"]["median"] == 200   # 400 tok over 2.0 s from first reasoning token
    assert b["decode_tok_s"]["median"] == 200   # 100 tok over 0.5 s
    assert (a["calls_retried"], b["calls_retried"]) == (0, 1)


def test_decode_rate_counts_only_content_tokens_when_reasoning_is_untimed(tmp_path):
    """Without a reasoning timestamp the reasoning ran before ttft, so
    counting it inside the ttft→last window would overstate the rate."""
    jsonl = tmp_path / "llm-calls.jsonl"
    _write_jsonl(jsonl, [
        {"event": "begin", "call_id": "0001", "stage": "extract", "category": "split_00",
         "model": "m", "started_at_iso": "2026-05-08T00:00:00.000Z"},
        {"event": "end", "call_id": "0001", "duration_ms": 30000, "success": True,
         "completion_tokens": 3000, "reasoning_tokens": 1000, "content_tokens": 2000,
         "ttft_ms": 20000, "last_token_ms": 30000},
    ])
    st = materialize_run_stats(jsonl)["per_stage"]["extract"]
    assert st["decode_tok_s"]["median"] == 200   # 2000 content tok over 10 s


def test_first_token_is_the_per_call_minimum_before_the_distribution(tmp_path):
    """Calls that stream reasoning first and calls that don't must not be
    mixed through min(p50 ttft, p50 ttfr): the per-call first token is
    taken first, then its median."""
    jsonl = tmp_path / "llm-calls.jsonl"
    events = []
    for i, (ttft, ttfr) in enumerate([(1000, 20), (1000, 20), (30, None)], 1):
        cid = f"{i:04d}"
        events += [
            {"event": "begin", "call_id": cid, "stage": "extract", "category": f"s{i}",
             "model": "m", "started_at_iso": "2026-05-08T00:00:00.000Z"},
            {"event": "end", "call_id": cid, "duration_ms": 2000, "success": True,
             "completion_tokens": 10, "ttft_ms": ttft, "ttfr_ms": ttfr, "last_token_ms": 1500},
        ]
    _write_jsonl(jsonl, events)
    st = materialize_run_stats(jsonl)["per_stage"]["extract"]
    assert st["first_token_ms"]["median"] == 20
