"""Run-stats materialization — the offline twin of the Rust live materializer.

ONE module, kept a 1:1 STRUCTURAL mirror of the Rust materializer in
src-tauri (derive_run_state + its rollup): the same three function
boundaries — ``_materialize_calls_from_jsonl`` (event log → call
records), ``_classify_outcome`` (+ the chain-aware pass) and
``materialize_run_stats`` (records → the llm-stats.json rollup) — so a
change on either side has exactly one place to be mirrored on the
other. Do not merge or re-split these functions without doing the same
in lib.rs.

Also owns the end-of-run observability dump lifecycle: the
write-llm-stats / cycle-end once-guards, their reset between cycles
(cancel+resume), and the llm-stats.txt human rendering.

Run-lifecycle state (run name, agent tag, run.log writer, merged
warnings) still lives on the composition root; the few reads here go
through lazy ``from engine import runner`` imports at call time —
dissolved when the runner's stage segments move out (plan step ⑦).

This module is a PROJECTION over the llm-calls.jsonl event log
(``llm_log`` is the producer): "materialize" = fold the begin/end/
counts event stream into per-call state records. Its outputs
(llm-stats.json / .txt) are derived and disposable — delete them and
they rebuild from the log, byte-for-byte.

Data-flow (event sourcing — one log, two projections)::

    kernel dispatch ──▶ llm_log ──appends──▶ llm-calls.jsonl   ◀─ SOURCE OF TRUTH
                     (event producer)             │               (append-only, crash-safe)
                                  ┌───────────────┤
                       read live  │               │  read at run end / atexit / re-rollup
                                  ▼               ▼
                    lib.rs derive_run_state    run_stats        ◀─ two implementations of
                       (UI run rows)              │                ONE projection (keep 1:1)
                                                  ▼
                                  llm-stats.json / llm-stats.txt ◀─ DERIVED, disposable,
                                                                    rebuildable from the log
"""
from __future__ import annotations

import json
from pathlib import Path

from engine.common.utils import iso_z_full, run_agent, short_id_from_name
from engine.common.status import (
    OUTCOME_ABORTED,
    OUTCOME_CAP_HIT,
    OUTCOME_EMPTY_RESPONSE,
    OUTCOME_FAILED_LOAD,
    OUTCOME_FAILED_OTHER,
    OUTCOME_FAILED_SIZING,
    OUTCOME_INTERRUPTED_LOAD,
    OUTCOME_INTERRUPTED_SIZING,
    OUTCOME_PARSE_ERROR,
    OUTCOME_SKIPPED,
    OUTCOME_SUCCESS,
    OUTCOME_SUCCESS_EMPTY,
    OUTCOME_SUCCESS_REASONING_OFF,
    OUTCOME_SUCCESS_SAMPLED,
    OUTCOME_TIMEOUT_LOAD,
    OUTCOME_TIMEOUT_SIZING,
)


# Module-level guard so `_write_llm_stats` is safe to call from
# multiple paths (success-end-of-run, atexit, future early exits).
# First call writes; subsequent calls no-op.
#
# Reset by `_reset_llm_stats_dump_state()` at the top of each run() so
# multiple `run()` calls within one Python process (only realistic in
# tests; production spawns a fresh subprocess per run) each write
# their own llm-stats.json.
def _root():
    """The composition root (engine.runner), resolved lazily at call
    time — run-lifecycle state (run name, agent tag, run.log writer,
    merged warnings) still lives there. Dissolves with plan step ⑦."""
    from engine import runner
    return runner


_llm_stats_written: bool = False


# Cycle-end idempotency guard (issue #52). The cycle_end event must
# fire exactly once per cycle, but multiple termination paths could
# race to emit it (normal completion, atexit, SIGTERM). Guarded the
# same way as `_llm_stats_written`; reset alongside it at run entry.
_cycle_end_emitted: bool = False


def _reset_llm_stats_dump_state() -> None:
    """Reset the MODULE-LEVEL idempotent-write guards. Only the legacy
    single-run path uses these (subprocess test helpers that drive
    `_write_llm_stats` without a RunState); `runner.run()` carries
    per-run guards on its RunState (#1043) so concurrent runs can't
    suppress each other's rollups."""
    global _llm_stats_written, _cycle_end_emitted
    _llm_stats_written = False
    _cycle_end_emitted = False


def _emit_cycle_end_once(reason: str, run=None) -> None:
    """Idempotent cycle_end emit. Safe to call from any termination
    path (normal completion, atexit handler, SIGTERM signal handler).
    First call emits the event with the given reason; subsequent calls
    no-op. The reason field surfaces WHICH path closed the cycle —
    useful when reading the jsonl post-mortem.

    `run` is the invoking `runner.RunState`: the once-guard and the
    jsonl stream are then per-run, so concurrent runs each close their
    own cycle (#1043). `None` keeps the legacy module-guard +
    global-stream path (subprocess helpers, tests).

    Wraps emit_cycle_event() in a try/except so a jsonl write failure
    during shutdown can never block the termination path."""
    global _cycle_end_emitted
    if run is not None:
        if run.cycle_end_emitted:
            return
        run.cycle_end_emitted = True
        log_state = run.log_state
    else:
        if _cycle_end_emitted:
            return
        _cycle_end_emitted = True
        log_state = None
    try:
        from engine.llm_log import emit_cycle_event
        emit_cycle_event("cycle_end", {
            "reason": reason,
        }, state=log_state)
    except Exception:
        # Termination paths must never raise — the rollup or the
        # process exit is more important than a missing marker.
        pass


def _iso_delta_ms(start_iso: str | None, end_iso: str | None) -> int | None:
    """Best-effort millisecond delta between two ISO-Z timestamps.
    Returns ``None`` if either is missing or unparseable (defensive —
    ``total_wall_clock_ms`` isn't load-bearing). Thin int-cast wrapper
    around ``common.dates.iso_delta_ms``."""
    from engine.common.dates import iso_delta_ms as _common_delta
    delta = _common_delta(start_iso, end_iso)
    return int(delta) if delta is not None else None


def _materialize_calls_from_jsonl(
    jsonl_path: "Path", ended_at_iso: str
) -> list[dict]:
    """Collapse the begin/end/counts event log into per-call records.

    A `begin` opens a record. An `end` populates duration / success /
    error / tokens. A `counts` attaches input/output. A begin without
    a matching end is the smoking gun for "this call was in flight
    when the run wound down" — the materialized record gets
    `aborted: true`, `success: False`, and an estimated `duration_ms`
    (now − started_at). No synthetic error is stamped: the call itself
    didn't fail, the run wound down. Downstream `_classify_outcome`
    surfaces this distinct from any `failed (X)` bucket as
    `OUTCOME_ABORTED`, matching the Rust live materializer.

    The .jsonl is canonical: this function does NOT consult
    `_stats_records` (the in-memory list) so the rollup is
    reproducible from disk alone (e.g. running this offline against
    a recovered .jsonl from a SIGKILL'd run)."""
    if not jsonl_path.exists():
        return []
    by_id: dict[str, dict] = {}
    order: list[str] = []
    for raw in jsonl_path.read_text().splitlines():
        raw = raw.strip()
        if not raw:
            continue
        try:
            ev = json.loads(raw)
        except Exception:
            continue
        cid = ev.get("call_id")
        if cid is None:
            continue
        kind = ev.get("event")
        if kind == "begin":
            if cid in by_id:
                continue  # ignore duplicate begin
            by_id[cid] = {
                "call_id": cid,
                "stage": ev.get("stage"),
                "category": ev.get("category"),
                "model": ev.get("model"),
                "mode": None,
                "started_at_iso": ev.get("started_at_iso"),
                "started_at_human": None,
                "duration_ms": None,
                "success": None,
                "error": None,
                # Seed `prompt_tokens` from the begin-event's pre-flight
                # estimate (issue #225). The end event's value overwrites
                # ONLY when truthy — a 0 from a wire-cut response leaves
                # the estimate intact so the per-call detail UI surfaces
                # a real number for the failed attempt. Pre-this-fix
                # jsonl files without the field read None here, identical
                # to the old behavior.
                "prompt_tokens": ev.get("prompt_tokens_est"),
                "completion_tokens": None,
                # Streaming observability fields (issue #104 part 1).
                # All None until the end event populates them; absent on
                # pre-this-PR jsonl files so consumers reading older
                # logs get a uniform shape with explicit "no data".
                "reasoning_tokens": None,
                # `reasoning_tokens_source` is "api" / "streamed" /
                # "estimated" / None — distinguishes provider-reported
                # counts from delta-math estimates so consumers can
                # surface confidence (Tinfoil today is always
                # "estimated" because it hides reasoning server-side).
                "reasoning_tokens_source": None,
                "content_tokens": None,
                "cached_prompt_tokens": None,
                "finish_reason": None,
                "ttft_ms": None,
                "ttfr_ms": None,
                "last_token_ms": None,
                # Actual `max_tokens` reservation passed to the API for
                # this call (Ollama: num_predict). Distinct from the
                # static `budget.max_output` per-stage ceiling: budget
                # is the cap, max_tokens_reserved is what the call
                # actually asked for after `dynamic_max_tokens()`. The
                # runner wrapper stamps the value on the begin event so
                # in-flight calls surface it; the end event overwrites
                # with the same value at completion. Cache hits leave it
                # None ("not applicable" — no reservation went on the
                # wire); pre-this-PR jsonl files leave None too. Either
                # way, `_agg_dist` filters None so the field's
                # distribution reflects only real reservations.
                "max_tokens_reserved": ev.get("max_tokens_reserved"),
                "budget": ev.get("budget") or {
                    "stage_cap": None, "max_output": None, "scaffolding": None,
                    "has_llm_calls": None,
                },
                "input": None,
                "output": None,
                "attempt": ev.get("attempt"),
                "retry_of_call_id": ev.get("retry_of_call_id"),
                # `llm_status` is the kernel's categorized outcome
                # (LlmStatus.name), populated from the end event below.
                # None until end lands (or on pre-this-fix jsonl files /
                # aborted begins) — `_failure_class_for_label` reads it
                # via `.get()` and buckets absent as "other".
                "llm_status": None,
                "aborted": False,
                # `skipped` (issue #333): True when the run dir's
                # `skipped_calls/<call_id>` marker exists. Stamped at
                # the end of `_materialize_calls_from_jsonl` once all
                # begin/end events are reconciled, so the flag survives
                # any error-finalize that hit before the marker was
                # observed.
                "skipped": False,
                # `cached` is set on the end-event payload by
                # finalize_stat_record when complete() short-circuited
                # on the prompt-hash cache. Initialize False so an
                # aborted call (begin without end) doesn't silently
                # carry a missing key — debug-bundle consumers can
                # rely on every record having the field.
                "cached": False,
                # `cache_key` is set on the end event by
                # `finalize_stat_record` from the live stat record. None
                # for calls that never hit the cache layer (failures
                # before the lookup, monkeypatched-complete() tests).
                "cache_key": None,
                # Materially-relevant call kwargs (reasoning,
                # temperature, etc.). None on pre-this-PR jsonl files
                # so consumers can distinguish "field absent" from
                # "field present with reasoning=False".
                "request_extras": ev.get("request_extras"),
                # `template_hash` is the stable scaffold fingerprint
                # passed by the stage caller via `_stat_template_hash`.
                # None for stages that don't yet plumb it through.
                "template_hash": ev.get("template_hash"),
                # `parse_error` is set by
                # record_stage_counts(failure_kind="parse_error")
                # when the stage's parser couldn't decode the response.
                # Distinct from `error` (provider/network failure):
                # parse_error means the provider returned text but it
                # wasn't valid JSON / didn't match the expected schema.
                "parse_error": False,
                # `empty_response` is set by
                # record_stage_counts(failure_kind="empty_response")
                # when the model returned literal "" / whitespace on
                # the wire — distinct from `success_empty` (model
                # returned valid `[]` / 0 entries). Outcome bucket
                # renders red.
                "empty_response": False,
                # `interrupted` is set by
                # record_stage_counts(failure_kind="interrupted")
                # when the stream delivered some bytes but closed
                # cleanly without a terminating finish_reason chunk
                # and below max_tokens_reserved — typically a clean
                # SSE close mid-flow that the SDK didn't surface as
                # an exception. Distinct from cap-hit
                # (finish_reason="length") and empty_response (no
                # bytes flowed at all). Outcome
                # bucket renders red.
                "interrupted": False,
            }
            order.append(cid)
        elif kind == "end":
            rec = by_id.get(cid)
            if rec is None:
                continue
            rec["duration_ms"] = ev.get("duration_ms")
            rec["success"] = ev.get("success")
            rec["error"] = ev.get("error")
            # Issue #225: end's prompt_tokens overwrites the begin-time
            # estimate ONLY when truthy. A 0 (wire-cut, provider's usage
            # chunk never arrived) leaves the estimate intact so the UI
            # never shows `0 in` for a call that genuinely sent thousands
            # of input tokens.
            _end_pt = ev.get("prompt_tokens")
            if _end_pt:
                rec["prompt_tokens"] = _end_pt
            rec["completion_tokens"] = ev.get("completion_tokens")
            if ev.get("model") is not None:
                rec["model"] = ev.get("model")
            if ev.get("mode") is not None:
                rec["mode"] = ev.get("mode")
            # Pass through streaming observability fields (issue #104
            # part 1). `.get()` so pre-this-PR jsonl files (no field on
            # the line) read as None instead of KeyError.
            for _f in (
                "reasoning_tokens", "reasoning_tokens_source",
                "content_tokens", "cached_prompt_tokens", "finish_reason",
                "ttft_ms", "ttfr_ms", "last_token_ms",
                "max_tokens_reserved",
            ):
                if ev.get(_f) is not None:
                    rec[_f] = ev.get(_f)
            # Pass through cache-hit flag. Old event logs (pre-this-PR
            # without `cached` in the payload) read as False — same
            # default as the begin-init above.
            if ev.get("cached") is not None:
                rec["cached"] = bool(ev.get("cached"))
            # `cache_key` is the sha256 cache identifier llm.complete
            # stamps on the live stat record at lookup time. Threading
            # it onto the materialized record lets the per-call detail
            # UI offer "remove from cache" without needing the raw
            # messages (which the rollup deliberately doesn't store).
            if ev.get("cache_key") is not None:
                rec["cache_key"] = ev.get("cache_key")
            # Kernel's categorized outcome — drives the failure-label
            # bucket. `.get()` so pre-this-fix end lines (no field) read
            # as None instead of clobbering the begin-init.
            if ev.get("llm_status") is not None:
                rec["llm_status"] = ev.get("llm_status")
            if ev.get("repeat_guard"):
                rec["repeat_guard"] = True
        elif kind == "counts":
            rec = by_id.get(cid)
            if rec is None:
                continue
            if ev.get("input") is not None:
                rec["input"] = ev.get("input")
            if ev.get("output") is not None:
                rec["output"] = ev.get("output")
            if ev.get("parse_error"):
                rec["parse_error"] = True
            if ev.get("empty_response"):
                rec["empty_response"] = True
            if ev.get("interrupted"):
                rec["interrupted"] = True
        elif kind == "stream_progress":
            # One-shot event emitted by `_consume_chat_stream` at the
            # first-token-received moment, carrying TTFT (and TTFR for
            # reasoning models). Surfaces a durable "stream started"
            # signal on the in-flight rec before the end event lands.
            # The end event still wins at finalize for token counts;
            # token-count fields are tolerated for back-compat with
            # historical multi-event logs but no longer populated by
            # the current emitter.
            rec = by_id.get(cid)
            if rec is None:
                continue
            _ct = ev.get("completion_tokens")
            if _ct is not None:
                rec["completion_tokens"] = _ct
            _rt = ev.get("reasoning_tokens")
            if _rt is not None:
                rec["reasoning_tokens"] = _rt
            _cot = ev.get("content_tokens")
            if _cot is not None:
                rec["content_tokens"] = _cot
            for _tf in ("ttft_ms", "ttfr_ms", "last_token_ms"):
                _v = ev.get(_tf)
                if _v is not None:
                    rec[_tf] = _v
        elif kind == "full_io":
            # Legacy: pre-#195 runs stored full_io records inline in
            # llm-calls.jsonl. Newer runs split them out to a sibling
            # llm-payloads.jsonl (handled below); this branch keeps
            # old runs viewable. Off-by-default toggle — for normal
            # runs this never fires regardless of file layout.
            rec = by_id.get(cid)
            if rec is None:
                continue
            if ev.get("full_prompt") is not None:
                rec["full_prompt"] = ev.get("full_prompt")
            if ev.get("full_response") is not None:
                rec["full_response"] = ev.get("full_response")

    # ── Sibling payload stream (issue #195) ───────────────────────────
    # Full prompt + response payloads live in `llm-payloads.jsonl`
    # rather than inline in llm-calls.jsonl. Walk it after the main
    # event log so by_id is fully populated; payload records key on
    # call_id and thread `full_prompt` / `full_response` onto the
    # matching record. Missing file = no payloads logged this run.
    payloads_path = jsonl_path.parent / "llm-payloads.jsonl"
    if payloads_path.exists():
        for raw in payloads_path.read_text().splitlines():
            raw = raw.strip()
            if not raw:
                continue
            try:
                ev = json.loads(raw)
            except Exception:
                continue
            cid = ev.get("call_id")
            if cid is None:
                continue
            rec = by_id.get(cid)
            if rec is None:
                continue
            if ev.get("full_prompt") is not None:
                rec["full_prompt"] = ev.get("full_prompt")
            if ev.get("full_response") is not None:
                rec["full_response"] = ev.get("full_response")

    # Mark unmatched begins as aborted. The call itself didn't fail —
    # the run wound down (paused / cancelled / errored) with this call
    # mid-flight, so `error` stays None and `_classify_outcome` reads
    # `aborted=True` to produce the distinct `OUTCOME_ABORTED` bucket.
    # Mirrors the Rust live materializer at lib.rs:1101-1131.
    for cid in order:
        rec = by_id[cid]
        if rec["success"] is None:
            rec["aborted"] = True
            rec["success"] = False
            # Clamp to >= 0 — the begin's started_at_iso has millisecond
            # precision while ended_at_iso may be whole-second only
            # (`_root()._iso_z_full`), so within the same second a begin can
            # appear "after" ended_at by a few hundred ms.
            d = _iso_delta_ms(rec.get("started_at_iso"), ended_at_iso) or 0
            rec["duration_ms"] = max(0, d)

    # Issue #333: per-call skip markers. The Tauri ✕ control writes
    # `<run_dir>/skipped_calls/<call_id>` on click; the marker is the
    # durable source of truth (the in-process `_skipped_call_ids` set
    # is the fast path for the stream consumer). Stamp `skipped=True`
    # on every matching rec and null out any error payload the wrapper
    # may have written before short-circuiting — a skip is a human
    # signal, not a provider failure, so the rec should not carry an
    # `_SkippedByUser` error class through to consumers.
    run_dir = jsonl_path.parent
    skipped_dir = run_dir / "skipped_calls"
    if skipped_dir.is_dir():
        try:
            skipped_ids = {p.name for p in skipped_dir.iterdir() if p.is_file()}
        except OSError:
            skipped_ids = set()
        for cid in skipped_ids:
            rec = by_id.get(cid)
            if rec is None:
                continue
            rec["skipped"] = True
            rec["error"] = None
            # `aborted` and `skipped` are mutually exclusive — a
            # skipped call's begin had a matching end (the wrapper
            # finalized when `_SkippedByUser` bubbled up), so this
            # is defensive against a race where the wrapper never
            # finalized and the rec was tagged aborted first.
            rec["aborted"] = False
    return [by_id[cid] for cid in order]


def _is_timeout_error(err: dict | None) -> bool:
    """True when the error class/message looks timeout-shaped. Used by
    `_classify_outcome` to label timeouts specifically and bucket the
    rest as generic 'failed (CLASS)'."""
    if not err:
        return False
    cls = (err.get("class") or "").lower()
    msg = (err.get("message") or "").lower()
    if "timeout" in cls or "timeout" in msg:
        return True
    if "timed out" in msg:
        return True
    return False


def _failure_class_for_label(rec: dict, err: dict) -> str:
    """Map a failed record to one of `"load"` / `"sizing"` / `"other"` —
    the parenthetical suffix in user-visible labels like `'failed (load)'`
    / `'cap_hit (sizing)'`.

    The kernel stamps each record with `llm_status` — its OWN categorized
    outcome (`LlmStatus` already encodes load / sizing / other), written by
    the KernelTelemetryHook. Read the bucket straight off it. Pre-kernel
    records (no `llm_status`) predate the cutover and the legacy
    class-name classifier (`retry.classify_bucket`) is gone, so they bucket
    to `"other"`."""
    status = rec.get("llm_status")
    if not status:
        return "other"
    from kernel.enums import LlmStatus
    _KERNEL_BUCKET = {
        LlmStatus.LOAD.name: "load",
        LlmStatus.CAP_HIT.name: "sizing",
        LlmStatus.PARSE_ERROR.name: "sizing",
        LlmStatus.TIMEOUT_WITH_TOKENS.name: "sizing",
        LlmStatus.OTHER.name: "other",
    }
    return _KERNEL_BUCKET.get(status, "other")


def _classify_outcome(rec: dict) -> str:
    """Single source of truth for a per-call record's user-visible
    label. Reads the same fields the UI eventually renders, so
    derivation is stable across re-materialization (offline rollup
    vs end-of-run).

    Failure labels carry a parenthetical suffix marking which retry
    strategy classified them: `failed (load)`, `failed (sizing)`,
    `failed (other)`. When a more specific name is available —
    `cap_hit`, `timeout`, `parse_error`, `empty_response`,
    `interrupted` — that name replaces 'failed' but keeps the suffix:
    `cap_hit (sizing)`, `timeout (load)`, `interrupted (sizing)`, etc.

    Order of checks matters: timeouts win over generic failures;
    parse_error (parser-level rejection) wins over success_empty
    (parser succeeded, model returned []); the TTFT-fraction rule
    decides sizing vs load on tokens-flowed failures (timeout,
    midstream, interrupted). `skipped` and `aborted` are checked
    first (skipped before aborted) so a user-skip that races a
    pause/cancel still surfaces as the explicit human signal, and
    a begin-without-end rec on a wound-down run doesn't fall
    through to a failure bucket — the call didn't fail."""
    if rec.get("skipped"):
        return OUTCOME_SKIPPED
    if rec.get("aborted"):
        return OUTCOME_ABORTED
    # A cooperatively-cancelled / ✕-skipped call writes a PROPER end
    # record (success=False, error=None) carrying the kernel's terminal
    # llm_status (`response.status.name`) — distinct from the `aborted`
    # FIELD above, which is a begin-WITHOUT-end. Without this, a paused
    # run's ABORTED calls fell through to the failure branch and rendered
    # as a red `failed (other)`; map them to the neutral buckets so a
    # pause reads as grey. Mirrors the Rust live materializer.
    _kstatus = rec.get("llm_status")
    if _kstatus == "SKIPPED":
        return OUTCOME_SKIPPED
    if _kstatus == "ABORTED":
        return OUTCOME_ABORTED
    err = rec.get("error")
    success_flag = rec.get("success")
    if err is not None or success_flag is not True:
        cls = (err or {}).get("class") or ""
        # Read the kernel's `llm_status` bucket even when there's no
        # exception (synthetic / from_status failures: success=False,
        # error=None). `_failure_class_for_label` already returns
        # "other" when `llm_status` is absent, so dropping the old
        # `if err` gate is safe and lets a no-exception LOAD label as
        # load instead of collapsing to other.
        fclass = _failure_class_for_label(rec, err or {})
        # Specific names take priority over the generic 'failed (X)'.
        if cls.endswith("_CapHitResponse") or rec.get("finish_reason") == "length":
            return OUTCOME_CAP_HIT  # cap_hit always classifies as sizing
        if rec.get("parse_error") or "parse_error" in (err or {}).get("message", ""):
            return OUTCOME_PARSE_ERROR  # parse_error always sizing
        if rec.get("empty_response") or "empty_response" in (err or {}).get("message", ""):
            return OUTCOME_EMPTY_RESPONSE  # empty_response always load
        if rec.get("interrupted") or "interrupted" in (err or {}).get("message", ""):
            # interrupted: TTFT-fraction discriminates sizing vs load.
            return (OUTCOME_INTERRUPTED_SIZING if fclass == "sizing"
                    else OUTCOME_INTERRUPTED_LOAD)
        if (cls.endswith("_SuccessEmpty")
                or rec.get("success_empty")
                or "success_empty" in (err or {}).get("message", "")):
            # Parsed-empty: the call streamed successfully but the
            # structured output had zero entries. Surfaces in run
            # records as the dedicated success_empty bucket — never
            # plain green even though the bytes-on-wire were clean.
            return OUTCOME_SUCCESS_EMPTY
        if _is_timeout_error(err):
            return (OUTCOME_TIMEOUT_SIZING if fclass == "sizing"
                    else OUTCOME_TIMEOUT_LOAD)
        # Generic failure with the strategy classification only.
        return {
            "load": OUTCOME_FAILED_LOAD,
            "sizing": OUTCOME_FAILED_SIZING,
            "other": OUTCOME_FAILED_OTHER,
        }[fclass]
    # Success path. Cap-hit on success can no longer occur in the
    # post-refactor architecture (wrapper raises _CapHitResponse and
    # routes through the failure branch above), but check defensively
    # in case a stage path bypasses the wrapper.
    if rec.get("finish_reason") == "length":
        return OUTCOME_CAP_HIT
    if rec.get("parse_error"):
        return OUTCOME_PARSE_ERROR
    if rec.get("empty_response"):
        return OUTCOME_EMPTY_RESPONSE
    # Defer the "is the primary entry count zero?" decision to the
    # shared rule `llm_log._output_is_zero_size` — same convention the
    # auto-payload-log trigger uses (first integer leaf in the output
    # dict is the primary count; subsequent ints like capacity limits
    # are auxiliary). Summing every int here would inflate `kept` past
    # zero on stages whose output dict carries cap fields alongside
    # the entry counts (insights, actions) and misroute a clean
    # empty result through `success` instead of `success_empty`.
    #
    # Clean valid empty: model returned `[]` (or equivalent) as its
    # parsed answer. The post-stream failure shapes (empty_response /
    # interrupted / parse_error) are reserved for zero-content-token
    # failures. Reasoning_tokens > 0 with a valid empty payload is
    # "model thought, then decided nothing applied" — a legitimate
    # answer, not a failure.
    from engine.llm_log import _output_is_zero_size as _is_zero
    output = rec.get("output")
    if _is_zero(output) or _kstatus == "SUCCESS_EMPTY":
        # Two ways to reach the empty-but-valid bucket on the success
        # path: `_output_is_zero_size` (an output dict whose primary
        # count is 0), or the kernel's authoritative `SUCCESS_EMPTY`
        # stamp. The latter catches empty shapes that carry no zero
        # integer leaf — e.g. entities_dedupe's no-merges `{"merges": []}`
        # or a null output — which `_output_is_zero_size` misses, so they
        # wrongly counted as plain `success`. Mirrors the Rust materializer.
        return OUTCOME_SUCCESS_EMPTY
    return OUTCOME_SUCCESS


def _apply_chain_aware_outcomes(records: list[dict]) -> None:
    """Issue #105 v3 follow-up: re-bucket chain LEAVES whose chain
    contains a /sample-N call from `success` to `sampled`.

    A leaf is a record whose call_id doesn't appear in any other
    record's `retry_of_call_id`. For each successful leaf, walk back
    via retry_of_call_id; if any record on the path (including the
    leaf itself) has a category containing "/sample-", the leaf's
    output came from a reduced fact set — the patterns work-reducing
    loop succeeded only after dropping facts. The user wants this
    surfaced as a warning rather than clean success (b889 / #171
    follow-up #4).

    Operates IN PLACE on `records`. Earlier (non-leaf) records keep
    their per-call outcome so the chain-expand view still shows what
    actually happened at each attempt."""
    if not records:
        return
    by_id: dict[str, dict] = {}
    children_of: set[str] = set()
    for r in records:
        cid = r.get("call_id")
        if cid is None:
            continue
        by_id[cid] = r
        parent = r.get("retry_of_call_id")
        if parent is not None:
            children_of.add(parent)

    def _walk_chain(leaf: dict) -> list[dict]:
        chain = [leaf]
        seen = {leaf.get("call_id")}
        cur = leaf
        for _ in range(64):  # defensive cap on cycle / pathological depth
            parent_id = cur.get("retry_of_call_id")
            if parent_id is None or parent_id in seen:
                break
            parent = by_id.get(parent_id)
            if parent is None:
                break
            chain.append(parent)
            seen.add(parent_id)
            cur = parent
        return chain

    for r in records:
        cid = r.get("call_id")
        if cid is None or cid in children_of:
            # Not a leaf — chain-aware bucketing only applies to leaves.
            continue
        if r.get("outcome") != OUTCOME_SUCCESS:
            # Pre-fix only `success` leaves under sample chains
            # convert. Failed leaves keep their failure outcome —
            # the work-reducer didn't recover, so it's not "sampled
            # but ok," it's just a failure.
            continue
        chain = _walk_chain(r)
        # Three sizing-chain paths, three outcomes:
        #   • `/sample-N - retry/sizing` → success_sampled (reduced
        #     input set; full coverage NOT preserved).
        #   • `/reasoning-off - retry/sizing` (no sample) →
        #     success_reasoning_off (full coverage but degraded
        #     compute path; warn).
        #   • `/half-N - retry/sizing` only → clean success
        #     (both halves processed; nothing degraded).
        # `sample-N` outranks `reasoning-off` since the chain
        # might have BOTH (depth=1 reasoning-off step then
        # depth>=2 sampling). Sampling is the bigger caveat.
        had_sampled = False
        had_reasoning_off = False
        for c in chain:
            cat = c.get("category") or ""
            if "/sample-" in cat:
                had_sampled = True
            elif "/reasoning-off" in cat:
                had_reasoning_off = True
        if had_sampled:
            r["outcome"] = OUTCOME_SUCCESS_SAMPLED
        elif had_reasoning_off:
            r["outcome"] = OUTCOME_SUCCESS_REASONING_OFF


def _leaf_aware_warnings(
    leaf_outcomes: dict[str, int],
    leaf_input_overflows: int = 0,
) -> dict[str, int]:
    """Build the run-row warnings dict from leaf outcomes.

    Single source of truth for the warning buckets the UI's run-row
    badge sums into "X calls flagged". Every value reflects LEAVES
    only — chains that recovered via halving / sample-fewer-facts
    don't inflate counts. Per-call detail in llm-stats.calls / per-
    stage outcomes_total still shows every attempt for debugging.

    Bucket mapping:
      - cap_hits: leaves with any `cap_hit (...)` label.
      - timeouts: leaves with any `timeout (...)` label.
      - parse_errors / empty_responses / interrupted: leaves with
        the matching post-stream-failure prefix label.
      - input_overflows: leaf-filtered count of `kind=input_overflow`
        warnings. Request-shape signal (no leaf outcome bucket), so
        the rollup filters warnings by call_id ∈ leaves and passes
        the count via `leaf_input_overflows`.
      - success_empty / sampled: direct leaf outcome bucket counts."""
    # Outcome labels now carry a parenthetical strategy tag — match
    # by prefix so e.g. both `timeout (sizing)` and `timeout (load)`
    # count toward `timeouts`. Same for cap_hit / parse_error /
    # empty_response / interrupted.
    def _sum_prefix(prefix: str) -> int:
        return sum(
            n for label, n in leaf_outcomes.items()
            if isinstance(label, str) and label.startswith(prefix)
        )
    return {
        "cap_hits": _sum_prefix("cap_hit"),
        "empty_responses": _sum_prefix("empty_response"),
        "interrupted": _sum_prefix("interrupted"),
        "input_overflows": leaf_input_overflows,
        "timeouts": _sum_prefix("timeout"),
        "success_empty": leaf_outcomes.get(OUTCOME_SUCCESS_EMPTY, 0),
        "parse_errors": _sum_prefix("parse_error"),
        # Generic `failed (X)` leaves — catch-all for failures
        # without a specific name. One bucket across all four
        # strategy classifications.
        "failed": _sum_prefix("failed"),
        # Chain-leaf-only success-with-caveat outcomes (yellow
        # band). `sampled` keeps the ⚠ marker (input was reduced);
        # `success_empty` and `reasoning_off` are data-complete
        # and don't fire ⚠ in the per-row view.
        "sampled": leaf_outcomes.get(OUTCOME_SUCCESS_SAMPLED, 0),
        "reasoning_off": leaf_outcomes.get(
            OUTCOME_SUCCESS_REASONING_OFF, 0),
    }


def _agg_dist(values: list[int]) -> dict:
    """Distribution stats over a list of non-None ints. Returns total
    + avg / median / p95 / min / max. Empty input → all None / 0 total
    so the JSON shape is uniform across stages with zero data.

    `p95` is computed as the value at the rank-0.95 index of the sorted
    list (linear interpolation skipped — fine for ms / token counts and
    keeps the shape integer-friendly). For n=1 it equals the single
    sample; for n=2 it equals max."""
    if not values:
        return {
            "total": 0, "avg": None, "median": None, "p95": None,
            "min": None, "max": None,
        }
    n = len(values)
    sv = sorted(values)
    total = sum(values)
    avg = total / n
    if n % 2 == 1:
        median = float(sv[n // 2])
    else:
        median = (sv[n // 2 - 1] + sv[n // 2]) / 2
    if n == 1:
        p95 = float(sv[0])
    else:
        idx = max(0, min(n - 1, int(round(0.95 * (n - 1)))))
        p95 = float(sv[idx])
    return {
        "total": total,
        "avg": round(avg, 2),
        "median": round(median, 2),
        "p95": round(p95, 2),
        "min": sv[0],
        "max": sv[-1],
    }


def _rollup_by(records: list[dict], key_fn) -> dict[str, dict]:
    """Per-key call statistics (distributions, outcomes, models, streaming
    timings). Keyed by stage for `per_stage`; by stage AND model for
    `per_stage_model`, which separates the models a stage mixes (the
    entities stage carries its dedupe calls on their own model)."""
    per_stage_stats: dict[str, dict] = {}
    stages_in_order: list[str] = []
    _outcome_keys = (
        OUTCOME_SUCCESS, OUTCOME_ABORTED, OUTCOME_SKIPPED,
        OUTCOME_CAP_HIT, OUTCOME_SUCCESS_EMPTY,
        OUTCOME_EMPTY_RESPONSE,
        OUTCOME_INTERRUPTED_SIZING, OUTCOME_INTERRUPTED_LOAD,
        OUTCOME_PARSE_ERROR,
        OUTCOME_TIMEOUT_SIZING, OUTCOME_TIMEOUT_LOAD,
        OUTCOME_FAILED_LOAD, OUTCOME_FAILED_SIZING,
        OUTCOME_FAILED_OTHER,
        OUTCOME_SUCCESS_SAMPLED,
        OUTCOME_SUCCESS_REASONING_OFF,
    )
    for r in records:
        s = key_fn(r)
        if s not in per_stage_stats:
            stages_in_order.append(s)
            per_stage_stats[s] = {
                "_pt": [], "_ct": [], "_dur": [], "_models": [],
                # Streaming observability buckets (issue #104 part 1).
                # Each call contributes at most one int per list; None
                # entries are dropped so cache-only records (ttft=0)
                # vs un-instrumented records (ttft=None) don't both
                # roll up at "0" and silently skew percentiles.
                "_rt": [], "_cont": [], "_ttft": [], "_ttfr": [], "_last": [],
                "_decode_tps": [], "_first_tok": [],
                "_finish_reasons": {},
                "calls_total": 0, "calls_failed": 0, "calls_retried": 0,
                "calls_aborted": 0, "calls_skipped": 0,
                "_reasoning_seen": set(),
                "_extras_seen": [],
                "calls_cached": 0,
                "outcomes": {k: 0 for k in _outcome_keys},
            }
        bucket = per_stage_stats[s]
        bucket["calls_total"] += 1
        if r.get("skipped"):
            bucket["calls_skipped"] += 1
        elif r.get("aborted"):
            bucket["calls_aborted"] += 1
        elif r.get("success") is False:
            bucket["calls_failed"] += 1
        if r.get("cached"):
            bucket["calls_cached"] += 1
        oc = r.get("outcome")
        if oc in bucket["outcomes"]:
            bucket["outcomes"][oc] += 1
        if r.get("prompt_tokens") is not None:
            bucket["_pt"].append(int(r["prompt_tokens"]))
        if r.get("completion_tokens") is not None:
            bucket["_ct"].append(int(r["completion_tokens"]))
        if r.get("duration_ms") is not None:
            bucket["_dur"].append(int(r["duration_ms"]))
        # Streaming observability rollup. Skip None so providers /
        # call paths that didn't emit a metric (ollama has no usage
        # chunk for vision; cache hits emit ttfr=None) don't pull the
        # distribution toward zero.
        rt = r.get("reasoning_tokens")
        if rt is not None:
            bucket["_rt"].append(int(rt))
        ct_only = r.get("content_tokens")
        if ct_only is not None:
            bucket["_cont"].append(int(ct_only))
        ttft = r.get("ttft_ms")
        if ttft is not None:
            bucket["_ttft"].append(int(ttft))
        ttfr = r.get("ttfr_ms")
        if ttfr is not None:
            bucket["_ttfr"].append(int(ttfr))
        last_t = r.get("last_token_ms")
        if last_t is not None:
            bucket["_last"].append(int(last_t))

        # Decode rate: tokens generated per second after the first token,
        # so queueing before it (shared lanes, pacing) doesn't count
        # against the model. With a reasoning timestamp, every completion
        # token over the span from the first token of either kind; without
        # one (some providers stream reasoning untimed), the reasoning ran
        # before ttft, so only content tokens fall inside the window.
        # First token of either kind, per call, BEFORE any distribution —
        # min(p50 ttft, p50 ttfr) mixes calls and misstates both.
        firsts = [t for t in (ttft, ttfr) if t is not None]
        if firsts:
            bucket["_first_tok"].append(int(min(firsts)))
        ct_all = r.get("completion_tokens")
        if ttfr is not None:
            first_t, n_tok = min(t for t in (ttft, ttfr) if t is not None), ct_all
        else:
            first_t = ttft
            n_tok = ct_only if ct_only is not None else (
                ct_all if not r.get("reasoning_tokens") else None)
        if first_t is not None and last_t is not None and n_tok and last_t > first_t:
            bucket["_decode_tps"].append(int(n_tok * 1000 / (last_t - first_t)))
        if (r.get("attempt") or 1) > 1:
            bucket["calls_retried"] += 1
        fr = r.get("finish_reason")
        if fr:
            bucket["_finish_reasons"][fr] = (
                bucket["_finish_reasons"].get(fr, 0) + 1
            )
        m = r.get("model")
        if m and m not in bucket["_models"]:
            bucket["_models"].append(m)
        extras = r.get("request_extras") or {}
        if isinstance(extras, dict):
            bucket["_reasoning_seen"].add(bool(extras.get("reasoning", False)))
            # Capture the first non-empty extras dict per stage so the
            # rollup carries a representative example without
            # ballooning into per-call payloads.
            if extras and not bucket["_extras_seen"]:
                bucket["_extras_seen"].append(dict(extras))
    per_stage: dict[str, dict] = {}
    for s in stages_in_order:
        b = per_stage_stats[s]
        # reasoning_enabled is True when at least one call in this
        # stage carried reasoning=True. Defaults to False for stages
        # whose calls all pre-dated this PR's request_extras logging.
        reasoning_enabled = True in b["_reasoning_seen"]
        # mixed=True signals "some calls reasoning ON, some OFF" — only
        # surfaced when both states appear (e.g. mid-run config
        # change or a bug). Most runs are single-state.
        reasoning_mixed = (True in b["_reasoning_seen"] and
                            False in b["_reasoning_seen"])
        per_stage[s] = {
            "name": s,
            "calls_total": b["calls_total"],
            "calls_failed": b["calls_failed"],
            "calls_aborted": b["calls_aborted"],
            "calls_skipped": b["calls_skipped"],
            "calls_cached": b["calls_cached"],
            "outcomes": dict(b["outcomes"]),
            "models_used": list(b["_models"]),
            "prompt_tokens": _agg_dist(b["_pt"]),
            "completion_tokens": _agg_dist(b["_ct"]),
            "duration_ms": _agg_dist(b["_dur"]),
            # Streaming observability (issue #104 part 1). reasoning +
            # content_tokens roll up alongside completion_tokens — sum
            # is the cost lever, p50/p95 ttft is the admission /
            # latency signal retry-policy v2 reads. finish_reasons is
            # a {reason: count} dict (e.g. {"stop": 47, "length": 1}).
            "reasoning_tokens": _agg_dist(b["_rt"]),
            "content_tokens": _agg_dist(b["_cont"]),
            "ttft_ms": _agg_dist(b["_ttft"]),
            "ttfr_ms": _agg_dist(b["_ttfr"]),
            "last_token_ms": _agg_dist(b["_last"]),
            "decode_tok_s": _agg_dist(b["_decode_tps"]),
            "first_token_ms": _agg_dist(b["_first_tok"]),
            "calls_retried": b["calls_retried"],
            "finish_reasons": dict(b["_finish_reasons"]),
            "reasoning_enabled": reasoning_enabled,
            "reasoning_mixed": reasoning_mixed,
            "request_extras_sample": (
                b["_extras_seen"][0] if b["_extras_seen"] else None
            ),
        }
    return per_stage


def materialize_run_stats(
    jsonl_path: "Path | str",
    config_path: "Path | str | None" = None,
    *,
    ended_at_iso: str | None = None,
    llm_cache_stats: dict | None = None,
    call_warnings: "list[dict] | None" = None,
    live_warnings_baseline: dict | None = None,
    primary_model: str | None = None,
    started_at_iso: str | None = None,
) -> dict:
    """Pure rollup function — single source of truth for the
    llm-stats/v1 payload. Same logic running and finished, by
    construction (issue #189).

    Reads `llm-calls.jsonl` (the canonical event log) and an optional
    `config.json` (run metadata) and returns a dict matching the
    llm-stats/v1 schema. No side effects: no file writes, no global
    state mutation, no logging.

    The end-of-run writer (`_write_llm_stats`) calls this to compute
    the .txt summary; on-demand readers (eval/judge.py, future Tauri
    Python bridge, ad-hoc scripts) call it to derive stats from disk
    without re-running the pipeline.

    Args:
      jsonl_path: path to llm-calls.jsonl. Missing/empty → records=[].
      config_path: optional config.json — read for run_id / short_id /
          agent / mode / created_at. Caller can override any field via
          the keyword args below.
      ended_at_iso: when the run "ended" — used to estimate
          duration_ms for unmatched-begin records (aborted in flight)
          and total_wall_clock_ms. Defaults to now.
      llm_cache_stats: in-process cache stats from
          `llm_cache.get_cache_stats()`. End-of-run callsite passes
          this; on-demand readers don't have it (rendered as {}).
      call_warnings: in-process call-warnings list from
          `llm_log.get_call_warnings()`. End-of-run callsite passes this;
          without it, `input_overflows = 0` (warning emit is
          in-memory only — not on-disk-derivable today).
      live_warnings_baseline: extras (cap_hits / empty_responses /
          input_overflows live counters) to merge in BEFORE the
          leaf-aware override. End-of-run callsite passes
          `_root()._run_state["warnings"]`; on-demand readers omit.
      primary_model / started_at_iso: caller overrides for
          config.json's `model` / `created_at`. Used by the end-of-run
          callsite to keep behavior identical when a config field is
          missing or stale.
    """
    # ── Resolve metadata from config.json (with caller overrides) ──────
    config: dict = {}
    if config_path is not None:
        try:
            config = json.loads(Path(config_path).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            config = {}

    run_id = config.get("run_id")
    short_id = config.get("short_id") or (
        (short_id_from_name(run_id) or "") if run_id else None
    )
    # Pure helpers from engine.common.utils, not `_root()`: importing
    # engine.runner resolves the store roots at import time, which a
    # non-app process that only reads a finished run (the eval report
    # step) has no reason to set, and which fails loud (ProdStoreLeak).
    agent = config.get("agent") or run_agent()
    mode_str = config.get("mode") or "unknown"
    primary_model_resolved = primary_model or config.get("model")
    started_at = started_at_iso or config.get("created_at")

    ended_at = ended_at_iso or iso_z_full()

    # ── Read + materialize the event log ──────────────────────────────
    jsonl_path = Path(jsonl_path)
    records_raw = _materialize_calls_from_jsonl(jsonl_path, ended_at)
    # Per-call outcome classification (issue #104). `outcome` is
    # additive — `success` boolean stays on every record so legacy
    # consumers keep working; the UI reads `outcome` for richer
    # bucketing.
    records = []
    for r in records_raw:
        rec = dict(r)
        rec["outcome"] = _classify_outcome(rec)
        records.append(rec)
    # Chain-leaf-only re-bucketing (issue #105 v3): `success` leaves
    # whose chain includes a /sample-N attempt convert to `sampled` —
    # the leaf output came from reduced facts, not the full set.
    _apply_chain_aware_outcomes(records)

    aborted_count = sum(1 for r in records if r.get("aborted"))
    skipped_count = sum(1 for r in records if r.get("skipped"))
    # `failed` excludes aborted AND skipped — both are neutral (run
    # wound down / user intervened), not provider failures.
    failed_count = sum(
        1 for r in records
        if (r.get("error") is not None
            and not r.get("aborted")
            and not r.get("skipped")))
    successful_count = sum(1 for r in records if r.get("success") is True)

    # Outcome totals (issue #104). Buckets mirror per_stage.outcomes.
    _outcome_keys_top = (
        OUTCOME_SUCCESS, OUTCOME_ABORTED, OUTCOME_SKIPPED,
        OUTCOME_CAP_HIT, OUTCOME_SUCCESS_EMPTY,
        OUTCOME_EMPTY_RESPONSE,
        OUTCOME_INTERRUPTED_SIZING, OUTCOME_INTERRUPTED_LOAD,
        OUTCOME_PARSE_ERROR,
        OUTCOME_TIMEOUT_SIZING, OUTCOME_TIMEOUT_LOAD,
        OUTCOME_FAILED_LOAD, OUTCOME_FAILED_SIZING,
        OUTCOME_FAILED_OTHER,
        OUTCOME_SUCCESS_SAMPLED,
        OUTCOME_SUCCESS_REASONING_OFF,
    )
    outcomes_total = {k: 0 for k in _outcome_keys_top}
    for r in records:
        oc = r.get("outcome")
        if oc in outcomes_total:
            outcomes_total[oc] += 1

    # Leaf-only counters for the run-row banner (issue #105 v3
    # follow-up). A chain like split_00 (timeout) → split_00/half-1
    # (success) inflated `warnings.timeouts=1` despite the chain
    # recovering cleanly. Leaves are records whose call_id is NOT in
    # any other record's retry_of_call_id.
    _child_of: set = set()
    for r in records:
        rof = r.get("retry_of_call_id")
        if rof is not None:
            _child_of.add(rof)
    leaf_outcomes = {k: 0 for k in _outcome_keys_top}
    _leaf_ids: set = set()
    for r in records:
        cid = r.get("call_id")
        if cid is None or cid in _child_of:
            continue
        _leaf_ids.add(cid)
        oc = r.get("outcome")
        if oc in leaf_outcomes:
            leaf_outcomes[oc] += 1
    # Leaf-filter input_overflow warnings by stamped call_id.
    # `_record_call_warning` writes call_id at emit time; parent
    # attempts that overflowed and were halved produce non-leaf
    # warnings that don't count toward the badge — only overflows
    # surviving to the chain leaf are user-visible failures.
    _warnings_for_filter = call_warnings if call_warnings is not None else []
    _leaf_input_overflows = sum(
        1 for w in _warnings_for_filter
        if w.get("kind") == "input_overflow"
        and w.get("call_id") in _leaf_ids
    )

    totals = {
        "calls": len(records),
        "successful": successful_count,
        "failed": failed_count,
        "aborted": aborted_count,
        "skipped": skipped_count,
        # categories_lost rolled up from by_stage below.
        "categories_lost": 0,
        "outcomes": outcomes_total,
        "prompt_tokens": sum((r.get("prompt_tokens") or 0) for r in records),
        "completion_tokens": sum(
            (r.get("completion_tokens") or 0) for r in records),
        # Server-side prefix-cache hit summed across calls (glm-5-2 on
        # Tinfoil): the portion of prompt_tokens billed at the cached rate.
        "cached_prompt_tokens": sum(
            (r.get("cached_prompt_tokens") or 0) for r in records),
    }
    by_stage: dict[str, dict] = {}
    for r in records:
        s = r.get("stage") or "unknown"
        bucket = by_stage.setdefault(s, {
            "calls": 0, "successful": 0, "failed": 0,
            "aborted": 0, "skipped": 0,
            "categories_lost": 0,  # filled below
            "prompt_tokens": 0, "completion_tokens": 0,
            "wall_clock_ms": 0,
        })
        bucket["calls"] += 1
        if r.get("skipped"):
            bucket["skipped"] += 1
        elif r.get("aborted"):
            bucket["aborted"] += 1
        elif r.get("success") is True:
            bucket["successful"] += 1
        else:
            bucket["failed"] += 1
        bucket["prompt_tokens"] += (r.get("prompt_tokens") or 0)
        bucket["completion_tokens"] += (r.get("completion_tokens") or 0)
        bucket["wall_clock_ms"] += (r.get("duration_ms") or 0)

    # categories_lost = count of (stage, category) tuples where every
    # attempt across the retry chain failed (no successful record).
    # Distinct from `failed` (which counts attempts not topics): a
    # single topic that recovers on retry contributes 1 to `failed`
    # AND 0 to `categories_lost`; a topic that fails both attempts
    # contributes 2 to `failed` AND 1 to `categories_lost`. Surfaces
    # the actual user-facing data loss separately from the retry
    # cost. Run fagv showed totals.failed=7 but only 1 topic
    # actually lost — without this rollup, "7 failed calls" reads as
    # "7 lost topics" to a casual viewer.
    cat_outcomes: dict[tuple[str, str], list[bool]] = {}
    for r in records:
        s = r.get("stage") or "unknown"
        cat = r.get("category")
        if cat is None:
            continue
        cat_outcomes.setdefault((s, cat), []).append(r.get("success") is True)
    lost_per_stage: dict[str, int] = {}
    for (s, _cat), outcomes in cat_outcomes.items():
        if not any(outcomes):
            lost_per_stage[s] = lost_per_stage.get(s, 0) + 1
    for s, n in lost_per_stage.items():
        if s in by_stage:
            by_stage[s]["categories_lost"] = n
    totals["categories_lost"] = sum(lost_per_stage.values())
    by_model: dict[str, dict] = {}
    for r in records:
        m = r.get("model") or "unknown"
        bucket = by_model.setdefault(m, {
            "calls": 0, "prompt_tokens": 0, "completion_tokens": 0,
        })
        bucket["calls"] += 1
        bucket["prompt_tokens"] += (r.get("prompt_tokens") or 0)
        bucket["completion_tokens"] += (r.get("completion_tokens") or 0)

    # ── Per-stage statistics (Round 3 — distribution, models_used) ─────
    # Richer view than `by_stage`: for each stage, capture the full
    # distribution of prompt_tokens / completion_tokens / duration_ms
    # (avg / median / min / max + total) plus the SET of models used
    # (not just one — if the user changed settings mid-session, or
    # per-stage routing sends different stages to different models,
    # multiple models can appear).
    # The legacy `by_stage` shape stays intact for back-compat with
    # eval/judge.py; this is additive.
    per_stage = _rollup_by(records, lambda r: r.get("stage") or "unknown")
    per_stage_model = _rollup_by(
        records, lambda r: f"{r.get('stage') or 'unknown'} · {r.get('model') or 'unknown'}")

    # Top-level distribution stats across ALL calls regardless of stage.
    all_pt = [int(r["prompt_tokens"]) for r in records
              if r.get("prompt_tokens") is not None]
    all_ct = [int(r["completion_tokens"]) for r in records
              if r.get("completion_tokens") is not None]
    all_dur = [int(r["duration_ms"]) for r in records
               if r.get("duration_ms") is not None]
    statistics = {
        "calls_total": len(records),
        "calls_failed": failed_count,
        "calls_aborted": aborted_count,
        "calls_skipped": skipped_count,
        "models_used": sorted({r.get("model") or "unknown" for r in records}),
        "prompt_tokens": _agg_dist(all_pt),
        "completion_tokens": _agg_dist(all_ct),
        "duration_ms": _agg_dist(all_dur),
    }

    aborted_calls = [
        {
            "call_id": r["call_id"],
            "stage": r.get("stage"),
            "category": r.get("category"),
            "model": r.get("model"),
            "started_at_iso": r.get("started_at_iso"),
            "duration_ms": r.get("duration_ms"),
        }
        for r in records if r.get("aborted")
    ]
    skipped_calls = [
        {
            "call_id": r["call_id"],
            "stage": r.get("stage"),
            "category": r.get("category"),
            "model": r.get("model"),
            "started_at_iso": r.get("started_at_iso"),
            "duration_ms": r.get("duration_ms"),
        }
        for r in records if r.get("skipped")
    ]

    # Coarse total wall-clock from run.started → now. Per-call
    # wall_clock is exact; this is the human-friendly run length.
    total_ms = _iso_delta_ms(started_at, ended_at)

    # cycles_count (issue #52): how many `runner.run()` cycles
    # contributed to this jsonl. Counted from `cycle_start` event
    # records on disk. `cycles_count > 1` is a visible signal that
    # the jsonl spans multiple resume cycles — the per-stage / totals
    # numbers reflect the cumulative event log (which is what the
    # materializer reads) so cross-cycle scope is consistent here.
    from engine.llm_log import summarize_run_events
    run_events = summarize_run_events(jsonl_path)
    cycles_count = max(1, run_events["cycles"])

    # Warnings + cache stats live in the rollup so the UI's runs list
    # can read them post-#165 (run.json no longer carries the mid-run
    # mirror; the rollup is the canonical end-of-run record). See
    # `_leaf_aware_warnings` for why every bucket maps to leaf outcomes
    # — no attempt-based counters survive.
    rollup_warnings = dict(live_warnings_baseline or {})
    rollup_warnings.update(_leaf_aware_warnings(
        leaf_outcomes,
        leaf_input_overflows=_leaf_input_overflows,
    ))
    # Record-level, not call-level: records missing from the index after
    # the latest embeddings pass, whatever their calls' outcomes.
    rollup_warnings["not_embedded"] = run_events["not_embedded"]
    rollup_llm_cache = dict(llm_cache_stats or {})

    return {
        "schema": "llm-stats/v1",
        "run_id": run_id,
        "short_id": short_id,
        "agent": agent,
        "mode": mode_str,
        "primary_model": primary_model_resolved,
        "started_at_iso": started_at,
        "ended_at_iso": ended_at,
        "total_wall_clock_ms": total_ms,
        "cycles_count": cycles_count,
        "totals": totals,
        "by_stage": by_stage,
        "by_model": by_model,
        "per_stage": per_stage,
        "per_stage_model": per_stage_model,
        "statistics": statistics,
        "aborted_calls": aborted_calls,
        "skipped_calls": skipped_calls,
        "calls": records,
        "warnings": rollup_warnings,
        "llm_cache": rollup_llm_cache,
    }


def _write_llm_stats(
    out_dir: "Path", mode, primary_model: str,
    run_started_at_iso: str,
    run=None,
) -> None:
    """End-of-run side-effects for the rollup. Calls
    `materialize_run_stats` to build the dict, mirrors leaf-aware
    warnings to in-memory state (so other in-process consumers see
    them), and writes the human-readable .txt summary sibling.

    Three files form the observability trio per run:

      llm-calls.jsonl   append-only event log (begin/end/counts).
                        Written by llm_log.begin_stat_record /
                        finalize_stat_record / record_stage_counts.
                        Survives SIGKILL — the on-disk truth.
      config.json       static start-of-run snapshot (run_id,
                        agent, mode, model, created_at, etc.)
      llm-stats.txt     human-readable monospace summary,
                        materialized at end-of-run.

    The rollup dict (llm-stats/v1 schema) is no longer cached as
    llm-stats.json — consumers (UI, eval/judge.py, debug bundles)
    derive it on-demand from llm-calls.jsonl + config.json via
    `materialize_run_stats(...)`. See issue #189.

    Idempotent — guarded by `_llm_stats_written` so a normal-end-of-run
    call followed by an atexit call writes once.

    In-flight calls at SIGTERM-cancel/pause time get `aborted: true`
    records with `error=None` (the call didn't fail — the run wound
    down) and a duration estimate derived from begin's started_at.
    `_classify_outcome` surfaces these as `OUTCOME_ABORTED`.

    `run` is the invoking `runner.RunState`: the once-guard, run.log
    narration, warnings source and in-memory mirrors are then per-run
    (#1043). `None` keeps the legacy module-guard + runner-module-
    globals path (subprocess helpers, tests)."""
    global _llm_stats_written
    if run is not None:
        if run.llm_stats_written:
            return
        run.llm_stats_written = True
    else:
        if _llm_stats_written:
            return
        _llm_stats_written = True
    try:
        _do_write_llm_stats(out_dir, mode, primary_model,
                            run_started_at_iso, run=run)
    except BaseException as e:
        # atexit silently swallows exceptions. Record them.
        import traceback as _tb
        try:
            err_path = out_dir / "atexit-error.txt"
            err_path.write_text(
                f"_write_llm_stats raised:\n"
                f"  class: {type(e).__module__}.{type(e).__name__}\n"
                f"  message: {e}\n\n"
                f"{_tb.format_exc()}"
            )
        except Exception:
            pass
        try:
            (run.log_write if run is not None else _root()._log_write)(
                f"_write_llm_stats raised "
                f"{type(e).__name__}: {e} — see atexit-error.txt"
            )
        except Exception:
            pass
        # Re-raise so non-atexit callers see the failure (the
        # signal-handler inline call wraps this in another try
        # so it doesn't block exit).
        raise


def _do_write_llm_stats(
    out_dir: "Path", mode, primary_model: str,
    run_started_at_iso: str,
    run=None,
) -> None:
    """Inner body of _write_llm_stats. Split out so the caller can
    wrap in a try/except that records failures to disk; atexit
    silently swallows exceptions otherwise.

    Builds the rollup dict via `materialize_run_stats`, mirrors
    leaf-aware warnings to in-memory state, and writes the .txt
    summary. The dict itself is no longer persisted (issue #189) —
    on-demand readers re-derive it from disk."""
    if run is not None:
        _log = run.log_write
        _run_state_dict = run.run_state
        _log_state = run.log_state
        _merge_warnings = run.merge_run_warnings
    else:
        _log = _root()._log_write
        _run_state_dict = _root()._run_state
        _log_state = None
        _merge_warnings = _root()._merge_run_warnings
    _log("rollup: starting (read jsonl → materialize → write txt)")
    ended_at = _root()._iso_z_full()
    jsonl_path = out_dir / "llm-calls.jsonl"
    config_path = out_dir / "config.json"

    # In-process state the pure function can't read from disk:
    # warnings + cache stats live on the run's telemetry state,
    # populated as the run progressed. On-demand callers (eval/judge,
    # Tauri) pass None for these and accept the limitation that
    # input_overflows / cache stats reflect "post-rollup" view only on
    # the writing process.
    from engine.llm_log import get_call_warnings
    live_warnings_baseline = (
        dict(_run_state_dict.get("warnings") or {}) if _run_state_dict else {}
    )
    live_llm_cache = (
        dict(_run_state_dict.get("llm_cache") or {}) if _run_state_dict else {}
    )
    payload = materialize_run_stats(
        jsonl_path,
        config_path,
        ended_at_iso=ended_at,
        llm_cache_stats=live_llm_cache,
        call_warnings=get_call_warnings(state=_log_state),
        live_warnings_baseline=live_warnings_baseline,
        primary_model=primary_model,
        started_at_iso=run_started_at_iso,
    )
    _log(
        f"rollup: built payload ({len(payload.get('calls') or [])} "
        f"records from {jsonl_path.name})"
    )

    # Recompute leaf-aware warnings from the payload's calls list so
    # the in-memory mirror matches what consumers re-deriving from
    # disk would see. Costs ~one pass over `calls`; trivial vs. the
    # full materialize that just ran.
    leaf_outcomes_now: dict = {}
    leaf_ids_now: set = set()
    _child_now: set = set()
    for r in (payload.get("calls") or []):
        rof = r.get("retry_of_call_id")
        if rof is not None:
            _child_now.add(rof)
    for r in (payload.get("calls") or []):
        cid = r.get("call_id")
        if cid is None or cid in _child_now:
            continue
        leaf_ids_now.add(cid)
        oc = r.get("outcome")
        leaf_outcomes_now[oc] = leaf_outcomes_now.get(oc, 0) + 1
    _leaf_input_overflows_now = sum(
        1 for w in get_call_warnings(state=_log_state)
        if w.get("kind") == "input_overflow"
        and w.get("call_id") in leaf_ids_now
    )
    _merge_warnings(_leaf_aware_warnings(
        leaf_outcomes_now,
        leaf_input_overflows=_leaf_input_overflows_now,
    ))

    # Sibling human-readable summary. The .txt is the only on-disk
    # rollup artifact post-#189 — it's part of debug bundles and
    # doubles as a quick `cat`-able summary on a run dir.
    txt_target = out_dir / "llm-stats.txt"
    txt_target.write_text(_render_llm_stats_text(payload))
    _log(f"rollup: wrote {txt_target.name}")

    totals = payload.get("totals") or {}
    prompt_in = totals.get("prompt_tokens") or 0
    cached_in = totals.get("cached_prompt_tokens") or 0
    cached_frag = (
        f" ({cached_in:,} cached, {cached_in / prompt_in * 100:.0f}%)"
        if cached_in else ""
    )
    _log(
        f"LLM stats: {totals.get('calls', 0)} calls "
        f"({totals.get('successful', 0)} ok, {totals.get('failed', 0)} failed, "
        f"{totals.get('aborted', 0)} aborted, "
        f"{totals.get('skipped', 0)} skipped) — "
        f"{prompt_in:,} in{cached_frag} / "
        f"{(totals.get('completion_tokens') or 0):,} out — "
        f"wrote {txt_target.name}"
    )


def _fmt_int(n: int | None) -> str:
    """Comma-grouped integer; None → '—'."""
    return "—" if n is None else f"{int(n):,}"


def _fmt_num(n) -> str:
    """Human-friendly numeric (avg/median may be float). None → '—'.
    Floats that are integral collapse to no-decimal form."""
    if n is None:
        return "—"
    if isinstance(n, float) and n.is_integer():
        n = int(n)
    if isinstance(n, int):
        return f"{n:,}"
    return f"{n:,.2f}"


def _fmt_duration_ms(ms: int | None) -> str:
    """Render a millisecond count as h?m?s/ms for the .txt summary."""
    if ms is None:
        return "—"
    s = ms / 1000.0
    if s < 1:
        return f"{int(ms)}ms"
    if s < 60:
        return f"{s:.1f}s"
    if s < 3600:
        m, sec = divmod(int(s), 60)
        return f"{m}m {sec}s"
    h, rem = divmod(int(s), 3600)
    m, sec = divmod(rem, 60)
    return f"{h}h {m}m {sec}s"


def _fmt_iso_local(iso: str | None) -> str:
    """ISO-Z → 'YYYY-MM-DD HH:MM:SS TZ' in local time. Best-effort —
    falls back to the raw string if parse fails."""
    if not iso:
        return "—"
    try:
        import datetime as _dt
        s = iso.replace("Z", "+00:00")
        utc = _dt.datetime.fromisoformat(s)
        local = utc.astimezone()
        tz = local.tzname() or ""
        return local.strftime("%Y-%m-%d %H:%M:%S") + (f" {tz}" if tz else "")
    except Exception:
        return iso


def _render_llm_stats_text(payload: dict) -> str:
    """Plain-text monospace summary of a run's llm-stats payload.

    Format: header (run id, status, duration, mode), per-stage table,
    models-used count, in-flight aborted list. Targeting a 120-char
    terminal — column widths are deliberate, not auto-fit, so the
    output is stable across runs (snapshot-friendly).

    The snapshot test in test_llm_stats_text.py pins this format; if
    you change column widths or labels, update the expected output."""
    lines: list[str] = []
    short_id = payload.get("short_id") or payload.get("run_id") or "—"
    status_dur = payload.get("total_wall_clock_ms")
    # The header reports the run mode only. The "Models used" table
    # below enumerates what actually ran per call — when the user
    # overrides per-stage models, a preset id in the header would
    # claim a config that wasn't honored.
    mode = payload.get("mode") or "—"

    totals = payload.get("totals") or {}
    # Heuristic: any aborted call ⇒ the run wound down before all
    # work finished, so the .txt header surfaces it as "cancelled"
    # status (run-level vocabulary). Aborted is the per-call axis;
    # the run-level "cancelled" status string is unchanged.
    aborted = totals.get("aborted", 0)
    failed = totals.get("failed", 0)
    if aborted > 0:
        status = "cancelled"
    elif failed > 0:
        status = "completed (with failures)"
    else:
        status = "completed"

    lines.append("BaseVault run summary")
    lines.append("=" * 21)
    lines.append(f"Run id:    {short_id}")
    lines.append(f"Status:    {status}")
    lines.append(f"Started:   {_fmt_iso_local(payload.get('started_at_iso'))}")
    lines.append(f"Ended:     {_fmt_iso_local(payload.get('ended_at_iso'))}")
    lines.append(f"Duration:  {_fmt_duration_ms(status_dur)}")
    lines.append(f"Mode:      {mode}")
    # Server-side prompt-cache win (glm-5-2 on Tinfoil). Shown only when a
    # cache hit landed, so runs with no cacheable traffic stay uncluttered.
    _prompt_in = totals.get("prompt_tokens") or 0
    _cached_in = totals.get("cached_prompt_tokens") or 0
    if _cached_in:
        lines.append(
            f"Cached in: {_cached_in:,} / {_prompt_in:,} input tokens "
            f"({_cached_in / _prompt_in * 100:.0f}%)"
        )
    cycles_count = payload.get("cycles_count", 1)
    if cycles_count > 1:
        # Multi-cycle warning (issue #52): the numbers below describe
        # ONLY the latest cycle, while llm-calls.jsonl on disk has
        # events from every cycle. Splitting by `cycle_start` events
        # is the supported way to scope-match per cycle.
        lines.append(
            f"Cycles:    {cycles_count}  (jsonl spans every cycle; "
            f"stats below describe the latest cycle only)"
        )
    lines.append("")

    # Per-stage table.
    per_stage = payload.get("per_stage") or {}
    if per_stage:
        lines.append("Per-stage statistics")
        lines.append("-" * 20)
        # Stage column sized to the longest stage name + 1 so longer
        # names (e.g. `entities_dedupe`, 15 chars) don't push the
        # numeric columns rightward and break alignment.
        stage_w = max(len("stage"), max(len(s) for s in per_stage.keys())) + 1
        # `total_completion` is the new label for completion_tokens
        # (issue #104 part 1) — it's now the sum of content + reasoning
        # tokens per call, so the rename clarifies what it means when
        # the reasoning column is non-zero next to it.
        # Numbers right-aligned for column scanning.
        header = (
            f"{'stage':<{stage_w}}"
            f"{'calls':>6}"
            f"{'ok':>5}"
            f"{'fail':>5}"
            f"{'abrt':>5}"
            f"{'skip':>5}"
            f"  "
            f"{'prompt_tokens (avg / med / min / max)':<46}"
            f"{'total_completion (avg / med / min / max)':<46}"
            f"{'reasoning (sum)':>16}"
            f"  "
            f"{'duration (avg / med / min / max)':<36}"
            f"{'ttft p50':>10}"
        )
        lines.append(header)
        for s, b in per_stage.items():
            ok = (b["calls_total"] - b["calls_failed"]
                  - b["calls_aborted"] - b.get("calls_skipped", 0))
            pt = b["prompt_tokens"]
            ct = b["completion_tokens"]
            dur = b["duration_ms"]
            rt = b.get("reasoning_tokens") or {}
            ttft = b.get("ttft_ms") or {}
            pt_s = (
                f"{_fmt_num(pt['avg'])} / {_fmt_num(pt['median'])} "
                f"/ {_fmt_int(pt['min'])} / {_fmt_int(pt['max'])}"
            )
            ct_s = (
                f"{_fmt_num(ct['avg'])} / {_fmt_num(ct['median'])} "
                f"/ {_fmt_int(ct['min'])} / {_fmt_int(ct['max'])}"
            )
            rt_total = rt.get("total") if isinstance(rt, dict) else None
            rt_s = _fmt_int(rt_total) if rt_total else "—"
            dur_s = (
                f"{_fmt_duration_ms(int(dur['avg'])) if dur['avg'] is not None else '—'}"
                f" / {_fmt_duration_ms(int(dur['median'])) if dur['median'] is not None else '—'}"
                f" / {_fmt_duration_ms(dur['min'])} / {_fmt_duration_ms(dur['max'])}"
            )
            ttft_med = ttft.get("median") if isinstance(ttft, dict) else None
            ttft_s = _fmt_duration_ms(int(ttft_med)) if ttft_med is not None else "—"
            lines.append(
                f"{s:<{stage_w}}"
                f"{b['calls_total']:>6}"
                f"{ok:>5}"
                f"{b['calls_failed']:>5}"
                f"{b['calls_aborted']:>5}"
                f"{b.get('calls_skipped', 0):>5}"
                f"  "
                f"{pt_s:<46}"
                f"{ct_s:<46}"
                f"{rt_s:>16}"
                f"  "
                f"{dur_s:<36}"
                f"{ttft_s:>10}"
            )
        lines.append("")

    # Models used (count of calls per model). Annotated with a
    # reasoning marker when at least one stage that called this model
    # had reasoning=True — material to cost/quality and the user's
    # primary lever for runs feeling "slow / expensive".
    by_model = payload.get("by_model") or {}
    if by_model:
        per_stage = payload.get("per_stage") or {}
        models_with_reasoning: set[str] = set()
        reasoning_stages_by_model: dict[str, list[str]] = {}
        for s, b in per_stage.items():
            if not b.get("reasoning_enabled"):
                continue
            for m in b.get("models_used") or []:
                models_with_reasoning.add(m)
                reasoning_stages_by_model.setdefault(m, []).append(s)
        lines.append("Models used")
        lines.append("-" * 11)
        # Model column sized to the longest model id + 1 so vendor-
        # qualified ids (e.g. `mistralai/...`) don't push the call
        # counts rightward.
        model_w = max(25, max(len(m) for m in by_model.keys()) + 1)
        for m, b in by_model.items():
            tag = ""
            if m in models_with_reasoning:
                stages = reasoning_stages_by_model.get(m) or []
                tag = f"   ← reasoning ON ({', '.join(stages)})"
            lines.append(f"{m:<{model_w}} {b.get('calls', 0):>5} calls{tag}")
        lines.append("")

    # In-flight aborted list — the smoking gun for "what was running
    # when the run wound down".
    aborted_calls = payload.get("aborted_calls") or []
    if aborted_calls:
        lines.append("Calls in flight when run wound down")
        lines.append("-" * 35)
        # Stage / model columns sized to the longest values present, so
        # `entities_dedupe` or vendor-qualified model ids don't push
        # later fields rightward and break alignment between rows.
        c_stage_w = max(10, max(len(c.get("stage") or "—") for c in aborted_calls))
        c_model_w = max(20, max(len(c.get("model") or "—") for c in aborted_calls))
        for c in aborted_calls:
            lines.append(
                f"call {c['call_id']:>4}  stage={c.get('stage') or '—':<{c_stage_w}}  "
                f"model={c.get('model') or '—':<{c_model_w}}  "
                f"started={_fmt_iso_local(c.get('started_at_iso'))}  "
                f"in-flight={_fmt_duration_ms(c.get('duration_ms'))}"
            )
        lines.append("")

    # Calls the user explicitly skipped via the run details modal ✕
    # control (issue #333). Distinct section from aborted because the
    # cause is different — human intervention vs. run wind-down — and
    # the operator may want to scan the list separately to confirm
    # what was pruned.
    skipped_calls = payload.get("skipped_calls") or []
    if skipped_calls:
        lines.append("Calls skipped by user")
        lines.append("-" * 21)
        c_stage_w = max(10, max(len(c.get("stage") or "—") for c in skipped_calls))
        c_model_w = max(20, max(len(c.get("model") or "—") for c in skipped_calls))
        for c in skipped_calls:
            lines.append(
                f"call {c['call_id']:>4}  stage={c.get('stage') or '—':<{c_stage_w}}  "
                f"model={c.get('model') or '—':<{c_model_w}}  "
                f"started={_fmt_iso_local(c.get('started_at_iso'))}  "
                f"in-flight={_fmt_duration_ms(c.get('duration_ms'))}"
            )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"
