"""LLM call telemetry — the pipeline's per-call observability surface.

ONE module for everything a call leaves behind: the token usage log,
per-call stat records and their llm-calls.jsonl / llm-payloads.jsonl /
YAML streams, cycle events, the user-skip + wall-clock socket-abort
machinery, call warnings, the dev-tab full prompt/response capture,
and the kernel ``LlmHook`` (``KernelTelemetryHook``) that reproduces
all of it on the kernel dispatch path.

Records are SHAREABLE debug artifacts: no message content lands in the
metadata streams — prompts/responses only ever reach the dedicated
payload stream, gated by the dev-tab toggle or the failure capture.

This module is the EVENT PRODUCER: llm-calls.jsonl is the run's source
of truth, and everything downstream is a projection over it.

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

import os
import socket
import time
import threading
from contextlib import contextmanager as _contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from collections import OrderedDict as _OrderedDict

from typing import Any, Callable, override

from kernel.abstractions import LlmCall, LlmHook, LlmResponse
from kernel.enums import LlmStatus, PhaseName, RetryType

from engine.common.repeat_guard import stop_status
from engine.common.dates import (
    now_human_local as _now_human_local,
    now_iso_z_ms as _now_iso_utc,
)
from engine.tokens import estimate_prompt_tokens
from threading import Lock

import json

from engine._dotenv import load as _load_dotenv
_load_dotenv()


# ── Run-scoped telemetry state ──────────────────────────────────────────────
# Everything a single pipeline run accumulates or points at lives on ONE
# state object so concurrent runs inside one process (the in-process job
# host, #1043) can't stomp each other. The per-run ``KernelTelemetryHook``
# carries its run's state onto the SHARED kernel scheduler threads (hooks
# ride the ExecutionEnv to every call site) — the hook instance, not a
# thread-local, is the attribution vehicle. The module-level
# ``_GLOBAL_STATE`` serves every legacy single-state path (chat sidecar,
# eval harnesses, ad-hoc scripts, tests): module functions default to it
# when no ``state`` is passed, so their call shapes are unchanged.


class LlmLogState:
    """Run-scoped telemetry state — one instance per concurrent run."""

    def __init__(self) -> None:
        # ── Token usage log ──
        # One record per completed call. The runner dumps the log at the
        # end of its run to attribute tokens + derived cost per stage.
        self.usage_log: list[dict] = []
        self.usage_lock = Lock()
        # Stage tag stamped onto usage records / dev-tab toggles; set by
        # the runner before each stage (stages are sequential per run).
        self.current_stage: str | None = None
        # ── Per-call stat records (llm-stats.json + llm-calls.jsonl) ──
        self.stats_records: list[dict] = []
        self.stats_lock = Lock()
        self.call_id_counter = [0]
        # Per-thread mirror of the in-flight stream's parts (issue #266).
        self.active_partial_response = threading.local()
        # ── User-skip + live-stream socket-abort machinery (issue #333) ──
        self.skipped_call_ids: set[str] = set()
        self.skipped_lock = Lock()
        self.live_streams: dict[str, object] = {}
        self.live_streams_lock = Lock()
        # ── Output streams (paths set once the run dir is known) ──
        self.calls_jsonl_path: "Path | None" = None
        self.calls_jsonl_lock = Lock()
        self.payloads_jsonl_path: "Path | None" = None
        self.payloads_jsonl_lock = Lock()
        self.payloads_yaml_path: "Path | None" = None
        self.payloads_yaml_lock = Lock()
        self.payloads_yaml_turn: "dict[Path, dict]" = {}
        self.payloads_yaml_call_timings: "dict[str, dict]" = {}
        # ── Payload dedup set + pending payload buffer ──
        self.payload_call_ids_written: set = set()
        self.payload_call_ids_written_lock = Lock()
        self.pending_payloads: "_OrderedDict[str, dict]" = _OrderedDict()
        self.pending_payloads_lock = Lock()
        # ── Call-level warnings ──
        self.call_warnings: list[dict] = []
        # ── Live-skip bridge: this state's telemetry hooks ──
        self.active_hooks: list = []
        self.active_hooks_lock = threading.Lock()
        # ── Hosted-job identity + cooperative cancel (#1043 follow-up) ──
        # job_id == the run's client_job_id (== run_name): stamped onto
        # live_tokens heartbeats so the shared sidecar sink can attribute
        # them to the right concurrent run. cancel_token is the run-scoped
        # CancelToken the host binds each job's CancellationManager to.
        self.job_id: str | None = None
        self.cancel_token = None


_GLOBAL_STATE = LlmLogState()


# Optional heartbeat sink (#1043): when jobs run inside the sidecar, the
# host points this at the locked sidecar emitter so live_tokens lines
# never write raw to the shared stdout protocol. None = CLI/spawned
# runner → plain stdout print, the historical wire.
LIVE_TOKENS_SINK = None


def _state(state: "LlmLogState | None") -> LlmLogState:
    return state if state is not None else _GLOBAL_STATE


def state_for_env(execution_env) -> LlmLogState:
    """Resolve the telemetry state attached to an ExecutionEnv (via its
    ``KernelTelemetryHook``). Falls back to the global state when no
    telemetry hook is attached (eval/offline envs)."""
    for hook in getattr(execution_env, "llm_hooks", []) or []:
        if isinstance(hook, KernelTelemetryHook):
            return hook._log_state
    return _GLOBAL_STATE


def reset_usage_log(state: "LlmLogState | None" = None) -> None:
    st = _state(state)
    with st.usage_lock:
        st.usage_log.clear()

def get_usage_log(state: "LlmLogState | None" = None) -> list[dict]:
    st = _state(state)
    with st.usage_lock:
        return list(st.usage_log)

# ── CompletionResult ──────────────────────────────────────────────────────
# Structured return value of `complete()`. Replaces the previous
# `str`-only return + the `_active_stat_record` threadlocal back-channel
# that wrapper / stage helpers used to read finish_reason, call_id,
# cache_key, etc. (Issue #264.)
@dataclass(frozen=True)
class CompletionResult:
    content: str
    call_id: str | None
    cache_key: str | None
    cached: bool
    finish_reason: str | None
    model: str
    mode: str
    prompt_tokens: int | None
    completion_tokens: int
    reasoning_tokens: int
    reasoning_tokens_source: str | None
    content_tokens: int
    ttft_ms: int | None
    ttfr_ms: int | None
    last_token_ms: int | None
    max_tokens_reserved: int | None

def set_stage(name: str | None, state: "LlmLogState | None" = None) -> None:
    """Tag subsequent `_record_usage` calls with this stage name.

    Thread-safety caveat: `current_stage` is state-global. Within one
    pipeline run, stages are sequential; within-stage concurrency
    shares the same stage name, so this is safe. Concurrent runs each
    tag their OWN state (the runner passes its per-run state).
    """
    _state(state).current_stage = name


def get_current_stage(state: "LlmLogState | None" = None) -> str | None:
    """The active stage tag (see `set_stage`). Read by budget fallbacks
    for interactive callers that don't pass an explicit stage."""
    return _state(state).current_stage

@_contextmanager
def stage_scope(name: str | None, state: "LlmLogState | None" = None):
    """Set `current_stage` for the duration of the block, then restore
    the prior value.

    Interactive callers (retrieval rerank, chatbot answer composition) run
    `complete()` outside the runner's per-stage `set_stage` bracketing.
    Without a stage tag, `complete()`'s budget computation hits
    `_ratio_for_stage(None)` → `KeyError` (the silent unknown-stage
    fallback was deliberately removed in #357 so a routing bug surfaces
    loudly). These callers wrap their `complete()` in
    `stage_scope("rerank")` / `stage_scope("chatbot")`; both names are
    registered as single-LLM-call stages in `_MAX_RATIO_BY_STAGE`.

    Save/restore (vs a bare `set_stage`) keeps a nested or
    pipeline-adjacent caller from leaking the interactive tag into a
    subsequent pipeline stage. The sidecar is single-shot so the
    restore is belt-and-suspenders there, but `retrieve()` is library
    code and shouldn't mutate global stage state as a side effect.
    """
    st = _state(state)
    prior = st.current_stage
    st.current_stage = name
    try:
        yield
    finally:
        st.current_stage = prior

def _record_usage(
    mode: str,
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    *,
    call_id: str | None = None,
    reasoning_tokens: int = 0,
    reasoning_tokens_source: str | None = None,
    content_tokens: int | None = None,
    cached_prompt_tokens: int = 0,
    finish_reason: str | None = None,
    ttft_ms: int | None = None,
    ttfr_ms: int | None = None,
    last_token_ms: int | None = None,
    max_tokens_reserved: int | None = None,
    state: "LlmLogState | None" = None,
) -> None:
    st = _state(state)
    # Update the live stat record (looked up by call_id) BEFORE the
    # legacy log. _record_usage is called from inside complete() once
    # the provider response is parsed, so the record's `model` field
    # gets the per-stage-routed model id (e.g. "kimi-k2-6" for a
    # synthesis stage), not the budget-anchor placeholder.
    #
    # Per-call observability fields (issue #104, part 1):
    #   reasoning_tokens   from usage.completion_tokens_details when the
    #                      provider reports it; falls back to a token
    #                      count of the streamed reasoning_content.
    #   content_tokens     completion_tokens - reasoning_tokens; computed
    #                      here when caller doesn't pass it explicitly.
    #   finish_reason      stop / length / content_filter / etc — load-
    #                      bearing for retry classification (length
    #                      → _CapHitResponse → sizing cascade).
    #   ttft_ms / ttfr_ms / last_token_ms
    #                      monotonic ms from request fire to first
    #                      content delta / first reasoning delta / last
    #                      delta. ttfr separates "server didn't admit"
    #                      from "model degenerated mid-stream".
    if content_tokens is None:
        content_tokens = max(0, int(completion_tokens) - int(reasoning_tokens or 0))
    rec = _get_rec(call_id, state=st) if call_id is not None else None
    if rec is not None:
        # Issue #225: protect the begin-time pre-flight estimate from
        # being clobbered by a 0 from a wire-cut response. The provider
        # only reports prompt_tokens when the stream completed cleanly
        # (final usage chunk arrived); on any mid-stream cut we'd
        # otherwise overwrite a real estimate with 0. Truthy values
        # always win — if the provider reports a real count, that's
        # ground truth; the estimate was just a fallback.
        if prompt_tokens:
            rec["prompt_tokens"] = prompt_tokens
            rec["prompt_tokens_estimated"] = False
        rec["completion_tokens"] = completion_tokens
        rec["model"] = model
        rec["mode"] = mode
        rec["reasoning_tokens"] = int(reasoning_tokens or 0)
        # Source label distinguishes API-reported / streamed-counted /
        # delta-estimated reasoning attribution. Stays None when no
        # reasoning was detected. retry-policy v2 + the per-call UI
        # both branch on this so an "estimated" zero doesn't read the
        # same as an API-reported zero.
        rec["reasoning_tokens_source"] = reasoning_tokens_source
        rec["content_tokens"] = int(content_tokens)
        # Server-side prefix-cache hit (glm-5-2 on Tinfoil): the subset of
        # prompt_tokens billed at the cached rate. Distinct from `cached`,
        # which flags a whole-call hit on the local disk cache.
        rec["cached_prompt_tokens"] = int(cached_prompt_tokens or 0)
        rec["finish_reason"] = finish_reason
        rec["ttft_ms"] = ttft_ms
        rec["ttfr_ms"] = ttfr_ms
        rec["last_token_ms"] = last_token_ms
        # Actual max_tokens reservation passed to the API for THIS call
        # (post `dynamic_max_tokens()`, post per-spec clamp). The static
        # `budget` snapshot on the stat record carries the per-stage
        # ceiling; this field carries what got reserved on the wire.
        # Together they let a debug bundle reader verify post-hoc that
        # a per-call reservation was sized correctly without re-deriving
        # the formula from the run config.
        rec["max_tokens_reserved"] = max_tokens_reserved
    if not prompt_tokens and not completion_tokens:
        return  # providers sometimes return 0/0; don't log empty records
    with st.usage_lock:
        st.usage_log.append({
            "stage": st.current_stage,
            "mode": mode,
            "model": model,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "ts": time.time(),
        })

# ── Dev tab: full prompt + response logging ──────────────────────────────
# Off by default. Toggled per-stage via Settings → Development. When ON,
# the stat record gets `full_prompt` (input messages) and/or
# `full_response` (output text) stamped on it for every call to that
# stage. Rendered in the Run Details modal as expandable sub-sections.
#
# WARNING: this deliberately breaks the "stat record is a SHAREABLE
# debug artifact, no message content ever lands here" invariant called
# out at the top of this file. The dev tab disclaimer covers the trade-
# off ("you're on your own"), but anything that bundles llm-stats.json
# / llm-calls.jsonl for sharing MUST strip these fields if the toggle
# was on. Disk impact is real — extract on long runs can produce 100MB+
# of logged prompts per run.
def _dev_logging_for_stage(stage: str | None) -> tuple[bool, bool]:
    """Read config.json and return (log_input, log_output) for `stage`.
    Both False when the toggle is absent / off / config unreadable.
    Reads on every call — config.json is small and this only fires for
    explicitly-enabled stages."""
    if not stage:
        return (False, False)
    from engine.config import _read_app_config
    cfg = _read_app_config()
    raw = cfg.get("dev_full_prompt_logging") if isinstance(cfg, dict) else None
    if not isinstance(raw, dict):
        return (False, False)
    entry = raw.get(stage)
    if not isinstance(entry, dict):
        return (False, False)
    return (bool(entry.get("input")), bool(entry.get("output")))

def _stamp_full_io(
    call_id: str | None,
    messages: list[dict] | None,
    content: str | None,
    state: "LlmLogState | None" = None,
) -> None:
    """Stamp full_prompt + full_response on the live stat record when
    the active stage's toggles are ON. No-op otherwise. Called from
    complete() at both cache-hit and cache-miss return points.

    Also streams a `full_io` JSONL event so the offline rollup
    materializer can rebuild the fields from disk alone (e.g. when
    re-rolling-up a SIGKILL'd run). The on-disk event mirrors the
    in-memory shape; the materializer attaches it to the matching call
    record by call_id.

    Side-effect: ALWAYS stashes a (messages, content) snapshot under the
    call_id in `_pending_payloads` so `record_stage_counts` can write a
    full payload retroactively if the call turns out to be a parse_error
    or zero-size output (issue #197). The dev-tab toggle path is
    independent of that auto-log path; we just track whether THIS call
    already wrote a payload via the toggle so we don't double-write."""
    st = _state(state)
    rec = _get_rec(call_id, state=st) if call_id is not None else None
    if rec is None:
        return
    # Key the dev-tab toggle off the CALL's own recorded stage, not the
    # mutable global `current_stage`: a phase that never calls
    # `log_stage()` (e.g. timeprop) leaves `current_stage` stale/None, so
    # its prompts silently went unlogged even with the toggle on. The rec
    # carries the stage stamped at `begin_stat_record`, which is always
    # the call's true stage; fall back to the global for records without.
    log_in, log_out = _dev_logging_for_stage(
        rec.get("stage") or st.current_stage)
    snap_messages: list[dict] | None = None
    if messages is not None:
        # Take the snapshot once: shared between the toggle path and the
        # auto-log buffer. Storing a list-of-dict copy guards against a
        # later caller mutation (kwargs threading, etc.) corrupting the
        # captured prompt.
        snap_messages = [
            {"role": m.get("role"), "content": m.get("content")}
            for m in messages if isinstance(m, dict)
        ]
    written = False
    if log_in or log_out:
        payload: dict = {"call_id": call_id}
        if log_in and snap_messages is not None:
            rec["full_prompt"] = snap_messages
            payload["full_prompt"] = snap_messages
        if log_out and content is not None:
            rec["full_response"] = content
            payload["full_response"] = content
        if "full_prompt" in payload or "full_response" in payload:
            _append_payload_jsonl(payload, state=st)
            written = True
    if call_id is not None:
        _stash_pending_payload(call_id, snap_messages, content, written,
                               state=st)

# ── Per-call stat records (llm-stats.json + llm-calls.jsonl) ──────────────
# Richer than _usage_log: one record per LLM call attempt, including
# success/failure, duration, structured input/output counts, retry
# linkage. Designed to be a SHAREABLE debug artifact — no message
# content (prompts/responses/fact summaries) ever lands here; only
# stage names, batch indices, topic tags, and hashed-or-public file
# identifiers via `category`.
#
# Three output artifacts (see run_stats._write_llm_stats schema docstring
# for the full contract):
#   llm-calls.jsonl   append-only NDJSON, EVENT-PER-LINE log:
#                       {event:"begin",  call_id, stage, ...} at begin
#                       {event:"end",    call_id, success, ...}  at finalize
#                       {event:"counts", call_id, input, output}  at stage_counts
#                     A begin without a matching end means the call
#                     was in flight when the run was killed — the
#                     rollup materializer surfaces these as
#                     cancelled records. Survives SIGKILL.
#   llm-stats.json    rollup snapshot at run end (totals, by_stage,
#                     by_model, per-stage statistics, full calls[]).
#                     Idempotent rewrite. Materialized from the
#                     llm-calls.jsonl event log.
#   llm-stats.txt     human-readable monospace summary, sibling of
#                     llm-stats.json. Format owned by runner.
#
# The records list + call-id counter live on ``LlmLogState``
# (``stats_records`` / ``stats_lock`` / ``call_id_counter``) so
# concurrent runs mint non-clashing in-memory registries.
#
# ``state.active_partial_response`` is the per-thread mirror of the
# in-flight stream's content+reasoning parts. `_consume_chat_stream`
# appends each delta as it arrives so the failure-payload helper
# (issue #266) can read whatever was buffered when a stream raised
# mid-iteration. Reset by `begin_stat_record` so each attempt has
# its own buffer. Cache-hit returns never populate it; the helper
# falls back to the `pending_payloads` snapshot in that case.
#
# ``state.skipped_call_ids`` (issue #333): per-call user-skip signal.
# The runner's marker-dir poller writes call_ids into this set whenever
# the Tauri side touches `<run_dir>/skipped_calls/<call_id>`.
# `_consume_chat_stream` checks the set per chunk and raises
# `_SkippedByUser` for the matching call_id, which the classifier
# routes to "skipped" so every stage thunk short-circuits — no
# record_outcome charge, no retry. Marker-dir presence is the durable
# record; the set is the in-process fast path so the stream consumer
# doesn't stat the filesystem on every chunk.

# ``state.live_streams``: per-call live-stream registry. `_consume_chat_stream` registers the
# in-flight OpenAI-SDK Stream object on entry and unregisters in
# finally; the skip path reaches that stream's underlying socket and
# `shutdown()`s it from another thread so a read blocked on the
# pre-first-token wait (tens of seconds on Tinfoil's kimi tier) aborts
# immediately instead of waiting for the next chunk.
#
# Why shutdown and not close: closing the httpx response from another
# thread does NOT interrupt a recv() already blocked on the first byte
# — it only takes effect on the next read attempt, which never comes
# during the pre-TTFT wait. `socket.shutdown(SHUT_RDWR)` is the POSIX
# mechanism that wakes a blocked recv (verified ~1ms on both plain TCP
# and TLS-wrapped sockets). The blocked iterator then raises an
# httpx error which the consumer translates to `_SkippedByUser`.
#
# httpx evicts the shutdown connection from its pool on the resulting
# read error, so the next call gets a fresh connection — no pool
# poisoning.

def _register_live_stream(
    call_id: str, stream: object, state: "LlmLogState | None" = None,
) -> None:
    """Make `stream` reachable from the skip path so a marker arriving
    mid-iteration can abort it. Caller guarantees a matching
    `_unregister_live_stream` in a finally."""
    st = _state(state)
    with st.live_streams_lock:
        st.live_streams[call_id] = stream

def _unregister_live_stream(
    call_id: str, state: "LlmLogState | None" = None,
) -> None:
    """Drop the registry entry. Idempotent."""
    st = _state(state)
    with st.live_streams_lock:
        st.live_streams.pop(call_id, None)

def _stream_socket(stream: object):
    """Reach the underlying socket of an in-flight OpenAI-SDK stream so
    the skip path can `shutdown()` it. Returns None when the transport
    doesn't expose a socket (the caller then relies on the per-chunk
    skip check — no worse than the pre-shutdown behavior).

    Path: the SDK Stream holds the `httpx.Response`; httpx exposes the
    live network stream via `response.extensions["network_stream"]`,
    and httpcore's stream exposes the raw socket via
    `get_extra_info("socket")`. Tinfoil wraps a standard `httpx.Client`
    with a custom pinned-TLS context; TLS connections return the
    `SSLSocket`, which is shutdown-able."""
    try:
        response = getattr(stream, "response", None)
        if response is None:
            return None
        network_stream = response.extensions.get("network_stream")
        if network_stream is None:
            return None
        return network_stream.get_extra_info("socket")
    except Exception:
        return None

def _abort_stream_socket(
    call_id: str, state: "LlmLogState | None" = None,
) -> None:
    """Shut down the socket of the in-flight stream registered for
    `call_id`, interrupting a recv blocked on the pre-first-token wait
    (or a mid-stream stall) so the call aborts immediately instead of
    hanging until the provider responds. Shared by the user-skip path
    (`register_skip`) and the wall-clock watchdog
    (`_trigger_wall_clock_timeout`) — both reach a blocked read the same
    way; only the marker set they consult (and the translated exception)
    differs.

    No-op when no stream is registered or the transport doesn't expose a
    socket — in the latter case the partner per-chunk check still fires
    once a chunk arrives, no regression vs. the pre-shutdown behavior.

    Snapshots the stream under the registry lock, then does the socket
    teardown outside it (no reason to serialize a network shutdown
    behind unrelated registry traffic)."""
    st = _state(state)
    with st.live_streams_lock:
        stream = st.live_streams.get(call_id)
    if stream is None:
        return
    sock = _stream_socket(stream)
    if sock is None:
        return
    try:
        sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        # Already torn down / mid-teardown. Idempotent — the consumer's
        # exception wrapper observes the registered marker and converts
        # any resulting iteration error to the right class.
        pass

def register_skip(call_id: str, state: "LlmLogState | None" = None) -> None:
    """Mark `call_id` as user-skipped and abort any in-flight stream
    for that call. Two effects:

      1. The next chunk read by `_consume_chat_stream` for this call
         raises `_SkippedByUser` via the per-chunk check (covers the
         post-first-token case where chunks are already flowing).
      2. If a stream is registered for this call, its socket is
         `shutdown()`-ed from this thread (`_abort_stream_socket`) —
         interrupting a recv blocked on the pre-first-token wait so the
         call aborts within the marker-poll cadence instead of hanging
         until the provider responds or times out. The blocked iterator
         raises an httpx error which the consumer's exception wrapper
         translates to `_SkippedByUser`.

    The runner's marker-dir poller calls this; tests can call it
    directly to drive the skip path without writing markers."""
    st = _state(state)
    with st.skipped_lock:
        st.skipped_call_ids.add(call_id)
    _abort_stream_socket(call_id, state=st)

def clear_skipped(state: "LlmLogState | None" = None) -> None:
    """Wipe the skip set and the live-stream registry. Called at
    runner-startup so a leaked id from a prior run / test doesn't haunt
    the next one."""
    st = _state(state)
    with st.skipped_lock:
        st.skipped_call_ids.clear()
    with st.live_streams_lock:
        st.live_streams.clear()

def _get_rec(
    call_id: str | None, state: "LlmLogState | None" = None,
) -> dict | None:
    """Look up an in-memory stat record by call_id. Returns None if no
    matching record exists (caller can decide to noop). Threading: the
    lookup runs under `stats_lock` so it doesn't race with appends in
    `begin_stat_record`; the returned dict is mutated in-place by the
    streaming consumer / `_record_usage` / `finalize_stat_record`,
    which is safe because each call_id is unique to one logical call."""
    if call_id is None:
        return None
    st = _state(state)
    with st.stats_lock:
        for r in st.stats_records:
            if r["call_id"] == call_id:
                return r
    return None

# Output-stream state now lives on ``LlmLogState``:
#
#   calls_jsonl_path      the streaming llm-calls.jsonl. Set once the run
#                         dir is known (`set_calls_jsonl_path`); None
#                         disables streaming (tests, ad-hoc scripts).
#   payloads_jsonl_path   sibling stream for full_prompt + full_response
#                         payloads (issue #195). Split out so the metadata
#                         file stays small + analyzable; payloads can
#                         balloon to 50KB+ per call when the per-stage
#                         dev-tab toggle is on.
#   payloads_yaml_path    opt-in human-readable YAML companion. The chat
#                         sidecar turns this on (low-volume, legibility
#                         matters); pipeline / perf runners leave it off.
#                         ONE document per chat turn, buffered between an
#                         explicit `begin_payloads_yaml_turn()` and either
#                         the next begin (auto-flush) or an explicit
#                         `flush_payloads_yaml()`.
#   payloads_yaml_turn    in-flight turn state per YAML path: {"turn",
#                         "session_id", "calls", "started_at",
#                         "started_mono"}.
#   payloads_yaml_call_timings
#                         per-call timing side channel read by
#                         `_append_payload_yaml`; keyed by call_id,
#                         popped on read so the dict stays bounded.
#   payload_call_ids_written
#                         set of call_ids for which a payload has already
#                         been streamed to llm-payloads.jsonl (any source).
#                         `_log_call_failure_payload` (issue #266) consults
#                         it to avoid duplicate records. Reset by
#                         `reset_stat_records`.
#
# Module-level aliases for the two objects the chatbot sidecar binds via
# from-import (they are only ever MUTATED, never rebound, so aliasing the
# global-state objects keeps that import shape working):
_payload_call_ids_written = _GLOBAL_STATE.payload_call_ids_written
_payload_call_ids_written_lock = _GLOBAL_STATE.payload_call_ids_written_lock

_PENDING_PAYLOADS_MAX = 64

def _stash_pending_payload(
    call_id: str,
    messages: list[dict] | None,
    content: str | None,
    written: bool,
    state: "LlmLogState | None" = None,
) -> None:
    """Buffer (messages, content) for a call so record_stage_counts can
    later auto-log a payload on parse_error / zero-size. `written=True`
    means the dev-tab toggle already streamed a payload for this call;
    record_stage_counts then skips its auto-log to avoid double-writing
    (issue #197)."""
    st = _state(state)
    with st.pending_payloads_lock:
        st.pending_payloads[call_id] = {
            "messages": messages,
            "content": content,
            "written": written,
        }
        while len(st.pending_payloads) > _PENDING_PAYLOADS_MAX:
            st.pending_payloads.popitem(last=False)

def _output_is_zero_size(output: dict | None) -> bool:
    """Detect zero-size output: the producing stage emitted no entries.

    Each stage's `output` dict starts with the primary count (facts,
    patterns, entities, merges, actions, insights). We treat the call
    as zero-size when that first integer leaf is 0. Bool values and
    non-int leaves (sub-dicts, floats, strings) are skipped — bool
    subclasses int so we'd otherwise misread `parse_error: True` as a
    primary count, and capacity fields (`total_cap`, `cross_cap`,
    `critical_cap`, `max_actions_cap`) are typically non-leading
    numerics that shouldn't gate the trigger.

    Single source of truth for the "is this an empty success?" rule.
    Used both by the auto-payload-log trigger here in llm.py AND by
    `_classify_outcome` in runner.py to route `OUTCOME_SUCCESS_EMPTY`
    — keeping the two consumers on one helper prevents the kept-count
    convention from drifting between them."""
    if not isinstance(output, dict):
        return False
    for v in output.values():
        if isinstance(v, bool):
            continue
        if isinstance(v, int):
            return v == 0
    return False

def set_calls_jsonl_path(p, state: "LlmLogState | None" = None) -> None:
    """Runner sets this once its run dir is known so begin/finalize/counts
    can stream events to a sibling NDJSON file. Pass None to disable
    streaming (tests reset between cases). Idempotent."""
    _state(state).calls_jsonl_path = p

def set_payloads_jsonl_path(p, state: "LlmLogState | None" = None) -> None:
    """Runner sets this once its run dir is known so the dev-tab full
    prompt + response logger can stream to `llm-payloads.jsonl`. Pass
    None to disable the payload stream (tests reset between cases).
    Idempotent."""
    _state(state).payloads_jsonl_path = p

def payloads_yaml_turn_floor(state: "LlmLogState | None" = None) -> int:
    """Highest ``turn: N`` value already on disk in the YAML, or 0 if
    the file is absent / unset / unreadable. Sidecar reads this at
    session boot to seed its turn counter past any prior sessions of
    the same chat (perma-id) — so turn numbering stays monotonic
    across sidecar restarts instead of resetting to 1 on every process
    spawn. Same role as ``bootstrap_call_id_counter_from_jsonl`` but
    for the per-turn YAML document boundary.
    """
    p = _state(state).payloads_yaml_path
    if p is None:
        return 0
    try:
        if not p.exists():
            return 0
        import re as _re
        max_turn = 0
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                m = _re.match(r"^turn:\s*(\d+)\s*$", line)
                if m:
                    n = int(m.group(1))
                    if n > max_turn:
                        max_turn = n
        return max_turn
    except OSError:
        return 0

def set_payloads_yaml_path(p, state: "LlmLogState | None" = None) -> None:
    """Opt-in human-readable YAML companion to the jsonl payload stream.
    The YAML emits ONE document per chat turn (= one user-message
    round-trip), with every LLM call of that turn listed under a
    ``calls:`` list — so both the decision call and the grounded call
    are visible per turn, and slice-2's multi-hop turns get all their
    hops in one doc. Pass ``None`` to disable.

    Sidecar contract: call ``begin_payloads_yaml_turn(turn, session_id)``
    once per user message before any ``complete()`` fires, then call
    ``flush_payloads_yaml()`` on each return path out of the turn body
    (early return + normal completion both flush). Two safety nets cover
    the cases an explicit flush misses: the next ``begin_payloads_yaml_turn``
    auto-flushes any in-flight buffer left over from a crash, and
    ``atexit.register(flush_payloads_yaml)`` writes whatever's buffered
    if the process exits mid-turn.
    """
    st = _state(state)
    st.payloads_yaml_path = None if p is None else Path(p)
    if st.payloads_yaml_path is not None:
        st.payloads_yaml_turn.pop(st.payloads_yaml_path, None)

def begin_payloads_yaml_turn(
    turn: int, session_id: str, state: "LlmLogState | None" = None,
) -> None:
    """Mark the start of a chat turn for the YAML writer. Flushes any
    in-flight turn on this path first (defensive — a crash mid-turn
    would otherwise leave its buffer dangling and the next turn would
    inherit those calls). No-op when no YAML path is set.

    Captures both wall-clock and monotonic start times so the flushed
    turn doc carries an ISO-8601 ``started_at`` (real moment a reader
    can pin to) and a clock-skew-free ``duration_ms`` (computed via
    ``time.monotonic`` at flush)."""
    st = _state(state)
    p = st.payloads_yaml_path
    if p is None:
        return
    import time as _time
    with st.payloads_yaml_lock:
        _flush_yaml_turn_locked(p, st)
        st.payloads_yaml_turn[p] = {
            "turn": int(turn),
            "session_id": str(session_id or ""),
            "calls": [],
            "started_at": _iso_now(),
            "started_mono": _time.monotonic(),
        }

def _iso_now() -> str:
    """UTC ISO-8601 timestamp with seconds resolution, ``Z`` suffix —
    matches the format used in ``llm-calls.jsonl`` so a reader can
    cross-reference the two streams by start time."""
    import datetime as _dt
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

def flush_payloads_yaml(state: "LlmLogState | None" = None) -> None:
    """Explicit end-of-turn flush. Idempotent; safe to call from
    ``atexit`` for a final flush on shutdown."""
    st = _state(state)
    p = st.payloads_yaml_path
    if p is None:
        return
    with st.payloads_yaml_lock:
        _flush_yaml_turn_locked(p, st)

def emit_cycle_event(
    event: str, payload: dict, state: "LlmLogState | None" = None,
) -> None:
    """Emit a cycle-boundary event into the llm-calls.jsonl log so
    downstream consumers can split a multi-cycle file (cancel+resume,
    replay-validation) into per-cycle slices, and so the post-#165
    derivation can read run state without consulting run.json.

    Allowed event names:
      cycle_start      runner started a fresh / resumed cycle
      cycle_end        runner finished naturally
      cycle_cancelled  user-initiated cancel landed (Rust-side or runner-side)
      cycle_error      runner / Rust observed a fatal error mid-cycle
      entities_decision   stage stamped subject_resolution / bundle_mode

    No-op when `_calls_jsonl_path` is unset (matches `_append_event_jsonl`'s
    contract). Tests patch `_calls_jsonl_path` directly.

    See issue #52 (multi-cycle jsonl scope) + #165 (run.json retirement)."""
    allowed = (
        "cycle_start", "cycle_end",
        "cycle_cancelled", "cycle_error",
        "entities_decision",
        # progress_tick — runner emits one per `_emit()` call (LLM-call
        # boundaries + stage transitions). Carries completed /
        # eta_seconds / total / stage so the Tauri runs-list can
        # surface progress on stages that don't fan out begin/end
        # events fast enough (insights / actions are single-call —
        # once begin lands no more events fire until the call ends).
        "progress_tick",
        # embeddings_result — one per completed embeddings pass, listing
        # the records it could not embed (possibly none). The LATEST one
        # is the index's state: both rollups report its count as the run's
        # `warnings.not_embedded`; a resume that skips embeddings emits
        # none, so the previous result stands.
        "embeddings_result",
    )
    if event not in allowed:
        raise ValueError(
            f"emit_cycle_event: unknown event {event!r}; expected one "
            f"of {allowed}"
        )
    _append_event_jsonl(event, payload, state=state)

def count_cycle_starts_in_jsonl(
    path: "Path | None" = None, state: "LlmLogState | None" = None,
) -> int:
    """Count `cycle_start` events in a jsonl file. Used by the rollup
    to surface `cycles_count` so consumers see the multi-cycle scope
    at a glance.

    `path` defaults to the active `_calls_jsonl_path` (the in-process
    runner's stream); on-demand readers (eval/judge.py, ad-hoc
    scripts) pass an explicit path so derivation works against a
    foreign run dir without setting module globals.

    Pre-marker historical jsonl files have zero cycle_start records;
    callers default to 1 in that case (single-cycle assumption — that's
    the regime the file format was originally designed for)."""
    return sum(1 for ev in _jsonl_events(path, state)
               if ev.get("event") == "cycle_start")


def summarize_run_events(path: "Path") -> dict:
    """One pass over a run's jsonl: `cycles` (cycle_start count) and
    `not_embedded` (records missing from the index per the latest
    `embeddings_result`; 0 when no pass completed)."""
    cycles = 0
    not_embedded = 0
    for ev in _jsonl_events(path, None):
        kind = ev.get("event")
        if kind == "cycle_start":
            cycles += 1
        elif kind == "embeddings_result":
            missing = ev.get("not_embedded")
            not_embedded = len(missing) if isinstance(missing, list) else 0
    return {"cycles": cycles, "not_embedded": not_embedded}


def _jsonl_events(path: "Path | None", state: "LlmLogState | None"):
    """Parsed events of a jsonl file; `path` defaults to the state's
    active stream. Missing file or unparseable lines yield nothing."""
    p = path if path is not None else _state(state).calls_jsonl_path
    if p is None:
        return
    try:
        if not p.exists():
            return
        text = p.read_text(encoding="utf-8")
    except OSError:
        return
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            yield json.loads(line)
        except Exception:
            continue


def bootstrap_call_id_counter_from_jsonl(
    state: "LlmLogState | None" = None,
) -> int:
    """If the state's `calls_jsonl_path` is set and the file already has
    events on disk, advance `call_id_counter` past the highest call_id
    seen so a resumed session emits non-colliding ids.

    Resume-by-run-id re-uses the prior session's run dir, including
    its `llm-calls.jsonl`. Without this bootstrap, session 2 would
    restart at 0001 and collide with session 1's ids; the rollup
    materializer keys on call_id alone, so collisions yield mis-paired
    begin/end events (wrong stage, wrong durations).

    Always safe to call: missing file or fresh run → returns 0 and
    leaves the counter alone. Only `begin` events are scanned (each
    pair has exactly one begin). Returns the new floor for callers
    that want to log it."""
    st = _state(state)
    p = st.calls_jsonl_path
    if p is None:
        return 0
    try:
        if not p.exists():
            return 0
        text = p.read_text(encoding="utf-8")
    except OSError:
        return 0
    max_id = 0
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            ev = json.loads(line)
        except Exception:
            continue
        if ev.get("event") != "begin":
            continue
        cid = ev.get("call_id")
        if not isinstance(cid, str):
            continue
        try:
            n = int(cid)
        except ValueError:
            continue
        if n > max_id:
            max_id = n
    if max_id <= 0:
        return 0
    with st.stats_lock:
        if st.call_id_counter[0] < max_id:
            st.call_id_counter[0] = max_id
    return max_id

def _append_event_jsonl(
    event: str, payload: dict, state: "LlmLogState | None" = None,
) -> None:
    """Append one event line to llm-calls.jsonl. Append-only is
    naturally crash-safe: SIGKILL between calls leaves a complete
    prefix; no atomic-replace dance, no partial-write window across
    a record boundary.

    Thread-safe via `_calls_jsonl_lock` — concurrent emissions from
    the runner threadpool would otherwise interleave bytes from
    partial json.dumps writes.

    Open mode "a" each call. Per-event open/close is negligible at
    peak ~50 calls/sec × 3 events; simpler FD lifecycle than holding
    a handle (no leaked handles on early exit, no flush worries).

    Three event types:
      begin   emitted from begin_stat_record  (call started)
      end     emitted from finalize_stat_record (call ended, with
              success/duration/error/tokens but NOT input/output —
              record_stage_counts runs after finalize)
      counts  emitted from record_stage_counts (input/output counts
              attached, OPTIONAL per stage)

    A begin without an end means the call was in flight when the
    process was killed — the rollup materializer surfaces these as
    cancelled records. SIGKILL between begin and end leaves the
    begin on disk; the rollup picks it up if it later runs (e.g.
    via atexit on a SIGTERM-cancelled run).

    Every line carries an ISO-Z `ts` stamped here at write time so
    downstream consumers can correlate the jsonl with app.log + any
    other clock-stamped artifact without relying on order-in-file as
    a proxy for order-in-time. If a caller supplies its own `ts`
    (test fixtures pin literal values), that wins."""
    st = _state(state)
    p = st.calls_jsonl_path
    if p is None:
        return
    ts = payload.get("ts") or datetime.now(timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )
    body = {k: v for k, v in payload.items() if k != "ts"}
    line = json.dumps(
        {"event": event, "ts": ts, **body, "schema": "llm-calls/v1"},
        default=str,
    )
    with st.calls_jsonl_lock:
        with open(p, "a", encoding="utf-8") as f:
            f.write(line + "\n")

def _append_payload_jsonl(
    payload: dict, state: "LlmLogState | None" = None,
) -> None:
    """Append one full_io record to llm-payloads.jsonl. Sibling of
    `_append_event_jsonl` — same crash-safety + lock discipline, but
    routes to the dedicated payload stream so `llm-calls.jsonl` stays
    small (issue #195: full_io records were 82% of file size at 2% of
    record count and drowned the structured metadata stream).

    No `event` field: the file is single-purpose, every record is a
    full_io payload. `schema` stays so future format changes can
    discriminate.

    The ``.jsonl`` write is gated by ``_payloads_jsonl_path``; when
    unset the file is skipped (tests, ad-hoc scripts, and the chat
    sidecar — chat reads the per-turn YAML and the structured calls
    stream, never the jsonl bytes). The YAML companion + call-id
    bookkeeping still fire regardless, so a YAML-only consumer keeps
    its surface even when the jsonl path is off.
    """
    st = _state(state)
    p = st.payloads_jsonl_path
    if p is not None:
        line = json.dumps(
            {**payload, "schema": "llm-payloads/v1"}, default=str,
        )
        with st.payloads_jsonl_lock:
            with open(p, "a", encoding="utf-8") as f:
                f.write(line + "\n")
    # Opt-in human-readable companion (chat sidecar enables; pipeline /
    # perf runners leave off).
    _append_payload_yaml(payload, state=st)
    # Track that a payload landed for this call_id so duplicate writers
    # (issue #266: failure-path helper running after record_stage_counts
    # auto-log) can short-circuit. Bare set; `reset_stat_records` clears
    # between runs / tests.
    cid = payload.get("call_id")
    if cid is not None:
        with st.payload_call_ids_written_lock:
            st.payload_call_ids_written.add(cid)

def _yaml_block(key: str, text: str, indent: int = 0) -> str:
    """Render ``key: |2- <text>`` as a YAML literal block scalar.
    ``indent`` is the column where ``key`` sits; body lines are indented
    two more spaces (the standard nested-block convention). Empty text
    degrades to ``key: ''`` so the file stays valid.

    The ``2`` after ``|`` is the explicit indentation indicator (relative
    to the parent node): without it, YAML auto-detects the indent from
    the first content line, so a body whose first line happens to begin
    with whitespace would be mis-parsed. Setting it explicitly pins the
    content indent regardless of the body's leading characters.
    """
    key_pad = " " * indent
    body_pad = " " * (indent + 2)
    if not text:
        return f"{key_pad}{key}: ''\n"
    body = "\n".join(body_pad + line for line in text.split("\n"))
    return f"{key_pad}{key}: |2-\n{body}\n"

def _append_payload_yaml(
    payload: dict, state: "LlmLogState | None" = None,
) -> None:
    """Buffer this call into the in-flight turn's ``calls:`` list.
    Actual file write happens when the turn flushes (next
    ``begin_payloads_yaml_turn`` or explicit ``flush_payloads_yaml``).
    No-op when no YAML path is set or no turn has been begun."""
    st = _state(state)
    p = st.payloads_yaml_path
    if p is None:
        return
    msgs = payload.get("full_prompt") or []
    if not isinstance(msgs, list):
        return
    last_user = next(
        (m.get("content", "") for m in reversed(msgs)
         if m.get("role") == "user"),
        "",
    )
    sys_msg = next(
        (m.get("content", "") for m in msgs if m.get("role") == "system"),
        "",
    )
    resp = payload.get("full_response") or ""
    # System-persona label, derived from prompt-builder contracts the
    # personas honor: (1) only grounded turns inject the
    # ``CONTEXT (numbered):`` block into the last user message;
    # (2) only personas authorized to issue tool calls (``decision`` and
    # ``grounded_decision``) include the tool-protocol's
    # ``Available tools`` directory in their system prompt —
    # ``grounded_final`` omits it. The three-way split is exact under
    # those contracts and avoids plumbing an explicit persona kwarg
    # through ``complete()`` for what is fundamentally a telemetry label.
    has_context = "CONTEXT (numbered):" in last_user
    has_tool_protocol = "Available tools" in sys_msg
    if not has_context:
        system_label = "decision"
    elif has_tool_protocol:
        system_label = "grounded_decision"
    else:
        system_label = "grounded_final"

    call_id = str(payload.get("call_id") or "")
    # Pull the side-channel timing the sidecar recorded after this
    # complete() returned. Absent for code paths that don't go through
    # ``_tracked_complete`` (tests, ad-hoc scripts) — the YAML entry
    # then just omits the timing fields.
    timing = (
        st.payloads_yaml_call_timings.pop(call_id, None) if call_id else None
    )

    with st.payloads_yaml_lock:
        turn_state = st.payloads_yaml_turn.get(p)
        if turn_state is None:
            # Caller forgot to begin a turn. Be defensive: open an
            # anonymous turn so the call isn't silently dropped.
            turn_state = {"turn": -1, "session_id": "", "calls": []}
            st.payloads_yaml_turn[p] = turn_state
        call_entry = {
            "call_id": call_id,
            "system_label": system_label,
            "request": last_user,
            "response": resp,
        }
        if timing is not None:
            call_entry["started_at"] = timing["started_at"]
            call_entry["duration_ms"] = timing["duration_ms"]
        turn_state["calls"].append(call_entry)

def _flush_yaml_turn_locked(p: "Path", st: "LlmLogState") -> None:
    """Write the buffered turn (if any) to ``p`` as one YAML document
    and clear the buffer. Caller holds the state's ``payloads_yaml_lock``.

    The turn doc carries timestamps + durations at two scopes: a
    turn-level ``started_at`` + ``duration_ms`` (set at
    ``begin_payloads_yaml_turn`` / computed at flush via the monotonic
    clock) and a per-call ``started_at`` + ``duration_ms`` for each
    entry under ``calls:`` (pulled from
    ``payloads_yaml_call_timings`` when ``_append_payload_yaml`` was
    invoked).
    """
    turn_state = st.payloads_yaml_turn.pop(p, None)
    if turn_state is None or not turn_state["calls"]:
        return
    import time as _time
    turn_started = turn_state.get("started_at") or ""
    turn_started_mono = turn_state.get("started_mono")
    turn_duration_ms: int | None = None
    if isinstance(turn_started_mono, float):
        turn_duration_ms = int((_time.monotonic() - turn_started_mono) * 1000)
    parts: list[str] = ["---\n"]
    parts.append(f"turn: {turn_state['turn']}\n")
    parts.append(f"session_id: {turn_state['session_id']}\n")
    if turn_started:
        parts.append(f"started_at: {turn_started}\n")
    if turn_duration_ms is not None:
        parts.append(f"duration_ms: {turn_duration_ms}\n")
    parts.append("calls:\n")
    for c in turn_state["calls"]:
        parts.append(f"  - call_id: {c['call_id']}\n")
        parts.append(f"    system: {c['system_label']}\n")
        if c.get("started_at"):
            parts.append(f"    started_at: {c['started_at']}\n")
        if c.get("duration_ms") is not None:
            parts.append(f"    duration_ms: {c['duration_ms']}\n")
        parts.append(_yaml_block("request", c["request"], indent=4))
        parts.append(_yaml_block("response", c["response"], indent=4))
    with open(p, "a", encoding="utf-8") as f:
        f.write("".join(parts))

def _log_call_failure_payload(
    call_id: str | None,
    messages: list[dict] | None,
    state: "LlmLogState | None" = None,
) -> None:
    """Issue #266: write one llm-payloads.jsonl record for a call that
    raised. Called from the runner wrapper's exception path so every
    failed attempt — timeout, transport error, attestation failure,
    `_raise_if_empty_on_wire` / `_raise_if_interrupted_on_wire`,
    `wr_failure` cache-hit replay — leaves its full prompt on disk for
    debugging. Independent of the dev-tab toggle: failures are rare
    enough that always-on is the right default for the case where you
    most need the prompt.

    `full_response` is included only when partial bytes were buffered
    before the raise (mid-stream cut on `_consume_chat_stream`); omitted
    when no bytes flowed (per-spec — don't fabricate empty).

    Cache-hit replay coordination: `_stamp_full_io` runs at the cache-
    hit return point (3301) BEFORE the synthetic `wr_failure` raise, so
    when the dev-tab toggle is ON the success-path write already landed.
    A pending-payloads entry with `written=True` short-circuits this
    helper to avoid a duplicate record. Toggle-OFF cache-hit replays
    still get a record from this helper (new behavior).

    No-op when `call_id` is None (defensive — wrapper always has one)."""
    if call_id is None:
        return
    st = _state(state)
    # Deconfliction check #1: `record_stage_counts`'s parse_error /
    # empty / interrupted / zero-output auto-log path (issue #197)
    # runs BEFORE this helper when the parser inside the wrapper
    # raised a `_PostStreamFailure`. That path already streamed a
    # record to llm-payloads.jsonl and announced the call_id via the
    # shared written-set. Bail so we don't double-write the call_id.
    with st.payload_call_ids_written_lock:
        if call_id in st.payload_call_ids_written:
            return
    with st.pending_payloads_lock:
        pending = st.pending_payloads.pop(call_id, None)
    # Deconfliction check #2: `_stamp_full_io` with the dev-tab
    # toggle ON already wrote a payload AND stashed pending with
    # `written=True`. The written-set check above usually catches
    # this first (`_append_payload_jsonl` adds to the set), but the
    # flag is the structural signal coming from `_stamp_full_io`
    # itself — defending both paths keeps the contract obvious even
    # if a future caller writes a payload outside `_append_payload_jsonl`.
    if pending is not None and pending.get("written"):
        return
    snap_messages: list[dict] | None = None
    if pending is not None and pending.get("messages") is not None:
        snap_messages = pending["messages"]
    elif messages is not None:
        snap_messages = [
            {"role": m.get("role"), "content": m.get("content")}
            for m in messages if isinstance(m, dict)
        ]
    parts = getattr(st.active_partial_response, "parts", None)
    streamed_partial = "".join(parts) if parts else ""
    full_response: str | None = None
    if pending is not None and pending.get("content"):
        full_response = pending["content"]
    elif streamed_partial:
        full_response = streamed_partial
    if snap_messages is None and full_response is None:
        return
    payload: dict = {"call_id": call_id}
    # Mirror the chat-session id (set at begin) so a failed call's
    # payload groups by session like its success-path sibling. Reads the
    # in-memory rec; absent / None for pipeline-runner calls (no key
    # added, payload shape unchanged for non-chatbot consumers).
    _fail_rec = _get_rec(call_id, state=st)
    if _fail_rec is not None and _fail_rec.get("session_id"):
        payload["session_id"] = _fail_rec["session_id"]
    if snap_messages is not None:
        payload["full_prompt"] = snap_messages
    if full_response is not None:
        payload["full_response"] = full_response
    _append_payload_jsonl(payload, state=st)

def reset_stat_records(state: "LlmLogState | None" = None) -> None:
    st = _state(state)
    with st.stats_lock:
        st.stats_records.clear()
        st.call_id_counter[0] = 0
    with st.pending_payloads_lock:
        st.pending_payloads.clear()
    with st.payload_call_ids_written_lock:
        st.payload_call_ids_written.clear()

def get_stat_records(state: "LlmLogState | None" = None) -> list[dict]:
    st = _state(state)
    with st.stats_lock:
        return list(st.stats_records)

def begin_stat_record(
    stage: str | None,
    category: str | None,
    model_hint: str,
    attempt: int = 1,
    retry_of_call_id: str | None = None,
    retry_delay_ms: int = 0,
    budget: dict | None = None,
    request_extras: dict | None = None,
    template_hash: str | None = None,
    prompt_tokens_est: int | None = None,
    session_id: str | None = None,
    max_tokens_reserved: int | None = None,
    provider: str | None = None,
    state: "LlmLogState | None" = None,
) -> str:
    """Open a new stat record for an LLM call. The runner wrapper calls
    this before invoking complete(). Returns the call_id; caller should
    pass it back to finalize_stat_record() AND thread it to complete()
    via the `_call_id` kwarg so the streaming consumer / `_record_usage`
    can mutate the rec by id (issue #264 dropped the thread-scoped slot
    that previously routed those writes).

    `request_extras` carries the materially-relevant call kwargs the
    wrapper resolved (reasoning state, temperature if non-default,
    explicit max_tokens, etc.) so a debug bundle reader can answer
    "why was this call slow / expensive" without correlating against
    config.json. Empty / None elides the field from the begin event so
    older readers don't see a new key on every line.

    `prompt_tokens_est` (issue #225) is the caller's pre-flight estimate
    of input tokens (chars/3 via tokens.estimate_prompt_tokens). Stamped
    onto the live rec as `prompt_tokens` immediately so the field carries
    a useful number even when the response stream cuts before usage
    lands. `_record_usage` overwrites with the provider's reported value
    only when truthy (> 0); a 0 from a wire-cut response never clobbers
    the estimate. Same protection in `finalize_stat_record` and the
    rollup materializer. Pre-this-fix, wire-cut responses surfaced as
    `0 in / 0 out` in the run-details UI even though the prompt was
    fully built and sent.

    `session_id` (issue #503) demarcates a chatbot conversation: the
    sidecar passes a per-conversation id so every begin/end (and, via
    the rec, failure-payload) record groups by chat session, making one
    session's calls selectable without guessing the cutoff in the
    append-only chatbot log. Stamped on the rec and the begin event only
    when supplied — pipeline-runner calls never pass it, so their event
    lines are byte-unchanged (no new key for older readers).
    """
    st = _state(state)
    with st.stats_lock:
        st.call_id_counter[0] += 1
        call_id = f"{st.call_id_counter[0]:04d}"
        started_at_iso = _now_iso_utc()
        rec = {
            "call_id": call_id,
            "stage": stage,
            "category": category,
            "model": model_hint,
            # `mode` is the legacy field (filled by `_record_usage` on
            # wire-success only — null on cache-hit and failure paths).
            # Kept for backward compat with older readers; new code
            # consumes `provider` below, which is the finer-grained
            # backend tag (mode collapses MLX+Ollama into "local"
            # whereas provider distinguishes them).
            "mode": None,
            # Stamped at begin so cache-hit and failure paths (which
            # skip `_record_usage`) carry the actual backend the call
            # ran against — otherwise short-circuit paths would
            # surface as "unknown provider" in run-details and the UI
            # couldn't tell post-hoc whether a particular call ran
            # local-Ollama, local-MLX, attested-Tinfoil, etc. Caller
            # passes a string (e.g. `_provider_str(spec.provider)`); None for
            # tests/ad-hoc calls that don't resolve a spec.
            "provider": provider,
            "started_at_iso": started_at_iso,
            "started_at_human": _now_human_local(),
            "duration_ms": None,
            # success starts None — finalize_stat_record sets True/False.
            # A None on disk means the call never finalized (process
            # killed mid-call). Consumers that need a strict boolean
            # should treat None as failure-like.
            "success": None,
            "error": None,
            # `prompt_tokens` carries the caller's pre-flight estimate
            # at begin time (issue #225). `_record_usage` overwrites
            # ONLY with truthy provider values — a 0 from a wire-cut
            # response leaves the estimate intact so the run-details UI
            # never shows `0 in` for a call that genuinely sent a
            # multi-thousand-token prompt. The estimate uses
            # tokens.estimate_prompt_tokens (chars/3); over-counts
            # slightly relative to most real tokenizers but is
            # self-consistent with the splitter / cap formulas.
            "prompt_tokens": (
                int(prompt_tokens_est)
                if prompt_tokens_est is not None
                else None
            ),
            # True while `prompt_tokens` holds that estimate; cleared once
            # the provider reports a real count.
            "prompt_tokens_estimated": prompt_tokens_est is not None,
            "completion_tokens": None,
            # Per-call streaming observability (issue #104 part 1).
            # All None at begin so a record cancelled mid-stream surfaces
            # the absence cleanly (vs. zero, which would say "ran to
            # completion with no tokens").
            "reasoning_tokens": None,
            "reasoning_tokens_source": None,
            "content_tokens": None,
            "cached_prompt_tokens": None,
            "finish_reason": None,
            "ttft_ms": None,
            "ttfr_ms": None,
            "last_token_ms": None,
            # Actual `max_tokens` reservation the call will pass to the
            # API (`dynamic_max_tokens()` output, post-clamp). The runner
            # wrapper computes it pre-begin and threads it in so the live
            # rec + the begin event carry the reservation while the call
            # is still in flight (UI surfaces it on pending rows, not
            # just on completion). `_record_usage` later overwrites with
            # the same value at end-of-call. None when the runner didn't
            # pre-compute (Ollama path uses num_predict, set by complete();
            # caller-set `max_tokens` short-circuits this too). Pre-this-
            # PR jsonl files don't carry the field — materializer reads
            # it as None which the rollup naturally skips.
            "max_tokens_reserved": (
                int(max_tokens_reserved)
                if max_tokens_reserved is not None
                else None
            ),
            "budget": dict(budget) if budget else {
                "stage_cap": None, "max_output": None, "scaffolding": None,
                "has_llm_calls": None,
            },
            "input": None,
            "output": None,
            "attempt": attempt,
            "retry_of_call_id": retry_of_call_id,
            "retry_delay_ms": int(retry_delay_ms),
            "request_extras": dict(request_extras) if request_extras else None,
            "template_hash": template_hash,
            "parse_error": False,
            # None for pipeline-runner calls; set by the chatbot sidecar
            # so finalize + the failure-payload helper can mirror it onto
            # the end / payload records by reading the rec.
            "session_id": session_id,
        }
        st.stats_records.append(rec)
    # Reset the per-attempt partial-response buffer (issue #266). Each
    # attempt streams into a fresh list so the failure-payload helper
    # only ever sees this attempt's bytes — the previous attempt's
    # content (if any) was already consumed by its own end-of-call
    # handler.
    st.active_partial_response.parts = []
    # Stream the begin event so an in-flight call leaves a smoking-gun
    # record on disk if the process is killed before finalize_stat_record
    # runs (rbw8 had 6+ extract calls in flight at SIGKILL with no jsonl
    # trace; the rollup materializer pairs begin/end and surfaces
    # unmatched begins as cancelled).
    begin_payload = {
        "call_id": call_id,
        "stage": stage,
        "category": category,
        "model": model_hint,
        "started_at_iso": started_at_iso,
        "attempt": attempt,
        "retry_of_call_id": retry_of_call_id,
        "retry_delay_ms": int(retry_delay_ms),
        "budget": dict(budget) if budget else None,
        "template_hash": template_hash,
    }
    if request_extras:
        begin_payload["request_extras"] = dict(request_extras)
    # Issue #225: streamed pre-flight prompt-token estimate so the
    # offline rollup materializer can repopulate `prompt_tokens` even
    # when the end event reports 0 (wire-cut). Only emitted when caller
    # passed a value — older jsonl files without the field stay
    # backward-compatible (materializer treats absent as None).
    if prompt_tokens_est is not None:
        begin_payload["prompt_tokens_est"] = int(prompt_tokens_est)
    # Streamed pre-call max_tokens reservation so the UI shows it on
    # in-flight rows. Mirrors `prompt_tokens_est`: only emitted when
    # the wrapper supplied a value, keeping older begin lines unchanged
    # for backward-compat readers.
    if max_tokens_reserved is not None:
        begin_payload["max_tokens_reserved"] = int(max_tokens_reserved)
    # Elided when absent so pipeline-runner begin lines stay unchanged
    # for older readers; present only on chatbot-sidecar calls.
    if session_id:
        begin_payload["session_id"] = session_id
    # Streamed so in-flight calls in the run-details UI surface the
    # actual backend the call ran against (cache-hit + failure paths
    # would otherwise read provider:null until end). Only emitted when
    # caller passed a value — older readers without the field stay
    # backward-compatible.
    if provider is not None:
        begin_payload["provider"] = provider
    _append_event_jsonl("begin", begin_payload, state=st)
    return call_id

def finalize_stat_record(
    call_id: str,
    success: bool,
    duration_ms: int,
    error: dict | None = None,
    state: "LlmLogState | None" = None,
) -> None:
    """Close out a stat record. Sets success / duration / (on failure)
    error fields. Tokens were already populated by _record_usage on
    success. Caller should not mutate the record after this returns.

    `success` is derived from the caller's signal AND `error is None`
    so the per-call boolean is internally consistent: aggregators
    that bucket by `record["success"]` agree with aggregators that
    bucket by `record["error"] is None`. The pre-fix serializer left
    success absent on every record, forcing consumers to derive it
    from `error` (which works for the totals aggregator but is
    invisible at the per-call level)."""
    st = _state(state)
    with st.stats_lock:
        rec = next(
            (r for r in st.stats_records if r["call_id"] == call_id), None)
    if rec is None:
        return
    rec["duration_ms"] = int(duration_ms)
    if error is not None:
        rec["error"] = error
    rec["success"] = bool(success and error is None)
    # On failure tokens were never recorded by the provider; leave as
    # None so consumers can distinguish "0 tokens used" from "call
    # never produced a usage record".
    # Stream the end event. Survives SIGKILL / sigsegv / a stuck
    # atexit — each event fsyncs before the next call's begin. No-op
    # if the runner hasn't called set_calls_jsonl_path (tests, ad-hoc
    # scripts). NOTE: input/output are NOT here — record_stage_counts
    # fires AFTER finalize and emits a separate "counts" event.
    end_payload = {
        "call_id": rec["call_id"],
        "duration_ms": rec["duration_ms"],
        "success": rec["success"],
        "error": rec["error"],
        "prompt_tokens": rec["prompt_tokens"],
        "prompt_tokens_estimated": bool(rec.get("prompt_tokens_estimated")),
        "completion_tokens": rec["completion_tokens"],
        "model": rec["model"],
        "mode": rec["mode"],
        # Backend tag stamped at begin so cache-hit and failure paths
        # carry it; `mode` (above) stays for backward compat and is
        # wire-success-only via _record_usage.
        "provider": rec.get("provider"),
        # Streaming observability (issue #104 part 1). Captured in
        # `_record_usage` from the streamed response. None on failure
        # paths that never reached the response (attestation, early
        # network errors). retry-policy v2 reads `finish_reason` +
        # `ttfr_ms` to discriminate work-reducing retries.
        "reasoning_tokens": rec.get("reasoning_tokens"),
        "reasoning_tokens_source": rec.get("reasoning_tokens_source"),
        "content_tokens": rec.get("content_tokens"),
        "cached_prompt_tokens": rec.get("cached_prompt_tokens"),
        "finish_reason": rec.get("finish_reason"),
        "ttft_ms": rec.get("ttft_ms"),
        "ttfr_ms": rec.get("ttfr_ms"),
        "last_token_ms": rec.get("last_token_ms"),
        "max_tokens_reserved": rec.get("max_tokens_reserved"),
        # `cached` is set on the live record by `complete()` when the
        # call short-circuited on the prompt-hash cache. Surface it in
        # the event log so the materializer can preserve it on the
        # llm-stats.json calls[] entry — without this, cache hits look
        # identical to provider calls in the per-call view (only their
        # 0/0 token + ~0ms duration give them away). Fall back to
        # False so non-cache callers don't grow a key.
        "cached": bool(rec.get("cached", False)),
        # `cache_key` lets the per-call detail UI invalidate just this
        # entry via the bust_llm_cache_entry Tauri command. None for
        # calls that never reached the cache layer (early-failure,
        # tests that monkeypatch complete()).
        "cache_key": rec.get("cache_key"),
        # Time we slept BEFORE launching this attempt (set by the
        # wrapper after a backoff). None on the first attempt of any
        # wrapper invocation — surfaces in the per-call detail
        # panel as "waited Xs before this call."
        "retry_delay_ms": rec.get("retry_delay_ms"),
    }
    # Mirror the chat-session id stamped at begin onto the end record so
    # a reader groups paired begin/end by session. Elided when absent so
    # pipeline-runner end lines stay byte-unchanged for older readers.
    if rec.get("session_id"):
        end_payload["session_id"] = rec["session_id"]
    # The kernel's categorized outcome (`LlmStatus.name`, stamped on the
    # rec by KernelTelemetryHook before this finalize). Carry it onto the
    # end event so the run-details rollup can bucket the failure label
    # (load / sizing / other) off the kernel's own classification instead
    # of collapsing every retry to `other` — pre-fix it lived only on the
    # in-memory rec and never reached llm-calls.jsonl. Elided when absent
    # (non-kernel callers, tests) so those end lines stay unchanged.
    if rec.get("llm_status"):
        end_payload["llm_status"] = rec["llm_status"]
    if rec.get("repeat_guard"):
        end_payload["repeat_guard"] = True
    _append_event_jsonl("end", end_payload, state=st)

# The stat-record fields a post-stream failure can stamp. Mirrors
# the `stat_field` class attributes on `retry._PostStreamFailure`'s
# subclasses; an unrecognized `failure_kind` is a silent no-op.
_FAILURE_KIND_FIELDS = frozenset(
    {"parse_error", "empty_response", "interrupted"})

def record_stage_counts(
    call_id: str | None,
    input: dict | None = None,
    output: dict | None = None,
    failure_kind: str | None = None,
    state: "LlmLogState | None" = None,
) -> None:
    """Stage-level helper: attach structured input/output counts to the
    LLM call identified by `call_id`. Called by stage code AFTER the
    LLM response has been parsed, so the parser-side counts (e.g.
    output={"facts": N}) are known. Caller passes the call_id from
    the `CompletionResult` returned by `complete()`. Silently no-ops
    when `call_id` is None or doesn't match a known record (tests that
    exercise pure parsing without a call context).

    `failure_kind` flags the call body as a post-stream failure and
    is one of:

      "parse_error"    — parser-rejected (json.JSONDecodeError,
                          schema mismatch, etc). Materializer buckets
                          the call as `parse_error`.
      "empty_response" — model returned a literal empty /
                          whitespace-only response on the wire.
                          Distinct from `success_empty` (parseable
                          JSON with zero entries): the former renders
                          red, the latter gray.
      "interrupted"    — partial-stream cut: bytes flowed but the
                          stream closed cleanly without a terminating
                          finish_reason chunk and below
                          max_tokens_reserved. Distinct from
                          `empty_response` (no bytes at all) and
                          `cap_hit` (finish_reason="length").

    An unrecognized value is a no-op on the failure path (counts
    still record)."""
    st = _state(state)
    rec = _get_rec(call_id, state=st) if call_id is not None else None
    if rec is None:
        return
    if input is not None:
        rec["input"] = input
    if output is not None:
        rec["output"] = output
    is_failure = failure_kind in _FAILURE_KIND_FIELDS
    if is_failure:
        rec[failure_kind] = True
        # Cache hygiene per the retry spec: don't cache load
        # failures, degrading sizing failures, or post-stream
        # failures. Bust the just-stored entry so a re-run can't
        # short-circuit on cached bad content. cache_key was
        # stamped by complete() / vision on both hit and miss paths.
        ck = rec.get("cache_key")
        if ck:
            try:
                from engine.llm_cache import bust as _cache_bust
                _cache_bust(rec.get("stage"), ck)
            except Exception:
                pass
    # Stream a counts event so the .jsonl-only recovery path (e.g.
    # SIGKILL after finalize but before atexit) still has the
    # post-finalize input/output counts available to the materializer.
    if input is not None or output is not None or is_failure:
        _append_event_jsonl("counts", {
            "call_id": rec["call_id"],
            "input": input,
            "output": output,
            "parse_error": True if failure_kind == "parse_error" else None,
            "empty_response": True if failure_kind == "empty_response" else None,
            "interrupted": True if failure_kind == "interrupted" else None,
        }, state=st)
    # Auto-log full prompt + response on a post-stream failure.
    # Pops the (messages, content) snapshot stashed by `_stamp_full_io`
    # regardless of trigger so the buffer doesn't accumulate across the
    # run; only writes a payload record when this call hit a failure
    # signal AND the dev-tab toggle didn't already write one.
    call_id = rec["call_id"]
    with st.pending_payloads_lock:
        pending = st.pending_payloads.pop(call_id, None)
    if pending is None:
        return
    if pending["written"]:
        return
    if not (is_failure or _output_is_zero_size(output)):
        return
    payload: dict = {"call_id": call_id}
    if pending["messages"] is not None:
        payload["full_prompt"] = pending["messages"]
    if pending["content"] is not None:
        payload["full_response"] = pending["content"]
    if "full_prompt" in payload or "full_response" in payload:
        _append_payload_jsonl(payload, state=st)

# ── Call-level warnings ───────────────────────────────────────────────────────
# Two failure modes both produce silent-empty downstream output and both
# need to surface to the user:
#   kind="max_tokens"  finish_reason / done_reason == "length"; model hit
#                      the cap and was cut off mid-output. Garbage JSON
#                      or repetition loops.
#   kind="empty"       call returned no content at all (provider-side
#                      timeout, vLLM scheduler kill, etc). We saw this
#                      on Tinfoil at 30-min hard timeout when max_tokens
#                      was over-reserved (Apr 24 data).
# Runner reads both at end of run via get_call_warnings().
# The list lives on ``LlmLogState.call_warnings``.

def reset_call_warnings(state: "LlmLogState | None" = None) -> None:
    st = _state(state)
    with st.usage_lock:
        st.call_warnings.clear()

def get_call_warnings(state: "LlmLogState | None" = None) -> list[dict]:
    st = _state(state)
    with st.usage_lock:
        return list(st.call_warnings)

def _record_call_warning(
    kind: str,
    mode: str,
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    max_tokens: int,
    note: str = "",
    call_id: str | None = None,
    state: "LlmLogState | None" = None,
) -> None:
    # Caller passes the live call's call_id when one is active. Lets
    # the rollup filter warnings to chain LEAVES — a parent attempt
    # that input-overflowed and got halved is an intermediate retry,
    # not a user-visible failure; the badge should only count overflows
    # that survived to the leaf. None when no call context (e.g. wrapper-
    # level retry-policy warnings fired before begin_stat_record).
    st = _state(state)
    with st.usage_lock:
        st.call_warnings.append({
            "kind": kind,
            "stage": st.current_stage,
            "mode": mode,
            "model": model,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "max_tokens": max_tokens,
            "note": note,
            "call_id": call_id,
            "ts": time.time(),
        })


# ═══ Kernel telemetry hook (the dispatch-path writer of the streams above) ═══
#
# ``KernelTelemetryHook`` is the kernel ``LlmHook`` that reproduces the
# per-call record lifecycle (begin → usage → finalize → counts) for
# calls dispatched by the kernel, including live stream progress and
# the payload capture sinks. ``stage_label`` maps PhaseName → the
# stage-string vocabulary every table and record in this module keys on.


class _LiveStreamEmitter:
    """Per-call stream callback that reproduces the legacy live telemetry the
    run-details UI needs to come alive mid-call:

    * a one-shot ``stream_progress`` JSONL event at the first token (the
      durable "stream started" signal the Rust live materializer reads), and
    * a ~1Hz ``live_tokens`` STDOUT heartbeat carrying the running chars/3
      token estimate (the Tauri shell overlays it on the per-call detail).

    The kernel provider calls ``call.stream_handler(piece)`` per chunk; the
    telemetry hook installs one of these as that handler. Also tracks
    ``last_token_ms`` so the finalize record carries it."""

    _INTERVAL_S = 1.0

    def __init__(self, call_id: str, state: "LlmLogState | None" = None):
        self._cid = call_id
        self._state = _state(state)
        self._t0 = time.monotonic()
        self._chars = 0
        self._started = False
        self._last_hb = self._t0
        self._quiet = bool(os.environ.get("BASEVAULT_LIVE_TOKENS_QUIET"))
        self.last_token_ms: int | None = None

    def __call__(self, piece: str) -> None:
        if not isinstance(piece, str) or not piece:
            return
        self._chars += len(piece)
        now = time.monotonic()
        self.last_token_ms = int((now - self._t0) * 1000)
        if not self._started:
            self._started = True
            try:
                _append_event_jsonl("stream_progress", {
                    "call_id": self._cid,
                    "ttft_ms": self.last_token_ms,
                    "ttfr_ms": None,
                }, state=self._state)
            except Exception:
                pass
        if (now - self._last_hb) >= self._INTERVAL_S and not self._quiet:
            self._last_hb = now
            ct = self._chars // 3
            payload = {
                "event": "live_tokens",
                "call_id": self._cid,
                "completion_tokens": ct,
                "reasoning_tokens": 0,
                "content_tokens": ct,
                "last_token_ms": self.last_token_ms,
            }
            # Attribute the heartbeat to its run so the shared sidecar sink
            # can route it to the right concurrent job (None for CLI/eval).
            if self._state.job_id is not None:
                payload["client_job_id"] = self._state.job_id
            sink = LIVE_TOKENS_SINK
            if sink is not None:
                # In-process job host (#1043): heartbeats fire on shared
                # scheduler threads; a raw print would bypass the
                # sidecar's locked stdout protocol and interleave with
                # event frames. The host installs a protocol-safe sink.
                try:
                    sink(payload)
                except Exception:
                    pass
            else:
                try:
                    print(json.dumps(payload), flush=True)
                except (BrokenPipeError, OSError):
                    pass


def _budget_for(mode, stage: str | None) -> dict | None:
    """The static budget snapshot (stage_cap / max_output / scaffolding) the
    per-call detail shows. Computed straight from ``budgets.compute_budget(mode,
    stage)`` — NOT via the runner's mode global, which is unreadable here: the
    process runs runner.py as ``__main__`` so ``import runner`` would bind a
    second module copy whose ``_active_mode`` is None. ``mode`` is threaded in
    from build_env instead. None when unresolvable (eval/off-path)."""
    if mode is None or stage is None:
        return None
    try:
        from engine.budgets import compute_budget
        b = compute_budget(mode, stage)
        return {
            "stage_cap": b.max_input,
            "max_output": b.max_output,
            "scaffolding": b.scaffolding,
            "has_llm_calls": b.has_llm_calls,
        }
    except Exception:
        return None

# Statuses that mean the leaf did not return usable content.
_FAILURE_STATUSES = {
    LlmStatus.LOAD,
    LlmStatus.OTHER,
    LlmStatus.CAP_HIT,
    LlmStatus.PARSE_ERROR,
    LlmStatus.TIMEOUT_WITH_TOKENS,
    LlmStatus.ABORTED,
    LlmStatus.SKIPPED,
}


# The kernel's StageName.EXTRACTION.value is "extraction" (fixed from the
# accidental "extraction_splitter" in #1118), but the legacy runner +
# run-details UI key the extraction stage on "extract". Map both spellings
# so kernel extraction calls land in the same UI section / stat bucket as
# legacy (old jsonl files may still carry the pre-#1118 token).
_STAGE_ALIAS = {"extraction": "extract", "extraction_splitter": "extract"}


# The per-call category label for a retry attempt, ported VERBATIM from the
# legacy `app/pipeline/retry.py::category_for_retry` that the kernel cutover
# deleted (#912 removed its callers in scheduler.py; #943 deleted the function).
# It is a pure string transform on the PARENT's emitted category:
#   1. strip the parent's trailing ` - retry/<class>`,
#   2. ACCUMULATE the structural step (`/half-1`, `/half-2`, `/sample-N`,
#      `/reasoning-off`, `/model-fallback`) onto the prefix,
#   3. append a fresh ` - retry/<class>` for THIS retry's failure class.
# Because it transforms the parent (which already carries the accumulated
# prefix), the structural path stacks — nested halves get unique names like
# `topic/half-1/half-2 - retry/sizing`. EVERY retry is labelled, including a
# plain transient load retry (`topic - retry/load`). The run-details UI renders
# these AND the chain-aware reclassifiers (`run_stats._apply_chain_aware_outcomes`
# + the Rust materializer) substring-match `/sample-` and `/reasoning-off` to
# derive success_sampled / success_reasoning_off.
_RETRY_SUFFIX_SEP = " - retry/"


def category_for_retry(
    parent_category: str,
    classification: str,
    structural_transform: str | None = None,
) -> str:
    """Build the per-call category string for a retry attempt:

      <structural-chain> - retry/<class>

    Structural transforms (halving, sampling, reasoning-off) ACCUMULATE
    in the prefix as `/half-1`, `/half-2`, `/sample-N`, `/reasoning-off`
    (caller passes the new step via `structural_transform`). The trailing
    ` - retry/<class>` suffix is REPLACED each call so it reflects only the
    MOST RECENT retry's classification.

    Examples:
      category_for_retry("topic", "load")
        → "topic - retry/load"
      category_for_retry("topic - retry/load", "sizing", "/half-1")
        → "topic/half-1 - retry/sizing"
      category_for_retry("topic/half-1 - retry/sizing", "load")
        → "topic/half-1 - retry/load"
      category_for_retry("topic/half-1 - retry/sizing", "sizing", "/half-2")
        → "topic/half-1/half-2 - retry/sizing"
    """
    base = parent_category
    idx = base.find(_RETRY_SUFFIX_SEP)
    if idx >= 0:
        base = base[:idx]
    if structural_transform:
        base = base + structural_transform
    return f"{base}{_RETRY_SUFFIX_SEP}{classification}"


# Structural-transform token for the work-reducing RetryTypes that carry no
# index (the indexed ones — HALVES, SAMPLE — are built in `_structural_transform`).
_RETRY_TRANSFORM_TOKEN = {
    RetryType.REASONING_OFF: "/reasoning-off",
    RetryType.MODEL_FALLBACK: "/model-fallback",
}

# The triggering-failure class for the ` - retry/<class>` suffix. Same
# load/sizing/other mapping the failure-label classifier uses; an unknown /
# None status leaves the child on its bare inherited category (no retry label).
_STATUS_RETRY_BUCKET = {
    LlmStatus.LOAD: "load",
    LlmStatus.CAP_HIT: "sizing",
    LlmStatus.PARSE_ERROR: "sizing",
    LlmStatus.TIMEOUT_WITH_TOKENS: "sizing",
    LlmStatus.OTHER: "other",
}


def call_cache_key(call, execution_env) -> str | None:
    """The `cache_key` stamped on a call's log record:
    cache_entry_id(<kernel cache key>), the same id the cache uses for
    its filename. The progress tracker dedupes credits on this exact
    value, so both readers of "one unit of work" agree. None when the
    key can't be computed — telemetry must never break the call."""
    try:
        from engine.llm_cache import cache_entry_id
        return cache_entry_id(execution_env._cache_key(call))
    except Exception:
        return None


def stage_label(phase: PhaseName) -> str:
    v = phase.stage_name().value
    return _STAGE_ALIAS.get(v, v)


def _provider_mode_tag(provider_name: str) -> str:
    """Coarse mode tag for a provider's name() in stat records. The production
    binary only ever runs the attested TEE provider or a local one
    (ollama / mlx). Any other provider is non-attested and eval-only (never
    shipped), so it is tagged with its own name rather than naming a specific
    cloud provider here — keeping the production trust surface free of a
    non-attested provider reference."""
    n = provider_name.lower()
    if "tinfoil" in n:
        return "tinfoil"
    if "ollama" in n or "mlx" in n:
        return "local"
    return n.split()[0] if n.split() else "cloud"


# Live-skip bridge: the runner's skip-marker poller knows only stat call_ids;
# the telemetry hooks hold the stat→kernel-id map + the env cancellation
# manager. Hooks register onto their state's ``active_hooks`` (one hook per
# env build); the poller fans a skipped stat call_id out to the hooks of ITS
# run's state only — call_ids are per-state, so fanning across states would
# skip the wrong run's call.


def _register_active_hook(hook, state: "LlmLogState | None" = None) -> None:
    st = _state(state)
    with st.active_hooks_lock:
        st.active_hooks.append(hook)


def skip_kernel_call(stat_cid: str, state: "LlmLogState | None" = None) -> None:
    """Route a skipped stat call_id to the kernel (abort the matching in-flight
    call). Called by the runner's skip-marker poller alongside llm.register_skip
    so skip works on both the legacy and kernel paths."""
    st = _state(state)
    with st.active_hooks_lock:
        hooks = list(st.active_hooks)
    for h in hooks:
        try:
            h.skip(stat_cid)
        except Exception:
            pass


class KernelTelemetryHook(LlmHook):
    """Reproduces ``llm-calls.jsonl`` stat records on the kernel path.

    ``category_for`` optionally maps a ``PhaseName`` to the per-call
    category column (chat distinguishes converse / grounded; pipeline
    stages can pass ``None`` to use just the stage)."""

    def __init__(
        self,
        session_id: str | None = None,
        category_for: Callable[[PhaseName], str | None] | None = None,
        payload_sink: Callable[[str, list, str], None] | None = None,
        failure_payload_sink: Callable[[str, list], None] | None = None,
        mode=None,
        log_state: "LlmLogState | None" = None,
    ):
        self._session_id = session_id
        self._category_for = category_for
        # The run-scoped telemetry state every record/stream write of this
        # hook lands on. Hooks are built per run (build_env) and ride the
        # ExecutionEnv onto the SHARED kernel scheduler threads, so the
        # hook instance is what attributes a call to its run (#1043 —
        # thread-locals cannot: concurrent runs share the pool threads).
        # Defaults to the module-global state for single-state paths
        # (chat sidecar, eval harnesses, tests).
        self._log_state = _state(log_state)
        # The BaseVault Mode (TEE / LOCAL) — used to resolve the per-call
        # budget (stage_cap / max_output / scaffolding). Threaded in from
        # build_env since the runner's mode global isn't reachable here.
        self._mode = mode
        # Optional full-IO capture (stat_call_id, messages, content) — the
        # sidecar passes its _capture_payload so the dev-tab prompt/response
        # capture is reproduced on the kernel chat path.
        self._payload_sink = payload_sink
        # Optional always-on FAILURE-prompt capture (stat_call_id, messages) —
        # the pipeline passes llm._log_call_failure_payload so every failed
        # call leaves its prompt in llm-payloads.jsonl, exactly as the legacy
        # runner wrapper's exception path did (#266). The success sink only
        # fires for str payloads, so a from_status failure (payload=None — an
        # injected or real LOAD/timeout/parse_error) would otherwise log
        # nothing and the dev-tab "full prompt + response" view shows it blank.
        self._failure_payload_sink = failure_payload_sink
        self._lock = threading.Lock()
        self._call_ids: dict[str, str] = {}   # kernel call.id → stat call_id
        self._t0: dict[str, float] = {}
        # kernel call.id → live-stream emitter (stream_progress + live_tokens),
        # so finalize can read its last_token_ms.
        self._emitters: dict[str, _LiveStreamEmitter] = {}
        # kernel call.id → stat call_id, NOT popped at completion, so a phase
        # can emit a per-call `counts` event after it parses the output (the
        # cid is gone from _call_ids by then). Subprocess-scoped, bounded by
        # the run's call count.
        self._cid_by_call: dict[str, str] = {}
        # kernel call.id → attempt depth (1 = original, 2+ = a retry/halve/
        # sample child). Same not-popped lifetime as _cid_by_call so a child
        # started after its parent completed can still read the parent's
        # depth. Lets the diagnostics adapter surface is_retry / attempt for
        # the kernel path (the legacy retry-suffix category is gone).
        self._attempt_by_call: dict[str, int] = {}
        # Live-skip bridge: stat call_id → kernel call.id (the inverse of
        # _call_ids), + the env's cancellation manager + stat_cids the user
        # skipped before their call mapped. The runner's skip-marker poller
        # carries stat call_ids; the kernel aborts by kernel call.id.
        self._kernel_call_by_cid: dict[str, str] = {}
        self._cancellation_manager = None
        self._pending_skips: set[str] = set()
        # Per-call category column (the legacy "batch-3-of-5" / per-topic /
        # "insights" labels). Phases register a label on each root call via
        # set_category(); retries / halves inherit it down the
        # previous_call_id chain.
        self._categories: dict[str, str] = {}
        # Retry-strategy labels: the kernel decides the strategy for each
        # retry (RetryType) and hands it to hook_llm_completed. We stash the
        # decision keyed by the FAILING call's id, then — when its child
        # starts — build the child's category via `category_for_retry` from the
        # PARENT's emitted label, accumulating the `/<strategy>` step.
        self._retry_strategy_by_call: dict[str, RetryType] = {}
        # Parent call.id → the failure bucket (load/sizing/other) that
        # triggered its retry, for the ` - retry/<bucket>` label half.
        self._retry_bucket_by_call: dict[str, str] = {}
        # call.id → the FULL emitted category (with accumulated retry prefix +
        # suffix). `category_for_retry` transforms this to build each child's
        # label, so the structural path stacks down a halve/sample tree.
        self._emitted_category: dict[str, str] = {}
        # Parent call.id → count of HALVES children seen, so the two halves a
        # HALVES decision spawns get `/half-1` and `/half-2`.
        self._retry_child_idx: dict[str, int] = {}
        # call.id → SAMPLE ordinal down the chain (a sample ladder spawns one
        # child per parent; the ordinal increments so successive samples read
        # `/sample-1`, `/sample-2`, …).
        self._sample_ordinal: dict[str, int] = {}
        _register_active_hook(self, state=self._log_state)

    def skip(self, stat_cid: str) -> None:
        """Abort the in-flight kernel call behind a stat call_id (the id the
        run-details ✕ writes to skipped_calls/). Remembers the skip if the
        call hasn't mapped yet so hook_llm_started can apply it on start."""
        with self._lock:
            self._pending_skips.add(stat_cid)
            kernel_id = self._kernel_call_by_cid.get(stat_cid)
            cm = self._cancellation_manager
        if kernel_id is not None and cm is not None:
            try:
                cm.skip_call(kernel_id)
            except Exception:
                pass

    def set_category(self, call_id: str, category: str) -> None:
        """Tag a call's stat-record category column. Called by phases (which
        reach this hook through ``execution_env.llm_hooks``) at call-build
        time — see ``set_call_category``."""
        if category:
            with self._lock:
                self._categories[call_id] = category

    def _resolve_category(self, call: LlmCall, phase: PhaseName) -> str | None:
        # Prefer the phase-assigned per-call label; inherit it down the
        # retry / halve chain (children get fresh ids); fall back to the
        # optional per-phase category_for (chat's converse / grounded).
        with self._lock:
            cat = self._categories.get(call.id)
            if cat is None and call.previous_call_id:
                cat = self._categories.get(call.previous_call_id)
                if cat is not None:
                    self._categories[call.id] = cat  # propagate down the chain
        if cat is not None:
            return cat
        return self._category_for(phase) if self._category_for else None

    def _retry_category(self, call: LlmCall, base: str) -> str:
        """The full category label for `call`, via the legacy `category_for_retry`
        transform. For a root / first attempt (parent didn't trigger a retry) the
        bare `base` is returned unchanged. For a retry child it transforms the
        PARENT's emitted category — stripping the old ` - retry/<class>`,
        accumulating this step's structural token (`/half-N`, `/sample-N`,
        `/reasoning-off`, `/model-fallback`; none for a plain FULL_RETRY) onto the
        prefix, and appending ` - retry/<class>` for the failure that triggered
        it. So nested halves stack (`…/half-1/half-2 - retry/sizing`) and every
        retry — load/other included — shows why it fired."""
        parent = call.previous_call_id
        if not parent:
            return base
        with self._lock:
            strat = self._retry_strategy_by_call.get(parent)
            if strat is None:
                # Parent wasn't a retry-triggering failure (root / NO_RETRY /
                # successful terminal) — keep the bare inherited category.
                return base
            classification = self._retry_bucket_by_call.get(parent)
            if not classification:
                # Triggering status didn't map to a class — leave it bare.
                return base
            transform = self._structural_transform(strat, parent, call.id)
            parent_category = self._emitted_category.get(parent, base)
        return category_for_retry(parent_category, classification, transform)

    def _structural_transform(
        self, strat: RetryType, parent: str, child_id: str
    ) -> str | None:
        """The structural step token a retry child accumulates, per RetryType.
        Caller holds `self._lock`. HALVES spawns two children → a per-parent
        `/half-1` / `/half-2`; SAMPLE is a one-child-per-parent ladder → a
        `/sample-N` ordinal that increments down the chain. REASONING_OFF /
        MODEL_FALLBACK are fixed tokens; FULL_RETRY has none."""
        if strat == RetryType.HALVES:
            idx = self._retry_child_idx.get(parent, 0) + 1
            self._retry_child_idx[parent] = idx
            return f"/half-{idx}"
        if strat == RetryType.SAMPLE:
            n = self._sample_ordinal.get(parent, 0) + 1
            self._sample_ordinal[child_id] = n
            return f"/sample-{n}"
        return _RETRY_TRANSFORM_TOKEN.get(strat)

    @staticmethod
    def _request_extras(execution_env) -> dict:
        # The two always-present per-call kwargs the run-details modal shows:
        # the pipeline runs at temperature 0, and reasoning is the phase's
        # thinking flag.
        return {
            "temperature": 0.0,
            "reasoning": bool(getattr(execution_env, "thinking", False)),
        }

    def _stamp_cache_key(self, cid: str, call: LlmCall, execution_env) -> None:
        # Stamp the per-call record's cache_key so the run-details Copy/Delete
        # cache buttons appear (canBust = !!cache_key) and resolve to the
        # KernelDiskCache file.
        key = call_cache_key(call, execution_env)
        if key is None:
            return
        rec = _get_rec(cid, state=self._log_state)
        if rec is not None:
            rec["cache_key"] = key

    @override
    def hook_llm_queued(self, call: LlmCall, execution_env) -> None:
        # No record yet: the run-details row should appear when the call
        # STARTS (hook_llm_started), not when it's queued. A separate queued
        # state is tracked in a follow-up ticket.
        pass

    @override
    def hook_llm_started(self, call: LlmCall, execution_env) -> None:
        phase: PhaseName = execution_env.phase.name()
        stage = stage_label(phase)
        # Base (inherited) category, then build this attempt's full retry label
        # via `category_for_retry` from the PARENT's emitted category (so the
        # structural prefix accumulates down a halve/sample tree). `_categories`
        # keeps the BARE inherited label propagating; the full label is recorded
        # in `_emitted_category` so THIS call's own children transform from it.
        category = self._resolve_category(call, phase)
        if category is not None:
            category = self._retry_category(call, category)
            with self._lock:
                self._emitted_category[call.id] = category
        model = execution_env.model_spec.model()
        provider = execution_env.model_spec.inference_provider().name()
        try:
            pt_est = int(estimate_prompt_tokens(call.messages))
        except Exception:
            pt_est = None
        # Resolve retry linkage BEFORE opening the stat record so the
        # attempt / retry_of_call_id land in the begin event written to
        # llm-calls.jsonl — which is what the run-details rollup reads.
        # A retry / halve / sample child is a fresh call whose
        # ``previous_call_id`` points at the call it descends from;
        # record the parent's cid + this call's attempt depth so the
        # rollup derives is_retry / attempt instead of reading every
        # kernel call as an independent first attempt (which hid, e.g.,
        # 5 LOAD retries of one chat hop as 5 fresh calls — the
        # motivating chat-503/502 case). Stamping these on the
        # in-memory rec AFTER begin_stat_record (as the pre-fix code
        # did) never reached the jsonl, so retries showed null linkage.
        with self._lock:
            _parent_kid = call.previous_call_id
            _attempt = (
                self._attempt_by_call.get(_parent_kid, 0) + 1
                if _parent_kid else 1
            )
            _retry_of_cid = (
                self._cid_by_call.get(_parent_kid) if _parent_kid else None
            )
        cid = begin_stat_record(
            stage,
            category,
            model_hint=model,
            attempt=_attempt,
            retry_of_call_id=_retry_of_cid,
            prompt_tokens_est=pt_est,
            session_id=self._session_id,
            provider=_provider_mode_tag(provider),
            max_tokens_reserved=call.max_tokens or None,
            request_extras=self._request_extras(execution_env),
            budget=_budget_for(self._mode, stage),
            state=self._log_state,
        )
        self._stamp_cache_key(cid, call, execution_env)
        # Install the live-stream emitter as the call's stream_handler so the
        # provider's per-chunk callback fires stream_progress + live_tokens
        # (don't clobber a handler a phase already set, e.g. chat streaming).
        emitter = _LiveStreamEmitter(cid, state=self._log_state)
        if call.stream_handler is None:
            call.stream_handler = emitter
        elif getattr(call.stream_handler, "downstream", False) is None:
            # A phase's stream watcher that forwards every chunk (the
            # extraction repeat guard): live progress rides behind it.
            call.stream_handler.downstream = emitter
        with self._lock:
            self._call_ids[call.id] = cid
            self._t0[call.id] = time.monotonic()
            self._emitters[call.id] = emitter
            self._cid_by_call[call.id] = cid
            self._kernel_call_by_cid[cid] = call.id
            # Persist this call's attempt depth so a later retry child
            # (whose ``previous_call_id`` is this call) resolves its own
            # depth + parent cid above, before its begin_stat_record.
            self._attempt_by_call[call.id] = _attempt
            # Capture the env's cancellation manager so skip() can abort calls.
            if self._cancellation_manager is None:
                self._cancellation_manager = getattr(
                    execution_env, "cancellation_manager", None
                )
            already_skipped = cid in self._pending_skips
            cm = self._cancellation_manager
        # If the user already skipped this call_id (marker landed before the
        # call started), abort it now.
        if already_skipped and cm is not None:
            try:
                cm.skip_call(call.id)
            except Exception:
                pass

    def emit_counts(self, call_id: str, input: dict | None, output: dict | None) -> None:
        """Emit the per-call `counts` event (input chunks / output items) the
        legacy stages write via record_stage_counts. Called by a phase after it
        parses a call's output — see ``record_call_counts``."""
        with self._lock:
            cid = self._cid_by_call.get(call_id)
        if cid is None:
            return
        try:
            record_stage_counts(
                cid, input=input, output=output, state=self._log_state)
        except Exception:
            pass

    @override
    def hook_llm_completed(
        self,
        call: LlmCall,
        execution_env,
        response: LlmResponse,
        retry: RetryType,
        from_cache: bool,
        should_cache: bool,
    ) -> None:
        # The kernel's retry decision for THIS failure picks the strategy of
        # the child it spawns (a HALVES/SAMPLE/REASONING_OFF/MODEL_FALLBACK
        # cascade step). Stash it keyed by this call's id; the child reads it
        # in `_retry_category` when it starts (hook ordering guarantees
        # this completion fires before the child's hook_llm_started). Only a
        # real retry is recorded — NO_RETRY / a successful terminal call
        # spawns nothing.
        if retry is not None and retry != RetryType.NO_RETRY:
            bucket = _STATUS_RETRY_BUCKET.get(response.status)
            with self._lock:
                self._retry_strategy_by_call[call.id] = retry
                if bucket:
                    self._retry_bucket_by_call[call.id] = bucket
        with self._lock:
            cid = self._call_ids.pop(call.id, None)
            t0 = self._t0.pop(call.id, None)
            emitter = self._emitters.pop(call.id, None)
        last_token_ms = emitter.last_token_ms if emitter is not None else None
        model = execution_env.model_spec.model()
        provider = execution_env.model_spec.inference_provider().name()
        # Cache hits skip the scheduler, so hook_llm_started never fired and
        # there's no open record. Synthesize one now (duration 0) so the hit
        # is VISIBLE in run-details with cached=true — matching how the legacy
        # complete() path always wrote a record then stamped it cached.
        if cid is None:
            if not from_cache:
                return  # genuinely no record (non-cache path shouldn't hit this)
            phase = execution_env.phase.name()
            try:
                pt_est = int(estimate_prompt_tokens(call.messages))
            except Exception:
                pt_est = None
            cid = begin_stat_record(
                stage_label(phase),
                self._resolve_category(call, phase),
                model_hint=model,
                prompt_tokens_est=pt_est,
                session_id=self._session_id,
                provider=_provider_mode_tag(provider),
                max_tokens_reserved=call.max_tokens or None,
                request_extras=self._request_extras(execution_env),
                budget=_budget_for(self._mode, stage_label(phase)),
                state=self._log_state,
            )
            self._stamp_cache_key(cid, call, execution_env)
            t0 = None

        duration_ms = (
            int((time.monotonic() - t0) * 1000)
            if t0 is not None
            else int((response.duration or 0) * 1000)
        )
        finish_reason = "length" if response.status == LlmStatus.CAP_HIT else "stop"
        ttft_ms = int(response.ttft * 1000) if response.ttft else None
        # Split completion tokens into visible content vs reasoning, the same
        # "estimated" way legacy does (reasoning = completion - content, where
        # content is chars/3 of the returned text). The kernel response payload
        # is the visible content; the API's completion_tokens covers both.
        payload_str = response.payload if isinstance(response.payload, str) else ""
        content_tokens = (len(payload_str) // 3) if payload_str else None
        reasoning_tokens = 0
        reasoning_tokens_source = None
        if response.completion_tokens and content_tokens is not None:
            reasoning_tokens = max(0, response.completion_tokens - content_tokens)
            reasoning_tokens_source = "estimated"
        # Embedding responses carry a vector payload; chat/synthesis carry a
        # string. Either way the token counts come off the response.
        _record_usage(
            _provider_mode_tag(provider),
            model,
            response.prompt_tokens,
            response.completion_tokens,
            call_id=cid,
            finish_reason=finish_reason,
            ttft_ms=ttft_ms,
            last_token_ms=last_token_ms,
            content_tokens=content_tokens,
            reasoning_tokens=reasoning_tokens,
            reasoning_tokens_source=reasoning_tokens_source,
            cached_prompt_tokens=response.cached_prompt_tokens,
            max_tokens_reserved=call.max_tokens or None,
            state=self._log_state,
        )
        success = response.exception is None and response.status not in _FAILURE_STATUSES
        error: dict[str, Any] | None = None
        if response.exception is not None:
            etype = type(response.exception)
            error = {
                "type": f"{etype.__module__}.{etype.__name__}",
                "message": str(response.exception),
            }
        rec = _get_rec(cid, state=self._log_state)
        if rec is not None:
            if from_cache:
                # Stamp the live record so run-details shows cached=true,
                # exactly as legacy complete() did on a cache hit.
                rec["cached"] = True
            # Record the kernel's categorized status so the failure-label
            # adapter (run_stats._failure_class_for_label) reads the bucket
            # straight off it — the kernel ALREADY classified the outcome
            # (LlmStatus encodes load / sizing / other), so there is no need
            # to re-derive it from the exception class via the legacy
            # retry.classify_bucket.
            if response.status is not None:
                rec["llm_status"] = response.status.name
            # A repeat-guard stop is reported to the kernel as a cap hit;
            # mark it so a reader can tell the two apart.
            if stop_status(call) is not None:
                rec["repeat_guard"] = True
        finalize_stat_record(
            cid, success=success, duration_ms=duration_ms, error=error,
            state=self._log_state,
        )
        if self._payload_sink is not None and isinstance(response.payload, str):
            try:
                self._payload_sink(cid, call.messages, response.payload)
            except Exception:
                pass  # telemetry must never break the call
        # Failed call: log its prompt unconditionally (the success sink above
        # only fires for str payloads, so a from_status failure logs nothing).
        # _log_call_failure_payload's own written-set dedup makes this a no-op
        # when the success path already captured a partial mid-stream payload.
        if not success and self._failure_payload_sink is not None:
            try:
                self._failure_payload_sink(cid, call.messages)
            except Exception:
                pass  # telemetry must never break the call


def set_call_category(execution_env, call: LlmCall, category: str | None) -> None:
    """Tag ``call``'s stat-record category column (the legacy per-call label:
    per-topic for patterns, ``batch-N-of-M`` for entities, etc.).

    Phases call this at call-build time. The telemetry hook isn't handed to
    phases directly, but the bound env exposes its hooks — so we find the
    ``KernelTelemetryHook`` among ``execution_env.llm_hooks`` and register the
    label there. No-op when telemetry isn't attached (e.g. eval/offline envs).
    """
    if not category:
        return
    for hook in getattr(execution_env, "llm_hooks", []) or []:
        if isinstance(hook, KernelTelemetryHook):
            hook.set_category(call.id, category)
            return


def record_call_counts(execution_env, call: LlmCall, input: dict, output: dict) -> None:
    """Emit a per-call ``counts`` event (legacy record_stage_counts parity).

    Phases call this after parsing a call's output (e.g. extract: input
    ``{"chunks": 1}``, output ``{"facts": n}``). Routed through the telemetry
    hook on ``execution_env.llm_hooks`` so it resolves the call's stat id."""
    for hook in getattr(execution_env, "llm_hooks", []) or []:
        if isinstance(hook, KernelTelemetryHook):
            hook.emit_counts(call.id, input, output)
            return
