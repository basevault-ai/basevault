"""
The engine host: the ONE long-lived Python process of the live app.

It hosts every engine workload — chatbot conversational turns AND every
pipeline job (#1043: ingestion, consolidation, attestation — one process,
one resident local model). Spawned **once per app session** by the Rust
shell and kept alive for its whole life: it runs a request loop reading
one newline-delimited JSON frame per iteration from stdin. It is never
killed — every state change (chat stop, corpus rebind, conversation
switch) is an in-process frame, because killing this process would take
down every job it hosts. The frame shapes (dispatched by ``kind``,
default ``"turn"`` when absent so older shells stay backward-compatible):

  * ``{"kind": "turn", "query": "<new message>",
       "history": [{role, content}, …], "turn_id": <int>}`` — one
    conversational turn. The kept-open pipe means the attested
    TinfoilAI client built lazily on the first turn is reused for
    every later turn (its ~2 s construction is paid once per process,
    not once per message). ``turn_id`` is echoed on every event so a
    late event from a finished/cancelled turn cannot bleed into the
    next turn's UI.
  * ``{"kind": "run_available", "run_id": "...", "store_path": "...",
       "selection": "default"}`` — out-of-band notification that an
    ingest run has finished with a non-empty vectors.db (#780).
    ``run_id`` is a stable SOURCE TOKEN (``set:``/``file:``), the same
    id the selector exposes. When the session is currently unbound (no
    source existed at process start), this binds it to the pushed
    source and re-emits ``chatbot_bound``. When already bound to the
    SAME token but a different store, it's a store UPGRADE (a ``file:``
    source's backing run went fast → full): swap the store and re-emit.
    When already bound to a DIFFERENT token, it's a no-op (no silent
    swap to another corpus mid-conversation — switching source stays
    the dropdown's explicit job). Carries no ``turn_id`` (not a turn).
  * ``{"kind": "chat_cancel", "turn_id": <int>}`` — in-process chat
    Stop (#1177), the chat mirror of ``job_cancel``. Fires the
    identified turn's cooperative CancelToken; the bound kernel
    CancellationManager aborts the live generation in place (TEE
    stream close / mlx owner per-token poll). Dispatched inline on
    the read loop so it lands WHILE the turn streams. The process —
    and every job it hosts — keeps running; the cancelled turn ends
    silently (no ``chatbot_done``, no ``chatbot_error``).
  * ``{"kind": "rebind", "store_path"?: str, "run_id"?: str,
       "selection"?: str, "convo_dir"?: str}`` — in-process corpus
    and/or conversation rebind (#1177): swap the bound vectors.db
    and/or re-scope telemetry to another conversation dir IN PLACE.
    Carries the INITIAL binding right after spawn too (the spawn-time
    binding/convo env vars are gone). Unlike ``run_available`` this is
    the resolver's/user's explicit instruction — it always applies.
    Rides the chat queue, so it is ordered w.r.t. turns.

EOF on stdin (Rust drops the pipe on app exit) ends the process
cleanly. Falls back to a single argv query (no history, no framing,
one-shot turn) for ad-hoc / test invocation.

The turn runs the converse → (maybe) retrieve → answer loop:

  1. Build the conversational prompt (persona + prior turns + the new
     message) and run the model's reply. This decision turn is NOT
     live-streamed: its deltas are withheld and the full returned
     content is classified once it completes. A reply containing a JSON
     tool call (anywhere — the model sometimes prepends a prose preamble
     or a fence before it) is a corpus-retrieval request; the whole
     turn, preamble included, is suppressed and never reaches the user.
     Any other reply is ordinary conversation and is emitted whole. The
     leak this prevents: streaming the decision turn live committed to
     "this is conversation" on the first chunk, so a late tool call (and
     its preamble) streamed straight to the user.
  2. On a tool call, validate and dispatch it against the bound corpus
     (search runs dense retrieval), then stream a second call with the
     matching records as numbered context — the grounded ANSWER turn
     still streams live. Corpus claims in that answer carry ``[N]``
     references.
  3. References are emitted only for entries the finished answer
     actually cited, so a non-grounded or "not in your data" reply
     never renders with references.

Stdout event schema (one JSON object per line, newline-terminated).
Every event also carries ``"turn_id": <int>`` (the turn fence) when
running framed under the persistent loop; it is omitted only on the
ad-hoc argv path.

    {"event": "chatbot_bound", "run": "<run-name>"|null,
     "store_path": ..., "selection": "user"|"default"}
        The corpus run this session is answering from (the resolved
        vectors.db's run dir), or null when no processed run exists.
        Emitted once per session at process start so the chat panel's
        run selector can mark the bound run as current. ``selection``
        is ``"user"`` when the user explicitly picked this run in the
        selector, ``"default"`` when it's the most-recent-non-empty
        fallback (no explicit pick yet, or the pick went stale).
        Re-emitted exactly once when a session that started unbound
        (no run had finished ingesting at process start) gets a
        ``run_available`` push from Rust and binds to that run
        (``_handle_run_available``). After that the binding is steady
        for the rest of the process — switching corpus stays the
        selector's explicit job and re-spawns the sidecar with a
        fresh ``chatbot_bound``.

    {"event": "chatbot_thinking"}
        Emitted at the very start of EVERY turn. The decision turn is
        always buffered (its deltas are withheld until the full reply
        is classified), so every response has an in-flight gap with no
        visible output while the model works; the panel shows a
        "Thinking…" state from this event until the first chunk /
        retrieving / done / error. Fired for ALL responses regardless
        of reasoning (reasoning-on just lengthens the gap with its
        chain-of-thought). Purely sidecar-driven and per-turn — no
        once-per-session or UI-inferred state that could go stale.
        Turn-fenced like every other turn event.

    {"event": "chatbot_chunk", "delta": "<content delta>"}
        One streamed content delta. Append-only on the UI side.

    {"event": "chatbot_replace", "text": "<replacement text>"}
        Overwrite the in-flight turn's bubble content with ``text``
        verbatim — NOT an append. The mixed-shape recovery: the model
        emitted a prose preamble around a JSON tool call and the
        stream-gate already leaked some of that prose into the bubble
        before suppression kicked in. The loop emits this event after
        ``parse_tool_call`` extracts the call so the UI wipes the
        leaked content and the persisted transcript stays clean. The
        wipe is always empty text in the dispatch path; the next-hop
        ``chatbot_retrieving`` event then drives the visible state
        from there.

    {"event": "chatbot_retrieving", "query": "<what's being looked up>"}
        The assistant called a retrieval tool and it is firing; ``query``
        is a short description of the lookup (the search query). The UI
        shows a visible "searching your data…" state on this turn until
        ``chatbot_done``.

    {"event": "chatbot_done", "resources": null | [ {...}, ... ],
     "run": "<run-name>"|null, "selection": "user"|"default",
     "refused": true (only when set)}
        Turn finished cleanly. ``selection`` says whether ``run`` was
        picked by hand, as on ``chatbot_bound``. ``resources`` is ``null`` when no
        resources block should render — either pure conversation (no
        lookup directive) or a lookup turn refused before retrieval
        because the session has no corpus to search (``run: null``).
        A list of ``{index, kind, record_id, preview}`` (the chunks the
        answer actually grounded on) when the tool ran and the answer
        cited some. An empty list means the tool ran but the answer
        grounded on nothing — the UI renders the explicit "no matching
        resources" state, never a silent omit and never a list of
        irrelevant chunks beside a refusal.
        ``run`` is the corpus run this turn was answered against —
        the session binding, stamped on every completion so the UI can
        PIN it onto the persisted turn. A citation then resolves
        against the run that produced it regardless of the currently-
        selected run and across restarts; it does NOT depend on a
        later session re-emitting ``chatbot_bound``. Same value as the
        session's ``chatbot_bound.run`` (the binding is resolved once
        and reused for every turn), repeated here so it travels with
        the message instead of living only in transient UI state.
        ``refused`` is present and ``true`` only for the no-corpus
        carve-out, where the assistant text was the deterministic
        refusal chunk (not a real model reply). The UI uses this to
        mark the persisted turn so its assistant content does NOT ride
        into the next turn's history — the deterministic text, fed
        back as conversation history, taught the model to imitate it
        as prose even after a corpus was bound. Absent (or false) on
        every other completion path; pure-conversation turns and
        empty-result turns are not refusals.

    {"event": "chatbot_error", "message": "<short error>"}
        Anything unexpected (config load, store open, generator raise).
        UI renders a one-line error.

The sidecar exits 0 on stdin-EOF (clean shutdown). A per-turn failure
is signalled in-band via ``chatbot_error`` and the process stays alive
for the next turn — a recoverable error must not discard the warm
attested client. A hard process death (segfault / user-Stop SIGKILL)
is detected Rust-side via the pipe closing, not a non-zero exit code.
"""
from __future__ import annotations

import argparse
import atexit
import io
import json
import os
import queue
import sys
import threading
import time
import traceback

# Chat does not touch the disk LLM cache — hit rate is near zero (every
# turn grows the prompt, so every key is unique) and a re-asked question
# after the vault changes could replay a stale response. That bypass is
# scoped to chat by building the chat env with `caching=False` (see
# build_env below / _run), which registers NO cache hook.
#
# It must NOT be a process-wide env override: since #1043 this same
# process HOSTS pipeline jobs (job_host), and a global
# BASEVAULT_LLM_CACHE_BYPASS=1 would silently disable those jobs' cache
# regardless of their config. Do not re-add a module-level setdefault
# here — bypass chat via `caching=False`, not the process env.
import uuid
from pathlib import Path

from engine.chatbot import (
    carryover_refs,
    resolve_chatbot_from_config,
    resources_for_emit,
    seed_records_for,
)
from engine.chatbot_tools import (
    audit_record,
)
from engine.llm_log import (
    _append_event_jsonl,
    _append_payload_jsonl,
    _payload_call_ids_written,
    _payload_call_ids_written_lock,
    begin_payloads_yaml_turn,
    begin_stat_record,
    bootstrap_call_id_counter_from_jsonl,
    finalize_stat_record,
    flush_payloads_yaml,
    payloads_yaml_turn_floor,
    set_calls_jsonl_path,
    set_payloads_jsonl_path,
    set_payloads_yaml_path,
)
from engine.common.store_roots import chats_root
from engine.common.utils import new_id
from engine.config import _read_app_config
from engine.models import Mode
from engine.models import local_backend, local_model_id
from engine.chatbot_turn import TurnContext
from engine.rag_vector_store import open_store

from engine import shareable
from engine import shareable_markers


# Turn fence. The persistent sidecar serves many turns over its
# lifetime; Rust stamps each request with a monotonic ``turn_id`` and
# every event this turn echoes it. A late event from a finished or
# cancelled turn can therefore never be misattributed to the next
# turn's UI — defense-in-depth alongside the monotonic counter the
# React panel already filters on. ``None`` on the ad-hoc / argv path
# (no framing) → the key is simply omitted, exactly the pre-persistent
# event shape.
_TURN_ID: int | None = None


def _set_turn(turn_id: int | None) -> None:
    global _TURN_ID
    _TURN_ID = turn_id


_EMIT_LOCK = threading.Lock()


def _emit(event: str, **payload) -> None:
    """Write one JSON-line event to stdout and flush. Flushing per
    event keeps the Rust BufReader's line-iterator hot — without it a
    Python-side stdio buffer would hold chunks until it fills or the
    process exits, defeating the streaming half of the surface.

    Locked: the request loop AND the job-host worker (#1043) both emit
    here; interleaved partial lines would corrupt the JSONL protocol.
    """
    payload["event"] = event
    # Job events (they carry client_job_id) never get the chat turn id:
    # _TURN_ID is chat-loop state, and a hosted job emitting while a
    # turn streams would inherit a stale, misleading attribution.
    if _TURN_ID is not None and "client_job_id" not in payload:
        payload["turn_id"] = _TURN_ID
    line = json.dumps(payload) + "\n"
    with _EMIT_LOCK:
        sys.stdout.write(line)
        sys.stdout.flush()


def _read_one_request() -> tuple[str, object] | None:
    """Read ONE framed line from stdin and dispatch it by ``kind``.

    Returns a ``(kind, payload)`` tuple, or ``None`` when input is
    exhausted (caller stops the loop). The persistent stdin pipe
    carries two frame shapes today:

    - ``{"kind": "turn", "query": str, "history": [...], "turn_id": int}``
      — a conversational turn (the original frame the loop has always
      served). The ``kind`` field defaults to ``"turn"`` when absent,
      so an older Rust shell that wrote ``{"query":..., "history":...,
      "turn_id":...}`` without the discriminator is still dispatched
      as a turn — backward-compat through one shipped pair.
      Payload: ``(query, history, turn_id)``.
    - ``{"kind": "run_available", "run_id": str, "store_path": str,
      "selection": "default"}`` — a Rust-side notification that an
      ingest run has finished and its vectors.db is now bindable.
      Closes #780: a session that started before any run existed
      binds to this run on receipt (when currently unbound), so the
      user doesn't have to restart the app or pick from the dropdown.
      No ``turn_id`` (not a turn). Payload: the parsed dict.

    Other shapes (blank lines, malformed JSON, unknown ``kind``) come
    back as ``("noop", None)`` so the loop survives garbage input —
    the only condition that ends the process is genuine stdin EOF.

    For ad-hoc / test invocation the query may instead arrive as a
    single argv arg (no stdin, no framing) — a one-shot turn with no
    turn_id; returned as ``("turn", (query, [], None))``.
    """
    if not sys.stdin.isatty():
        line = sys.stdin.readline()
        if line == "":
            return None  # EOF — stdin closed, end the process
        if not line.strip():
            return ("noop", None)  # blank keepalive line
        try:
            obj = json.loads(line)
        except ValueError:
            return ("noop", None)
        if not isinstance(obj, dict):
            return ("noop", None)
        kind = obj.get("kind") or "turn"
        if kind == "run_available":
            run_id = obj.get("run_id")
            store_path = obj.get("store_path")
            if not isinstance(run_id, str) or not isinstance(store_path, str):
                return ("noop", None)
            return ("run_available", {
                "run_id": run_id,
                "store_path": store_path,
                "selection": obj.get("selection") or "default",
            })
        if kind == "prewarm":
            # Out-of-band prewarm push from Rust (#1060): the app entered
            # local mode, so warm the resident model + static-preamble KV
            # cache before the user's first message. No turn_id (not a
            # turn); carries no payload — the sidecar resolves the model
            # and preamble itself.
            return ("prewarm", None)
        if kind == "attest":
            # #1064: run ONE attestation verification IN this host process
            # (no separate python spawn — human: "no random processes")
            # and emit the result correlated by attest_id. Carries the
            # config-resolved provider/model for the tinfoil gate + the
            # non-tinfoil failure label. The verify itself is unchanged.
            return ("attest", {
                "attest_id": obj.get("attest_id"),
                "provider": obj.get("provider") or "tinfoil",
                "model": obj.get("model") or "",
            })
        if kind == "job":
            if not isinstance(obj.get("job"), dict):
                return ("noop", None)
            return ("job", obj["job"])
        if kind == "job_cancel":
            cid = obj.get("client_job_id")
            if not isinstance(cid, str):
                return ("noop", None)
            # "cancelled" (user Stop → terminal, overlay reverted) vs
            # "paused" (resumable, overlay kept). Absent/unknown reasons
            # degrade to "cancelled" — the pre-reason wire shape.
            reason = obj.get("reason")
            if reason not in ("cancelled", "paused"):
                reason = "cancelled"
            return ("job_cancel", (cid, reason))
        if kind == "chat_cancel":
            # In-process chat Stop (#1177): fire the identified turn's
            # cooperative CancelToken — the chat mirror of job_cancel.
            # This replaced the process-kill Stop: the host also runs
            # every pipeline job, so killing it for a chat Stop aborted
            # them all. Dispatched inline on the read loop (never queued
            # behind chat) so Stop lands while the turn streams.
            tid = obj.get("turn_id")
            if not isinstance(tid, int):
                return ("noop", None)
            return ("chat_cancel", tid)
        if kind == "rebind":
            # In-process corpus/conversation rebind (#1177): swap the
            # session's bound store and/or telemetry conversation scope
            # IN PLACE — the respawn this replaced discarded the warm
            # model + cache and killed every hosted job. Also carries
            # the INITIAL binding right after spawn (the binding env
            # vars are gone): one code path for first bind and every
            # later switch. Payload validated in the handler.
            return ("rebind", obj)
        if kind == "turn":
            query = str(obj.get("query") or "")
            history = obj.get("history")
            if not isinstance(history, list):
                history = []
            else:
                # Defensive normalize: drop history entries that aren't
                # role+content dicts. Cited refs (if present on an
                # assistant turn) ride through as the third allowed
                # field so the carryover-seed walk can re-hydrate the
                # most recent grounding into the next turn's brackets.
                history = [h for h in history if isinstance(h, dict)]
            turn_id = obj.get("turn_id")
            if not isinstance(turn_id, int):
                turn_id = None
            # The client's ACTUAL transcript turn id (app: queryIdRef; CLI:
            # self._turn_id) — distinct from the process-monotonic ``turn_id``
            # fence above. Keys the after-response chat ingest on the exact
            # turn the UI shows (#1181).
            convo_turn_id = obj.get("convo_turn_id")
            if not isinstance(convo_turn_id, int):
                convo_turn_id = None
            return ("turn", (query, history, turn_id, convo_turn_id))
        return ("noop", None)  # unknown kind — forward-compat ignore
    parser = argparse.ArgumentParser(description="BaseVault chatbot sidecar.")
    parser.add_argument("query", nargs="?", default="")
    args = parser.parse_args()
    return ("turn", (args.query, [], None))


_DEFAULT_SESSION_DIR: Path | None = None

# The ACTIVE conversation dir — the telemetry/convo scope of the session.
# Set and RE-SET at runtime by ``rebind`` frames (a conversation switch is
# an in-place re-scope, never a process respawn); the shell/CLI push the
# initial value as their first frame right after spawn. This replaced the
# spawn-time BASEVAULT_CHATBOT_CONVO_DIR env var — session-mutable state
# carried as env was exactly why switching a conversation used to require
# killing the process (and every job it hosted) (#1177).
_CONVO_DIR: Path | None = None


def _telemetry_dir() -> Path:
    """Where this turn's ``llm-{calls,payloads}.jsonl`` go — always a
    per-conversation session dir, never the bare store root.

    ``_CONVO_DIR`` set (via a ``rebind`` frame) → that existing
    conversation's dir (the app's Rust shell / CLI select it to CONTINUE
    a chat). Unset → a fresh ``<chats-root>/<ISO-Z>-<short-id>/`` session
    minted once for this process (ad-hoc host runs), so telemetry is
    always session-scoped. Resolved lazily (on the first turn's write) so
    a host that never chats — e.g. the pre-conversation prewarm process —
    mints nothing.
    """
    global _DEFAULT_SESSION_DIR
    if _CONVO_DIR is not None:
        return _CONVO_DIR
    if _DEFAULT_SESSION_DIR is None:
        _DEFAULT_SESSION_DIR = chats_root() / new_id()[1]
    return _DEFAULT_SESSION_DIR


def _append_tool_audit(record: dict) -> None:
    """Append one tool-call record to the conversation's
    ``tool-calls.jsonl`` for replay/audit — the per-call trail the
    structured tool surface requires. Carries the tool, its validated
    args (the query, a kind, a record id), and the result count: a
    faithful, replayable trace of what was asked. It lives in the same
    per-conversation
    telemetry dir as the full prompt/response capture, so it is scoped to
    this thread, not the content-free shareable surface. Best-effort: a
    logging-dir problem must never break the chat turn.
    """
    try:
        path = _telemetry_dir() / "tool-calls.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
    except OSError:
        pass


def _is_nonempty_store(store_path: Path) -> bool:
    """A bound-able vectors.db: a regular file with content. A 0-byte
    file is an in-flight / aborted store (embeddings never finished
    writing) and must be excluded from both the selector list and the
    default binding — the guarantee this function's callers' docstrings
    long claimed but never enforced (#507 defect #2).
    """
    try:
        return store_path.is_file() and store_path.stat().st_size > 0
    except OSError:
        return False


def _default_store_path() -> Path | None:
    """The binding a host outside the app starts with: the vault set's
    live store, the same one the app binds by default, when it holds
    anything. ``None`` (unbound) otherwise, and when the vault dir is
    not self-homed (``ProdStoreLeak``): never a run's own store, so a
    test or script never silently answers from whatever ran last."""
    from engine import vault
    from engine.common.store_roots import ProdStoreLeak
    try:
        # A pure probe: ``vault.set_db_path`` would create the dir.
        store = vault.vault_dir() / f"set-{vault.VAULT}" / "vectors.db"
    except ProdStoreLeak:
        return None
    return store if _is_nonempty_store(store) else None


def _bound_run_name(store_path: Path | None) -> str | None:
    """The corpus run a chat turn answered from, derived READ-ONLY from
    the bound store path. The store layout is
    ``<jobs_root>/<type>/<run-name>/stages/08-embeddings/vectors.db`` so the
    run name is the path's third parent. ``None`` when no store bound.

    Pure name derivation: it reports the run a resolved path belongs to
    for telemetry + the panel selector; it does not itself pick a store.
    Which store binds is decided by the user's selector pick (else the
    vault set) — see ``_resolve_session_binding``.
    """
    if store_path is None:
        return None
    set_id = _set_id_of(store_path)
    if set_id is not None:
        return f"set:{set_id}"
    try:
        return store_path.parent.parent.parent.name
    except (AttributeError, IndexError):
        return None


def _set_id_of(store_path: Path) -> str | None:
    """``<vault>/set-<id>/vectors.db`` -> ``<id>``; None for run stores
    (``<run>/stages/<stage>/vectors.db``).

    Live per-set DBs (#618) bind the chat directly — they have no run
    dir behind them, so both the label (``set:<id>``) and the run-dir
    telemetry derivations must not walk parents as if they were a
    ``<run>/stages/08-embeddings/vectors.db`` layout."""
    parent = store_path.parent.name
    if store_path.name == "vectors.db" and parent.startswith("set-"):
        return parent[len("set-"):]
    return None


# ── Chat-session demarcation ────────────────────────────────────────────────
#
# The dedicated chatbot llm-calls.jsonl / llm-payloads.jsonl are append-
# only across every chat session ever; without a boundary a reader can't
# tell where one conversation's calls end and the next begin. #503
# established the contract; the #454-P1 persistent sidecar performs the
# source swap #503's gate-1 explicitly designed for:
#
#   * A "session" is now the **process lifecycle**. The sidecar is
#     spawned once per session and serves every turn of it; a user-Stop
#     (or a crash) ends the session and the next message starts a fresh
#     process = a fresh session. So:
#       - session_id  = a process-minted uuid (was: content-hash of the
#                        conversation's first message). Stable across all
#                        turns of the process, distinct across processes.
#       - session start = process start (was: the empty-history turn).
#                        Exactly one `session_start` marker per session,
#                        emitted once before the request loop.
#       - bound run    = resolved ONCE at process start (was: per turn) —
#                        one fs scan per session, not per message.
#
# Selected-run binding (#507). The deployed app lets the user explicitly
# pick which run's vectors.db a session answers from; the Rust shell
# resolves the binding (the explicit pick, else the most-recent-non-empty
# default over the SAME predicate) and passes it in via env at spawn —
# changing the selection re-spawns the sidecar, so a fresh pick is just a
# fresh session, no new lifecycle. `_start_session` consumes that env
# (falling back to `_default_store_path` for the ad-hoc/argv/test path)
# and records whether the binding was user-selected or the default in
# both the `session_start` marker and the `chatbot_bound` UI event.
#
# The contract #503 pinned is unchanged: every begin/end + payload record
# (incl. the nested rerank fired deep inside retrieve()) carries
# `session_id`, and there is exactly one `session_start` marker per
# session. `_start_session` sets these once; `_tracked_complete` reads
# `_SESSION_ID` so records carry it without plumbing through retrieval.
# `_SESSION_STORE_PATH` is the once-resolved binding the turn loop reuses.
_SESSION_ID: str | None = None
_SESSION_STORE_PATH: Path | None = None
_SESSION_BOUND_RUN: str | None = None
# 4-letter perma-id of the bound run dir, resolved once at session
# start (via ``shareable.resolve_perma_id``) and refreshed on any
# mid-session rebind. ``None`` when no run is bound OR a bindable run
# has no resolvable short_id (legacy dirs predating the perma-id model).
# Surfaced informationally in the chat marker; skip-reason resolution
# branches on ``_SESSION_STORE_PATH is not None``, not on this — a
# legacy bindable run still produces clean retrieval. Codex P2 (#818).
_SESSION_BOUND_RUN_PID: str | None = None
_SESSION_BOUND_SELECTION: str = "default"


def _app_spawned() -> bool:
    """Whether the app's Rust shell spawned this host. The shell is the
    binding RESOLVER in app-land: it pushes the initial corpus + convo
    binding as a ``rebind`` frame right after spawn (the richer
    sets+files source list lives on its side). Ad-hoc / CLI / test hosts
    have no shell to push, so they self-resolve a default binding."""
    return os.environ.get("BASEVAULT_AGENT", "").strip() == "app"


def _resolve_session_binding() -> tuple[Path | None, str | None, str]:
    """Resolve ``(store_path, run_name, selection)`` for this session.

    App-spawned hosts start UNBOUND: the Rust shell pushes the binding
    as the first ``rebind`` frame right after spawn (one code path for
    the initial bind and every later switch). The spawn-time binding
    env vars this replaced were the root defect of #1177 — binding
    carried as env could only be changed by killing the process, which
    also killed every hosted job.

    Ad-hoc / argv / test hosts (no shell to push a frame) bind the vault
    set, as the app does by default (``_default_store_path``), reported
    as ``"default"``.
    """
    if _app_spawned():
        return None, None, "default"
    fallback = _default_store_path()
    return fallback, _bound_run_name(fallback), "default"


def _start_session() -> None:
    """Open a telemetry session = this process's lifetime. Mints the
    process session_id, resolves the bound corpus run ONCE, and emits
    the single `session_start` marker plus the `chatbot_bound` UI event.
    Called once at process start (before the request loop) — the source
    swap #503's gate-1 designed for; the boundary contract is unchanged.
    """
    global _SESSION_ID, _SESSION_STORE_PATH, _SESSION_BOUND_RUN
    global _SESSION_BOUND_RUN_PID, _SESSION_BOUND_SELECTION
    _SESSION_ID = uuid.uuid4().hex[:16]
    (
        _SESSION_STORE_PATH,
        _SESSION_BOUND_RUN,
        _SESSION_BOUND_SELECTION,
    ) = _resolve_session_binding()
    # Cache the perma-id for the bound run dir once per session. The
    # shareable chat marker keys on this every turn to make rebinds /
    # empty-binding cases legible from the yaml alone.
    _SESSION_BOUND_RUN_PID = shareable.resolve_perma_id(
        _run_dir_of(_SESSION_STORE_PATH)
    )
    store_path_s = (
        str(_SESSION_STORE_PATH) if _SESSION_STORE_PATH is not None else None
    )
    cfg = _read_app_config()
    chatbot = resolve_chatbot_from_config(cfg)
    # The session's provider mode + the model that will actually be
    # called, so telemetry shows whether a chat ran LOCAL or cloud (and
    # on which model) without inferring it from the per-call records.
    session_mode = _resolve_chatbot_mode(cfg)
    session_model = _chat_call_kwargs(session_mode, chatbot)["model"]
    # Surface the bound run + whether the user explicitly picked it so
    # the panel's run selector can mark the current entry. App-spawned
    # hosts start deliberately unbound (the shell's initial ``rebind``
    # frame, already in the pipe, binds and emits within ms) — emitting
    # an unbound event first would only flicker the selector.
    if not _app_spawned():
        _emit(
            "chatbot_bound",
            run=_SESSION_BOUND_RUN,
            store_path=store_path_s,
            selection=_SESSION_BOUND_SELECTION,
        )
    # One marker per session, written once the calls log has a path. When a
    # conversation dir is set, telemetry is already wired here and it lands
    # now; unscoped, wiring (and the default-session mint) is deferred to the
    # first turn, so the marker rides along there — never dropped.
    _SESSION_START_PAYLOAD[0] = {
        "session_id": _SESSION_ID,
        "mode": session_mode.value,
        "model": session_model,
        "chatbot_config": chatbot,
        "bound_run": _SESSION_BOUND_RUN,
        "bound_store_path": store_path_s,
        "bound_selection": _SESSION_BOUND_SELECTION,
    }
    _emit_session_start_if_ready()


def _handle_run_available(payload: dict) -> None:
    """Bind the session to a just-finished ingest run pushed by Rust.

    The Rust shell writes one ``{"kind":"run_available", ...}`` frame
    on the sidecar's stdin when a pipeline run finishes with a
    non-empty vectors.db. This closes #780: a session that started
    before any run existed (the cached `None` was sticky for the
    process's life — every lookup short-circuiting silently) now
    picks up its first run without restart or dropdown interaction.

    Three cases:

    - Currently unbound (``_SESSION_STORE_PATH is None``): bind to
      the pushed source, then emit a fresh ``chatbot_bound`` so the
      panel's selector tracks the real binding. React's reducer on
      ``chatbot_bound`` already calls ``refreshRuns``, so the new
      source appears in the dropdown AND is marked bound in one event.
    - Already bound, SAME source token but a DIFFERENT store: a store
      UPGRADE, not a swap. The selector speaks stable source tokens
      (``set:``/``file:``), and a ``file:`` source's backing run
      improves fast-ingest → full-ingest — same logical source, better
      vectors.db. Follow it: swap ``_SESSION_STORE_PATH`` (``open_store``
      is per-turn from that global, so the next turn answers from the
      upgraded DB) and re-emit ``chatbot_bound`` so the highlight stays
      honest. The token + selection are preserved (a "user" pick is
      never downgraded to "default" by an auto-upgrade). Without this,
      the sidecar keeps answering from the stale fast DB while the UI
      shows the row now backed by full.
    - Already bound to a DIFFERENT source token: NO-OP. The push is
      dropped (logged to stderr for operational visibility). Human's
      call: an in-conversation user must NOT be silently swapped to a
      different corpus — the new source becomes visible in the dropdown
      via ``chatbot_list_runs`` on the next open (fs-driven), and the
      user picks it manually via ``chatbot_select_run`` (the existing
      respawn path, which is a fresh session by design).

    The ``session_start`` telemetry marker stays once-per-session by
    contract (it captures STARTING state, not the current state). The
    per-turn shareable + llm-calls.jsonl record the actual answering
    run for each turn, so a rebind is observable in telemetry without
    re-stamping the session marker.
    """
    global _SESSION_STORE_PATH, _SESSION_BOUND_RUN
    global _SESSION_BOUND_RUN_PID, _SESSION_BOUND_SELECTION
    store_path_s = payload["store_path"]
    pushed_run_id = payload.get("run_id")
    pushed_token = (
        pushed_run_id if isinstance(pushed_run_id, str) and pushed_run_id
        else None
    )
    if _SESSION_STORE_PATH is not None:
        # Only a SAME-token store upgrade (fast → full ingest of the same
        # source) is honoured; every other already-bound push is the
        # no-silent-swap drop.
        is_same_token_upgrade = (
            pushed_token is not None
            and pushed_token == _SESSION_BOUND_RUN
            and str(_SESSION_STORE_PATH) != store_path_s
        )
        if not is_same_token_upgrade:
            # Trace to stderr (Rust's stderr drainer logs at warn!) so an
            # operator can correlate a settled session with a dropped push.
            sys.stderr.write(
                "engine.host: run_available push dropped — "
                f"already bound to {_SESSION_BOUND_RUN!r}; "
                f"pushed run_id={pushed_run_id!r}\n"
            )
            sys.stderr.flush()
            return
        # Upgrade in place: keep the token + selection, swap the store.
        _SESSION_STORE_PATH = Path(store_path_s)
    else:
        # First bind of an unbound session.
        _SESSION_STORE_PATH = Path(store_path_s)
        _SESSION_BOUND_RUN = (
            pushed_token if pushed_token is not None
            else _bound_run_name(_SESSION_STORE_PATH)
        )
        _SESSION_BOUND_SELECTION = payload.get("selection") or "default"
    # Refresh the cached perma-id for the (now-)bound run dir. The chat
    # marker reads this every turn; without the refresh, turns after the
    # (re)bind would still report the stale perma-id.
    _SESSION_BOUND_RUN_PID = shareable.resolve_perma_id(
        _run_dir_of(_SESSION_STORE_PATH)
    )
    _emit(
        "chatbot_bound",
        run=_SESSION_BOUND_RUN,
        store_path=store_path_s,
        selection=_SESSION_BOUND_SELECTION,
    )


def _handle_rebind(payload: dict) -> None:
    """Apply a ``rebind`` frame: swap the session's corpus binding and/or
    conversation scope IN PLACE (#1177).

    This is the explicit successor to BOTH former respawn paths — the
    source-selector pick and the conversation switch — and also carries
    the INITIAL binding the Rust shell pushes right after spawn (the
    spawn-time binding/convo env vars are gone). Rides the chat worker
    queue like ``run_available``, so it is ordered w.r.t. turns: a
    rebind behind an in-flight turn takes effect after that turn.

    Unlike ``run_available`` (an unsolicited push, dropped when it would
    silently swap a settled binding), a rebind is the resolver's/user's
    explicit instruction: it always applies.

    Fields (each optional — present means "set this"):
      * ``convo_dir``   — conversation/telemetry scope (see
        ``_set_convo_dir``).
      * ``store_path``  — the corpus vectors.db; empty string unbinds.
        With it ride ``run_id`` (the source token the selector
        highlights) and ``selection`` (``"user"``/``"default"``).

    A corpus swap re-emits ``chatbot_bound`` so the selector tracks the
    real binding. The warm model + prefill cache are deliberately
    untouched: the LOCAL preamble cache is corpus-independent (static
    persona+tools prefix), so a rebind keeps every warmed byte.
    """
    global _SESSION_STORE_PATH, _SESSION_BOUND_RUN
    global _SESSION_BOUND_RUN_PID, _SESSION_BOUND_SELECTION

    convo = payload.get("convo_dir")
    if isinstance(convo, str) and convo.strip():
        _set_convo_dir(convo.strip())

    if "store_path" not in payload:
        return  # convo-only rebind — binding untouched, no re-emit
    store_s = payload.get("store_path")
    if isinstance(store_s, str) and store_s.strip():
        _SESSION_STORE_PATH = Path(store_s)
        rid = payload.get("run_id")
        _SESSION_BOUND_RUN = (
            rid if isinstance(rid, str) and rid
            else _bound_run_name(_SESSION_STORE_PATH)
        )
    else:
        # Explicit unbind (no qualifying source exists).
        _SESSION_STORE_PATH = None
        _SESSION_BOUND_RUN = None
    _SESSION_BOUND_SELECTION = payload.get("selection") or "default"
    _SESSION_BOUND_RUN_PID = shareable.resolve_perma_id(
        _run_dir_of(_SESSION_STORE_PATH)
    )
    store_path_s = (
        str(_SESSION_STORE_PATH) if _SESSION_STORE_PATH is not None else None
    )
    # The session_start marker captures the session's STARTING state; the
    # app path's initial bind arrives as the first rebind frame, ms after
    # spawn and before any turn — fold it into the pending marker so the
    # recorded starting state is the real initial binding, not the
    # pre-frame blank. Once written, later rebinds never re-stamp it
    # (they are observable per-turn instead — unchanged contract).
    if not _SESSION_START_WRITTEN[0] and _SESSION_START_PAYLOAD[0]:
        _SESSION_START_PAYLOAD[0].update({
            "bound_run": _SESSION_BOUND_RUN,
            "bound_store_path": store_path_s,
            "bound_selection": _SESSION_BOUND_SELECTION,
        })
    # Echo the frame's request number, when it carries one, so the shell
    # can tell which corpus request this announcement answers (a pick that
    # was superseded, or a fallback the resolver chose, is then an explicit
    # outcome rather than a token match).
    req = payload.get("req")
    extra = {"req": req} if isinstance(req, int) and not isinstance(req, bool) else {}
    _emit(
        "chatbot_bound",
        run=_SESSION_BOUND_RUN,
        store_path=store_path_s,
        selection=_SESSION_BOUND_SELECTION,
        **extra,
    )


# ── Per-call chatbot telemetry (dedicated llm-calls.jsonl + llm-payloads.jsonl) ──
#
# Pipeline-stage LLM calls are visible in Run Details because the runner
# *brackets* each one (begin_stat_record → call → finalize_stat_record)
# into a run's llm-calls.jsonl, and captures each call's full prompt +
# response into a sibling llm-payloads.jsonl. The chatbot sidecar is a
# separate process that never runs the runner, so its converse / rerank
# / answer calls emitted nothing — neither timing (human can't
# see where a chat turn's wall-clock goes) nor the prompts/responses
# (no way to inspect what the chatbot actually sent or got back). We reuse the
# runner's exact primitives at one shared bracket: begin/finalize for
# the call-stats (the same standalone bracket the embeddings stage
# uses) AND the existing payload-capture primitive for full_io, both
# pointed at a DEDICATED chatbot subdir so interactive telemetry stays
# cleanly separated from pipeline-run telemetry (no concurrent-writer
# race against an in-flight run's log; trivially greppable on its own).
# Payloads carry the same per-call discriminator as the calls log, so a
# reader correlates each prompt/response 1:1 to its begin/end record by
# call_id.


def _wire_call_stats(defer_if_unscoped: bool = False) -> None:
    """Point the call-stats stream at the dedicated chatbot log and bracket
    the nested rerank call.

    Best-effort: a logging-dir problem must degrade to "no chatbot
    telemetry", never break the chat turn. The two direct sidecar calls
    are bracketed at their call sites via ``_tracked_complete``; the
    rerank call lives *inside* ``retrieval.retrieve()``, so — exactly as
    the runner rebinds ``complete`` in each stage module — we rebind
    ``retrieval.complete`` to the same shared bracket. One helper, two
    bind points; no fork of the runner's heavy wrapper. Idempotent so a
    persistent (warm) sidecar can call this once per process safely.

    Called at process start (``defer_if_unscoped=True``) and again on the
    first turn. With a conversation scope already set it wires at start so
    the ``session_start`` marker lands in it; with none set it defers to
    the first turn, where ``_telemetry_dir`` mints the default session —
    so a host that never chats (the pre-conversation prewarm process)
    mints nothing.
    """
    if _TELEMETRY_WIRED[0]:
        return
    if defer_if_unscoped and _CONVO_DIR is None:
        return
    _TELEMETRY_WIRED[0] = True
    try:
        _point_telemetry_at(_telemetry_dir())
        # Atexit-flush in case the process exits mid-turn so the
        # buffered yaml calls still land. Registered once per process —
        # re-points (conversation switches) swap the target path, not
        # the flush hook.
        atexit.register(flush_payloads_yaml)
        # Flush a session_start marker held from _start_session (the unscoped
        # path defers wiring to here, after the default session dir is minted).
        _emit_session_start_if_ready()
    except OSError:
        # Disk / permission failure: skip telemetry, keep chatting.
        return


def _point_telemetry_at(chatbot_dir: Path) -> None:
    """Aim every chat telemetry stream at ``chatbot_dir`` — the active
    conversation's own dir. Called for the first wire AND re-called on a
    ``rebind`` conversation switch: the streams re-target in place
    (per-conversation telemetry survives without the respawn that used
    to carry the new dir in via env).

    Per-conversation telemetry dir (#565): same schema/version as a
    run's logs (the primitives write "llm-calls/v1" / "llm-payloads/v1");
    just separate files — calls + payloads side by side.
    """
    chatbot_dir.mkdir(parents=True, exist_ok=True)
    set_calls_jsonl_path(chatbot_dir / "llm-calls.jsonl")
    # ``llm-payloads.yaml`` (set below) carries the same content
    # turn-organized and human-readable; the chat-side
    # ``llm-payloads.jsonl`` had no programmatic readers and just
    # duplicated bytes on disk. Pipeline-side ``llm-payloads.jsonl``
    # stays untouched — ``build_fixtures.py`` reads it.
    set_payloads_jsonl_path(None)
    # Human-readable YAML companion: one document per chat TURN,
    # every LLM call of that turn listed under a `calls:` list, so
    # decision + grounded (and slice-2's multi-hop) are visible
    # together. Chat-only — the pipeline runner's high-volume
    # payload stream doesn't enable it.
    set_payloads_yaml_path(chatbot_dir / "llm-payloads.yaml")
    # Continue per-chat turn numbering past any existing YAML turns:
    # session_id is process-local, but the YAML is per-chat (perma-id)
    # and survives process restarts (and, now, conversation switches
    # within one process). Without this seed, turn 1 would write a
    # second ``turn: 1`` doc into a YAML that already has prior turns —
    # readable but confusing. Read the highest turn-N on disk and seed
    # the counter past it so numbering stays monotonic per chat.
    _TURN_COUNTER[0] = payloads_yaml_turn_floor()
    # Successive turns / host invocations append to the same file;
    # advance the call-id counter past ids already on disk so begin/
    # end pairs never collide (the rollup keys on call_id alone).
    bootstrap_call_id_counter_from_jsonl()


def _set_convo_dir(dir_s: str) -> None:
    """Re-scope the session to conversation dir ``dir_s`` (a ``rebind``
    frame's ``convo_dir``): swap the ``_CONVO_DIR`` global and, when
    telemetry is already wired, flush the outgoing conversation's
    buffered yaml turn and re-point every stream at the new dir. The
    in-place successor to the spawn-env conversation scope — switching
    conversations no longer costs the process (or the jobs it hosts).
    Best-effort like all telemetry: a disk failure downgrades to
    unscoped logging, never breaks chat."""
    global _CONVO_DIR
    new_dir = Path(dir_s)
    if _CONVO_DIR == new_dir:
        return
    _CONVO_DIR = new_dir
    if not _TELEMETRY_WIRED[0]:
        return  # first wire (turn or rebind later) reads _CONVO_DIR
    try:
        flush_payloads_yaml()
        _point_telemetry_at(new_dir)
    except OSError:
        pass


def _build_chat_env(mode: Mode):
    """The env a chat turn runs under. ``chat=True`` puts the turn's
    embeddings (lookup query vectors, the answered turn's ingest) on the
    chat lane, so a lookup never waits behind a pipeline call in
    flight on the shared local lane."""
    from engine.env import build_env
    return build_env(
        mode, session_id=_SESSION_ID,
        payload_sink=_capture_payload, caching=False, chat=True)


def _capture_payload(call_id: str, messages, content: str | None) -> None:
    """Stream the call's full prompt + response into the dedicated chatbot
    llm-payloads.jsonl via the existing payload primitive.

    Unconditional for the chatbot (it's the deliverable, not the pipeline's
    per-stage dev-tab toggle). The snapshot shape mirrors the pipeline's
    full_io records so the same readers parse it. Guarded by the
    primitive's own written-set: if the dev-tab toggle happens to be on
    for the active stage, ``complete()``'s ``_stamp_full_io`` already
    wrote (and registered the call_id) before returning — skip to avoid
    a duplicate, the same dedup contract ``_log_call_failure_payload``
    honours.
    """
    with _payload_call_ids_written_lock:
        if call_id in _payload_call_ids_written:
            return
    payload: dict = {
        "call_id": call_id,
        "full_prompt": [
            {"role": m.get("role"), "content": m.get("content")}
            for m in messages if isinstance(m, dict)
        ],
    }
    if _SESSION_ID:
        payload["session_id"] = _SESSION_ID
    if content is not None:
        payload["full_response"] = content
    _append_payload_jsonl(payload)


def _tracked_complete(*_args, **_kwargs):
    """Placeholder that seeds ``TurnContext.tracked_complete`` at construction.

    Chat runs on the kernel: ``run_chat_turn`` injects a
    kernel-backed ``tracked_complete`` onto the TurnContext (phases/chat.py),
    which opens the stat record / captures the payload via the
    KernelTelemetryHook. This stub is replaced before any hop dispatches, so
    it is never actually called."""
    raise NotImplementedError(
        "ctx.tracked_complete is injected by run_chat_turn"
    )


def _iso_now() -> str:
    """UTC ISO-8601 timestamp with seconds resolution, ``Z`` suffix —
    matches the format used in ``llm-calls.jsonl`` so a reader can
    cross-reference the two streams by start time."""
    import datetime as _dt
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


_TURN_COUNTER = [0]
# One-shot guard: telemetry is wired on the first turn, not at process start.
_TELEMETRY_WIRED = [False]
# The session_start marker payload (set by _start_session) and a write-once
# guard. The marker is held until the calls log has a path — for an unscoped
# sidecar that is the first turn's lazy wiring, not process start.
_SESSION_START_PAYLOAD: list = [None]
_SESSION_START_WRITTEN = [False]


def _emit_session_start_if_ready() -> None:
    """Write the one-per-session ``session_start`` marker, but only once
    telemetry is wired (a calls-log path exists) — else it would no-op and
    the boundary marker would be lost. Idempotent; a no-op until both the
    payload is set and the log is wired."""
    if (
        _SESSION_START_WRITTEN[0]
        or not _TELEMETRY_WIRED[0]
        or _SESSION_START_PAYLOAD[0] is None
    ):
        return
    # ts/schema/event are stamped by _append_event_jsonl; no call_id (not a
    # call) so the call-id bootstrap (which scans only "begin" events) is
    # unaffected.
    _append_event_jsonl("session_start", _SESSION_START_PAYLOAD[0])
    _SESSION_START_WRITTEN[0] = True
# Run perma-ids whose static corpus file we've already emitted this
# process — the run/corpus file is written once, never per turn.
_RUN_EMITTED: set[str] = set()


def _run_dir_of(store_path: Path | None) -> Path | None:
    """``<run-dir>/stages/08-embeddings/vectors.db`` -> ``<run-dir>``.
    ``None`` for a live per-set DB — there is no run dir behind it, and
    the run-dir consumers (perma-id, run marker) are all best-effort."""
    if store_path is None or _set_id_of(store_path) is not None:
        return None
    try:
        return store_path.parent.parent.parent
    except (AttributeError, IndexError):
        return None


def _emit_shareable_markers(
    *,
    turn_index: int,
    lookup_fired: bool,
    hops_diag: list[dict],
    calls_baseline: int,
    store_bound: bool = False,
    store_stats: "shareable.StoreStats | None" = None,
    history_turn_count: int = 0,
    resources_emitted_count: int = 0,
) -> None:
    """Emit the two DISJOINT content-free shareable markers:

    - chat-side: this conversation turn — turn-level fields plus the
      per-hop ReAct trace (one entry per LLM call this turn fired,
      from ``ctx.hops_diag``), keyed by the CONVERSATION perma-id;
    - run-side: the bound corpus run's static structure (record counts,
      embed dim, size histograms, stages), written ONCE per RUN
      perma-id (idempotent — never re-appended per turn).

    No field appears in both; the chat file references the corpus only
    by the run perma-id, so nothing is duplicated. Strictly
    best-effort: any failure here must never break the chat turn — but
    a content-free violation inside ``shareable.emit`` is a loud crash
    *inside this guarded scope*, not a silent leak. The perma-id is
    read through the ``resolve_perma_id`` seam (consumed verbatim).
    """
    try:
        calls_path = _telemetry_dir() / "llm-calls.jsonl"
        llm_block = shareable_markers.build_llm_calls_block(
            calls_path, calls_baseline
        )

        chat_pid = shareable.resolve_perma_id(
            str(_CONVO_DIR) if _CONVO_DIR is not None else None
        )
        if chat_pid is not None:
            chat_marker = shareable_markers.build_chat_marker(
                turn_index=turn_index,
                # 16-hex session id minted once per host process at
                # ``_start_session``. Surfaced on every chat marker so
                # a reader can tell "same conversation, new host
                # process" apart from missing data — the host persists
                # across Stop / rebinds now, but app relaunches still
                # reset ``turn_index`` per process.
                session_id=_SESSION_ID or "",
                lookup_fired=lookup_fired,
                hops_diag=hops_diag,
                llm_calls=llm_block,
                # ``store_bound`` is the authoritative skip-reason
                # signal: a legacy bindable run with no resolvable
                # 4-letter perma-id still has ``_SESSION_STORE_PATH``
                # set and retrieval runs cleanly — but its perma-id
                # ``bound_run`` resolves to None. Branching the skip-
                # reason on the binding (not the perma-id) avoids a
                # falsely-labelled ``no_bound_run`` for legacy runs.
                store_bound=store_bound,
                bound_run=_SESSION_BOUND_RUN_PID,
                store_stats=store_stats,
                history_turn_count=history_turn_count,
                resources_emitted_count=resources_emitted_count,
            )
            shareable.emit(shareable.Stream.CHAT, chat_pid, chat_marker)

        # The run/corpus file for a bound (completed) run is stable, so
        # the `_RUN_EMITTED` process-set caps this to one emit per run
        # perma-id per process — skip the per-turn store-open + rebuild
        # entirely once emitted. (emit() for the RUN stream is now
        # latest-wins/overwrite, driven by run wind-down events; this
        # guard is what keeps the chat path from re-dumping per turn.)
        run_dir = _run_dir_of(_SESSION_STORE_PATH)
        run_pid = shareable.resolve_perma_id(run_dir)
        if run_pid is not None and run_pid not in _RUN_EMITTED:
            _RUN_EMITTED.add(run_pid)
            store_cm = (
                open_store(_SESSION_STORE_PATH)
                if _SESSION_STORE_PATH is not None
                else None
            )
            try:
                store = store_cm.__enter__() if store_cm is not None else None
                run_marker = shareable_markers.build_run_marker(
                    store=store,
                    run_dir=run_dir,
                )
            finally:
                if store_cm is not None:
                    store_cm.__exit__(None, None, None)
            shareable.emit(shareable.Stream.RUN, run_pid, run_marker)
    except shareable.ContentFreeViolation:
        # By construction unreachable from the typed builders. If it
        # ever fires it is a real leak attempt — re-raise so it is
        # caught loudly in the per-turn handler, never written.
        raise
    except Exception:
        # Any other failure (disk, missing dir, telemetry race) is
        # non-fatal: shareable diagnostics are an aid, not the turn.
        pass


def _emit_tool_dispatch_records(hops_diag: list[dict]) -> None:
    """Record each tool dispatch this turn as its OWN row in the
    conversation's ``llm-calls.jsonl`` (#1185).

    A chat job's Details modal renders that jsonl through the SAME per-call
    table pipeline jobs use (an LLM call is one kind of task — #1064 — so a
    tool dispatch is just another task-row). This surfaces what the tools
    did beside the LLM calls, using the diagnostics ``chatbot_dispatch``
    already computes (content-free numerics: junk_dropped / degenerate /
    tied / union_size for retrieval; result count + failure reason for web).
    A web dispatch that failed soft records ``success=false`` with its
    reason, so a MISSING-KEY degrade reads distinctly from a genuine empty
    result set — the case a bare "0 results" hid before.

    Reuses the standalone begin/finalize bracket (the embeddings stage's
    pattern); runs AFTER ``_emit_shareable_markers`` so the marker's
    baseline-counted llm-calls block is unperturbed. Best-effort: a
    telemetry hiccup must never break or alter the chat turn.
    """
    for hop in hops_diag or ():
        is_web = "web_results" in hop or "web_error" in hop
        is_retrieval = "per_lookup" in hop or "union_size" in hop
        if not (is_web or is_retrieval):
            continue  # a hop that didn't dispatch (invalid / no-corpus skip)
        try:
            if is_web:
                reason = hop.get("web_error")
                success = reason is None
                stage = "web_search"
                diag = {
                    "tool": "web_search",
                    "web_results": hop.get("web_results"),
                    "web_count_requested": hop.get("web_count_requested"),
                    "web_query_char_len": hop.get("web_query_char_len"),
                    "web_error": reason,
                }
                error = None if success else {
                    "class": reason,
                    "message": f"web search failed soft: {reason}",
                }
            else:
                success = True
                stage = "retrieval"
                error = None
                diag = {
                    "tool": "retrieval",
                    "lookups": hop.get("lookups"),
                    "distinct_queries": hop.get("distinct_queries"),
                    "union_size": hop.get("union_size"),
                    "junk_dropped": hop.get("junk_dropped"),
                    "degenerate_dropped": hop.get("degenerate_dropped"),
                    "tied_dropped": hop.get("tied_dropped"),
                    "per_lookup": hop.get("per_lookup"),
                }
            dur = hop.get("dispatch_latency_ms")
            call_id = begin_stat_record(
                stage, "tool", "",
                request_extras={"chat_diag": diag},
                session_id=_SESSION_ID,
            )
            finalize_stat_record(
                call_id, success, int(dur) if dur is not None else 0, error,
            )
        except Exception:
            continue


def _resolve_chatbot_mode(cfg: dict) -> Mode:
    """The provider Mode this chat session runs in.

    LOCAL when the user picked the on-device Ollama/MLX mode; otherwise
    the attested cloud path (Mode.TEE). Read from config.json ``mode``
    — the single source the pipeline runner and this sidecar both agree
    on, and the SAME source slice A's embedding dispatch reads, so a
    turn's query embed and its chat calls never split across providers.

    Binary by design: only ``local`` forks; tee (and an unset /
    unreadable config) keep the attested cloud chatbot. TEE is the
    fail-safe default so a missing/garbled config never silently
    downgrades a cloud user onto a local model that may not be
    installed.
    """
    mode = str(cfg.get("mode") or "").strip().lower()
    return Mode.LOCAL if mode == Mode.LOCAL.value else Mode.TEE


def _chat_call_kwargs(mode: Mode, chatbot: dict) -> dict:
    """Model + provider kwargs for the per-turn ``complete()`` calls
    inside the ReAct loop.

    Cloud: the configured chatbot model (glm-5-2 by default) — the
    kernel chat spec pins the model, so no per-call force is needed.

    LOCAL: the local chat model (``qwen3.5:9b`` or the configured
    ``local_mlx_model``, resolved via ``model_specs.local_model_id``) on ``Mode.LOCAL``, running on the existing
    GPU-accelerated local path. Reasoning stays config-driven for both.

    The returned dict is splatted into every ``tracked_complete`` call
    by ``chatbot_turn.run`` via ``TurnContext.complete_kwargs``, so the
    decision call, every grounded hop, and the forced-final call all
    route through the same provider/model — never split modes mid-turn.
    """
    if mode == Mode.LOCAL:
        return {"model": local_model_id(), "mode": Mode.LOCAL}
    return {"model": chatbot["model"], "mode": Mode.TEE}


def _run(query: str, history: list[dict], cancel_token=None,
         convo_turn_id: int | None = None) -> int:
    """Drive one conversational turn. Thin I/O wrapper around
    ``chatbot_turn.run`` — builds the per-turn context from session
    state, delegates the LLM loop body, then emits the turn's terminal
    events (shareable markers + ``chatbot_done``). Returns 0, or raises
    ``RunCancelled`` (out of ``run_chat_turn``) when ``cancel_token``
    was fired mid-turn — the caller then emits NOTHING (a Stop is not a
    completion and not an error).
    """
    # Wire telemetry on the first turn (lazily mints the default session
    # dir when the caller set no conversation dir). Idempotent per process.
    _wire_call_stats()
    _TURN_COUNTER[0] += 1
    _turn_index = _TURN_COUNTER[0]
    # Open a YAML telemetry turn so every LLM call this turn fires lands
    # in one ``calls:`` block in llm-payloads.yaml. Flushed in the
    # finally below so a mid-turn crash still writes what it had.
    begin_payloads_yaml_turn(_turn_index, _SESSION_ID)
    _calls_baseline = shareable_markers.llm_calls_baseline(
        _telemetry_dir() / "llm-calls.jsonl"
    )

    cfg = _read_app_config()
    chatbot = resolve_chatbot_from_config(cfg)
    # Dispatch this whole turn through the user's actual mode (LOCAL
    # vs the attested cloud path) instead of the historical hardcoded
    # Mode.TEE inside chatbot_turn.run. One resolution per turn is
    # applied uniformly to every ReAct hop's complete() call AND to
    # the dispatch() retrieval call so they never split modes mid-turn.
    _mode = _resolve_chatbot_mode(cfg)
    _call_kwargs = _chat_call_kwargs(_mode, chatbot)

    # Carryover-seed: the most recent assistant turn that grounded
    # something seeds this turn's accumulator at brackets ``[1..K]``,
    # so the user can follow up with "tell me more about [3]" and the
    # bracket resolves to the same record they just clicked. Empty
    # when nothing in the recent window cited anything; the loop then
    # starts from a fresh acc and the model must look up to ground.
    _seed_records = seed_records_for(
        _SESSION_STORE_PATH, carryover_refs(history, _SESSION_BOUND_RUN),
    )

    ctx = TurnContext(
        query=query,
        history=history,
        turn_index=_turn_index,
        session_id=_SESSION_ID,
        store_path=_SESSION_STORE_PATH,
        bound_run=_SESSION_BOUND_RUN,
        chatbot_config=chatbot,
        # Per-mode model + provider kwargs the ReAct loop splats into
        # every ``tracked_complete`` call — see _chat_call_kwargs.
        complete_kwargs=_call_kwargs,
        # Plain provider mode the loop threads into the dispatch() call
        # for retrieval (the query embed inside dispatch already routes
        # by mode via slice A's embed chokepoint).
        mode=_mode,
        tracked_complete=_tracked_complete,
        emit=_emit,
        seed_records=_seed_records,
        # Audit trail: one content-light record per dispatched tool
        # call. The loop body invokes this after each dispatch so the
        # sidecar writes ``tool-calls.jsonl`` without the loop knowing
        # about that I/O concern.
        on_tool_call=lambda call, n: _append_tool_audit(
            audit_record(call, result_count=n),
        ),
    )
    # The kernel chat path runs the SAME ReAct loop (chatbot_turn.run) but
    # routes each hop's LLM call through the kernel (ChatPhase), with the
    # KernelTelemetryHook reproducing the per-call llm-calls.jsonl records AND
    # the _capture_payload dev-tab prompt/response capture (the hook's
    # payload_sink).
    # THE env, built by the host (the chat runner) job-agnostically: all
    # phases and specs registered. caching=False is the chat privacy line —
    # nothing chat-derived (turns, query embeds) touches the disk cache.
    # Held in a local so the after-response chat-ingest reuses the SAME env
    # (same mode, same caching=False) to embed the turn.
    _exec_env = _build_chat_env(_mode)
    try:
        from engine.jobs.chat_job_driver import run_chat_turn
        result = run_chat_turn(
            ctx, _mode, execution_env=_exec_env, cancel_token=cancel_token)
    finally:
        flush_payloads_yaml()

    # Terminal markers + done event. ``lookup_fired`` is True iff any
    # hop dispatched OR the #780 no-corpus refuse path fired (the
    # shareable marker shows the lookup intent for legibility even
    # though no records came back). ``refused`` short-circuits the
    # resources branch to pure-conversation shape (``resources=null,
    # run=null``) so the UI doesn't render the "no matching resources"
    # empty state alongside the deterministic refusal text — an
    # empty-query turn or pure-conversation turn still pass through
    # with ``lookup_fired=False``.
    # ``resources`` gates on whether there are records to render (carryover
    # seed OR fresh retrieval), not on whether a fresh lookup fired this
    # turn — see ``resources_for_emit``. Shared with the chat eval so the
    # bottom-panel decision can't drift between the live surface and the
    # eval's contract. Built before the markers emit so its count can be
    # stamped (resources_emitted_count) — the cited subset is what the UI
    # shows, not the dense top-k pool.
    resources = resources_for_emit(
        result.answer, result.retrieved,
        refused=result.refused, lookup_fired=result.lookup_fired,
    )
    _emit_shareable_markers(
        turn_index=_turn_index,
        lookup_fired=result.lookup_fired,
        hops_diag=ctx.hops_diag,
        calls_baseline=_calls_baseline,
        store_bound=_SESSION_STORE_PATH is not None,
        store_stats=result.store_stats,
        history_turn_count=(
            len(history) if isinstance(history, list) else 0
        ),
        resources_emitted_count=len(resources) if resources else 0,
    )
    # #1185: also log each tool dispatch as its own row in the calls
    # jsonl so the chat job's Details modal shows tool activity beside
    # the LLM calls. After the markers so the baseline-counted marker
    # block isn't perturbed; best-effort inside the helper.
    _emit_tool_dispatch_records(ctx.hops_diag)
    if result.refused:
        # #780 no-corpus carve-out: don't pin a run (there is none to
        # pin against). The shareable marker already encodes the lookup
        # intent via the hops trace + ``retrieve_skipped_reason=no_bound_run``.
        # ``refused=true`` lets the UI mark the persisted turn so its
        # assistant content is excluded from the history fed into the
        # next turn — without that, the deterministic refusal chunk
        # round-trips back through the prompt and teaches the model to
        # parrot it as prose on subsequent turns even after a corpus
        # is bound. ``selection`` still says whether the (empty) source was
        # picked by hand, so reopening the conversation restores the default
        # rather than whatever another conversation picked since.
        _emit("chatbot_done", resources=None, run=None, refused=True,
              selection=_SESSION_BOUND_SELECTION)
        return 0
    _emit(
        "chatbot_done",
        resources=resources,
        run=_SESSION_BOUND_RUN,
        selection=_SESSION_BOUND_SELECTION,
    )
    # After-every-response ingest (#1181): the just-finished turn becomes
    # retrievable vault content. Runs AFTER chatbot_done so it never delays
    # the reply, and fully fenced — a chat-ingest failure must never break
    # the chat. The same shared seam serves app and CLI, so both ingest
    # identically (no drift).
    _ingest_answered_turn(ctx, _mode, _exec_env, query, result, resources,
                          convo_turn_id)
    return 0


# ── In-process chat Stop (#1177) ─────────────────────────────────────────────
# One cooperative CancelToken per chat turn, registered AT ENQUEUE time on
# the read loop (not at serve time) so a `chat_cancel` frame can reach a
# turn still queued behind another — it is marked dead at the gate and
# never runs. The read loop fires the token; the serial chat worker binds
# it to the turn's kernel CancellationManager for the duration of the run
# (`run_chat_turn` → `bound_to`), so a fire aborts the live generation:
# TEE's stream closes, the mlx owner's per-token poll stops it in place —
# the SAME strong-cancel chain hosted jobs use (engine.job_cancel).
_TURN_CANCEL_LOCK = threading.Lock()
_TURN_CANCEL: dict = {}  # turn_id -> CancelToken, queued or in-flight


def _register_turn_cancel(turn_id: int | None):
    """Mint + register the turn's CancelToken (None turn_id — the argv
    one-shot path — is uncancellable: there is no Stop surface)."""
    if turn_id is None:
        return None
    from engine.job_cancel import CancelToken
    token = CancelToken()
    with _TURN_CANCEL_LOCK:
        _TURN_CANCEL[turn_id] = token
    return token


def _handle_chat_cancel(turn_id: int) -> None:
    """Fire the identified turn's CancelToken — the in-process chat Stop.
    A stale id (turn already finished, or never existed) is a logged
    no-op: the Stop raced the turn's natural completion and there is
    nothing left to stop."""
    with _TURN_CANCEL_LOCK:
        token = _TURN_CANCEL.get(turn_id)
    if token is None:
        sys.stderr.write(
            f"engine.host: chat_cancel for unknown/finished turn "
            f"{turn_id} — no-op\n"
        )
        sys.stderr.flush()
        return
    token.request("cancelled")


def _ingest_answered_turn(ctx, mode, exec_env, query, result, resources,
                          convo_turn_id=None) -> None:
    """Embed + persist the just-finished turn into the bound vault, keyed
    by ``chat:<cid>``. Reuses the turn's own EMBEDDINGS work (same env,
    ``caching=False``) so chat content never touches the disk cache and
    the write target follows the session's resolved store roots (a
    CLI-session / test chat lands in its relocated vault, never prod)."""
    # Conversation scope comes from the rebind-frame-set ``_CONVO_DIR``
    # (#1177), NOT a spawn-time env var — a conversation switch re-sets it
    # in-process, so the ingest always targets the ACTIVE conversation.
    convo_dir = _CONVO_DIR
    if convo_dir is None:
        return  # unscoped (ad-hoc / test) turn — no conversation to ingest
    # Only ingest once an actual message came back from the LLM. A turn
    # that produced no answer (empty generation, tool-only hop that never
    # finalized) has nothing to embed; its question rolls into the next
    # answered turn's payload on that turn's ingest (via the transcript).
    if not (isinstance(result.answer, str) and result.answer.strip()):
        return
    try:
        from engine.chat_turn_ingest import ingest_turn
        from engine.jobs.chat_job import ChatJob
        embed_fn = ChatJob(ctx, mode).bind_query_embed(exec_env)
        ingest_turn(
            convo_dir,
            query=query,
            answer=result.answer,
            resources=resources,
            embed_fn=embed_fn,
            now_ms=int(time.time() * 1000),
            turn_id=convo_turn_id,
        )
    except Exception:  # noqa: BLE001 — ingest must never break the chat
        traceback.print_exc(file=sys.stderr)


def _serve_one(query: str, history: list[dict], turn_id: int | None,
               convo_turn_id: int | None = None) -> None:
    """Run exactly one turn, fenced by ``turn_id``. A handled exception
    is surfaced in-band as ``chatbot_error`` and the process stays alive
    for the next turn — a recoverable per-turn failure must not throw
    away the warm attested client (that defeats P1). A user Stop
    (``chat_cancel`` frame) unwinds the turn SILENTLY — no done, no
    error: the shell already emitted ``chatbot_stopped`` and keeps the
    partial answer. Only stdin-EOF ends the process."""
    from engine.job_cancel import RunCancelled

    with _TURN_CANCEL_LOCK:
        token = _TURN_CANCEL.get(turn_id) if turn_id is not None else None
    try:
        if token is not None and token.cancelled:
            # Cancelled while still queued behind an earlier turn —
            # skip entirely: no provider call, no events.
            return
        _set_turn(turn_id)
        # Cross-reference into the session's app.log so a reader scanning
        # session events can jump to this turn's per-convo logs. Convo
        # dir's basename is the convo id (ISO-Z + 4-letter sid).
        try:
            from engine.common.session import session_log
            _convo_id = _CONVO_DIR.name if _CONVO_DIR else "<unscoped>"
            session_log(f"chat turn {turn_id} sent: {_convo_id}")
        except Exception:
            pass
        try:
            _run(query, history, cancel_token=token,
                 convo_turn_id=convo_turn_id)
        except RunCancelled:
            # User Stop landed mid-turn: the generation was aborted in
            # place (host + hosted jobs untouched). Silent by contract.
            pass
        except Exception as e:  # noqa: BLE001 — surface any failure to the UI
            _emit("chatbot_error", message=f"{type(e).__name__}: {e}")
            # Trace to stderr so the Rust side can capture it for app.log;
            # the UI only sees the short message.
            traceback.print_exc(file=sys.stderr)
    finally:
        if turn_id is not None:
            with _TURN_CANCEL_LOCK:
                _TURN_CANCEL.pop(turn_id, None)


# One prewarm at a time. Entering local mode (or a sidecar coming up in
# local mode) can fire the prewarm more than once; the model load is
# cached and a re-warm just re-prefills the preamble against an already-
# warm cache, but there is no point running two at once. A non-blocking
# acquire means a duplicate trigger is dropped rather than queued.
_PREWARM_LOCK = threading.Lock()


def _plog(msg: str) -> None:
    """One tagged diagnostic line to stderr — drained by Rust into app.log at
    ``warn!``. Tagged ``[prewarm]`` so a whole session's warm lifecycle is
    greppable after the fact: every sidecar (re)spawn, each warm's
    start/skip-reason/done+elapsed, and whether the model AND the KV cache
    actually loaded. This observability is deliberate: #1060's first cut was
    silent, so a warm that was never triggered, bailed on a gate, or got
    discarded by a sidecar respawn looked identical to one that worked — the
    exact ambiguity that made a slow first message impossible to diagnose."""
    try:
        sys.stderr.write(f"[prewarm] {msg}\n")
        sys.stderr.flush()
    except Exception:
        pass


# One warm per sidecar SESSION (human): entering local mode repeatedly must
# not re-warm — the model + preamble KV persist for the process's life, so a
# second warm is wasted work. Set once a warm SUCCEEDS; a failed warm leaves it
# clear so a later trigger can retry.
_WARMED_ONCE = threading.Event()


def _run_attest(frame: dict) -> None:
    """Run ONE attestation verification in-process (#1064) and emit the result
    correlated by ``attest_id``. Replaces the former per-verify python
    subprocess: attestation now runs on the ONE host, so its job record lands in
    ``jobs/`` (this process has the app env) and the app stops spawning a fresh
    process per verify.

    Fail-closed preserved: any construct/fetch failure surfaces as an
    ``ok: false`` result, never raised. The transport/enclave verify is
    byte-unchanged — ``attest_and_record`` wraps the identical
    ``attest_tinfoil_pipeline``; this only gates by provider (mirroring the old
    Rust script) and ships the result back over the frame channel."""
    import time as _time

    attest_id = frame.get("attest_id")
    provider = frame.get("provider") or "tinfoil"
    model = frame.get("model") or ""
    try:
        if provider == "tinfoil":
            from engine.attestation_view import attest_and_record

            result: dict = attest_and_record()
        else:
            result = {
                "provider": provider, "model": model, "ok": False,
                "fingerprint": None,
                "error": f"unsupported provider for attestation: {provider}",
                "ts": _time.time(), "transient": False, "constituents": [],
            }
    except Exception as e:  # noqa: BLE001 — fail closed, never raise
        result = {
            "provider": provider, "model": model, "ok": False,
            "fingerprint": None,
            "error": f"attestation error: {type(e).__name__}: {e}",
            "ts": _time.time(), "transient": False, "constituents": [],
        }
    _emit("attestation_result", attest_id=attest_id, result=result)


def _launch_attest(frame: dict) -> None:
    """Run the attest off the request loop so a slow network verify never
    blocks chat turns, jobs, or the loop; the result is correlated by
    ``attest_id`` so concurrent verifies can't be confused."""
    if _cli_spawned():
        # Attestation is an app-only concern (the CLI never sends attest
        # frames; this is belt-and-suspenders). Report unsupported rather
        # than silently swallowing, so a stray frame is visible.
        _emit("attestation_result", attest_id=frame.get("attest_id"),
              result={"error": "attestation not run in CLI-spawned sidecar"})
        return
    threading.Thread(
        target=_run_attest, args=(frame,), name="chatbot-attest", daemon=True
    ).start()


def _start_warmup_record():
    """Open a ``local-cache-warmup`` job record (#1064) so the prewarm shows
    in the unified jobs list (model-warmup + cache-prefill tasks). Best-effort:
    a record failure must never break the advisory warm — returns ``None`` on
    any error and the caller null-guards ``.finish``."""
    try:
        from engine import job_records
        from engine.jobs.local_cache_warmup_job import LocalCacheWarmupJob

        job = LocalCacheWarmupJob()
        return job_records.start(
            job.STORE_DIR,
            job.JOB_TYPE,
            job.name().value,
            [p.value for p in job.phase_names()],
            mode="local",
            task_details=job.phase_details(),
            retain=job.RECORD_RETENTION,
        )
    except Exception:  # noqa: BLE001 — recording is advisory, never fatal
        return None


def _prewarm_local_chat() -> None:
    """Prewarm the LOCAL chat prefill cache (issue #1060).

    Runs the static system+tools preamble through the MLX generation
    owner once so the resident model is loaded AND the shared chat
    ``PromptCacheState`` is warm before the user's first message — closing
    the cold-first-message gap #1057 left (it only warms within a session,
    after message 1). LOCAL/MLX only:

      * TEE has no in-process residency or prefill cache to warm.
      * The Ollama backend's daemon owns residency (loads on first call,
        keep-alive holds it) and exposes no in-process prefix cache, so
        there is nothing here to prewarm.

    The preamble is built through the REAL first-turn builder
    (``build_chat_prompt`` with an empty message, no history, and the
    session's resolved web_search flag + today's date) so the prewarmed
    prefix is byte-identical — persona + tool protocol + date line — to
    what the first real ``decision`` turn constructs, up to the
    diverging user query. That is what makes turn 1 a genuine cache HIT (``cached_tokens``
    covering the whole preamble), not merely a preloaded model: the common-
    prefix trim reuses this KV and prefills only the query/CONTEXT tail.
    Sharing the builder (rather than hand-assembling the messages) means the
    prewarm prefix can never drift from the real prefix. Preempt + never-
    worse are properties of the generation owner (see
    ``mlx_provider.prewarm_chat_prefix``).

    Runs under a non-blocking lock so a duplicate trigger is dropped, not
    queued. Best-effort: any failure is swallowed (traced to stderr) and
    the first turn pays the cold cost exactly as it would have anyway.

    No Tinfoil attestation runs here — LOCAL has no attestation surface, so
    this is NOT an attest call site (attestation stays at the three
    sanctioned app-side sites only).
    """
    if not _PREWARM_LOCK.acquire(blocking=False):
        _plog("skip: another warm already in flight")
        return  # a prewarm is already in flight — drop this duplicate
    t0 = time.monotonic()
    try:
        _prewarm_cfg = _read_app_config()
        mode = _resolve_chatbot_mode(_prewarm_cfg)
        if mode != Mode.LOCAL:
            _plog(f"skip: mode={mode.value}, not local")
            return
        backend = local_backend()
        if backend != "mlx":
            _plog(f"skip: backend={backend}, not mlx (no in-process cache)")
            return
        if _WARMED_ONCE.is_set():
            # Already warmed this session — re-entering local mode does not
            # re-warm (the model + preamble KV persist for the process life).
            _plog("skip: already warmed this session")
            return
        from engine.chatbot import build_chat_prompt
        from engine.mlx_provider import prewarm_chat_prefix

        model_id = local_model_id()
        _plog(f"start: model={model_id} (load-if-cold + preamble prefill)")
        # Represent this warm as a job in the unified jobs list (#1064) — a
        # local-cache-warmup record with model-warmup + cache-prefill tasks.
        rec = _start_warmup_record()
        # The REAL first-turn builder with an empty query + no history,
        # threaded with the SAME per-session knobs a real turn resolves
        # (the web_search persona variant and today's date suffix): the
        # system message is byte-identical to the first decision turn's,
        # so the common-prefix trim reuses the whole preamble KV. Any
        # restored history a real turn carries sits AFTER this system
        # message, so its system KV is reused regardless. Sole caveat:
        # a warm that straddles midnight diverges at the trailing date
        # line — the prefix up to it still reuses.
        _prewarm_chatbot = resolve_chatbot_from_config(_prewarm_cfg)
        try:
            prewarm_chat_prefix(model_id, build_chat_prompt(
                "", None,
                web_search=bool(_prewarm_chatbot.get("web_search")),
                today=time.strftime("%Y-%m-%d"),
            ))
        except Exception:
            if rec:
                rec.finish(False)
            raise
        if rec:
            rec.finish(True)
        _WARMED_ONCE.set()  # one warm per session — later triggers no-op
        _plog(f"done in {time.monotonic() - t0:.1f}s")
    except Exception:  # noqa: BLE001 — warmup is advisory, never fatal
        _plog(f"FAILED after {time.monotonic() - t0:.1f}s (traceback follows)")
        traceback.print_exc(file=sys.stderr)
    finally:
        _PREWARM_LOCK.release()


def _cli_spawned() -> bool:
    """Whether this sidecar was spawned by the ``basevault`` CLI (which sets
    ``BASEVAULT_CHATBOT_CLI``). Prewarm and attestation are app-only concerns —
    the CLI must trigger neither — so both launch points gate on this."""
    return os.environ.get("BASEVAULT_CHATBOT_CLI", "").strip() == "1"


def _launch_prewarm() -> None:
    """Kick ``_prewarm_local_chat`` on a daemon thread so warming never
    blocks the request loop (the prewarm frame handler) or an in-flight
    turn (the spawn-time warm). The thread does its own LOCAL/MLX gating
    and its own dedupe, so callers just fire-and-forget."""
    if _cli_spawned():
        _plog("skip: prewarm suppressed (CLI-spawned sidecar)")
        return
    threading.Thread(
        target=_prewarm_local_chat, name="chatbot-prewarm", daemon=True
    ).start()


def _warm_local_model() -> None:
    """Best-effort warm of the LOCAL chat path before the first turn.

    For the MLX backend, kick a background prewarm (issue #1060): load the
    resident weights AND warm the static-preamble KV cache off the request
    loop. For Ollama the daemon owns residency and exposes no in-process
    cache, so ``_prewarm_local_chat`` no-ops. Non-blocking so a sidecar
    coming up in local mode starts serving turns immediately while the
    warm runs behind it.
    """
    _plog("spawn-time local warm dispatched (sidecar came up in local mode)")
    _launch_prewarm()


def _warm_client() -> None:
    """Warm the per-process inference path before the first request so
    its cost overlaps the user's compose/think time. Mode-aware: LOCAL
    warms the local model (``_warm_local_model``); the attested cloud
    path constructs the TinfoilAI client as before.

    Construct the attested TinfoilAI singleton now, before the first
    request, so its cost overlaps the user's compose/think time instead
    of blocking their first message.

    Constructing the client *is* the per-request attestation: the
    `TinfoilAI()` ctor (in the kernel `TinfoilProvider`) runs the full
    cryptographic enclave verification + sigstore TUF refresh and pins
    the transport — there is no separate per-model attest step to
    pre-run, because every subsequent `complete()` rides the already-
    attested, pinned client intrinsically. This call therefore just
    moves the one unavoidable client construction off the user's first
    turn; it does NOT itself perform a supplementary attest pass (that
    lives only at the three sanctioned app-side call sites).

    This is what makes the eager-re-warm work: Rust re-spawns a fresh
    persistent sidecar the instant the user hits Stop, and by the time
    they finish typing the next message this process already holds a
    constructed, attested client. Best-effort: any failure here
    (offline / no key / transient verification blip) is swallowed —
    the first real turn's ``complete()`` re-builds the client and
    surfaces the same error in-band via ``chatbot_error``, exactly as
    before. The persistent loop must never crash on a startup blip; on
    failure the singleton stays unbuilt and the first turn pays the
    construction cost as it would have anyway.

    ATTESTATION DISCIPLINE: this only warms the SDK client the sidecar
    must build regardless — it is not an attest call site. Real per-
    request attestation is intrinsic to that client. The supplementary
    cross-check + audit log + UI exposure run from exactly three
    sanctioned points and nowhere else: app startup verify, the
    Settings re-check control, and the hourly background timer. Do NOT
    add an attest call here or in per-turn / per-call / inference code.
    """
    if _resolve_chatbot_mode(_read_app_config()) == Mode.LOCAL:
        _warm_local_model()
        return
    try:
        from kernel.tinfoil_provider import TinfoilProvider

        # Constructing the kernel provider kicks off its background client
        # warm (the TinfoilAI ctor: enclave verify + sigstore TUF refresh +
        # TLS pin), so the first turn's inference rides an already-attested,
        # pinned client. The provider holds the client as a process
        # singleton, so the throwaway instance here warms the same client
        # the real chat inference uses.
        TinfoilProvider()
    except Exception:  # noqa: BLE001 — warmup is advisory, never fatal
        traceback.print_exc(file=sys.stderr)


_JOB_HOST = None


def _job_host():
    """The one in-process JobHost (#1043), lazily built on first job."""
    global _JOB_HOST
    if _JOB_HOST is None:
        from engine.job_host import JobHost
        _JOB_HOST = JobHost(_emit)
    return _JOB_HOST


# ── Chat-turn worker (#1043 follow-up) ───────────────────────────────────────
# Chat turns run on a dedicated SERIAL worker thread, not inline on the stdin
# read loop, so the loop stays free to READ and dispatch `job` / `job_cancel`
# frames DURING a multi-minute chat turn. Without this, a pause/cancel (or a
# newly submitted job) waited out the whole chat turn — the single-threaded
# loop was blocked in `_serve_one`, so it couldn't even read the frame. This
# is what makes cooperative cancel responsive while a chat turn is streaming.
# `run_available` rides the SAME queue so its ordering w.r.t. turns is
# preserved (a bind pushed after a turn still takes effect after that turn —
# the documented single-threaded contract); jobs are dispatched inline on the
# read loop (immediate), never queued behind chat.
_CHAT_QUEUE: "queue.Queue" = queue.Queue()


def _chat_worker() -> None:
    while True:
        item = _CHAT_QUEUE.get()
        if item is None:  # shutdown sentinel
            return
        kind, payload = item
        try:
            if kind == "turn":
                _serve_one(*payload)
            elif kind == "run_available":
                _handle_run_available(payload)
            elif kind == "rebind":
                _handle_rebind(payload)
        except (Exception, SystemExit):
            # A turn / bind failure must never kill the worker — the next
            # queued item still runs (_serve_one reports its own UI errors).
            # SystemExit is caught too: it's BaseException, so a stray
            # sys.exit() deep in turn code would otherwise escape this guard
            # and silently kill the daemon worker, wedging every later turn
            # (queued, never served). Genuine shutdown is the None sentinel,
            # not an exception; KeyboardInterrupt still propagates.
            traceback.print_exc(file=sys.stderr)


def main() -> int:
    # SIGUSR2 → dump every thread's Python stack to stderr. The sidecar
    # hosts concurrent generation (chat + pipeline share one resident
    # model); when something wedges silently, `kill -USR2 <pid>` turns an
    # evening of native-stack archaeology into one signal.
    import faulthandler
    import signal
    try:
        faulthandler.register(signal.SIGUSR2, all_threads=True)
    except (OSError, ValueError, io.UnsupportedOperation):
        pass  # no real stderr (tests, exotic spawns) — debugging aid only

    # Wire per-call telemetry. With a conversation dir set (the app path)
    # this wires now so the session_start marker lands in it; unscoped, it
    # defers to the first turn so a never-chatting sidecar mints no session.
    _wire_call_stats(defer_if_unscoped=True)

    # One line per sidecar PROCESS start. Grepping ``[prewarm] engine host
    # started`` across a session's app.log counts respawns directly — the
    # signal that revealed the local model + warmed cache were being
    # discarded on every conversation/corpus/Stop respawn (#1060 follow-up).
    _plog(f"engine host started pid={os.getpid()} agent={os.environ.get('BASEVAULT_AGENT', '')}")

    # Settle orphaned RUNNING ledger rows before hosting any job: the
    # process that ran them is gone, so a still-"RUNNING" row is stale.
    # A paused ingestion left stuck at RUNNING otherwise holds the
    # consolidation gate open forever (should_consolidate sees an open
    # ingestion on a set member). Best-effort — a reconcile failure must
    # never keep the sidecar from starting.
    try:
        from engine.job_reconcile import reconcile_orphaned_jobs
        _applied = reconcile_orphaned_jobs()
        if _applied:
            _plog(f"reconciled {len(_applied)} orphaned job(s): "
                  f"{[(j, s.value) for j, s in _applied]}")
    except Exception as _e:  # pragma: no cover - defensive
        _plog(f"job reconcile failed (non-fatal): {_e}")

    # Persistent request loop. The attested TinfoilAI client is a
    # per-process singleton; keeping this process alive across turns is
    # exactly what amortizes its ~2 s construction (paid once per
    # process, not once per message). The ad-hoc argv path (no stdin)
    # is a single-shot turn and exits; the framed stdin path warms the
    # client up front, then loops until Rust drops the pipe (EOF on app
    # exit or before a re-spawn) — a clean shutdown, return 0.
    if sys.stdin.isatty():
        req = _read_one_request()
        if req is not None and req[0] == "turn":
            # One-shot = a one-turn session: same demarcation contract.
            # The argv path only produces turn frames; a run_available
            # frame here would be a misconfiguration, ignore.
            _start_session()
            _serve_one(*req[1])
        return 0
    _warm_client()
    # A session = this process's lifetime: mint the session id, resolve
    # the bound run once, emit the single session_start marker + the
    # chatbot_bound UI event — all before the first request.
    _start_session()
    # Chat turns run on this serial worker; the read loop below only
    # enqueues them, so it stays responsive to job / job_cancel frames
    # arriving DURING a turn.
    _chat_thread = threading.Thread(
        target=_chat_worker, name="chatbot-turn-worker", daemon=True
    )
    _chat_thread.start()
    try:
        while True:
            req = _read_one_request()
            if req is None:
                return 0
            kind, payload = req
            if kind == "turn":
                # Register the turn's CancelToken NOW, on the read loop,
                # so a chat_cancel arriving while this turn is still
                # queued behind an earlier one can already reach it.
                _register_turn_cancel(payload[2])
                _CHAT_QUEUE.put(("turn", payload))
            elif kind == "job":
                # #1043 one-process: jobs execute on the host's worker
                # thread, never on this request loop — a multi-minute job
                # must not block chat turns (and vice versa).
                _job_host().submit(payload)
            elif kind == "job_cancel":
                # Dispatched inline on the read loop (NOT queued behind
                # chat) so a pause/cancel fires immediately even while a
                # chat turn is streaming. payload = (cid, reason) — the
                # reason drives the token → ledger state (paused vs
                # cancelled) and the stages-new overlay fate.
                _job_host().cancel(*payload)
            elif kind == "chat_cancel":
                # In-process chat Stop (#1177) — the chat mirror of
                # job_cancel, dispatched inline for the same reason: it
                # must land WHILE the turn streams. Fires the turn's
                # CancelToken; the bound kernel CancellationManager
                # aborts the live generation in place. The host — and
                # every job it hosts — keeps running.
                _handle_chat_cancel(payload)
            elif kind == "rebind":
                # In-process corpus/convo rebind (#1177). Rides the chat
                # worker queue so it stays ordered w.r.t. turns (same
                # contract as run_available): a switch sent after a turn
                # takes effect after that turn.
                _CHAT_QUEUE.put(("rebind", payload))
            elif kind == "prewarm":
                # #1060 entered-local-mode push: warm the model + preamble
                # KV cache on a daemon thread. Does not consume a turn slot
                # or advance the turn counter; a real turn arriving mid-
                # prewarm simply interleaves with it via the generation
                # owner (never worse than cold).
                _plog("prewarm frame received from Rust (entered local mode)")
                _launch_prewarm()
            elif kind == "attest":
                # #1064: verify attestation on THIS host (no per-verify
                # subprocess). Runs off the read loop so a slow network
                # verify never blocks chat/jobs; result rides back
                # correlated by attest_id.
                _launch_attest(payload)
            elif kind == "run_available":
                # Out-of-band corpus-binding push from Rust (#780). Rides
                # the chat worker queue so it stays ordered w.r.t. turns —
                # a bind buffered behind an in-flight turn takes effect
                # only after that turn completes (unchanged contract).
                _CHAT_QUEUE.put(("run_available", payload))
            # "noop" → blank / malformed / unknown-kind line; continue.
    finally:
        # Clean shutdown on EOF. First cooperatively cancel in-flight hosted
        # jobs so they unwind to RESUMABLE state instead of being daemon-
        # killed mid-generation at process exit (only if a host was ever
        # built — no job this session means nothing to drain). Then let a
        # chat turn mid-flight finish (its final tokens reach the UI) before
        # the process exits, and stop the worker.
        if _JOB_HOST is not None:
            _JOB_HOST.shutdown()
        _CHAT_QUEUE.put(None)
        _chat_thread.join(timeout=30)


if __name__ == "__main__":
    sys.exit(main())
