"""The job-state ledger: the ONE place a job's lifecycle state lives.

Every job the app runs — pipeline (ingestion-fast / -full / consolidation /
full-pipeline), and eventually the ``job_records``-backed kinds (attestation,
local-cache-warmup) — has exactly one lifecycle state here, mutated through
exactly one setter (:func:`set_job_state`). Readers that used to re-derive
state independently (the consolidation gate off the manifest, the Rust run
list off the run-dir ladder) converge on this so they can no longer drift —
the drift was the bug: a run shown "cancelled" in the UI while the gate
still read it "running" and blocked consolidation forever.

Two synchronized representations, one logical ledger:
  * **durable** — the on-disk manifest (``jobs-manifest.json``); survives a
    crash, readable by any process (the CLI query subprocesses the Rust
    shell spawns, and the sidecar).
  * **live** — a process-local in-memory cache, authoritative inside the
    long-lived sidecar (the process that actually runs the jobs, so it
    knows thread liveness natively rather than guessing from a pid).

Every mutation takes the cross-process file lock, writes the manifest, and
refreshes the cache in the same call, so the two never diverge. This module
moved OUT of ``vault.py`` (vault deals with the fact pool + sets + vector
store, not jobs). Not kernel: ``JobName``/``PhaseName`` are read-only kernel
enums; lifecycle *state* is an app-side concern and lives here.
"""
from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

from engine.common.dates import now_iso_z
from engine.common.fslock import lock_path_for, posix_file_lock

# ── State vocabulary ─────────────────────────────────────────────────────────


class JobState(str, Enum):
    """A job's lifecycle state. Extends the ``job_records`` vocabulary
    (running/pending/completed/failed) with the two the app can drive
    without the runner present: ``cancelled`` (user/app stopped it) and
    ``paused`` (interrupted but resumable). ``str`` base so it JSON-encodes
    to its value and compares to the plain strings the run list renders."""

    PENDING = "pending"        # registered, not yet running
    RUNNING = "running"        # live
    COMPLETED = "completed"    # finished, produced its output
    FAILED = "failed"          # errored out
    CANCELLED = "cancelled"    # stopped by user/app; no resume
    PAUSED = "paused"          # interrupted, resumable


# The only state that means "this job is still in flight" — the sole thing
# that blocks the consolidation gate / counts a member as not-yet-ended.
RUNNING_STATES = frozenset({JobState.PENDING, JobState.RUNNING})
# Reached a final resting state — no resume expected.
TERMINAL_STATES = frozenset(
    {JobState.COMPLETED, JobState.FAILED, JobState.CANCELLED})


def _coerce_state(raw: object, finished_at: object) -> JobState:
    """Map a stored value to a :class:`JobState`. Prefers an explicit
    ``state`` field; falls back to the legacy ``outcome``/``finished_at``
    shape so the pre-existing manifest rows (written before this field
    existed) read correctly without a migration pass."""
    if isinstance(raw, str):
        try:
            return JobState(raw)
        except ValueError:
            pass
    # Legacy rows: outcome in {completed, failed, cancelled} or None-while-open.
    if isinstance(raw, str) and raw:  # unknown non-empty outcome → completed
        return JobState.COMPLETED
    return JobState.RUNNING if finished_at is None else JobState.COMPLETED


# ── Persistence path ─────────────────────────────────────────────────────────

_jobs_lock = threading.Lock()


def _jobs_path() -> Path:
    from engine.common.store_roots import resolve_root
    return resolve_root(
        "BASEVAULT_JOBS_MANIFEST", Path.home() / ".basevault" / "jobs-manifest.json")


# ── Entry ────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class JobEntry:
    job_id: str                   # run dir name under jobs/<type>/
    kind: str                     # "full-pipeline"|"ingestion-fast"|"ingestion-full"|"consolidation"|...
    files: tuple[str, ...]        # files-manifest keys this job covered
    set_id: str | None            # consolidation scope; None for per-file jobs
    started_at: str
    state: JobState = JobState.RUNNING
    updated_at: str | None = None  # when it last left RUNNING (terminal/paused ts)

    @property
    def is_running(self) -> bool:
        return self.state in RUNNING_STATES

    @property
    def is_terminal(self) -> bool:
        return self.state in TERMINAL_STATES


def _entry_dict(e: JobEntry) -> dict:
    # `outcome`/`finished_at` are written as derived mirrors of `state` so
    # any not-yet-repointed legacy reader still sees a coherent row.
    outcome = e.state.value if e.state in TERMINAL_STATES else None
    return {
        "job_id": e.job_id,
        "kind": e.kind,
        "files": list(e.files),
        "set": e.set_id,
        "started_at": e.started_at,
        "state": e.state.value,
        "updated_at": e.updated_at,
        "finished_at": e.updated_at if not e.is_running else None,
        "outcome": outcome,
    }


# ── In-memory ledger (process-local cache; authoritative in the sidecar) ─────

_cache: dict[str, JobEntry] | None = None


def _load_from_disk(p: Path) -> list[JobEntry]:
    if not p.exists():
        return []
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, ValueError, OSError):
        return []
    if not isinstance(raw, list):
        return []
    out: list[JobEntry] = []
    for entry in raw:
        if not isinstance(entry, dict):
            continue
        jid = entry.get("job_id")
        kind = entry.get("kind")
        started = entry.get("started_at")
        if not (isinstance(jid, str) and isinstance(kind, str)
                and isinstance(started, str)):
            continue
        files_raw = entry.get("files", [])
        files = tuple(f for f in files_raw if isinstance(f, str)) \
            if isinstance(files_raw, list) else ()
        state = _coerce_state(
            entry.get("state", entry.get("outcome")), entry.get("finished_at"))
        out.append(JobEntry(
            job_id=jid, kind=kind, files=files, set_id=entry.get("set"),
            started_at=started, state=state,
            updated_at=entry.get("updated_at") or entry.get("finished_at"),
        ))
    return out


def load_jobs(path: Path | None = None) -> list[JobEntry]:
    """All entries in registry (start) order. Reads the manifest fresh —
    it is the cross-process source of truth (CLI query subprocesses and the
    sidecar both write it) — and refreshes the in-memory cache."""
    global _cache
    p = path or _jobs_path()
    entries = _load_from_disk(p)
    if path is None:  # only the canonical manifest seeds the shared cache
        _cache = {e.job_id: e for e in entries}
    return entries


def _write_jobs(p: Path, entries: list[JobEntry]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(
        json.dumps([_entry_dict(e) for e in entries], indent=2),
        encoding="utf-8",
    )
    os.replace(tmp, p)
    if p == _jobs_path():
        global _cache
        _cache = {e.job_id: e for e in entries}


# ── Mutation ─────────────────────────────────────────────────────────────────


def record_job_start(
    job_id: str,
    kind: str,
    files: list[str],
    set_id: str | None = None,
    path: Path | None = None,
) -> None:
    """Register a job at launch as RUNNING. Idempotent for resume:
    re-starting a known job_id merges file coverage, keeps the original
    started_at + position, and re-opens the entry (state → RUNNING)."""
    if not job_id:
        raise ValueError("job_id must be non-empty")
    p = path or _jobs_path()
    with _jobs_lock, posix_file_lock(lock_path_for(p)):
        entries = _load_from_disk(p)
        for i, e in enumerate(entries):
            if e.job_id == job_id:
                merged = e.files + tuple(f for f in files if f not in e.files)
                entries[i] = JobEntry(
                    job_id=e.job_id, kind=kind, files=merged, set_id=set_id,
                    started_at=e.started_at, state=JobState.RUNNING,
                    updated_at=None,
                )
                break
        else:
            entries.append(JobEntry(
                job_id=job_id, kind=kind, files=tuple(files),
                set_id=set_id, started_at=now_iso_z(),
                state=JobState.RUNNING,
            ))
        _write_jobs(p, entries)


def set_job_state(
    job_id: str,
    state: JobState,
    path: Path | None = None,
) -> None:
    """THE setter: move a job to ``state`` in the durable manifest + the
    in-memory cache, atomically under the cross-process lock. A non-running
    state stamps ``updated_at``; RUNNING clears it (a resume re-opens the
    entry). Unknown job_id fails loud — transitioning a job that never
    started is a caller bug (callers that legitimately race a legacy/
    unregistered id catch KeyError, mirroring the old finish path)."""
    p = path or _jobs_path()
    with _jobs_lock, posix_file_lock(lock_path_for(p)):
        entries = _load_from_disk(p)
        for i, e in enumerate(entries):
            if e.job_id == job_id:
                entries[i] = JobEntry(
                    job_id=e.job_id, kind=e.kind, files=e.files,
                    set_id=e.set_id, started_at=e.started_at, state=state,
                    updated_at=None if state in RUNNING_STATES else now_iso_z(),
                )
                _write_jobs(p, entries)
                return
        raise KeyError(f"unknown job_id: {job_id!r}")


# Terminal shorthands used by the drivers/runner at each exit point.
_OUTCOME_TO_STATE = {
    "completed": JobState.COMPLETED,
    "failed": JobState.FAILED,
    "cancelled": JobState.CANCELLED,
    "paused": JobState.PAUSED,
}


def record_job_finish(
    job_id: str,
    outcome: str = "completed",
    path: Path | None = None,
) -> None:
    """Back-compat shim over :func:`set_job_state` — existing callers pass
    an ``outcome`` string ("completed"/"failed"/"cancelled")."""
    set_job_state(job_id, _OUTCOME_TO_STATE.get(
        outcome, JobState.COMPLETED), path)


# ── Queries (newest first — registry order is start order) ────────────────────


def jobs_for_file(file_path: str, path: Path | None = None) -> list[JobEntry]:
    return [e for e in reversed(load_jobs(path)) if file_path in e.files]


def jobs_for_set(set_id: str, path: Path | None = None) -> list[JobEntry]:
    return [e for e in reversed(load_jobs(path)) if e.set_id == set_id]


def open_jobs_for_file(file_path: str, path: Path | None = None) -> list[str]:
    """Job ids of the file's still-in-flight (RUNNING/PENDING) jobs, newest
    first — the delete cascade cancels these before removing the file."""
    return [e.job_id for e in jobs_for_file(file_path, path) if e.is_running]


def current_job_for_file(
    file_path: str,
    kind: str | None = None,
    path: Path | None = None,
) -> str | None:
    """Newest COMPLETED job covering the file (optionally of one kind), or
    None. Open/failed/cancelled/paused jobs never become current."""
    for e in jobs_for_file(file_path, path):
        if e.state == JobState.COMPLETED and (kind is None or e.kind == kind):
            return e.job_id
    return None


def current_job_for_set(
    set_id: str,
    kind: str | None = None,
    path: Path | None = None,
) -> str | None:
    for e in jobs_for_set(set_id, path):
        if e.state == JobState.COMPLETED and (kind is None or e.kind == kind):
            return e.job_id
    return None


# ── Startup reconcile (sudden-shutdown repair) ───────────────────────────────

# Per-kind policy for a job that was mid-run when the process died with no
# terminal signal on disk. A stale RUNNING row is NEVER left RUNNING (the
# process that owned it is gone) — reconcile always settles it to a
# not-running state so it stops looking active.
#
# Ephemeral advisory jobs (attestation, cache-warmup) settle to CANCELLED:
# they carry no durable work worth resuming. Everything else — ingestion,
# consolidation, full-pipeline — settles to PAUSED: resumable, and — per
# spec — a PAUSED job does NOT hold the consolidation gate open ("delay
# until no Fast/Full jobs are running … complete or paused"). A paused
# consolidation is only ever cancelled by the NEXT consolidation's start
# (spec: "a new job cancels any previous incomplete Consolidation job").
_CANCEL_ON_CRASH_KINDS = frozenset({"attestation", "local-cache-warmup"})


def reconcile_mid_run_state(kind: str) -> JobState:
    """The state a genuinely-mid-run orphan of ``kind`` becomes on restart
    (used when the run dir shows no terminal signal). Ephemeral advisory
    jobs are CANCELLED; everything else (ingestion, consolidation,
    full-pipeline) is PAUSED — resumable, and not counted as an open job by
    the consolidation gate."""
    if kind in _CANCEL_ON_CRASH_KINDS:
        return JobState.CANCELLED
    return JobState.PAUSED


def reconcile_on_startup(
    resolve_evidence,
    path: Path | None = None,
) -> list[tuple[str, JobState]]:
    """Repair every entry the manifest still calls RUNNING after a crash —
    on launch the process that ran them is gone, so a RUNNING row is by
    definition stale. ``resolve_evidence(entry)`` inspects the job's run-dir
    evidence and returns a terminal :class:`JobState` (COMPLETED/CANCELLED/
    FAILED) if the disk shows one, else None to mean "was genuinely mid-run"
    — in which case the per-kind :func:`reconcile_mid_run_state` decides.
    Returns the (job_id, new_state) transitions applied. The evidence reader
    is injected so the run-dir status ladder lives in ONE place (its caller),
    not duplicated here."""
    p = path or _jobs_path()
    applied: list[tuple[str, JobState]] = []
    for e in load_jobs(p):
        if e.state != JobState.RUNNING:
            continue
        new = resolve_evidence(e) or reconcile_mid_run_state(e.kind)
        if new == JobState.RUNNING:
            continue  # left eligible for resume; the app re-fires it
        set_job_state(e.job_id, new, p)
        applied.append((e.job_id, new))
    return applied
