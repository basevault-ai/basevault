"""Per-job record store for the unified jobs list (#1064).

Every job type the app runs writes a small pretty-JSON record so the left
"Jobs" panel can list them uniformly. Records live at
``~/.basevault/jobs/<type>/<id>.json`` where ``<id>`` is the standard
``<iso-z>-<short_id>`` perma-id (``engine.common.utils.new_id``) — the same
identity shape as run dirs, chat convos, and session dirs, so ``list_jobs``
gets a free newest-first sort by id.

This is a REPRESENTATION surface only. A job's actual logic runs exactly
where it always has (the mlx prewarm path, the attestation view); it just
ALSO stamps a record here so it shows up alongside pipeline runs and chat
turns (``chats/``). ``~/.basevault/jobs/`` holds every job: pipeline runs in
``jobs/<type>/<run>/``, and these records for the two kinds with no run dir —
cache-warmup (prewarm) and attestation — in ``jobs/prewarm/`` and
``jobs/attestation/``; ``list_jobs`` merges them with the chat turns.

Not the pipeline run-dir store (that is ``runner.py``). Not
kernel: these are app-side records. Writes are best-effort — a record that
fails to persist must never break the advisory work it describes.
"""
from __future__ import annotations

import datetime
import json
from dataclasses import dataclass, field
from pathlib import Path

from engine.common.store_roots import jobs_root  # noqa: F401  (re-exported for callers)
from engine.common.utils import new_id

# Task/job lifecycle states. Deliberately the same vocabulary the Rust
# run-state deriver uses for pipeline runs (running/completed/failed), so a
# jobs-list row renders identically regardless of source.
RUNNING = "running"
COMPLETED = "completed"
FAILED = "failed"
PENDING = "pending"


def _task(name: str, status: str, detail: str | None = None) -> dict:
    """One task entry. ``detail`` — a human description of what the stage does
    — is included only when present, so an LLM task (whose detail is its
    prompt/tokens, surfaced elsewhere) and a non-LLM task (model-warmup,
    cache-prefill, attestation — no LLM call, so a static description is the
    only detail there is) share one shape without empty keys."""
    t = {"name": name, "status": status}
    if detail:
        t["detail"] = detail
    return t


def _now_z() -> str:
    """ISO-8601 UTC with a ``Z`` suffix and colons — lexically sortable,
    matching the run-config ``created_at`` shape so merged rows sort
    together."""
    return datetime.datetime.now(datetime.timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )


@dataclass
class JobRecord:
    """A single job's on-disk record. Create via :func:`start`, mutate the
    tasks as work progresses, and call :meth:`finish`. Every mutation
    re-writes the whole pretty-JSON file (records are tiny; one-per-job, so
    a full rewrite is simpler and safer than append)."""

    store_dir: str         # jobs/ subdir the record lives in, e.g. "prewarm"
    job_type: str          # list badge / kind, e.g. "local-cache-warmup"
    name: str              # human label, e.g. "Local Cache Warmup" (JobName.value)
    id: str                # <iso-z>-<short_id>, also the filename stem
    short_id: str
    created_at: str
    tasks: list[dict] = field(default_factory=list)
    status: str = RUNNING
    mode: str | None = None
    error: str | None = None
    updated_at: str = ""
    # Free-form per-job diagnostics (#1185), surfaced in the job's detail
    # view. The Rust jobs-list reader (`list_record_jobs`) passes unknown
    # record keys through verbatim, so whatever a job type stamps here
    # reaches its detail UI with no Rust change. Attestation stamps its full
    # panel-shaped result here so opening the job shows the same panel the
    # attestation button does; a job type with nothing to add leaves it None
    # (omitted from the payload). MUST stay free of secrets and of vault
    # content beyond what the job's surface already shows.
    debug: dict | None = None

    @property
    def path(self) -> Path:
        # store_dir (e.g. "prewarm") is decoupled from job_type
        # (e.g. "local-cache-warmup") — human's dir naming, #1064.
        return jobs_root() / self.store_dir / f"{self.id}.json"

    def _payload(self) -> dict:
        payload = {
            "id": self.id,
            "short_id": self.short_id,
            "job_type": self.job_type,
            "name": self.name,
            "status": self.status,
            "mode": self.mode,
            "created_at": self.created_at,
            "updated_at": self.updated_at or self.created_at,
            "tasks": self.tasks,
            "error": self.error,
        }
        # Only serialize `debug` when a job type populated it, so records
        # without diagnostics keep their existing shape (no empty key).
        if self.debug is not None:
            payload["debug"] = self.debug
        return payload

    def write(self) -> None:
        """Persist the record (pretty JSON). Best-effort: any IO error is
        swallowed so the advisory work this record describes never breaks
        on a full disk / permission hiccup."""
        try:
            p = self.path
            p.parent.mkdir(parents=True, exist_ok=True)
            self.updated_at = self.updated_at or self.created_at
            tmp = p.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(self._payload(), indent=2) + "\n")
            tmp.replace(p)  # atomic swap so a reader never sees a half file
        except Exception:
            pass

    def set_task(self, task_name: str, status: str) -> None:
        for t in self.tasks:
            if t["name"] == task_name:
                t["status"] = status
                break

    def finish(
        self,
        ok: bool,
        *,
        task_status: dict[str, str] | None = None,
        error: str | None = None,
    ) -> None:
        """Mark the job done. ``task_status`` optionally overrides individual
        task outcomes (e.g. prewarm reporting model-load vs prefill
        separately); tasks without an explicit status inherit the job's
        completed/failed result."""
        default = COMPLETED if ok else FAILED
        for t in self.tasks:
            t["status"] = (task_status or {}).get(t["name"], default)
        self.status = COMPLETED if ok else FAILED
        self.error = error
        self.updated_at = _now_z()
        self.write()


def write_completed(
    store_dir: str,
    job_type: str,
    name: str,
    task_names: list[str],
    *,
    ok: bool,
    mode: str | None = None,
    error: str | None = None,
    task_status: dict[str, str] | None = None,
    task_details: dict[str, str] | None = None,
    debug: dict | None = None,
) -> JobRecord:
    """One-shot terminal record for work that already finished — a
    synchronous job (e.g. attestation) whose result is known when it is
    recorded, so there is no meaningful ``running`` phase to show. Writes a
    single completed/failed record and returns it. ``task_details`` optionally
    attaches a human description per task (what the non-LLM stage does).
    ``debug`` optionally attaches the job's free-form diagnostics payload
    (see :attr:`JobRecord.debug`)."""
    short_id, full_id = new_id()
    now = _now_z()
    default = COMPLETED if ok else FAILED
    rec = JobRecord(
        store_dir=store_dir,
        job_type=job_type,
        name=name,
        id=full_id,
        short_id=short_id,
        created_at=now,
        updated_at=now,
        mode=mode,
        status=default,
        error=error,
        debug=debug,
        tasks=[
            _task(tn, (task_status or {}).get(tn, default), (task_details or {}).get(tn))
            for tn in task_names
        ],
    )
    rec.write()
    return rec


def _prune_store(store_dir: str, keep: int) -> None:
    """Keep only the ``keep`` most-recently-written records in a store,
    deleting the rest. A high-frequency store (the local prewarm fires on
    every mode-entry / respawn) would otherwise grow without bound.

    Ordered by mtime, NOT by filename: the ``<iso-z>-<short_id>`` perma-id
    is only second-precision with a random suffix, so records written in
    the same second would sort by their random suffix rather than by
    recency. mtime is the chronological signal; filename breaks any tie
    deterministically. Best-effort — any IO error is swallowed so pruning
    never breaks the advisory work the records describe."""
    try:
        d = jobs_root() / store_dir
        records = [p for p in d.glob("*.json") if p.is_file()]
        records.sort(key=lambda p: (p.stat().st_mtime, p.name))
        for stale in records[:-keep] if keep > 0 else records:
            stale.unlink(missing_ok=True)
    except Exception:
        pass


def start(
    store_dir: str,
    job_type: str,
    name: str,
    task_names: list[str],
    *,
    mode: str | None = None,
    task_details: dict[str, str] | None = None,
    retain: int | None = None,
) -> JobRecord:
    """Mint a fresh job id, write a ``running`` record with its tasks
    pending, and return the handle. Callers mutate + :meth:`JobRecord.finish`
    it. ``task_names`` are the job's phases (``Job.phase_names()`` values) —
    an LLM call is one kind of task, so these generalize to non-LLM steps
    like model-warmup / cache-prefill / attestation. ``task_details``
    optionally attaches a human description per task. ``retain`` caps the
    store to its newest-N records (prune-on-write) for high-frequency job
    types; ``None`` leaves the store unbounded."""
    short_id, full_id = new_id()
    created = _now_z()
    rec = JobRecord(
        store_dir=store_dir,
        job_type=job_type,
        name=name,
        id=full_id,
        short_id=short_id,
        created_at=created,
        updated_at=created,
        mode=mode,
        tasks=[_task(tn, PENDING, (task_details or {}).get(tn)) for tn in task_names],
        status=RUNNING,
    )
    rec.write()
    if retain is not None:
        _prune_store(store_dir, retain)
    return rec
