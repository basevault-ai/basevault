"""Startup reconcile: settle orphaned RUNNING ledger entries.

On sidecar startup the process that ran any still-"RUNNING" job is gone
(app close, crash, respawn), so a RUNNING manifest row is by definition
stale. This module supplies the run-dir evidence reader and drives
:func:`engine.job_ledger.reconcile_on_startup` once per process launch.

Why it matters beyond tidiness: the consolidation gate treats a RUNNING
ingestion job on a set member as "ingestion still in flight" and refuses
to consolidate. A paused/orphaned ingestion left stuck at RUNNING holds
that gate open forever — reconciling it to PAUSED (its real state) frees
the set to consolidate.

Safe to call at startup only: a live process's OWN jobs are never in the
manifest as someone else's orphans (they are submitted after this runs).
"""
from __future__ import annotations

from pathlib import Path

from engine import job_ledger
from engine.common.store_roots import find_run_dir, run_dir_for
from engine.job_ledger import JobState


def _resolve_evidence(entry) -> JobState | None:
    """The terminal state the run dir PROVES, or None = genuinely mid-run
    (the per-kind policy decides). The run-dir status ladder, simplest
    signals first:

    * ``paused.flag`` — the user/app paused it → PAUSED (resumable, every
      kind; a paused consolidation is only cancelled by the NEXT
      consolidation's start, per spec).
    * ``run.log`` reached the ``── DONE:`` line — the run finished all
      stages; a lost terminal write left it stuck RUNNING → COMPLETED.
    * otherwise no terminal proof on disk → None (mid-run).
    """
    run_dir = run_dir_for(entry.kind, entry.job_id)
    if (run_dir / "paused.flag").exists():
        return JobState.PAUSED
    log = run_dir / "run.log"
    try:
        if log.exists() and "── DONE:" in log.read_text(
                encoding="utf-8", errors="ignore"):
            return JobState.COMPLETED
    except OSError:
        pass
    return None


def stamp_run_dir_cancelled(job_id: str, reason: str = "superseded") -> None:
    """Mirror a ledger CANCELLED onto the job's RUN DIR so the run-status
    ladder (Rust derive) agrees: append a ``cycle_cancelled`` event to
    the run's llm-calls.jsonl and drop any ``paused.flag``. Without this,
    a paused prior cancelled by a NEW job's start (spec: "a new job
    cancels any previous incomplete …") kept showing paused/running in
    the runs panel while the ledger said cancelled — and still offered
    Resume on a dead job. Best-effort: a missing run dir (deleted, other
    jobs root) is a no-op."""
    import json

    from engine.common.dates import now_iso_z

    run_dir = find_run_dir(job_id)
    if run_dir is None:
        return
    try:
        (run_dir / "paused.flag").unlink(missing_ok=True)
        with (run_dir / "llm-calls.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps({
                "event": "cycle_cancelled",
                "ts": now_iso_z(),
                "reason": reason,
                "schema": "llm-calls/v1",
            }) + "\n")
    except OSError:  # pragma: no cover - defensive
        pass


def reconcile_orphaned_jobs(path: Path | None = None) -> list[tuple[str, JobState]]:
    """Settle every stale RUNNING entry from its run-dir evidence. Returns
    the (job_id, new_state) transitions applied.

    Entries settled to CANCELLED also get their in-progress vault overlay
    (``stages-new``) discarded — the same cancel-revert the live cancel
    path applies, so an orphaned consolidation's partial set-wide writes
    don't linger as (new) records forever."""
    applied = job_ledger.reconcile_on_startup(_resolve_evidence, path)
    cancelled = {jid for jid, st in applied if st == JobState.CANCELLED}
    if cancelled:
        from engine import vault
        by_id = {e.job_id: e for e in job_ledger.load_jobs(path)}
        for jid in cancelled:
            e = by_id.get(jid)
            if e is None:
                continue
            try:
                if e.kind == "consolidation" and e.set_id:
                    vault.discard_new_set_state(e.set_id)
                for f in e.files:
                    vault.discard_new_file_state(f)
            except Exception:  # pragma: no cover - defensive
                pass
    return applied
