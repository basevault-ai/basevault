"""Startup reconcile: run-dir evidence → settled ledger states, plus the
cancel-revert (stages-new overlay discard) for entries settled CANCELLED.
"""
from __future__ import annotations

import pytest

from engine import job_ledger as J
from engine import job_reconcile as R
from engine import vault
from engine.job_ledger import JobState


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("BASEVAULT_JOBS_MANIFEST", str(tmp_path / "jobs.json"))
    monkeypatch.setenv("BASEVAULT_JOBS_ROOT", str(tmp_path / "jobs"))
    monkeypatch.setenv("BASEVAULT_VAULT_DIR", str(tmp_path / "vault"))
    J._cache = None


def _run_dir(tmp_path, name, log=None, paused=False):
    # The run dir sits in its job type's folder; these tests name each run
    # after its kind.
    kind = "consolidation" if "con" in name else "ingestion-full"
    d = tmp_path / "jobs" / kind / name
    d.mkdir(parents=True)
    if log:
        (d / "run.log").write_text(log, encoding="utf-8")
    if paused:
        (d / "paused.flag").write_text("", encoding="utf-8")
    return d


def test_evidence_ladder_settles_each_orphan_kind(tmp_path):
    J.record_job_start("ing-paused", "ingestion-full", ["/in/a.md"])
    _run_dir(tmp_path, "ing-paused", paused=True)
    J.record_job_start("ing-done", "ingestion-full", ["/in/b.md"])
    _run_dir(tmp_path, "ing-done", log="x\n── DONE: 3 facts ──\n")
    J.record_job_start("ing-bare", "ingestion-full", ["/in/c.md"])
    _run_dir(tmp_path, "ing-bare", log="mid run\n")
    J.record_job_start("con-paused", "consolidation", [], set_id="golden")
    _run_dir(tmp_path, "con-paused", paused=True)

    applied = dict(R.reconcile_orphaned_jobs())

    assert applied == {
        "ing-paused": JobState.PAUSED,     # paused.flag → resumable
        "ing-done": JobState.COMPLETED,    # DONE in run.log → lost terminal
        "ing-bare": JobState.PAUSED,       # bare orphan → never left RUNNING
        "con-paused": JobState.PAUSED,     # resumable too — only the NEXT
                                           # consolidation's start cancels it
    }
    # Nothing is left RUNNING after reconcile — that's its contract.
    assert all(not e.is_running for e in J.load_jobs())


def test_paused_consolidation_keeps_overlay_at_reconcile(tmp_path):
    # An orphaned/paused consolidation settles PAUSED and KEEPS its set
    # overlay — resume continues it; the overlay only dies when a new
    # consolidation starts (before_pipeline cancels + discards).
    set_dir = vault.set_state_dir("golden")
    (set_dir / "stages-new").mkdir(parents=True)
    (set_dir / "stages").mkdir(parents=True)
    J.record_job_start("con-orphan", "consolidation", [], set_id="golden")
    _run_dir(tmp_path, "con-orphan", paused=True)

    applied = dict(R.reconcile_orphaned_jobs())

    assert applied == {"con-orphan": JobState.PAUSED}
    assert (set_dir / "stages-new").is_dir()       # overlay kept
    assert (set_dir / "stages").is_dir()           # last successful intact


def test_paused_settlement_keeps_overlay(tmp_path):
    # A paused ingestion keeps its overlay — resume continues filling it.
    file_dir = vault.file_state_dir("/in/a.md")
    (file_dir / "stages-new").mkdir(parents=True)
    J.record_job_start("ing-orphan", "ingestion-full", ["/in/a.md"])
    _run_dir(tmp_path, "ing-orphan", paused=True)

    applied = dict(R.reconcile_orphaned_jobs())

    assert applied == {"ing-orphan": JobState.PAUSED}
    assert (file_dir / "stages-new").is_dir()


def test_stamp_run_dir_cancelled_mirrors_ledger_to_disk(tmp_path):
    # The supersede path stamps the prior's RUN DIR so the status ladder
    # agrees with the ledger: paused.flag dropped, cycle_cancelled
    # appended (the ynda ghost: flag-less run dir + live sidecar pid
    # derived "running" for a cancelled job).
    import json as _json
    d = _run_dir(tmp_path, "old-consol", paused=True)
    (d / "llm-calls.jsonl").write_text(
        _json.dumps({"event": "cycle_start"}) + "\n", encoding="utf-8")

    R.stamp_run_dir_cancelled("old-consol")

    assert not (d / "paused.flag").exists()
    events = [_json.loads(l) for l in
              (d / "llm-calls.jsonl").read_text().splitlines()]
    assert events[-1]["event"] == "cycle_cancelled"
    assert events[-1]["reason"] == "superseded"
    # Missing run dir → clean no-op.
    R.stamp_run_dir_cancelled("never-existed")
