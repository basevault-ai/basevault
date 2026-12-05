"""
Tests for the jobs tracker — the append-ordered registry of pipeline
jobs paralleling the files tracker: lifecycle, resume idempotency,
per-file/per-set queries, current-job semantics, cross-process
persistence.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from engine import job_ledger as J
from engine.job_ledger import JobState


@pytest.fixture(autouse=True)
def _isolated_tracker(tmp_path, monkeypatch):
    monkeypatch.setenv("BASEVAULT_JOBS_MANIFEST", str(tmp_path / "jobs-manifest.json"))


def test_start_finish_lifecycle():
    J.record_job_start("job-1", "run", ["a.md", "b.md"])
    [e] = J.load_jobs()
    assert e.job_id == "job-1" and e.kind == "run"
    assert e.files == ("a.md", "b.md")
    assert e.state == J.JobState.RUNNING and e.updated_at is None
    assert e.started_at.endswith("Z")

    J.record_job_finish("job-1")
    [e] = J.load_jobs()
    assert e.state == J.JobState.COMPLETED and e.updated_at.endswith("Z")


def test_restart_is_idempotent_and_reopens():
    """Resume re-enters the same job dir: coverage merges, position +
    started_at stay, terminal state clears."""
    J.record_job_start("job-1", "run", ["a.md"])
    J.record_job_finish("job-1", outcome="failed")
    first = J.load_jobs()[0].started_at
    J.record_job_start("job-1", "run", ["a.md", "c.md"])
    [e] = J.load_jobs()
    assert e.files == ("a.md", "c.md")
    assert e.started_at == first
    assert e.state == J.JobState.RUNNING and e.updated_at is None


def test_finish_unknown_job_fails_loud():
    with pytest.raises(KeyError):
        J.record_job_finish("ghost")
    with pytest.raises(ValueError):
        J.record_job_start("", "run", [])


def test_jobs_for_file_newest_first():
    J.record_job_start("job-1", "run", ["a.md"])
    J.record_job_start("job-2", "run", ["a.md", "b.md"])
    J.record_job_start("job-3", "run", ["b.md"])
    assert [e.job_id for e in J.jobs_for_file("a.md")] == ["job-2", "job-1"]
    assert [e.job_id for e in J.jobs_for_file("b.md")] == ["job-3", "job-2"]
    assert J.jobs_for_file("ghost.md") == []


def test_current_job_skips_open_and_failed():
    J.record_job_start("job-1", "run", ["a.md"])
    J.record_job_finish("job-1")
    J.record_job_start("job-2", "run", ["a.md"])
    J.record_job_finish("job-2", outcome="failed")
    J.record_job_start("job-3", "run", ["a.md"])  # still open
    assert J.current_job_for_file("a.md") == "job-1"
    J.record_job_finish("job-3")
    assert J.current_job_for_file("a.md") == "job-3"


def test_set_jobs_and_kind_filter():
    J.record_job_start("job-1", "full_ingest", ["a.md"])
    J.record_job_finish("job-1")
    J.record_job_start("job-2", "consolidation", [], set_id="golden")
    J.record_job_finish("job-2")
    J.record_job_start("job-3", "consolidation", [], set_id="golden")
    J.record_job_finish("job-3")
    assert [e.job_id for e in J.jobs_for_set("golden")] == ["job-3", "job-2"]
    assert J.current_job_for_set("golden") == "job-3"
    assert J.current_job_for_set("golden", kind="fast_ingest") is None
    assert J.current_job_for_file("a.md", kind="full_ingest") == "job-1"


def test_corrupt_tracker_degrades_to_empty(tmp_path, monkeypatch):
    store = tmp_path / "jobs-manifest.json"
    monkeypatch.setenv("BASEVAULT_JOBS_MANIFEST", str(store))
    store.write_text("{not json", encoding="utf-8")
    assert J.load_jobs() == []
    # And recovers on the next write.
    J.record_job_start("job-1", "run", ["a.md"])
    assert [e.job_id for e in J.load_jobs()] == ["job-1"]


_START_SNIPPET = """
import sys
sys.path.insert(0, {src!r})
from engine import job_ledger as jobs
jobs.record_job_start("job-x", "run", ["p.md"])
jobs.record_job_finish("job-x")
"""


def test_tracker_persists_across_processes(tmp_path, monkeypatch):
    store = tmp_path / "jobs-manifest.json"
    monkeypatch.setenv("BASEVAULT_JOBS_MANIFEST", str(store))
    src = str(Path(__file__).resolve().parents[2])
    subprocess.run(
        [sys.executable, "-c", _START_SNIPPET.format(src=src)],
        check=True, timeout=60,
        env={**os.environ, "BASEVAULT_JOBS_MANIFEST": str(store)},
    )
    assert J.current_job_for_file("p.md") == "job-x"


# ── The state enum + one setter ──────────────────────────────────────────────


def test_set_job_state_transitions_and_updated_at():
    J.record_job_start("job-1", "consolidation", [], set_id="s")
    for st in (JobState.CANCELLED, JobState.PAUSED):
        J.set_job_state("job-1", st)
        [e] = J.load_jobs()
        assert e.state == st and e.updated_at.endswith("Z")
    # Re-opening (RUNNING) clears the transition timestamp.
    J.set_job_state("job-1", JobState.RUNNING)
    assert J.load_jobs()[0].updated_at is None


def test_set_job_state_unknown_fails_loud():
    with pytest.raises(KeyError):
        J.set_job_state("ghost", JobState.CANCELLED)


def test_running_states_vs_terminal():
    J.record_job_start("r", "run", [])
    J.record_job_start("p", "run", [])
    J.set_job_state("p", JobState.PAUSED)
    J.record_job_start("c", "run", [])
    J.set_job_state("c", JobState.CANCELLED)
    by = {e.job_id: e for e in J.load_jobs()}
    assert by["r"].is_running and not by["r"].is_terminal   # RUNNING
    assert not by["p"].is_running and not by["p"].is_terminal  # PAUSED: neither
    assert by["c"].is_terminal and not by["c"].is_running   # CANCELLED


def test_legacy_row_back_compat_load(tmp_path, monkeypatch):
    """Rows written before the `state` field (outcome/finished_at shape)
    read back with a correctly-derived state — no migration pass."""
    store = tmp_path / "jobs-manifest.json"
    monkeypatch.setenv("BASEVAULT_JOBS_MANIFEST", str(store))
    store.write_text(json.dumps([
        {"job_id": "old-done", "kind": "ingestion-full", "files": ["a.md"],
         "set": None, "started_at": "2026-01-01T00:00:00Z",
         "finished_at": "2026-01-01T00:01:00Z", "outcome": "completed"},
        {"job_id": "old-open", "kind": "ingestion-full", "files": ["b.md"],
         "set": None, "started_at": "2026-01-01T00:00:00Z",
         "finished_at": None, "outcome": None},
    ]), encoding="utf-8")
    by = {e.job_id: e for e in J.load_jobs()}
    assert by["old-done"].state == JobState.COMPLETED
    assert by["old-open"].state == JobState.RUNNING


# ── Startup reconcile (per-kind policy) ──────────────────────────────────────


def test_reconcile_mid_run_policy_by_kind():
    # A stale RUNNING row is never left RUNNING — ingestion, legacy AND
    # consolidation settle to PAUSED (resumable; a paused job does not
    # block the consolidation gate; a paused consolidation is only ever
    # cancelled by the NEXT consolidation's start). Ephemeral advisory
    # jobs are cancelled — nothing durable to resume.
    assert J.reconcile_mid_run_state("ingestion-full") == JobState.PAUSED
    assert J.reconcile_mid_run_state("ingestion-fast") == JobState.PAUSED
    assert J.reconcile_mid_run_state("consolidation") == JobState.PAUSED
    assert J.reconcile_mid_run_state("attestation") == JobState.CANCELLED
    assert J.reconcile_mid_run_state("local-cache-warmup") == JobState.CANCELLED
    assert J.reconcile_mid_run_state("full-pipeline") == JobState.PAUSED


def test_reconcile_on_startup_applies_evidence_then_policy():
    J.record_job_start("bg", "ingestion-full", ["a.md"])       # → paused (no evidence)
    J.record_job_start("leg", "full-pipeline", ["b.md"])        # → paused (no evidence)
    J.record_job_start("att", "attestation", [])               # → cancelled (no evidence)
    J.record_job_start("done", "ingestion-full", ["c.md"])     # → completed (evidence)
    J.record_job_start("settled", "run", [])
    J.set_job_state("settled", JobState.COMPLETED)             # already terminal → untouched

    # Evidence reader: only "done" shows a terminal signal on disk.
    def resolve(e):
        return JobState.COMPLETED if e.job_id == "done" else None

    applied = dict(J.reconcile_on_startup(resolve))
    assert applied == {
        "bg": JobState.PAUSED,
        "leg": JobState.PAUSED,
        "att": JobState.CANCELLED,
        "done": JobState.COMPLETED,
    }  # every stale RUNNING settles; "settled" already terminal → untouched
    by = {e.job_id: e for e in J.load_jobs()}
    assert by["bg"].state == JobState.PAUSED
    assert by["settled"].state == JobState.COMPLETED
