"""The job-ledger lifecycle hookups in the runner + job host.

The ledger (engine.job_ledger) is the store; these are the seams that DRIVE
it on the transitions the drivers themselves don't cover:

  * cancel/pause — wind_down_cancelled stamps CANCELLED (user Stop) or PAUSED
    (app-shutdown) so a cancelled job stops blocking the consolidation gate
    (the original drift bug). The cancel token carries the intent.
  * the terminal chokepoint — mark_run_terminal maps completed/failed/paused
    onto the ledger for EVERY pipeline job type, incl. full-pipeline (whose
    driver has no before/after hooks).
"""
from __future__ import annotations

import pytest

from engine import job_ledger
from engine.job_cancel import CancelToken
from engine.job_host import JobHost
from engine.runner import RunState


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("BASEVAULT_JOBS_MANIFEST", str(tmp_path / "jobs.json"))
    job_ledger._cache = None


# ── CancelToken reason ───────────────────────────────────────────────────────


def test_cancel_token_reason_default_and_first_wins():
    t = CancelToken()
    assert t.reason == "cancelled"          # default before any request
    t.request("paused")
    assert t.cancelled and t.reason == "paused"
    t.request("cancelled")                  # second request: first reason wins
    assert t.reason == "paused"


def test_cancel_token_default_request_is_cancelled():
    t = CancelToken()
    t.request()
    assert t.reason == "cancelled"


# ── JobHost passes the right intent ─────────────────────────────────────────


class _FakeToken:
    def __init__(self):
        self.reasons = []

    def request(self, reason="cancelled"):
        self.reasons.append(reason)


def test_jobhost_cancel_is_cancelled_shutdown_is_paused():
    host = JobHost(emit=lambda *a, **k: None)
    cancel_tok, shutdown_tok = _FakeToken(), _FakeToken()
    host._cancels = {"c": cancel_tok, "s": shutdown_tok}
    host._threads = {}
    host.cancel("c")
    assert cancel_tok.reasons == ["cancelled"]   # user Stop (default)
    host.shutdown(timeout=0.0)
    assert shutdown_tok.reasons == ["paused"]     # app shutdown


def test_jobhost_cancel_forwards_pause_reason():
    # The in-app Pause rides the same job_cancel frame as Stop, with
    # reason="paused" — it must reach the token verbatim so the runner's
    # wind-down stamps PAUSED (resumable, overlay kept), not CANCELLED.
    # The hrt9 incident: a pause without the reason landed as CANCELLED
    # and the job's stages-new overlay was wrongly discarded.
    host = JobHost(emit=lambda *a, **k: None)
    tok = _FakeToken()
    host._cancels = {"p": tok}
    host._threads = {}
    host.cancel("p", "paused")
    assert tok.reasons == ["paused"]


# ── wind_down_cancelled stamps the ledger ────────────────────────────────────


def _run_state(tmp_path, reason: str) -> RunState:
    rs = RunState()
    rs.run_dir = tmp_path / "run-x"
    rs.run_dir.mkdir()
    tok = CancelToken()
    tok.request(reason)
    rs.log_state.cancel_token = tok
    # Isolate the ledger logic from the run-slot / log / shareable side effects.
    rs._release_live_slot = lambda: None
    rs.close_log = lambda: None
    return rs


def test_wind_down_cancelled_user_cancel_stamps_cancelled(tmp_path):
    rs = _run_state(tmp_path, "cancelled")
    job_ledger.record_job_start(rs.run_dir.name, "consolidation", [])
    rs.wind_down_cancelled()
    [e] = job_ledger.load_jobs()
    assert e.state == job_ledger.JobState.CANCELLED and not e.is_running


def test_wind_down_cancelled_shutdown_stamps_paused(tmp_path):
    rs = _run_state(tmp_path, "paused")
    job_ledger.record_job_start(rs.run_dir.name, "ingestion-full", [])
    rs.wind_down_cancelled()
    [e] = job_ledger.load_jobs()
    assert e.state == job_ledger.JobState.PAUSED and not e.is_running


def test_wind_down_cancelled_unregistered_job_is_noop(tmp_path):
    rs = _run_state(tmp_path, "cancelled")  # no record_job_start → no row
    rs.wind_down_cancelled()                # must not raise
    assert job_ledger.load_jobs() == []


# ── mark_run_terminal is the universal terminal chokepoint ───────────────────


def _terminal_run_state(tmp_path, monkeypatch) -> RunState:
    rs = RunState()
    rs.run_dir = tmp_path / "run-t"
    rs.run_dir.mkdir()
    rs._release_live_slot = lambda: None
    monkeypatch.setattr("engine.runner._emit_shareable_run_marker",
                        lambda *a, **k: None)
    return rs


@pytest.mark.parametrize("status,expected", [
    ("completed", job_ledger.JobState.COMPLETED),
    ("failed", job_ledger.JobState.FAILED),
    ("paused", job_ledger.JobState.PAUSED),
])
def test_mark_run_terminal_stamps_ledger(tmp_path, monkeypatch, status, expected):
    rs = _terminal_run_state(tmp_path, monkeypatch)
    job_ledger.record_job_start(rs.run_dir.name, "full-pipeline", [])
    rs.mark_run_terminal(status)
    assert job_ledger.load_jobs()[0].state == expected


def test_mark_run_terminal_unregistered_is_noop(tmp_path, monkeypatch):
    rs = _terminal_run_state(tmp_path, monkeypatch)
    rs.mark_run_terminal("completed")       # no row → clean no-op, no raise
    assert job_ledger.load_jobs() == []


# ── The reported bug: cancel unblocks consolidation (salvaged from #1084) ─────


def test_cancel_unblocks_consolidation(tmp_path, monkeypatch):
    # The incident: a cancelled consolidation stayed RUNNING in the tracker,
    # so should_consolidate saw an open consolidation forever and never let a
    # new one start. Now wind_down_cancelled stamps CANCELLED → the gate frees.
    monkeypatch.setenv("BASEVAULT_APP_CONFIG", str(tmp_path / "config.json"))
    monkeypatch.setenv("BASEVAULT_VAULT_DIR", str(tmp_path / "vault"))
    from engine import vault as sets_store
    from engine.jobs.consolidation_job_driver import should_consolidate
    from datetime import datetime, timezone

    now = datetime(2026, 7, 9, 12, 0, tzinfo=timezone.utc)
    sets_store.add_to_set(["/in/a.md", "/in/b.md"], "golden")
    job_ledger.record_job_start("full-1", "ingestion-full",
                                ["/in/a.md", "/in/b.md"], set_id=None)
    job_ledger.set_job_state("full-1", job_ledger.JobState.COMPLETED)
    # An open consolidation blocks a duplicate.
    job_ledger.record_job_start("consol-open", "consolidation", [],
                                set_id="golden")
    assert not should_consolidate("golden", now)

    # Cancel it exactly as the runner does — wind_down_cancelled with a
    # 'cancelled' token — and the gate frees for a fresh run.
    rs = _run_state(tmp_path, "cancelled")
    rs.run_dir = rs.run_dir.parent / "consol-open"  # point at the open job id
    rs.wind_down_cancelled()
    assert job_ledger.load_jobs()[-1].state == job_ledger.JobState.CANCELLED
    assert should_consolidate("golden", now)


# ── Cancel-revert: the stages-new overlay is discarded on cancel ─────────────


def test_wind_down_cancel_discards_overlay_pause_keeps_it(tmp_path, monkeypatch):
    monkeypatch.setenv("BASEVAULT_VAULT_DIR", str(tmp_path / "vault"))
    from engine import vault

    def _overlay(src: str):
        d = vault.file_state_dir(src)
        (d / "stages-new").mkdir(parents=True, exist_ok=True)
        (d / "stages").mkdir(parents=True, exist_ok=True)
        return d

    # User cancel → overlay discarded, last-successful stages intact.
    d1 = _overlay("/in/a.md")
    rs = _run_state(tmp_path, "cancelled")
    job_ledger.record_job_start(rs.run_dir.name, "ingestion-full", ["/in/a.md"])
    rs.wind_down_cancelled()
    assert not (d1 / "stages-new").exists()
    assert (d1 / "stages").is_dir()

    # App-shutdown pause → overlay kept (job resumes and keeps filling it).
    d2 = _overlay("/in/b.md")
    second = tmp_path / "second"
    second.mkdir()
    rs2 = _run_state(second, "paused")
    rs2.run_dir = second / "run-p"          # distinct ledger id from run-x
    rs2.run_dir.mkdir()
    job_ledger.record_job_start(rs2.run_dir.name, "ingestion-full", ["/in/b.md"])
    rs2.wind_down_cancelled()
    assert (d2 / "stages-new").is_dir()


def test_wind_down_cancel_discards_set_overlay_for_consolidation(
        tmp_path, monkeypatch):
    monkeypatch.setenv("BASEVAULT_VAULT_DIR", str(tmp_path / "vault"))
    from engine import vault
    d = vault.set_state_dir("golden")
    (d / "stages-new").mkdir(parents=True, exist_ok=True)
    rs = _run_state(tmp_path, "cancelled")
    job_ledger.record_job_start(rs.run_dir.name, "consolidation", [],
                                set_id="golden")
    rs.wind_down_cancelled()
    assert not (d / "stages-new").exists()


def test_wind_down_pause_of_consolidation_stays_paused(tmp_path, monkeypatch):
    # A consolidation pause is NOT a cancel: it settles PAUSED (resumable)
    # and keeps its set overlay. Only the NEXT consolidation's start
    # cancels a paused one (before_pipeline, per spec).
    monkeypatch.setenv("BASEVAULT_VAULT_DIR", str(tmp_path / "vault"))
    from engine import vault
    d = vault.set_state_dir("golden")
    (d / "stages-new").mkdir(parents=True, exist_ok=True)
    rs = _run_state(tmp_path, "paused")
    job_ledger.record_job_start(rs.run_dir.name, "consolidation", [],
                                set_id="golden")
    rs.wind_down_cancelled()
    [e] = job_ledger.load_jobs()
    assert e.state == job_ledger.JobState.PAUSED
    assert (d / "stages-new").is_dir()          # overlay kept for resume


# ── Ownership guard: a late wind-down never deletes a successor's overlay ────


def test_late_cancel_wind_down_spares_successor_file_overlay(
        tmp_path, monkeypatch):
    # Reviewer race: job A is superseded; its ASYNC wind-down lands after
    # replacement job B already started publishing into stages-new. A's
    # discard must skip overlays a newer job covers — B owns them now.
    monkeypatch.setenv("BASEVAULT_VAULT_DIR", str(tmp_path / "vault"))
    from engine import vault
    d = vault.file_state_dir("/in/a.md")
    (d / "stages-new").mkdir(parents=True)

    rs = _run_state(tmp_path, "cancelled")
    job_ledger.record_job_start(rs.run_dir.name, "ingestion-full", ["/in/a.md"])
    # Replacement registered AFTER the dying job, covering the same file.
    job_ledger.record_job_start("replacement", "ingestion-full", ["/in/a.md"])

    rs.wind_down_cancelled()

    assert (d / "stages-new").is_dir()          # successor's overlay intact
    by = {e.job_id: e.state for e in job_ledger.load_jobs()}
    assert by[rs.run_dir.name] == job_ledger.JobState.CANCELLED


def test_late_cancel_wind_down_spares_successor_set_overlay(
        tmp_path, monkeypatch):
    monkeypatch.setenv("BASEVAULT_VAULT_DIR", str(tmp_path / "vault"))
    from engine import vault
    d = vault.set_state_dir("golden")
    (d / "stages-new").mkdir(parents=True)

    rs = _run_state(tmp_path, "cancelled")
    job_ledger.record_job_start(rs.run_dir.name, "consolidation", [],
                                set_id="golden")
    job_ledger.record_job_start("successor", "consolidation", [],
                                set_id="golden")

    rs.wind_down_cancelled()

    assert (d / "stages-new").is_dir()          # successor's overlay intact
    # No successor → the discard still applies (covered by the existing
    # test_wind_down_cancel_discards_set_overlay_for_consolidation).
