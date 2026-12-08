"""
Tests for the consolidation trigger (the dual condition over the jobs
tracker), the >2-files gate, and the set-db write primitives'
exclusive-provenance enforcement.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from engine.jobs import consolidation_job_driver as C
from engine.rag_vector_store import StoredRecord
from engine import vault as D
from engine import job_ledger as J
from engine import vault as S

NOW = datetime(2026, 7, 6, 12, 0, tzinfo=timezone.utc)
DIM = 4


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("BASEVAULT_APP_CONFIG", str(tmp_path / "config.json"))
    monkeypatch.setenv("BASEVAULT_JOBS_MANIFEST", str(tmp_path / "jobs.json"))
    monkeypatch.setenv("BASEVAULT_VAULT_DIR", str(tmp_path / "vault"))
    # Seed the golden set's store: the trigger tests exercise the
    # job-history conditions (A/B and the member-shrink rule) and assume
    # the set's vault data EXISTS. Condition C (store missing → startup
    # rebuild) has its own tests, which unlink this seed.
    d = tmp_path / "vault" / "set-golden"
    d.mkdir(parents=True, exist_ok=True)
    (d / "vectors.db").touch()


def _golden_db():
    import os
    from pathlib import Path
    return (Path(os.environ["BASEVAULT_VAULT_DIR"])
            / "set-golden" / "vectors.db")


def _members(n):
    paths = [f"/in/f{i}.md" for i in range(n)]
    S.add_to_set(paths, "golden")
    return paths


def _job(job_id, files, started, ended=None, kind="ingestion-full"):
    J.record_job_start(job_id, kind, files)
    # Pin deterministic timestamps (record_* stamps wall clock).
    import json, os
    from pathlib import Path
    p = Path(os.environ["BASEVAULT_JOBS_MANIFEST"])
    data = json.loads(p.read_text())
    for e in data:
        if e["job_id"] == job_id:
            e["started_at"] = started.isoformat().replace("+00:00", "Z")
            if ended is not None:
                ts = ended.isoformat().replace("+00:00", "Z")
                e["state"] = "completed"
                e["updated_at"] = ts
                e["finished_at"] = ts      # legacy mirrors, kept coherent
                e["outcome"] = "completed"
    p.write_text(json.dumps(data))


def test_gate_single_file_consolidates():
    # A lone file consolidates — its only synthesis path now that per-file
    # synthesis is off (GATE_MIN_FILES=1). Only a 0-file set is gated out.
    _members(1)
    _job("j1", ["/in/f0.md"], NOW - timedelta(hours=1), NOW)
    assert C.should_consolidate("golden", NOW)


def test_gate_zero_files_never_consolidates():
    _members(0)
    assert not C.should_consolidate("golden", NOW)


def test_lone_first_file_synthesis_comes_from_consolidation(monkeypatch):
    """First-file experience: with per_file_synthesis OFF (the
    default), a full ingest stops at the entity view — entities + facts, no
    per-file patterns/insights/actions. The lone file's 1-file set is then
    consolidation-ready, so its synthesis arrives via single-file
    consolidation. Pins the full first-file contract across both subsystems."""
    from kernel.enums import PhaseName
    import engine.jobs.ingestion_full_job as ifj

    monkeypatch.setattr(ifj, "_per_file_synthesis_enabled", lambda: False)
    phases = ifj.IngestionFullJob({}).phase_names()
    assert PhaseName.ENTITY_GROUPING in phases          # entity view survives
    for absent in (PhaseName.ENTITY_SUMMARIZE, PhaseName.PATTERNS,
                   PhaseName.INSIGHTS, PhaseName.ACTIONS):
        assert absent not in phases                     # no per-file synthesis

    _members(1)
    _job("j1", ["/in/f0.md"], NOW - timedelta(hours=1), NOW)
    assert C.should_consolidate("golden", NOW)          # consolidation backfills


def test_gate_two_files_consolidate():
    _members(2)
    _job("j1", ["/in/f0.md", "/in/f1.md"],
         NOW - timedelta(hours=1), NOW - timedelta(minutes=5))
    assert C.should_consolidate("golden", NOW)


def test_all_ended_triggers():
    m = _members(3)
    _job("j1", m, NOW - timedelta(hours=1), NOW - timedelta(minutes=5))
    assert C.should_consolidate("golden", NOW)


def test_open_job_blocks_until_six_hour_floor():
    m = _members(3)
    _job("done", m[:2], NOW - timedelta(hours=2), NOW - timedelta(hours=1))
    _job("open", [m[2]], NOW - timedelta(hours=2))  # still running
    # Blocked: a member ingestion job is open, floor not reached.
    assert not C.should_consolidate("golden", NOW)
    # Floor reached: 6h+ since the end of the first new-work job.
    assert C.should_consolidate("golden", NOW + timedelta(hours=6))


def test_no_new_work_no_rerun():
    m = _members(3)
    _job("j1", m, NOW - timedelta(hours=3), NOW - timedelta(hours=2))
    _job("c1", [], NOW - timedelta(hours=2), NOW - timedelta(hours=1),
         kind="consolidation")
    import json, os
    from pathlib import Path
    p = Path(os.environ["BASEVAULT_JOBS_MANIFEST"])
    data = json.loads(p.read_text())
    for e in data:
        if e["job_id"] == "c1":
            e["set"] = "golden"
    p.write_text(json.dumps(data))
    # Everything ended BEFORE the consolidation → nothing new.
    assert not C.should_consolidate("golden", NOW)
    # New work after it → triggers again.
    _job("j2", [m[0]], NOW - timedelta(minutes=30), NOW - timedelta(minutes=1))
    assert C.should_consolidate("golden", NOW)
    assert C.sets_ready_for_consolidation(NOW) == ["golden"]


def _mark_set(job_id, set_id="golden"):
    import json, os
    from pathlib import Path
    p = Path(os.environ["BASEVAULT_JOBS_MANIFEST"])
    data = json.loads(p.read_text())
    for e in data:
        if e["job_id"] == job_id:
            e["set"] = set_id
    p.write_text(json.dumps(data))


def test_missing_set_store_triggers_rebuild():
    """Condition C (startup rebuild): identical nothing-new history, but
    the set's store is GONE (user deleted the vault) → re-consolidate."""
    m = _members(3)
    _job("j1", m, NOW - timedelta(hours=3), NOW - timedelta(hours=2))
    _job("c1", [], NOW - timedelta(hours=2), NOW - timedelta(hours=1),
         kind="consolidation")
    _mark_set("c1")
    assert not C.should_consolidate("golden", NOW)  # store present: no-op
    _golden_db().unlink()
    assert C.should_consolidate("golden", NOW)      # store missing: rebuild


def test_missing_set_store_waits_for_live_member_jobs():
    """Spec ordering — ingestion first, then consolidation: a RUNNING
    job covering the set (member ingestion here) holds Condition C off;
    its completion re-fires the check. A PAUSED job does NOT hold — the
    rebuild proceeds and the fresh cycle cancels paused priors."""
    m = _members(2)
    _job("j1", m, NOW - timedelta(hours=3), NOW - timedelta(hours=2))
    _job("c1", [], NOW - timedelta(hours=2), NOW - timedelta(hours=1),
         kind="consolidation")
    _mark_set("c1")
    _golden_db().unlink()
    _job("live", [m[0]], NOW - timedelta(minutes=5))  # running member ingest
    assert not C.should_consolidate("golden", NOW)
    J.set_job_state("live", J.JobState.PAUSED)        # paused never holds
    assert C.should_consolidate("golden", NOW)
    J.set_job_state("live", J.JobState.CANCELLED)     # terminal: not covering
    assert C.should_consolidate("golden", NOW)


def test_missing_set_store_paused_ingest_never_holds():
    """Spec: paused jobs never hold the rebuild. With the store missing
    and only a paused member ingestion covering the set, Condition C
    fires — the fresh cycle cancels paused priors rather than waiting
    on a resume. (Supersedes the earlier hard-hold rule.)"""
    m = _members(2)
    _job("c1", [], NOW - timedelta(hours=2), NOW - timedelta(hours=1),
         kind="consolidation")
    _mark_set("c1")
    # New facts-bearing work AFTER the last consolidation → A fires too.
    _job("j2", [m[1]], NOW - timedelta(minutes=30), NOW - timedelta(minutes=10))
    _job("pz", [m[0]], NOW - timedelta(minutes=20))
    J.set_job_state("pz", J.JobState.PAUSED)
    # Store present: the paused straggler neither blocks nor counts.
    assert C.should_consolidate("golden", NOW)
    # Store MISSING: paused never holds — C fires regardless.
    _golden_db().unlink()
    assert C.should_consolidate("golden", NOW)


def test_missing_set_store_waits_for_live_consolidation():
    """A running consolidation for the set also holds Condition C off (it
    is already rebuilding the store)."""
    m = _members(2)
    _job("j1", m, NOW - timedelta(hours=3), NOW - timedelta(hours=2))
    _golden_db().unlink()
    _job("c-live", [], NOW - timedelta(minutes=5), kind="consolidation")
    _mark_set("c-live")
    # Blocked by C's guard; A also cannot fire (j1 predates nothing —
    # there IS new work vs no prior consolidation, but the running
    # consolidation covers it via the supersede rule).
    assert not C.should_consolidate("golden", NOW)


def test_set_write_primitives_enforce_xor(tmp_path):
    good = StoredRecord(kind="entity", record_id="e1", text="t",
                        set_id="golden")
    D.add_set_records("golden", [good], [[0.1] * DIM], DIM)
    bad = StoredRecord(kind="entity", record_id="e2", text="t",
                       set_id="golden", file_id="a.md")
    with pytest.raises(ValueError):
        D.add_set_records("golden", [bad], [[0.1] * DIM], DIM)
    # Wipe removes exactly the kind, reports count; missing db = 0.
    assert D.wipe_set_kind("golden", "entity", dim=DIM) == 1
    assert D.wipe_set_kind("golden", "entity", dim=DIM) == 0
    assert D.wipe_set_kind("nonexistent", "entity") == 0


def test_fast_only_set_never_fires():
    # The golden crash loop: members only ever fast-ingested — no
    # extraction facts exist, so completed fast jobs are not new work.
    m = _members(3)
    _job("f1", m, NOW - timedelta(hours=1), NOW - timedelta(minutes=5),
         kind="ingestion-fast")
    assert not C.should_consolidate("golden", NOW)


def test_open_fast_blocks_condition_a():
    # A fast job open on a member still blocks (its auto-chained full
    # is coming), even though only full/legacy count as new work.
    m = _members(3)
    _job("full1", m[:2], NOW - timedelta(hours=2), NOW - timedelta(hours=1))
    _job("f-open", [m[2]], NOW - timedelta(minutes=10),
         kind="ingestion-fast")  # still running
    assert not C.should_consolidate("golden", NOW)
    assert C.should_consolidate("golden", NOW + timedelta(hours=6))


def test_reconsolidation_replaces_set_layer_not_accumulates():
    # Consolidation N+1 must replace N's set-wide rows wholesale:
    # store.add is a plain INSERT, so without the provenance wipe,
    # set-wide patterns/insights/actions pile up across runs. File
    # rows (chunks/facts) survive untouched.
    file_row = StoredRecord(kind="chunk", record_id="c1", text="t",
                            file_id="a.md")
    D.propagate_file("a.md", [file_row], [[0.2] * DIM], DIM,
                     set_ids=["golden"])

    def _consolidate_round(n):
        rows = [StoredRecord(kind=k, record_id=f"{k}-{n}", text="t",
                             set_id="golden")
                for k in ("entity", "pattern", "insight", "action")]
        D.wipe_set_provenance("golden", dim=DIM)
        D.wipe_set_kind("golden", "entity", dim=DIM)
        D.add_set_records("golden", rows, [[0.1] * DIM] * len(rows), DIM)

    _consolidate_round(1)
    _consolidate_round(2)
    from engine.vault import set_db_path
    from engine.rag_vector_store import VectorStore
    with VectorStore(set_db_path("golden"), dim=DIM) as store:
        rows = store.conn.execute(
            "SELECT kind, record_id, set_id FROM records ORDER BY kind"
        ).fetchall()
    set_rows = [r for r in rows if r[2]]
    assert [r[1] for r in set_rows] == [
        "action-2", "entity-2", "insight-2", "pattern-2"]
    assert ("chunk", "c1", None) in rows or ("chunk", "c1", "") in rows


def test_copy_pre_entity_stages(tmp_path):
    # Two source jobs: documents copy over (first wins on collision),
    # per-topic facts jsonl concatenate across sources.
    def _src(name, docs, facts):
        d = tmp_path / name
        dd = d / "stages" / "00-ingestion" / "documents"
        fd = d / "stages" / "03-extraction" / "facts"
        dd.mkdir(parents=True)
        fd.mkdir(parents=True)
        for fname, body in docs.items():
            (dd / fname).write_text(body)
        for topic, lines in facts.items():
            (fd / f"{topic}.jsonl").write_text(
                "".join(l + "\n" for l in lines))
        return d

    s1 = _src("j1", {"a.md": "A1", "shared.md": "FIRST"},
              {"work": ['{"f":1}', '{"f":2}'], "travel": ['{"f":3}']})
    # j2 is from an older vault: it kept a line for a fact its file no
    # longer supported. The vault's facts leave it out, and keep whole a
    # record with a U+2028 inside one of its strings.
    s2 = _src("j2", {"b.md": "B", "shared.md": "SECOND"},
              {"work": ['{"f":4,"s":"a\u2028b"}',
                        '{"f":5,"invalidated_at":"2026-06-01T00:00:00Z"}']})

    run_dir = tmp_path / "consol"
    C.copy_pre_entity_stages(run_dir, [s1, s2])

    docs = run_dir / "stages" / "00-ingestion" / "documents"
    assert (docs / "a.md").read_text() == "A1"
    assert (docs / "b.md").read_text() == "B"
    assert (docs / "shared.md").read_text() == "FIRST"
    facts = run_dir / "stages" / "03-extraction" / "facts"
    assert facts.joinpath("work.jsonl").read_text().split("\n") == [
        '{"f":1}', '{"f":2}', '{"f":4,"s":"a\u2028b"}', '']
    assert facts.joinpath("travel.jsonl").read_text().splitlines() == [
        '{"f":3}']


def test_open_consolidation_blocks_retrigger():
    m = _members(3)
    _job("j1", m, NOW - timedelta(hours=1), NOW - timedelta(minutes=5))
    assert C.should_consolidate("golden", NOW)
    # An open consolidation for the set blocks a duplicate spawn.
    J.record_job_start("c-open", "consolidation", [], set_id="golden")
    assert not C.should_consolidate("golden", NOW)


def test_before_pipeline_cancels_prior_incomplete_consolidation(tmp_path):
    # Spec: only 1 active Consolidation per set — a new run cancels any
    # previous incomplete consolidation for the set.
    J.record_job_start("old-running", C.JOB_TYPE, [], set_id="golden")
    J.record_job_start("old-paused", C.JOB_TYPE, [], set_id="golden")
    J.set_job_state("old-paused", J.JobState.PAUSED)
    J.record_job_start("old-done", C.JOB_TYPE, [], set_id="golden")
    J.set_job_state("old-done", J.JobState.COMPLETED)
    J.record_job_start("other-set", C.JOB_TYPE, [], set_id="silver")

    C.before_pipeline(tmp_path / "new-consol", "golden")

    by = {e.job_id: e.state for e in J.load_jobs()}
    assert by["old-running"] == J.JobState.CANCELLED   # incomplete → cancelled
    assert by["old-paused"] == J.JobState.CANCELLED    # incomplete → cancelled
    assert by["old-done"] == J.JobState.COMPLETED      # terminal → untouched
    assert by["other-set"] == J.JobState.RUNNING       # different set → untouched
    assert by["new-consol"] == J.JobState.RUNNING      # the new run is registered


def test_before_pipeline_discards_prior_overlay_on_cancel(tmp_path):
    # Cancelling the prior paused/orphan consolidation at new-run start
    # also discards the set's stages-new overlay — the old partial
    # records revert; this run's publishes rebuild the overlay fresh.
    from engine import vault
    d = vault.set_state_dir("golden")
    (d / "stages-new").mkdir(parents=True)
    (d / "stages").mkdir(parents=True)
    J.record_job_start("con-paused", C.JOB_TYPE, [], set_id="golden")
    J.set_job_state("con-paused", J.JobState.PAUSED)

    C.before_pipeline(tmp_path / "new-consol", "golden")

    by = {e.job_id: e.state for e in J.load_jobs()}
    assert by["con-paused"] == J.JobState.CANCELLED
    assert not (d / "stages-new").exists()   # old overlay reverted
    assert (d / "stages").is_dir()           # last successful intact


def test_before_pipeline_always_resets_the_set_overlay(tmp_path):
    # The set overlay is discarded unconditionally at cycle start — a
    # FAILED prior (terminal, so never cancelled here) also leaves an
    # overlay behind, and its stale partials must not mix into this
    # run's "(new)" view.
    from engine import vault
    d = vault.set_state_dir("golden")
    (d / "stages-new").mkdir(parents=True)
    J.record_job_start("con-failed", C.JOB_TYPE, [], set_id="golden")
    J.set_job_state("con-failed", J.JobState.FAILED)
    C.before_pipeline(tmp_path / "new-consol", "golden")
    assert not (d / "stages-new").exists()
    # Terminal prior stays terminal — only incomplete rows get cancelled.
    by = {e.job_id: e.state for e in J.load_jobs()}
    assert by["con-failed"] == J.JobState.FAILED


def test_stale_running_consolidation_is_superseded():
    # A running consolidation only blocks work it already covers. When a
    # facts-bearing job ENDS after it started, its input is stale — the
    # trigger fires anyway and the new run supersedes it (Rust cancels
    # the live one before submitting).
    import json as _json
    import os as _os
    from pathlib import Path as _P

    m = _members(3)
    # Prior completed consolidation long ago, so "new work" is measured
    # against it.
    _job("c-done", [], NOW - timedelta(hours=3),
         NOW - timedelta(hours=2), kind="consolidation")
    # Running consolidation started 30 min ago...
    J.record_job_start("c-run", "consolidation", [], set_id="golden")
    p = _P(_os.environ["BASEVAULT_JOBS_MANIFEST"])
    data = _json.loads(p.read_text())
    for e in data:
        if e["job_id"] in ("c-done", "c-run"):
            e["set"] = "golden"
        if e["job_id"] == "c-run":
            e["started_at"] = (NOW - timedelta(minutes=30)) \
                .isoformat().replace("+00:00", "Z")
    p.write_text(_json.dumps(data))
    # ...but a full ingest ENDED 10 min ago — after c-run started.
    _job("j-new", m, NOW - timedelta(minutes=20), NOW - timedelta(minutes=10))

    assert C.should_consolidate("golden", NOW)   # supersede fires

    # Flip the ending to BEFORE c-run started → covered → blocked.
    data = _json.loads(p.read_text())
    for e in data:
        if e["job_id"] == "j-new":
            ts = (NOW - timedelta(minutes=40)).isoformat().replace("+00:00", "Z")
            e["updated_at"] = ts
            e["finished_at"] = ts
    p.write_text(_json.dumps(data))
    assert not C.should_consolidate("golden", NOW)


def test_deleted_set_cancels_consolidation_outright(tmp_path, monkeypatch):
    # Set deleted while the job sat paused/queued → the segment cancels
    # itself at startup (fires its own token so the wind-down settles
    # CANCELLED) and stamps the run dir — never runs, never errors.
    from engine.job_cancel import CancelToken, RunCancelled
    from engine.phases.stage_run import StageRunContext
    from engine.llm_log import KernelTelemetryHook

    monkeypatch.setenv("BASEVAULT_JOBS_ROOT", str(tmp_path / "jobs"))
    run_dir = tmp_path / "jobs" / "consolidation" / "consol-x"
    run_dir.mkdir(parents=True)
    (run_dir / "paused.flag").write_text("")

    tok = CancelToken()

    class _LogState:
        cancel_token = tok

    class _Env:
        _llm_hooks = [KernelTelemetryHook.__new__(KernelTelemetryHook)]
    _Env._llm_hooks[0]._log_state = _LogState()

    ctx = StageRunContext(
        run_dir=run_dir, mode=None, resume_from="start",
        log_write=lambda *a: None, log_stage=lambda *a: None,
        emit=lambda *a, **k: None,
        reemit_total=lambda *a: None, progress_tracker=None,
        live_hook=None, mark_run_terminal=lambda *a, **k: None,
        env=_Env(),
    )
    with pytest.raises(RunCancelled):
        C.run_consolidation_segment("ghost-set", "S", "neutral", seam=ctx)
    assert tok.cancelled and tok.reason == "cancelled"
    assert not (run_dir / "paused.flag").exists()      # stamped on disk
    assert "cycle_cancelled" in (run_dir / "llm-calls.jsonl").read_text()


def _set_field(job_id, key, val):
    import json, os
    from pathlib import Path
    p = Path(os.environ["BASEVAULT_JOBS_MANIFEST"])
    data = json.loads(p.read_text())
    for e in data:
        if e["job_id"] == job_id:
            e[key] = val
    p.write_text(json.dumps(data))


def test_deleted_member_triggers_reconsolidation():
    """A delete that drops a member the last consolidation COVERED makes the
    set-vault stale → re-consolidate over the survivors, even with no new
    ingestion. A fresh consolidation clears it. This holds down to a lone
    survivor (single-file consolidation); only emptying the set stops firing
    (the delete cascade then drops the set-vault)."""
    m = _members(3)
    _job("j1", m, NOW - timedelta(hours=3), NOW - timedelta(hours=2))
    _job("c1", m, NOW - timedelta(hours=2), NOW - timedelta(hours=1),
         kind="consolidation")
    _set_field("c1", "set", "golden")
    assert not C.should_consolidate("golden", NOW)          # steady state

    S.remove_from_set([m[2]], "golden")                     # 3 → 2, a covered
    assert C.should_consolidate("golden", NOW)              # member gone → fire

    _job("c2", m[:2], NOW - timedelta(minutes=30),          # re-consolidate
         NOW - timedelta(minutes=10), kind="consolidation")
    _set_field("c2", "set", "golden")
    assert not C.should_consolidate("golden", NOW)          # cleared

    S.remove_from_set([m[1]], "golden")                     # 2 → 1, a covered
    assert C.should_consolidate("golden", NOW)              # re-consolidate survivor

    S.remove_from_set([m[0]], "golden")                     # 1 → 0, set empty
    assert not C.should_consolidate("golden", NOW)          # nothing to consolidate


def test_facts_source_job_ignores_consolidation(tmp_path, monkeypatch):
    """facts_source_job must return a file's own INGESTION job, never a
    consolidation — the consolidation records its member files and has a facts
    dir (copied members), so without the kind filter it would feed its MERGED
    output (incl. deleted members) back into the next consolidation."""
    import os
    monkeypatch.setenv("BASEVAULT_JOBS_ROOT", str(tmp_path / "jobs"))
    jobs = tmp_path / "jobs"

    _job("ing", ["/in/f0.md"], NOW - timedelta(hours=2), NOW - timedelta(hours=1))
    (jobs / "ingestion-full" / "ing" / "stages" / "03-extraction" / "facts").mkdir(parents=True)
    # a LATER consolidation that recorded f0 as a member, also with a facts dir
    _job("consol", ["/in/f0.md"], NOW - timedelta(minutes=30),
         NOW - timedelta(minutes=10), kind="consolidation")
    (jobs / "consolidation" / "consol" / "stages" / "03-extraction" / "facts").mkdir(parents=True)

    src = C.facts_source_job("/in/f0.md")
    assert src is not None and os.path.basename(str(src)) == "ing"
