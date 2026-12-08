"""Progress-bar invariants: one ledger owns numerator AND denominator.

The run-row bar renders `completed / total` from the latest
`progress_tick`. Both numbers must come from the same tracker
snapshot, and that snapshot must satisfy:

  (i)   an in-flight stage's denominator stays strictly above its
        completed count, whatever pushed actuals past the estimate
        (halving pairs, embedding batches, retries-as-leaves);
  (iii) re-registering a stage with the real plan at fan-out adopts
        the plan, but never drops an in-flight stage to (or below)
        what it has already completed.

Invariant (ii) — the bar is the tick's own done / total, so it steps
back when the denominator is revised — is a display concern pinned in
App.test.jsx.
"""
from __future__ import annotations

import pytest

from engine.progress import ProgressTracker, _dispatch_gap_seconds


# ── (i) in-flight stage < 100% ─────────────────────────────────────


def test_inflight_stage_estimate_grows_past_actuals():
    """Extract estimated at 54, halving pushes actual leaves to 56.
    Every intermediate snapshot must keep the stage's estimate above
    its completed count — the reported '54/54 while 56 done'."""
    t = ProgressTracker()
    t.register_stage("extract", "m", 54)
    t.register_stage("entities", "m", 10)
    t.mark_stage_started("extract")
    for _ in range(56):
        t.record_call("extract", 1.0)
        s = t._stages["extract"]
        assert s.est_calls > s.completed_calls, (
            f"in-flight extract est {s.est_calls} <= completed "
            f"{s.completed_calls}: the stage reads as done while running")


def test_pipeline_total_dominates_completed_through_overrunning_stages():
    """Stage shape of a real on-disk run: entities over-runs its
    estimate, then embeddings issues 34 batches against its
    one-unit estimate. Replay it through the tracker and check the
    snapshot the tick is built from after every call."""
    t = ProgressTracker()
    plan = {"entities": 20, "patterns": 13, "insights": 1,
            "actions": 1, "embeddings": 1}
    actual = {"entities": 33, "patterns": 13, "insights": 1,
              "actions": 1, "embeddings": 34}
    for stage, est in plan.items():
        t.register_stage(stage, "m", est)
    for stage, n in actual.items():
        t.mark_stage_started(stage)
        for _ in range(n):
            t.record_call(stage, 0.5)
            snap = t.snapshot()
            assert snap["completed_calls_pipeline"] < snap["total_calls_pipeline"], (
                f"{stage}: completed {snap['completed_calls_pipeline']} >= "
                f"total {snap['total_calls_pipeline']} while the stage is in flight")
        t.mark_stage_finished(stage)
    snap = t.snapshot()
    # Finished: the denominator is exactly the real work, no phantom units.
    assert snap["total_calls_pipeline"] == sum(actual.values())
    assert snap["completed_calls_pipeline"] == sum(actual.values())


def test_late_credit_on_finished_stage_never_exceeds_total():
    """A credit that lands after its stage was closed (calls drain
    after the runner moved on) must widen the finished stage too."""
    t = ProgressTracker()
    t.register_stage("extract", "m", 3)
    t.register_stage("entities", "m", 5)
    t.mark_stage_started("extract")
    for _ in range(3):
        t.record_call("extract", 1.0)
    t.mark_stage_finished("extract")
    t.record_call("extract", 1.0)
    snap = t.snapshot()
    assert snap["completed_calls_pipeline"] <= snap["total_calls_pipeline"]
    assert t._stages["extract"].est_calls == 4


def test_replayed_cache_key_credits_once():
    """A resumed cycle re-serves the prior cycle's successes from the
    LLM cache. One cache_key is one unit of work — it credits once,
    including keys seeded from the prior cycle's jsonl."""
    t = ProgressTracker()
    t.register_stage("extract", "m", 10)
    t.mark_stage_started("extract")
    t.seed_credited_cache_keys({"k-prior"})
    t.record_call("extract", 1.0, cache_key="k-prior")
    t.record_call("extract", 1.0, cache_key="k1")
    t.record_call("extract", 0.0, cache_key="k1")
    t.record_call("extract", 1.0)  # no key: counts individually
    assert t._stages["extract"].completed_calls == 2


def test_ingestion_phase_credits_vision_stage():
    """Vision calls are labelled 'ingestion' in the call log but the
    tracker registers them under 'vision'. Without the alias the
    credit is dropped: vision snaps to 0 on finish and the total
    shrinks under a numerator that already counted those calls."""
    t = ProgressTracker()
    t.register_stage("vision", "v", 4)
    t.mark_stage_started("vision")
    for _ in range(4):
        t.record_call("ingestion", 2.0)
    assert t._stages["vision"].completed_calls == 4
    t.mark_stage_finished("vision")
    assert t.compute_pipeline_total_calls() == 4


def test_resumed_stage_reentered_after_seed_is_in_flight_again():
    """Resume seeds every stage seen in the prior cycle's log as
    finished at its count. The stage the run resumes INTO is running
    again, so the in-flight floor applies to it."""
    t = ProgressTracker()
    t.register_stage("embeddings", "e", 30)
    s = t._stages["embeddings"]
    s.completed_calls = 30
    s.mark_started(0.0)
    s.mark_finished(1.0)
    t.mark_stage_started("embeddings")
    assert s.finished_at is None
    assert s.est_calls == 31
    t.record_call("embeddings", 0.1)
    snap = t.snapshot()
    assert snap["completed_calls_pipeline"] < snap["total_calls_pipeline"]


# ── (iii) denominator adopts actuals at fan-out ────────────────────


def test_fanout_reregistration_adopts_plan():
    """Preflight registers every stage from a pre-scan guess; extract
    fan-out re-registers with the real plan. The next total is the
    plan, not the guess (the 187 -> 259 revision)."""
    t = ProgressTracker()
    guess = {"extract": 60, "entities": 40, "patterns": 60,
             "insights": 10, "actions": 10, "embeddings": 7}
    for stage, est in guess.items():
        t.register_stage(stage, "m", est)
    assert t.compute_pipeline_total_calls() == 187
    t.mark_stage_started("extract")
    for _ in range(10):
        t.record_call("extract", 1.0)
    plan = {"extract": 120, "entities": 60, "patterns": 60,
            "insights": 10, "actions": 8, "embeddings": 1}
    for stage, est in plan.items():
        t.register_stage(stage, "m", est)
    assert t.compute_pipeline_total_calls() == sum(plan.values()) == 259


def test_fanout_reregistration_keeps_inflight_stage_above_completed():
    """`_reemit_total(remaining=0)` re-registers the current stage at
    exactly its completed count — and a downward refinement can ask
    for less. Either way an in-flight stage must stay above its
    actuals until `mark_stage_finished`."""
    t = ProgressTracker()
    t.register_stage("extract", "m", 20)
    t.mark_stage_started("extract")
    for _ in range(10):
        t.record_call("extract", 1.0)
    t.register_stage("extract", "m", 10)  # completed + remaining(0)
    assert t._stages["extract"].est_calls == 11
    t.register_stage("extract", "m", 5)   # refined below actuals
    assert t._stages["extract"].est_calls == 11
    t.mark_stage_finished("extract")
    assert t._stages["extract"].est_calls == 10


# ── the tick carries both numbers from one snapshot ────────────────


def _capture_progress_out(monkeypatch):
    from engine import runner
    sent: list[dict] = []
    monkeypatch.setattr(runner, "_progress_out", lambda p: sent.append(dict(p)))
    return sent


def test_tick_carries_completed_and_total_from_one_snapshot(monkeypatch):
    from engine import runner
    sent = _capture_progress_out(monkeypatch)
    rs = runner.RunState()
    t = ProgressTracker()
    t.register_stage("extract", "m", 2)
    t.mark_stage_started("extract")
    rs.progress_tracker = t
    rs.stage = "extract"
    for _ in range(3):
        t.record_call("extract", 1.0)
        rs.emit()
    ticks = [p for p in sent if p.get("stage") == "extract"]
    assert ticks, "emit() produced no extract tick"
    last = ticks[-1]
    assert last.get("completed") == 3
    assert last["completed"] < last["total"]


class _Phase:
    def __init__(self, pn):
        self._pn = pn

    def name(self):
        return self._pn


class _Env:
    def __init__(self, pn):
        self.phase = _Phase(pn)


def _ok():
    from kernel.abstractions import LlmResponse
    return LlmResponse(None, "x", None, 3, 5, 0, 0, 0.02, 0.1)


def test_cache_hit_completion_emits_a_tick(monkeypatch):
    """Cache hits credit the tracker; the tick that carries the new
    count must go out too, or a fully-cached resume freezes the bar."""
    from engine import runner
    from kernel.enums import PhaseName, RetryType
    rs = runner.RunState()
    emits: list[int] = []
    monkeypatch.setattr(rs, "emit", lambda: emits.append(1))
    t = ProgressTracker()
    t.register_stage("extract", "m", 5)
    rs.progress_tracker = t
    hook = runner._KernelLiveProgressHook(rs)
    hook.hook_llm_completed(None, _Env(PhaseName.EXTRACTION_LLM), _ok(), RetryType.NO_RETRY, True, False)
    assert t._stages["extract"].completed_calls == 1
    assert emits, "cache-hit credit was not followed by a progress tick"
    assert rs.in_flight_calls == 0


def test_hook_credits_vision_phase_to_vision_stage(monkeypatch):
    from engine import runner
    from kernel.enums import PhaseName, RetryType
    rs = runner.RunState()
    monkeypatch.setattr(rs, "emit", lambda: None)
    t = ProgressTracker()
    t.register_stage("vision", "v", 3)
    rs.progress_tracker = t
    hook = runner._KernelLiveProgressHook(rs)
    hook.hook_llm_completed(None, _Env(PhaseName.INGESTION_VISION), _ok(), RetryType.NO_RETRY, False, False)
    assert t._stages["vision"].completed_calls == 1


def test_bootstrap_returns_prior_cycle_cache_keys(tmp_path):
    from engine.runner import _bootstrap_cache_keys_from_jsonl
    import json
    p = tmp_path / "llm-calls.jsonl"
    rows = [
        {"event": "begin", "call_id": "0001", "stage": "extract"},
        {"event": "end", "call_id": "0001", "success": True, "cache_key": "a"},
        {"event": "begin", "call_id": "0002", "stage": "extract"},
        {"event": "end", "call_id": "0002", "success": False, "cache_key": "b"},
    ]
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    assert _bootstrap_cache_keys_from_jsonl(p) == {"a"}


# ── (iii) the denominator counts only work the job will do ───────────


SYNTHESIS_STAGES = {"entities", "patterns", "insights", "actions"}
ALL_STAGES_EST = {"vision": 3, "timeprop": 1, "extract": 4, "entities": 3,
                  "patterns": 6, "insights": 1, "actions": 1, "embeddings": 1}


def _full_job_stages(monkeypatch, per_file_synthesis):
    from engine import runner
    from engine.jobs import ingestion_full_job
    monkeypatch.setattr(ingestion_full_job, "_per_file_synthesis_enabled",
                        lambda: per_file_synthesis)
    return runner._job_tracker_stages("ingestion-full")


def _restricted_ctx(tmp_path, stages, resume_from="start"):
    from engine.phases.stage_run import StageRunContext
    t = ProgressTracker()
    t.restrict_to(stages)
    return StageRunContext(run_dir=tmp_path, progress_tracker=t,
                           resume_from=resume_from,
                           extras={"stage_model_map": {}}), t


def test_full_job_stages_exclude_the_synthesis_it_skips(monkeypatch):
    """The per-file synthesis tail is off by default (set consolidation
    owns it) and vision is the fast job's: neither is the full job's
    work, so neither may enter its denominator."""
    stages = _full_job_stages(monkeypatch, per_file_synthesis=False)
    assert stages == {"timeprop", "extract", "embeddings"}


def test_full_job_with_per_file_synthesis_counts_the_tail(monkeypatch):
    assert SYNTHESIS_STAGES <= _full_job_stages(monkeypatch, per_file_synthesis=True)


def test_full_pipeline_counts_every_stage():
    from engine import runner
    from engine.progress import PIPELINE_STAGES
    # entities_dedupe has a model of its own but no row: its calls
    # are credited to entities.
    assert runner._job_tracker_stages("full-pipeline") == (
        set(PIPELINE_STAGES) - {"entities_dedupe"})


def test_full_job_fresh_acquisition_counts_only_its_stages(monkeypatch, tmp_path):
    from engine.jobs import ingestion_full_job_driver as drv
    monkeypatch.setattr(drv, "_fast_documents_for_source", lambda p: ["doc"])
    monkeypatch.setattr(drv, "_seed_fast_stage0_marker", lambda *a: None)
    ctx, t = _restricted_ctx(tmp_path, _full_job_stages(monkeypatch, False))
    drv.acquire_full_documents(ctx, ["in.md"], ALL_STAGES_EST)
    assert t.compute_pipeline_total_calls() == 1 + 4 + 1  # timeprop + extract + embeddings


def test_full_job_deep_resume_counts_only_its_stages(monkeypatch, tmp_path):
    """A synthesis-off full job resumed past extraction re-registers
    upcoming stages from a fresh estimate: the skipped synthesis tail
    must not come back in through the resume path."""
    from engine import files_manifest
    from engine.phases import extraction
    monkeypatch.setattr(extraction, "_load_facts_by_topic", lambda d: {})
    monkeypatch.setattr(extraction, "_load_documents", lambda d: [])
    monkeypatch.setattr(files_manifest, "load_manifest", lambda *a, **k: [])
    monkeypatch.setattr(files_manifest, "position_index", lambda m: {})
    monkeypatch.setattr(extraction, "_estimate_per_stage",
                        lambda ctx, docs: dict(ALL_STAGES_EST))
    monkeypatch.setattr(extraction, "_actual_calls_per_stage",
                        lambda d: {"timeprop": 1, "extract": 5})
    ctx, t = _restricted_ctx(tmp_path, _full_job_stages(monkeypatch, False),
                             resume_from="entities")
    extraction.load_extract_resume(ctx)
    assert set(t._stages) & SYNTHESIS_STAGES == set()
    assert t.compute_pipeline_total_calls() == 1 + 5 + 1


def test_mid_run_estimate_for_a_stage_the_job_skips_is_ignored(monkeypatch):
    """The entities boundary still announces summarize batches; a job
    whose composition has no summarize must not count them."""
    t = ProgressTracker()
    t.restrict_to(_full_job_stages(monkeypatch, False))
    t.register_stage("extract", "m", 4)
    t.register_stage("entities", "m", 3)
    assert t.compute_pipeline_total_calls() == 4


def _credited_tracker():
    t = ProgressTracker()
    t.register_stage("extract", "m", 4)
    t.register_stage("patterns", "m", 6)  # never entered
    t.mark_stage_started("extract")
    for _ in range(3):
        t.record_call("extract", 1.0)
    return t


def test_settle_progress_leaves_a_final_tick_at_actuals(monkeypatch):
    """At the end of a run every stage collapses to its actuals; the
    ledger's last tick must carry that settled total, so the final
    count equals the completed calls instead of the last in-flight
    estimate."""
    from engine import runner
    sent = _capture_progress_out(monkeypatch)
    rs = runner.RunState()
    rs.progress_tracker = _credited_tracker()
    rs.stage = "extract"
    rs.settle_progress()
    last = [p for p in sent if "completed" in p][-1]
    assert last["completed"] == last["total"] == 3


def test_settle_collapses_a_finished_stage_widened_after_it_finished():
    """A resume re-registers finished stages at issued-call counts; a
    finished stage then holds more than its actuals until settle."""
    t = ProgressTracker()
    t.register_stage("extract", "m", 4)
    t.mark_stage_started("extract")
    t.record_call("extract", 1.0)
    t.record_call("extract", 1.0)
    t.mark_stage_finished("extract")
    t.register_stage("extract", "m", 7)
    assert t.compute_pipeline_total_calls() == 7
    t.settle()
    snap = t.snapshot()
    assert snap["completed_calls_pipeline"] == snap["total_calls_pipeline"] == 2


def test_completed_empty_run_settles_to_actuals(capsys):
    """Empty after the split: the remaining stages are aborted, so their
    estimates must leave the ledger before the run reports done."""
    from engine.jobs.pipeline_job_driver import close_extract_empty
    from engine.phases.stage_run import StageRunContext
    t = _credited_tracker()
    ticks = []
    ctx = StageRunContext(
        progress_tracker=t,
        emit=lambda: ticks.append(t.snapshot()),
        mark_run_terminal=lambda *a, **k: ticks.append("terminal"),
    )
    close_extract_empty(ctx, 3)
    assert ticks[-1] == "terminal"
    settled = ticks[-2]
    assert settled["completed_calls_pipeline"] == settled["total_calls_pipeline"] == 3
    assert '"stage": "done"' in capsys.readouterr().out


# ── credit parity: live hook == resume seed == the call log's leaf count ──


def _keyed_hook(monkeypatch):
    """A live hook whose calls carry distinct cache keys (a retry on
    another model or with reasoning off is a different key)."""
    from engine import llm_log, runner
    monkeypatch.setattr(llm_log, "call_cache_key", lambda call, env: call)
    rs = runner.RunState()
    monkeypatch.setattr(rs, "emit", lambda: None)
    t = ProgressTracker()
    t.register_stage("extract", "m", 5)
    t.mark_stage_started("extract")
    rs.progress_tracker = t
    return runner._KernelLiveProgressHook(rs), t


def _resp(status):
    from kernel.abstractions import LlmResponse
    return LlmResponse(status, "", None, 3, 0, 0, 0, 0.02, 0.1)


def test_retried_success_credits_only_its_terminal_child(monkeypatch):
    """An empty reply is a success the kernel can still retry (reasoning
    off, then a fallback model). The chain is one unit of work: the call
    log's leaf count credits only the child, so the live hook must too."""
    from kernel.enums import LlmStatus, PhaseName, RetryType
    hook, t = _keyed_hook(monkeypatch)
    env = _Env(PhaseName.EXTRACTION_LLM)
    hook.hook_llm_completed("key-a", env, _resp(LlmStatus.SUCCESS_EMPTY),
                            RetryType.REASONING_OFF, False, False)
    hook.hook_llm_completed("key-b", env, _resp(LlmStatus.SUCCESS_EMPTY),
                            RetryType.MODEL_FALLBACK, False, False)
    hook.hook_llm_completed("key-c", env, _resp(LlmStatus.SUCCESS_MODEL_FALLBACK),
                            RetryType.NO_RETRY, False, False)
    assert t._stages["extract"].completed_calls == 1


def test_terminal_empty_reply_is_credited(monkeypatch):
    """An empty reply the kernel accepts (no retry) is a finished unit."""
    from kernel.enums import LlmStatus, PhaseName, RetryType
    hook, t = _keyed_hook(monkeypatch)
    hook.hook_llm_completed("key-a", _Env(PhaseName.EXTRACTION_LLM),
                            _resp(LlmStatus.SUCCESS_EMPTY),
                            RetryType.NO_RETRY, False, False)
    assert t._stages["extract"].completed_calls == 1


def _write_jsonl(path, events):
    import json
    path.write_text("".join(json.dumps(e) + "\n" for e in events))


def _retried_chain_log(path):
    _write_jsonl(path, [
        {"event": "begin", "call_id": "p", "stage": "extract", "model": "m"},
        {"event": "end", "call_id": "p", "success": True, "cache_key": "key-a",
         "duration_ms": 900},
        {"event": "begin", "call_id": "c", "stage": "extract", "model": "m2",
         "retry_of_call_id": "p"},
        {"event": "end", "call_id": "c", "success": True, "cache_key": "key-b",
         "duration_ms": 800},
        {"event": "begin", "call_id": "x", "stage": "extract", "model": "m"},
        {"event": "end", "call_id": "x", "success": True, "cache_key": "key-x",
         "duration_ms": 700},
    ])


def test_resume_seed_counts_the_same_leaves_as_the_live_hook(tmp_path):
    """Two units of work (a retried chain and a plain call): the resume
    seed must say 2, not the 3 successful ends on disk."""
    from engine.runner import _bootstrap_per_stage_from_jsonl
    p = tmp_path / "llm-calls.jsonl"
    _retried_chain_log(p)
    assert _bootstrap_per_stage_from_jsonl(p)["extract"]["count"] == 2


def test_resume_seeds_only_credited_cache_keys(tmp_path):
    """The retried parent's key was never credited; seeding it would make
    a later cache replay of that key look like already-counted work."""
    from engine.runner import _bootstrap_cache_keys_from_jsonl
    p = tmp_path / "llm-calls.jsonl"
    _retried_chain_log(p)
    assert _bootstrap_cache_keys_from_jsonl(p) == {"key-b", "key-x"}


def test_concurrent_ticks_publish_in_snapshot_order(monkeypatch):
    """Two completions race: the first emitter takes its snapshot
    (completed=1) and stalls before publishing; the second credits and
    emits (completed=2). Published ticks must stay in snapshot order —
    a late completed=1 after 2 would walk the visible count backward."""
    import threading
    from engine import runner
    sent = _capture_progress_out(monkeypatch)
    rs = runner.RunState()
    t = ProgressTracker()
    t.register_stage("extract", "m", 5)
    t.mark_stage_started("extract")
    rs.progress_tracker = t
    rs.stage = "extract"

    snapped, release = threading.Event(), threading.Event()
    real_snapshot = t.snapshot
    holder = {}

    def stalling_snapshot():
        snap = real_snapshot()
        if threading.current_thread() is holder.get("a"):
            snapped.set()
            release.wait(5)
        return snap

    monkeypatch.setattr(t, "snapshot", stalling_snapshot)
    t.record_call("extract", 1.0)
    a = threading.Thread(target=rs.emit)
    holder["a"] = a
    a.start()
    assert snapped.wait(5)

    def second():
        t.record_call("extract", 1.0)
        rs.emit()

    b = threading.Thread(target=second)
    b.start()
    b.join(0.5)  # unserialized, B publishes completed=2 here
    release.set()
    a.join(5)
    b.join(5)
    completed = [p["completed"] for p in sent if "completed" in p]
    assert completed == sorted(completed), completed


# ── resume ledger policy: one seed for every job, prior work kept ─────


def _seed_rs(stages=None):
    from engine import runner
    rs = runner.RunState()
    rs.stage_model_map = {}
    t = ProgressTracker()
    if stages is not None:
        t.restrict_to(stages)
    rs.progress_tracker = t
    return rs, t


def test_resume_keeps_prior_work_in_a_stage_the_job_no_longer_runs(monkeypatch, tmp_path):
    """Paused with per-file synthesis on, resumed with it off: the
    `patterns` success on disk is work the run did. Seeding it must not
    crash, must keep it as finished actuals, and must keep its cache key
    seeded (counts and keys follow one decision)."""
    from engine import runner
    _write_jsonl(tmp_path / "llm-calls.jsonl", [
        {"event": "begin", "call_id": "e", "stage": "extract", "model": "m"},
        {"event": "end", "call_id": "e", "success": True, "cache_key": "k-e"},
        {"event": "begin", "call_id": "p", "stage": "patterns", "model": "m"},
        {"event": "end", "call_id": "p", "success": True, "cache_key": "k-p"},
    ])
    rs, t = _seed_rs(_full_job_stages(monkeypatch, per_file_synthesis=False))
    runner._seed_tracker_from_prior_cycles(rs, tmp_path, "m")
    assert t._stages["patterns"].completed_calls == 1
    assert t._stages["patterns"].finished_at is not None
    t.register_stage("patterns", "m", 6)  # a later estimate stays refused
    t.record_call("patterns", 1.0, cache_key="k-p")  # a replay credits nothing
    snap = t.snapshot()
    assert snap["completed_calls_pipeline"] == snap["total_calls_pipeline"] == 2


def test_fresh_timeprop_credit_counts_and_matches_its_resume_seed(monkeypatch, tmp_path):
    """No estimate covers timeprop, so its row never existed: a fresh
    run dropped its successes while a resume seeded them from disk."""
    from engine import runner
    from kernel.enums import LlmStatus, PhaseName, RetryType
    stages = _full_job_stages(monkeypatch, per_file_synthesis=False)

    rs, fresh = _seed_rs(stages)
    monkeypatch.setattr(rs, "emit", lambda: None)
    fresh.register_stage("extract", "m", 4)
    hook = runner._KernelLiveProgressHook(rs)
    hook.hook_llm_completed(None, _Env(PhaseName.TIMEPROP), _resp(LlmStatus.OK),
                            RetryType.NO_RETRY, False, False)
    assert fresh.snapshot()["completed_calls_pipeline"] == 1

    _write_jsonl(tmp_path / "llm-calls.jsonl", [
        {"event": "begin", "call_id": "t", "stage": "timeprop", "model": "m"},
        {"event": "end", "call_id": "t", "success": True, "cache_key": "k-t"},
    ])
    rs2, resumed = _seed_rs(stages)
    runner._seed_tracker_from_prior_cycles(rs2, tmp_path, "m")
    assert (resumed.snapshot()["completed_calls_pipeline"]
            == fresh.snapshot()["completed_calls_pipeline"])


def test_resumed_consolidation_first_tick_carries_prior_work(monkeypatch, tmp_path):
    """A paused consolidation resubmits under the same run id. Its first
    tick must carry the prior cycles' credited leaves (the leaf count the
    row showed before), and a replay of one must not count twice."""
    from engine import runner
    sent = _capture_progress_out(monkeypatch)
    _write_jsonl(tmp_path / "llm-calls.jsonl", [
        {"event": "begin", "call_id": "a", "stage": "entities", "model": "m"},
        {"event": "end", "call_id": "a", "success": True, "cache_key": "k-a"},
        {"event": "begin", "call_id": "b", "stage": "patterns", "model": "m"},
        {"event": "end", "call_id": "b", "success": True, "cache_key": "k-b"},
        {"event": "begin", "call_id": "c", "stage": "patterns", "model": "m"},
        {"event": "end", "call_id": "c", "success": True, "cache_key": "k-c"},
    ])
    monkeypatch.setattr(runner, "_resolve_stage_model_map_for_run",
                        lambda mode, spec: {})

    class _Spec:
        def model(self):
            return "m"

    rs = runner.RunState()
    rs.run_dir = tmp_path
    runner._start_consolidation_progress(rs, None, _Spec(), is_local=False)
    rs.stage = "patterns"
    rs.emit()
    first = [p for p in sent if "completed" in p][0]
    assert first["completed"] == 3
    assert first["total"] == 3
    rs.progress_tracker.record_call("patterns", 1.0, cache_key="k-b")
    assert rs.progress_tracker.snapshot()["completed_calls_pipeline"] == 3


# ── call ids across cycles ────────────────────────────────────────────


def _cycle(rs, stage, retry_child=False):
    """One cycle of real telemetry: cycle_start, then a successful call
    (and, optionally, a successful retry of it), via the call-log writer."""
    from engine.llm_log import begin_stat_record, emit_cycle_event, finalize_stat_record
    emit_cycle_event("cycle_start", {"run_id": rs.run_dir.name}, state=rs.log_state)
    cid = begin_stat_record(stage, None, "m", state=rs.log_state)
    finalize_stat_record(cid, success=True, duration_ms=10, error=None, state=rs.log_state)
    if retry_child:
        child = begin_stat_record(stage, None, "m", attempt=2,
                                  retry_of_call_id=cid, state=rs.log_state)
        finalize_stat_record(child, success=True, duration_ms=10, error=None,
                             state=rs.log_state)


def test_resumed_cycle_appends_fresh_ids_and_both_cycles_seed(tmp_path):
    """A paused consolidation resubmits under the same run id and appends
    to the same call log. Cycle 1 wrote a retry 0001 -> 0002; cycle 2's
    first call must not reuse 0001, or the next seed would take it for
    cycle 1's retry parent and lose it."""
    from engine import runner
    rs1 = runner.RunState()
    rs1.run_dir = tmp_path
    runner._wire_call_log(rs1)
    _cycle(rs1, "entities", retry_child=True)

    rs2 = runner.RunState()  # the resumed process: fresh telemetry state
    rs2.run_dir = tmp_path
    assert runner._wire_call_log(rs2) == 2
    _cycle(rs2, "patterns")

    seed = runner._bootstrap_per_stage_from_jsonl(tmp_path / "llm-calls.jsonl")
    assert {k: v["count"] for k, v in seed.items()} == {"entities": 1, "patterns": 1}


def test_resume_reader_scopes_reused_ids_to_their_cycle(tmp_path):
    """A log written before every job bootstrapped its id counter reuses
    0001 across cycles. Scoped to cycles, both stages and both credited
    keys survive the seed."""
    from engine import runner
    p = tmp_path / "llm-calls.jsonl"
    _write_jsonl(p, [
        {"event": "cycle_start"},
        {"event": "begin", "call_id": "0001", "stage": "entities", "model": "m"},
        {"event": "end", "call_id": "0001", "success": True, "cache_key": "k-1a"},
        {"event": "begin", "call_id": "0002", "stage": "entities", "model": "m",
         "retry_of_call_id": "0001"},
        {"event": "end", "call_id": "0002", "success": True, "cache_key": "k-1b"},
        {"event": "cycle_start"},
        {"event": "begin", "call_id": "0001", "stage": "patterns", "model": "m"},
        {"event": "end", "call_id": "0001", "success": True, "cache_key": "k-2"},
    ])
    seed = runner._bootstrap_per_stage_from_jsonl(p)
    assert {k: v["count"] for k, v in seed.items()} == {"entities": 1, "patterns": 1}
    assert runner._bootstrap_cache_keys_from_jsonl(p) == {"k-1b", "k-2"}


# ── every row the tracker expects is a row a call credits ────────────


def _creditable_stages() -> set[str]:
    from kernel.enums import PhaseName
    from engine.llm_log import stage_label
    from engine.progress import tracker_stage
    return {tracker_stage(stage_label(pn)) for pn in PhaseName}


def test_every_expected_row_is_one_a_call_credits():
    """A row no call can credit holds its estimate until the run
    settles: entities_dedupe (its calls are logged and credited as
    `entities`) kept one task and ~32 s in every consolidation tick."""
    from engine.jobs.consolidation_job_driver import _register_synthesis_stages
    from engine.phases.stage_run import StageRunContext
    from engine.progress import PHASE_TRACKER_STAGES, estimate_pipeline
    creditable = _creditable_stages()
    for phase, stages in PHASE_TRACKER_STAGES.items():
        assert set(stages) <= creditable, phase
    est = estimate_pipeline({"n_text_files": 2, "text_bytes": 90_000, "n_topics": 6})
    assert set(est.calls_per_stage) <= creditable
    t = ProgressTracker()
    _register_synthesis_stages(
        StageRunContext(progress_tracker=t, extras={"stage_model_map": {}}), 6)
    assert set(t._stages) <= creditable


# ── the time remaining prices only planned work ───────────────────────


def test_a_stage_past_its_plan_prices_its_last_round():
    """Extract planned at 8 makes 27 calls (more splits, halve retries).
    While it runs it has a call left, a last round on 16 lanes, so it
    reads two calls' time, not 0 s, which the row showed as "taking
    longer than estimated" at once."""
    t = ProgressTracker(
        historical_durations={("extract", "m"): [30.0] * 5})
    t.register_stage("extract", "m", 8)
    t.mark_stage_started("extract")
    for _ in range(8):
        t.record_call("extract", 30.0)
    assert t.compute_total_eta_seconds() == pytest.approx(60.0)
    for _ in range(19):
        t.record_call("extract", 30.0)
        snap = t.snapshot()
        assert snap["eta_seconds"] == pytest.approx(60.0)
        assert snap["completed_calls_pipeline"] < snap["total_calls_pipeline"]
    t.mark_stage_finished("extract")
    assert t.compute_total_eta_seconds() == 0.0


def test_stage_within_its_plan_prices_the_calls_left():
    t = ProgressTracker(
        parallelism_per_stage={"extract": 1},
        historical_durations={("extract", "m"): [30.0] * 5})
    t.register_stage("extract", "m", 8)
    t.mark_stage_started("extract")
    for _ in range(5):
        t.record_call("extract", 30.0)
    # Three calls left, one after another, one dispatch gap apart.
    assert t.compute_total_eta_seconds() == pytest.approx(
        90.0 + 2 * _dispatch_gap_seconds("m", local=False))
    t.record_call("extract", 30.0)
    t.record_call("extract", 30.0)
    t.record_call("extract", 30.0)
    assert t.compute_total_eta_seconds() == pytest.approx(30.0)
    t.mark_stage_finished("extract")
    assert t.compute_total_eta_seconds() == 0.0


def test_embeddings_time_comes_from_its_batch_plan():
    """Embeddings stays ONE task in the count but its time is the batch
    plan: 86 batches left is not one 0.3 s call left."""
    t = ProgressTracker(parallelism_per_stage={"embeddings": 1})
    t.register_stage("embeddings", "e", 1, planned_calls=86)
    t.mark_stage_started("embeddings")
    assert t.compute_pipeline_total_calls() == 1
    start = t.compute_total_eta_seconds()
    for _ in range(43):
        t.record_call("embeddings", 0.3)
    half = t.compute_total_eta_seconds()
    assert 0.0 < half < start
    for _ in range(43):
        t.record_call("embeddings", 0.3)
    assert 0.0 < t.compute_total_eta_seconds() < half  # one batch while it runs
    snap = t.snapshot()
    assert snap["completed_calls_pipeline"] == 86
    assert snap["total_calls_pipeline"] == 87


def test_full_job_plans_extract_from_the_fast_jobs_splits(monkeypatch, tmp_path):
    """The full job reuses the fast job's splits, so it knows its extract
    calls before the first one. The pre-scan guessed 7 for a file the
    fast job had cut into 22; extract then ran past its plan for most of
    the job."""
    from engine.jobs import ingestion_full_job_driver as drv
    monkeypatch.setattr(drv, "_fast_documents_for_source", lambda p: ["doc"])
    monkeypatch.setattr(drv, "_seed_fast_stage0_marker", lambda *a: 22)
    ctx, t = _restricted_ctx(tmp_path, _full_job_stages(monkeypatch, False))
    drv.acquire_full_documents(ctx, ["in.md"], {**ALL_STAGES_EST, "extract": 7})
    assert t._stages["extract"].planned_calls == 22
    assert t.compute_pipeline_total_calls() == 1 + 22 + 1


class _Plan:
    def __init__(self, n_records):
        self.records = [None] * n_records
        self.num_calls = -(-n_records // 32)

    def counts_by_kind(self):
        return {"chunk": len(self.records)}


def _embed_hooks(tmp_path, tracker, stage_model_map):
    from engine.phases.embeddings import embeddings_stage_hooks
    from engine.phases.stage_run import StageRunContext
    ctx = StageRunContext(
        run_dir=tmp_path, progress_tracker=tracker,
        extras={"stage_model_map": stage_model_map})
    return embeddings_stage_hooks(ctx, {})


def test_an_all_cached_embedding_pass_prices_one_batch_not_its_plan(tmp_path):
    """3,200 warm records plan 100 batches but send none: while the stage
    runs it reads one batch, not 100."""
    t = ProgressTracker(parallelism_per_stage={"embeddings": 1})
    hooks = _embed_hooks(tmp_path, t, {"embeddings": "e"})
    hooks["on_embed_planned"](_Plan(3200))
    t.mark_stage_started("embeddings")
    hooks["on_embed_dispatch"](0)
    from engine.progress import FALLBACK_SECONDS_PER_CALL
    assert t.compute_total_eta_seconds() == pytest.approx(
        FALLBACK_SECONDS_PER_CALL["embeddings"])
    assert t.compute_pipeline_total_calls() == 1


def test_embedding_dispatch_keeps_credited_batches(tmp_path):
    """A resumed pass sends only what the cache lacks; batches credited in
    the earlier cycle stay credited and are not priced again."""
    t = ProgressTracker(parallelism_per_stage={"embeddings": 1})
    hooks = _embed_hooks(tmp_path, t, {"embeddings": "e"})
    hooks["on_embed_planned"](_Plan(320))
    t.mark_stage_started("embeddings")
    for _ in range(3):
        t.record_call("embeddings", 0.3)
    hooks["on_embed_dispatch"](7)
    assert t._stages["embeddings"].calls_left_to_price() == 7


def test_embeddings_time_uses_the_runs_own_model(tmp_path):
    """Local runs time embeddings from the local model's history."""
    t = ProgressTracker()
    local = "nomic-ai/nomic-embed-text-v1.5@ctx8192"
    hooks = _embed_hooks(tmp_path, t, {"embeddings": local})
    hooks["on_embed_planned"](_Plan(64))
    assert t._stages["embeddings"].model == local



def test_entities_are_planned_at_their_packed_batches_plus_dedupe():
    """At the grouping boundary the packed batches are known: the entities
    row is one call per batch plus the dedupe call."""
    from kernel.enums import PhaseName

    from engine.phases.entities import entities_stage_hooks

    planned = []

    class _Ctx:
        def log_stage(self, *a): pass
        def emit(self): pass
        def reemit_total(self, n): planned.append(n)

    hooks = entities_stage_hooks(_Ctx(), get_facts=lambda: {})
    hooks["on_stage_done"][PhaseName.ENTITY_GROUPING](
        {"batches": [["a"], ["b", "c"], ["d"]], "facts_by_topic": {"x": [1] * 500}})
    assert planned == [4]


def test_a_splitterless_full_job_plans_timeprop_from_its_splits(monkeypatch, tmp_path):
    """The app's full job loads its splits driver-side, with no splitter
    phase: timeprop is replanned there at its packed batches, before its
    first call. The pre-scan guessed 5; 12 thin splits pack into 3."""
    from engine.jobs import pipeline_job_driver as drv
    from engine.schema import Document, SourceType

    splits = [Document(id=f"f::split_{i:02d}", source_path="f", file_id="f",
                       source_type=SourceType.MD_FILE, content="x")
              for i in range(12)]
    monkeypatch.setattr("engine.phases.ingestion_splitter.compute_stage0",
                        lambda state: {**state, "docs": splits})
    monkeypatch.setattr("engine.tokens.count_tokens", lambda s: 100)
    ctx, t = _restricted_ctx(tmp_path, _full_job_stages(monkeypatch, False))
    t.register_stage("timeprop", "m", 5)
    initial = {"all_docs": ["raw"]}
    drv._driver_stage0(ctx, initial)
    assert initial["docs"] == splits
    assert t._stages["timeprop"].planned_calls == 3
