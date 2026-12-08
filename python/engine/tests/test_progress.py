"""Unit tests for `progress.ProgressTracker` + historical loader.

Covers the core behaviors that drive the bar in App.jsx:
  - cumulative pipeline-total est_calls (Part 1)
  - time-based ETA: one call is priced at the mean duration of the
    history's and the run's own calls for the stage, over its
    parallelism.
"""
from __future__ import annotations

import json

import pytest


from engine.progress import (  # noqa: E402
    FALLBACK_SECONDS_PER_CALL,
    ProgressTracker,
    _dispatch_gap_seconds,
    load_historical_durations,
)


# Default fan-out for these tests forces each stage's parallelism to
# 1 so per_call × remaining is the wall-clock without batching. The
# coverage of parallelism behavior lives in the dedicated test below.
SERIAL = {"extract": 1, "metadata": 1, "entities": 1,
          "entities_dedupe": 1, "patterns": 1,
          "insights": 1, "actions": 1}


def test_pipeline_total_sums_across_stages():
    t = ProgressTracker()
    t.register_stage("metadata", "m", 1)
    t.register_stage("extract", "m", 5)
    t.register_stage("entities", "m", 3)
    t.register_stage("entities_dedupe", "m", 1)
    t.register_stage("patterns", "m", 4)
    t.register_stage("insights", "m", 1)
    t.register_stage("actions", "m", 1)
    assert t.compute_pipeline_total_calls() == 1 + 5 + 3 + 1 + 4 + 1 + 1


def test_register_stage_does_not_shrink_below_completed():
    """Refining `est_calls` downward must not drop below already-
    completed — nor, while the stage is still running, to it: an
    in-flight stage always has a call left."""
    t = ProgressTracker()
    t.register_stage("extract", "m", 10)
    t.mark_stage_started("extract")
    for _ in range(7):
        t.record_call("extract", 60.0)
    t.register_stage("extract", "m", 3)  # tries to shrink
    assert t._stages["extract"].est_calls == 8
    t.mark_stage_finished("extract")
    t.register_stage("extract", "m", 3)
    assert t._stages["extract"].est_calls == 7


def test_embeddings_one_unit_while_running_real_count_on_finish():
    """Issue #581 — the 'estimated while running, real on completion'
    contract for embeddings, end to end on the tracker.

    Embeddings registers as ONE collective unit so it does not balloon
    the pipeline denominator while the long stages run. As its many
    sub-second batches complete, each credit keeps the in-flight stage
    one unit ahead of its completed count — the denominator grows with
    the batches instead of being overrun by them, so the bar creeps
    forward and never pins at N / N. On stage finish,
    `mark_stage_finished` snaps est_calls to the REAL completed count,
    restoring the true number for the done state."""
    t = ProgressTracker()
    t.register_stage("extract", "m", 5)
    # Embeddings comes in as a single collective unit, NOT its real
    # batch count (would be e.g. 7 for a ~200-record run).
    t.register_stage("embeddings", "e", 1)
    assert t.compute_pipeline_total_calls() == 5 + 1

    t.mark_stage_started("embeddings")
    REAL_BATCHES = 7
    for _ in range(REAL_BATCHES):
        t.record_call("embeddings", 0.3)

    # While running: the unit grew with the batches, one call ahead.
    assert t._stages["embeddings"].completed_calls == REAL_BATCHES
    assert t._stages["embeddings"].est_calls == REAL_BATCHES + 1
    assert t.compute_pipeline_total_calls() == 5 + REAL_BATCHES + 1

    # On completion: snap down to the REAL count.
    t.mark_stage_finished("embeddings")
    assert t._stages["embeddings"].est_calls == REAL_BATCHES
    assert t.compute_pipeline_total_calls() == 5 + REAL_BATCHES


def test_resume_init_total_must_dominate_prior_cycles_completed():
    """Pin the post-resume bar-clamping contract.

    Symptom (observed on a paused-mid-entities resume): after resume,
    the run-row's progress chip reads 'entities N/N' for the rest of
    the run even though the jsonl is well past entities and into
    insights / actions / embeddings.

    Mechanism: Rust's `derive_run_state` counts `completed` as
    cumulative leaf successes across ALL cycles. Python's `_emit()`
    reports `total` from the in-process ProgressTracker, which is a
    FRESH instance per cycle. On a resume, the runner seeds the
    tracker's PAST stages from llm-calls.jsonl (extract / entities)
    but does NOT register upcoming stages (patterns / insights /
    actions / embeddings) until each one enters its body. Net: the
    emitted `total` matches the seed sum until each upcoming stage
    enters; meanwhile the cumulative leaf count Rust reports keeps
    growing through cycle 2. Once `completed` reaches the seed-
    derived `total`, JSX clamps `displayDone = min(completed, total)
    = total`, the chip reads 'total/total' and the bar appears
    frozen at the seed snapshot's stage label.

    Fix shape: at resume init, after past-stage seeding, register
    every upcoming stage with its initial estimate (same as the
    fresh-run path does at resume_from=="start"). The tracker total
    then reflects the FULL pipeline, dominating the cumulative leaf
    count and unclamping the bar throughout cycle 2.

    This pins the contract on the tracker side. The runner-side
    change is verified end-to-end via real pause/resume build
    verification described in the PR.
    """
    t = ProgressTracker()
    # Step 1: seed past stages from prior cycle's jsonl (mirrors the
    # _bootstrap_per_stage_from_jsonl path the runner already runs).
    SEEDED = {"extract": 14, "entities": 5}
    for stage, count in SEEDED.items():
        t.register_stage(stage, "m", count)
        t._stages[stage].completed_calls = count
        t._stages[stage].mark_started(0.0)
        t._stages[stage].mark_finished(0.001)
    bootstrap_completed = sum(SEEDED.values())

    # Step 2 (the post-fix sequence): register ALL upcoming stages
    # with full per-stage estimates — same shape as the fresh-run
    # `_register_initial_estimates(_estimate_per_stage(docs))`.
    FULL_PIPELINE = {
        "extract": 14, "entities": 10, "entities_dedupe": 1,
        "patterns": 12, "insights": 1, "actions": 1, "embeddings": 21,
    }
    for stage, est in FULL_PIPELINE.items():
        t.register_stage(stage, "m", est)

    total = t.compute_pipeline_total_calls()
    assert total == sum(FULL_PIPELINE.values()), (
        f"total should reflect full pipeline est ({sum(FULL_PIPELINE.values())}); "
        f"got {total} — register_initial_estimates must widen est_calls for "
        f"all upcoming stages, even those whose initial est is below their seed"
    )
    # Contract: tracker total must dominate the cumulative leaf
    # count from prior cycles, otherwise the bar clamps post-resume.
    assert total > bootstrap_completed, (
        f"total ({total}) must exceed prior-cycle leaves "
        f"({bootstrap_completed}) — otherwise displayDone clamps at total "
        f"and the chip reads 'baseline/baseline' for the rest of the run"
    )


# ── One call's price ───────────────────────────────────────────────


def test_a_call_is_priced_at_the_history_s_mean():
    """Before the run's first call, one call is the mean of the
    history for (stage, model)."""
    hist = {("extract", "m"): [50.0, 60.0, 70.0, 80.0, 160.0]}
    t = ProgressTracker(historical_durations=hist, parallelism_per_stage=SERIAL)
    t.register_stage("extract", "m", 4)
    # No live data: (50 + 60 + 70 + 80 + 160) / 5 = 84.
    assert t.per_call_seconds("extract") == pytest.approx(84.0)


def test_estimate_falls_back_when_history_missing():
    t = ProgressTracker(parallelism_per_stage=SERIAL)
    t.register_stage("extract", "m", 2)
    assert t.per_call_seconds("extract") == pytest.approx(
        FALLBACK_SECONDS_PER_CALL["extract"])


def test_a_fresh_home_s_first_fast_call_does_not_set_the_price_alone():
    """No history for the stage: the fallback counts as one past call, so
    one fast live call (10 s) prices a call at the mean of it and the
    fallback, not at 10 s; the next call can be the long one."""
    from engine.progress import FALLBACK_SECONDS_PER_CALL
    t = ProgressTracker(parallelism_per_stage=SERIAL)
    t.register_stage("extract", "m", 2)
    t.mark_stage_started("extract")
    t.record_call("extract", 10.0)
    fallback = FALLBACK_SECONDS_PER_CALL["extract"]
    assert t.per_call_seconds("extract") == pytest.approx(
        (10.0 + fallback) / 2)


def test_the_run_s_own_calls_join_the_history_in_one_mean():
    """One call's price is the mean of the history and the run's own
    calls: five 30 s historical calls and five 90 s live ones price a
    call at 60 s."""
    hist = {("extract", "m"): [30.0] * 5}
    t = ProgressTracker(
        historical_durations=hist, parallelism_per_stage=SERIAL)
    t.register_stage("extract", "m", 10)
    t.mark_stage_started("extract")
    for _ in range(5):
        t.record_call("extract", 90.0)
    assert t.per_call_seconds("extract") == pytest.approx(60.0)


def test_an_unseen_model_is_priced_from_every_model_s_history():
    """When (stage, model_X) has no history, the stage's history across
    models prices it."""
    hist = {
        ("patterns", "model-a"): [20.0, 22.0],
        ("patterns", "model-b"): [20.0, 22.0],
    }
    t = ProgressTracker(
        historical_durations=hist,
        parallelism_per_stage={"patterns": 1},
    )
    t.register_stage("patterns", "model-c", 1)  # unseen
    assert t.estimate_stage_seconds("patterns") == pytest.approx(21.0)


# ── Parallelism / batching ─────────────────────────────────────────


def test_a_parallel_stage_is_priced_in_rounds_plus_one_call():
    """On 16 lanes the calls left run in rounds of 16; the last round
    waits on its slowest call, counted as one more call, and the calls
    start one dispatch gap apart:
        5 left   → (1 + 1) × 70 + 4 × gap
        130 left → (9 + 1) × 70 + 129 × gap
    """
    gap = _dispatch_gap_seconds("m", local=False)
    hist = {("extract", "m"): [70.0] * 5}
    t = ProgressTracker(
        historical_durations=hist,
        parallelism_per_stage={"extract": 16},
    )
    t.register_stage("extract", "m", 5)
    assert t.estimate_stage_seconds("extract") == pytest.approx(
        2 * 70.0 + 4 * gap)
    t.register_stage("extract", "m", 130)
    assert t.estimate_stage_seconds("extract") == pytest.approx(
        10 * 70.0 + 129 * gap)


def test_a_serial_stage_is_priced_call_after_call():
    """On one lane, the calls left take their sum plus the gaps between
    them: 4 calls at 30 s read 4 × 30 + 3 × gap."""
    gap = _dispatch_gap_seconds("m", local=False)
    t = ProgressTracker(
        historical_durations={("extract", "m"): [30.0] * 5},
        parallelism_per_stage=SERIAL,
    )
    t.register_stage("extract", "m", 4)
    assert t.estimate_stage_seconds("extract") == pytest.approx(
        4 * 30.0 + 3 * gap)


def test_local_calls_have_no_dispatch_gap():
    """Local models start calls back to back: 4 serial calls at 30 s
    read 120 s."""
    t = ProgressTracker(
        historical_durations={("extract", "m"): [30.0] * 5},
        parallelism_per_stage=SERIAL, local=True,
    )
    t.register_stage("extract", "m", 4)
    assert t.estimate_stage_seconds("extract") == pytest.approx(120.0)


def test_the_dispatch_gap_is_the_model_s_interval():
    from engine.models import _interval_for
    assert _dispatch_gap_seconds("nomic-embed-text", local=False) == (
        _interval_for("nomic-embed-text"))
    assert _dispatch_gap_seconds("gpt-oss-120b", local=False) == (
        _interval_for("gpt-oss-120b"))
    assert _dispatch_gap_seconds("gpt-oss-120b", local=True) == 0.0


def test_the_last_round_counts_two_calls():
    """One 30 s call left on a 16-lane stage is a last round, which
    waits on its slowest call: it reads two calls, 60 s."""
    hist = {("extract", "m"): [30.0] * 5}
    t = ProgressTracker(
        historical_durations=hist,
        parallelism_per_stage={"extract": 16},
    )
    t.register_stage("extract", "m", 1)
    assert t.estimate_stage_seconds("extract") == pytest.approx(60.0)


def test_the_up_front_estimate_prices_a_one_call_stage_as_a_last_round():
    """The up-front estimate is priced by a tracker with the same rule:
    one extract call on 16 lanes is a last round, twice its fallback."""
    from engine.progress import estimate_pipeline
    est = estimate_pipeline({"n_text_files": 1, "text_bytes": 8000})
    assert est.calls_per_stage["extract"] == 1
    t = ProgressTracker(parallelism_per_stage={"extract": 16})
    t.register_stage("extract", "m", est.calls_per_stage["extract"])
    assert t.compute_total_eta_seconds() == pytest.approx(
        2 * FALLBACK_SECONDS_PER_CALL["extract"])


def test_timeprop_is_planned_up_front_from_files_splits_and_tokens():
    """Before splitting, timeprop's calls are the most of: one per file,
    the extract calls 5 to a batch, and the tokens 40,000 to a batch."""
    from engine.progress import estimate_pipeline
    one_small = estimate_pipeline({"n_text_files": 1, "text_bytes": 8000})
    assert one_small.calls_per_stage["timeprop"] == 1
    three_files = estimate_pipeline({"n_text_files": 3, "text_bytes": 30_000})
    assert three_files.calls_per_stage["timeprop"] == 3
    # ~166k tokens: 5 batches by tokens, more than ceil(6 extract / 5).
    big = estimate_pipeline({"n_text_files": 1, "text_bytes": 498_928})
    assert big.calls_per_stage["timeprop"] == 5


def test_the_estimate_falls_as_calls_complete():
    """50 calls on 16 lanes at 20 s a call, one gap apart:
       0 done → (4 + 1) × 20 + 49 × gap
      10 done → (3 + 1) × 20 + 39 × gap
      30 done → (2 + 1) × 20 + 19 × gap
      50 done → the stage is still running, so one call is left:
                (1 + 1) × 20
    Inside a round the gap term still falls with each call, and the
    estimate is re-priced at every tick."""
    gap = _dispatch_gap_seconds("m", local=False)
    hist = {("extract", "m"): [20.0] * 5}
    t = ProgressTracker(
        historical_durations=hist,
        parallelism_per_stage={"extract": 16},
    )
    t.register_stage("extract", "m", 50)
    expected_at = {0: 100 + 49 * gap, 10: 80 + 39 * gap,
                   30: 60 + 19 * gap, 50: 40.0}
    prev = None
    for done, want in expected_at.items():
        t._stages["extract"].completed_calls = done
        eta = t.estimate_stage_seconds("extract")
        assert eta == pytest.approx(want), (done, eta)
        assert prev is None or eta < prev
        prev = eta


def test_parallelism_per_stage_capped_at_16():
    """The global LLM-fan-out cap is 16 (matches Tinfoil router queue
    depth + bounds blast radius on disconnect events). PARALLELISM_PER_STAGE
    mirrors budgets.max_workers and must not drift back to 64 without an
    intentional change to both files in lockstep."""
    from engine.progress import PARALLELISM_PER_STAGE
    assert PARALLELISM_PER_STAGE["vision"] == 16
    assert PARALLELISM_PER_STAGE["extract"] == 16
    assert PARALLELISM_PER_STAGE["entities"] == 16
    assert PARALLELISM_PER_STAGE["patterns"] == 16
    assert PARALLELISM_PER_STAGE["embeddings"] == 16
    assert PARALLELISM_PER_STAGE["insights"] == 1
    assert PARALLELISM_PER_STAGE["actions"] == 1


# ── Bar behavior ───────────────────────────────────────────────────


def test_stage_transition_releases_only_the_pending_unit():
    """A running stage that has completed its whole estimate still
    holds one pending unit — until its terminal marker it cannot be
    known to be done, and it must not read as done. Finishing it
    releases exactly that unit (numerator unchanged); starting the
    next stage changes nothing. The display smooths the release (the
    run row re-anchors on a denominator revision instead of jumping).
    """

    t = ProgressTracker()
    t.register_stage("extract", "m", 5)
    t.register_stage("entities", "m", 5)
    # All 5 estimated extract calls done, stage still running.
    t.mark_stage_started("extract")
    for _ in range(5):
        t.record_call("extract", 10.0)
    assert t.compute_pipeline_total_calls() == 11
    assert t.snapshot()["completed_calls_pipeline"] == 5
    # Terminal marker: the pending unit goes, nothing else moves.
    t.mark_stage_finished("extract")
    assert t.compute_pipeline_total_calls() == 10
    assert t.snapshot()["completed_calls_pipeline"] == 5
    t.mark_stage_started("entities")
    assert t.compute_pipeline_total_calls() == 10
    assert t.snapshot()["completed_calls_pipeline"] == 5


def test_finished_stage_drops_to_actual_completed_count():
    """When a stage finishes with completed < est_calls (estimate
    was over), est_calls snaps down to actual. Past stages must
    contribute 0 to remaining; without this, the cumulative total
    stays inflated forever and bar % is dragged down.

    Regression for zpyv-class run: entities estimate = 4 calls but
    actual = 2. Without the snap, `Prioritizing actions · 17/20`
    appears at end of pipeline (18 actual, 2 phantom). With the
    snap, est tightens to 2 at entities → patterns transition,
    cumulative total drops to 18, bar reads 17/18 truthfully.
    """
    t = ProgressTracker()
    t.register_stage("entities", "m", 4)   # estimate
    t.register_stage("patterns", "m", 8)
    t.mark_stage_started("entities")
    # Actual: only 2 entities calls fire.
    t.record_call("entities", 10.0)
    t.record_call("entities", 10.0)
    # Total before stage finishes: still 12 (4 + 8).
    assert t.compute_pipeline_total_calls() == 12
    # Stage transition tightens entities to 2.
    t.mark_stage_finished("entities")
    t.mark_stage_started("patterns")
    assert t._stages["entities"].est_calls == 2
    assert t.compute_pipeline_total_calls() == 10  # 2 + 8


def test_remaining_excludes_past_stages():
    """The "remaining" calculation (compute_pipeline_total -
    compute_pipeline_completed) must equal current_stage_remaining +
    sum(future_stages.est_calls). Past finished stages should
    contribute exactly 0 to remaining — user instruction: "always
    compute remaining calls based on current and future stages, old
    ones should no longer be relevant".

    The snap fix (mark_stage_finished sets est_calls = completed)
    achieves this: for any finished stage, est == completed, so
    `est - completed = 0` and the stage drops out of the remaining
    sum entirely.
    """
    t = ProgressTracker()
    t.register_stage("a", "m", 5)
    t.register_stage("b", "m", 3)
    t.register_stage("c", "m", 2)
    t.mark_stage_started("a")
    # Stage a: estimate was 5, actual 4 (over-estimate by 1).
    for _ in range(4):
        t.record_call("a", 1.0)
    t.mark_stage_finished("a")
    # Past stage 'a' contributes 0 to remaining.
    assert t._stages["a"].est_calls - t._stages["a"].completed_calls == 0
    # Mid-pipeline: stage b in progress with 1 of 3 done.
    t.mark_stage_started("b")
    t.record_call("b", 1.0)
    total = t.compute_pipeline_total_calls()
    completed = sum(s.completed_calls for s in t._stages.values())
    remaining = total - completed
    # Remaining = b_remaining (3 - 1 = 2) + c_total (2) = 4.
    # Past stage 'a' irrelevant.
    assert remaining == 4
    # Verify by direct computation: only current + future scope.
    current_future_remaining = (
        (t._stages["b"].est_calls - t._stages["b"].completed_calls)
        + t._stages["c"].est_calls
    )
    assert remaining == current_future_remaining


def test_kernel_live_hook_credits_completed_calls(monkeypatch):
    """Regression: the snap (est_calls = completed_calls on finish) is
    correct AND relies on completed_calls being fed in real time. The legacy
    complete() wrapper bumped it on every success; when stage execution moved
    onto the kernel, the live-progress hook stayed cosmetic and the credit was
    dropped. completed_calls then stuck at 0, so mark_stage_finished snapped
    every finished stage to 0, it fell out of the denominator, and `total`
    decayed to bare remaining work — the chip read "99% (N / N)" and reset each
    stage (22/22 -> 11/11). The fix re-credits completed_calls in the hook.

    This drives the hook the way the kernel does and asserts (a) successes
    (incl. cache hits) credit, failures don't, and (b) the denominator stays a
    TRUE cumulative total (finished actuals + future estimates), not a
    remaining countdown. The older tests above feed completed_calls directly,
    so they never caught the missing hook credit — this one does.
    """
    from engine import runner
    from kernel.abstractions import LlmResponse
    from kernel.enums import LlmStatus, PhaseName, RetryType



    class _Phase:
        def __init__(self, pn):
            self._pn = pn

        def name(self):
            return self._pn

    class _Env:
        def __init__(self, pn):
            self.phase = _Phase(pn)

    def ok():
        # status None + no exception == success (matches the scripted provider).
        return LlmResponse(None, "x", None, 3, 5, 0, 0, 0.02, 0.1)

    def load_fail():
        return LlmResponse.from_status(LlmStatus.LOAD, 0.1)

    rs = runner.RunState()
    # emit() prints progress lines; isolate the test to the credit.
    monkeypatch.setattr(rs, "emit", lambda: None)
    hook = runner._KernelLiveProgressHook(rs)
    t = ProgressTracker()
    # Cold pipeline estimate: all stages registered up front, over-estimated
    # (entities 14 / patterns 13 vs actuals 5 / — the real ffqj shape).
    t.register_stage("extract", "m", 10)
    t.register_stage("entities", "m", 14)
    t.register_stage("patterns", "m", 13)
    t.register_stage("insights", "m", 1)
    rs.progress_tracker = t

    extract_env = _Env(PhaseName.EXTRACTION_LLM)
    # 6 productive extract leaves + 3 LOAD failures: only successes credit.
    for _ in range(6):
        hook.hook_llm_completed(None, extract_env, ok(), RetryType.NO_RETRY, False, False)
    for _ in range(3):
        hook.hook_llm_completed(None, extract_env, load_fail(), RetryType.NO_RETRY, False, False)
    # A cache hit is completed work too (served leaf), and must not decrement
    # in-flight below zero — exercise that path.
    hook.hook_llm_completed(None, extract_env, ok(), RetryType.NO_RETRY, True, False)
    assert t._stages["extract"].completed_calls == 7   # 6 + 1 cache, 0 failures

    t.mark_stage_finished("extract")                   # snaps est 10 -> 7
    ent_env = _Env(PhaseName.ENTITY_GROUPING)           # ENTITY_* -> "entities"
    for _ in range(5):
        hook.hook_llm_completed(None, ent_env, ok(), RetryType.NO_RETRY, False, False)
    t.mark_stage_finished("entities")                  # snaps est 14 -> 5

    # THE REGRESSION: pre-fix both finished stages snapped to 0 and the total
    # collapsed to patterns + insights = 13 + 1 = 14 (a remaining countdown).
    # With the credit it is the true cumulative total: 7 + 5 + 13 + 1 = 26.
    assert t.compute_pipeline_total_calls() == 7 + 5 + 13 + 1


def test_full_lifecycle_overestimating_then_underestimating_stages():
    """End-to-end lifecycle: stages with mixed over/under estimates
    all settle to actual on finish. The pipeline total at any point
    reflects only what's actually still ahead.
    """
    t = ProgressTracker()
    # Three stages, initial estimates: 5, 3, 2 (total 10).
    t.register_stage("a", "m", 5)
    t.register_stage("b", "m", 3)
    t.register_stage("c", "m", 2)

    # Stage a: over-estimate. Actual 3 calls.
    t.mark_stage_started("a")
    for _ in range(3):
        t.record_call("a", 1.0)
    t.mark_stage_finished("a")
    # After finish: total drops by 2 (5 → 3). Pipeline total: 3+3+2 = 8.
    assert t.compute_pipeline_total_calls() == 8

    # Stage b: under-estimate. Actual 5 calls. (The runner's
    # _reemit_total can grow est mid-stage; here we simulate by
    # re-registering with a higher count.)
    t.mark_stage_started("b")
    for _ in range(3):
        t.record_call("b", 1.0)
    # Mid-stage: completed=3, est=3, but two more calls land
    # before stage finishes — register_stage(b, m, 5) widens.
    t.register_stage("b", "m", 5)
    for _ in range(2):
        t.record_call("b", 1.0)
    t.mark_stage_finished("b")
    # After b finishes: completed=5, est snaps to 5. Total: 3+5+2 = 10.
    assert t._stages["b"].est_calls == 5
    assert t.compute_pipeline_total_calls() == 10

    # Stage c: estimate matches actual.
    t.mark_stage_started("c")
    for _ in range(2):
        t.record_call("c", 1.0)
    t.mark_stage_finished("c")
    # All stages done. Total = completed = 10.
    assert t.compute_pipeline_total_calls() == 10
    assert sum(s.completed_calls for s in t._stages.values()) == 10


def test_finished_stage_with_zero_completions_drops_to_zero():
    """A stage that registered with est_calls=N but got skipped
    entirely (completed=0) snaps to 0 on finish, contributing
    nothing to the cumulative total. Edge case: an optional stage
    that gets bypassed (e.g. dedupe with no entities to dedupe).
    """
    t = ProgressTracker()
    t.register_stage("dedupe", "m", 1)  # registered with est=1
    t.register_stage("patterns", "m", 5)
    # Dedupe never started — but mark_finished can still fire on
    # cleanup paths. With completed=0, est snaps to 0.
    t.mark_stage_finished("dedupe")
    assert t._stages["dedupe"].est_calls == 0
    # Total only counts patterns now.
    assert t.compute_pipeline_total_calls() == 5


# ── Historical loader ──────────────────────────────────────────────


def test_load_historical_durations_returns_durations(tmp_path):
    """Loader returns call durations in seconds per (stage, model)."""
    jsonl = tmp_path / "llm-calls.jsonl"
    events = [
        {"event": "begin", "call_id": "0001",
         "stage": "extract", "model": "m"},
        {"event": "end", "call_id": "0001", "success": True,
         "duration_ms": 60_000, "completion_tokens": 1500},
        {"event": "begin", "call_id": "0002",
         "stage": "extract", "model": "m"},
        {"event": "end", "call_id": "0002", "success": True,
         "duration_ms": 80_000, "completion_tokens": 2500},
    ]
    jsonl.write_text("\n".join(json.dumps(e) for e in events) + "\n")
    out = load_historical_durations(root=tmp_path)
    assert out == {("extract", "m"): [60.0, 80.0]}


def test_load_historical_durations_skips_failed_calls(tmp_path):
    """Failed end events (success=false) must be dropped."""
    jsonl = tmp_path / "llm-calls.jsonl"
    events = [
        {"event": "begin", "call_id": "0001",
         "stage": "extract", "model": "m"},
        {"event": "end", "call_id": "0001", "success": True,
         "duration_ms": 60_000, "completion_tokens": 1000},
        {"event": "begin", "call_id": "0002",
         "stage": "extract", "model": "m"},
        {"event": "end", "call_id": "0002", "success": False,
         "duration_ms": 50},
        {"event": "begin", "call_id": "0003",
         "stage": "extract", "model": "m"},
        {"event": "end", "call_id": "0003", "success": True,
         "duration_ms": 70_000, "completion_tokens": 1200},
    ]
    jsonl.write_text("\n".join(json.dumps(e) for e in events) + "\n")
    out = load_historical_durations(root=tmp_path)
    assert out == {("extract", "m"): [60.0, 70.0]}


def test_load_historical_durations_skips_non_finite_durations(tmp_path):
    """A saved `Infinity` or `NaN` duration would make every later
    estimate for the stage infinite or NaN through the mean."""
    jsonl = tmp_path / "llm-calls.jsonl"
    events = [
        {"event": "begin", "call_id": "0001",
         "stage": "extract", "model": "m"},
        {"event": "end", "call_id": "0001", "success": True,
         "duration_ms": float("inf")},
        {"event": "begin", "call_id": "0002",
         "stage": "extract", "model": "m"},
        {"event": "end", "call_id": "0002", "success": True,
         "duration_ms": float("nan")},
        {"event": "begin", "call_id": "0003",
         "stage": "extract", "model": "m"},
        {"event": "end", "call_id": "0003", "success": True,
         "duration_ms": 60_000},
    ]
    jsonl.write_text("\n".join(json.dumps(e) for e in events) + "\n")
    out = load_historical_durations(root=tmp_path)
    assert out == {("extract", "m"): [60.0]}


def test_load_historical_durations_skips_in_flight_begin(tmp_path):
    jsonl = tmp_path / "llm-calls.jsonl"
    events = [
        {"event": "begin", "call_id": "0001",
         "stage": "extract", "model": "m"},
        {"event": "end", "call_id": "0001", "success": True,
         "duration_ms": 60_000, "completion_tokens": 1000},
        {"event": "begin", "call_id": "0002",
         "stage": "extract", "model": "m"},
    ]
    jsonl.write_text("\n".join(json.dumps(e) for e in events) + "\n")
    out = load_historical_durations(root=tmp_path)
    assert out == {("extract", "m"): [60.0]}


def test_load_historical_durations_respects_window(tmp_path):
    import os
    for i, ts in enumerate([100, 200, 300]):
        d = tmp_path / f"run_{i}"
        d.mkdir()
        jp = d / "llm-calls.jsonl"
        ev = [
            {"event": "begin", "call_id": "0001",
             "stage": "extract", "model": "m"},
            {"event": "end", "call_id": "0001", "success": True,
             "duration_ms": (i + 1) * 1000,
             "completion_tokens": (i + 1) * 100},
        ]
        jp.write_text("\n".join(json.dumps(e) for e in ev) + "\n")
        os.utime(jp, (ts, ts))

    out = load_historical_durations(root=tmp_path, window_runs=2)
    samples = sorted(out[("extract", "m")])
    assert samples == [2.0, 3.0]


def test_snapshot_picks_user_visible_stage_via_runner():
    t = ProgressTracker()
    t.register_stage("metadata", "m", 1)
    t.register_stage("extract", "m", 5)
    t.mark_stage_started("extract")
    t.record_call("metadata", 12.5)
    snap = t.snapshot()
    assert snap["stage"] == "metadata"


def test_total_eta_drops_as_calls_complete():
    hist = {("extract", "m"): [60.0] * 5}
    t = ProgressTracker(historical_durations=hist, parallelism_per_stage=SERIAL)
    t.register_stage("extract", "m", 4)
    eta_initial = t.compute_total_eta_seconds()
    t.mark_stage_started("extract")
    t.record_call("extract", 60.0)
    eta_after_one = t.compute_total_eta_seconds()
    assert eta_after_one < eta_initial
    assert eta_after_one == pytest.approx(eta_initial * 0.75, rel=0.2)


# ── Runtime invariant: end-of-run total == actual completed (issue #244)
#
# The progress chip's denominator is `sum(s.est_calls for s in stages)`.
# At end of run, this MUST equal the sum of completed calls across
# stages — otherwise the chip stalls at e.g. `19/25` despite all 19 of
# the 19-actual calls having landed. Pre-fix, `mark_stage_finished`
# alone tightened est down to actual. The runner's close-loop in
# `_record_stage_started` skips stages whose `started_at is None`,
# leaving over-estimated stages that were registered but never
# entered (no calls fired) at their estimate forever.


def test_end_of_run_total_matches_actuals_full_pipeline():
    """Real-run shape from issue #244 (run 2026-05-10T09-45-18Z-4k2e).
    Post-ingest est = 37; actual = 20. After every stage transition +
    end-of-run close, total MUST equal 20."""
    t = ProgressTracker(parallelism_per_stage=SERIAL)
    # Post-ingest registration with the over-estimates from #244.
    plan = {
        "vision": (5, 5),
        "extract": (7, 7),
        "entities": (7, 1),       # est 7 vs actual 1 — primary culprit
        "entities_dedupe": (1, 1),
        "patterns": (15, 4),      # est 15 vs actual 4
        "insights": (1, 1),
        "actions": (1, 1),
    }
    for stage, (est, _) in plan.items():
        t.register_stage(stage, "m", est)
    assert t.compute_pipeline_total_calls() == sum(e for e, _ in plan.values())

    # Walk the stages in order: start, fire `actual` calls, transition.
    # The runner closes prior stages at the start of the next one
    # (defensive close-loop in _record_stage_started). On the LAST stage
    # the runner's end-of-run loop closes whatever's still open.
    order = list(plan)
    for i, stage in enumerate(order):
        t.mark_stage_started(stage)
        actual = plan[stage][1]
        for _ in range(actual):
            t.record_call(stage, 1.0)
        # Simulate _record_stage_started's close-loop on the next stage.
        if i + 1 < len(order):
            for s, st in list(t._stages.items()):
                if (s != order[i + 1]
                        and st.started_at is not None
                        and st.finished_at is None):
                    t.mark_stage_finished(s)
        else:
            # End-of-run close (runner.py:6024).
            for s, st in list(t._stages.items()):
                if st.started_at is not None and st.finished_at is None:
                    t.mark_stage_finished(s)

    expected = sum(a for _, a in plan.values())
    actual_total = t.compute_pipeline_total_calls()
    assert actual_total == expected, (
        f"end-of-run total {actual_total} != actual completed {expected}; "
        f"per-stage est: "
        f"{[(s, t._stages[s].est_calls, t._stages[s].completed_calls) for s in order]}"
    )


def test_unstarted_overestimated_stage_tightens_to_zero():
    """A stage that's registered but never started must collapse to
    zero at end of run. Issue #244: the prior end-of-run loop in
    runner.py was gated on `started_at is not None`, so an unentered
    stage's pre-estimate leaked into the chip's denominator forever
    and the bar could never reach 100%. Post-fix the close-loop
    iterates ALL registered stages."""
    t = ProgressTracker(parallelism_per_stage=SERIAL)
    t.register_stage("entities", "m", 5)
    # Stage was estimated but the run never actually entered it
    # (e.g. branch skipped; no calls). End-of-run close iterates every
    # registered stage with `finished_at is None` — INCLUDING
    # never-started ones — and tightens to completed_calls (0 here).
    for s, st in list(t._stages.items()):
        if st.finished_at is None:
            t.mark_stage_finished(s)
    assert t.compute_pipeline_total_calls() == 0, (
        f"unstarted stage's est={t._stages['entities'].est_calls} "
        f"leaked into pipeline total")


def test_vision_recording_path_does_not_double_count():
    """Issue #244 root cause: pre-#216 vision bypassed the chat
    wrapper, so the runner had a post-ingest sweep that retroactively
    fed each successful vision stat record into the tracker via
    `record_call("vision", ...)`. Post-#216 vision routes through
    `complete()` and the wrapper already calls `record_call` in real
    time. Re-applying the sweep on top of the wrapper's
    real-time bookkeeping double-counted vision: 5 actual calls
    landed `completed_calls=10`, then `mark_stage_finished` froze
    `est_calls=10`, leaking 5 calls into the chip's denominator
    (run 2026-05-10T09-45-18Z-4k2e showed `total=25` for 20 actual
    calls). Test pins the invariant: a single record_call per vision
    success → completed_calls == actual successes."""
    t = ProgressTracker(parallelism_per_stage=SERIAL)
    t.register_stage("vision", "m", 5)
    t.mark_stage_started("vision")
    # Real-time bookkeeping: the wrapper calls record_call on each
    # vision success.
    for _ in range(5):
        t.record_call("vision", 1.0)
    assert t._stages["vision"].completed_calls == 5
    # Mark finished — est_calls should tighten to the real-time
    # completed count, NOT the doubled count from a redundant sweep.
    t.mark_stage_finished("vision")
    assert t._stages["vision"].est_calls == 5, (
        f"vision est={t._stages['vision'].est_calls} — likely "
        f"double-counted (real-time + post-hoc sweep)")


def test_mid_run_estimate_revision_then_close_tightens_to_completed():
    """`_reemit_total(remaining)` mid-stage sets est = completed +
    remaining. If `remaining` overshoots actual (e.g. estimator says
    2 more, but only 1 fires), `mark_stage_finished` must close the
    gap — est should equal completed after close, not the over-
    estimate."""
    t = ProgressTracker(parallelism_per_stage=SERIAL)
    t.register_stage("entities", "m", 7)
    t.mark_stage_started("entities")
    # Mid-stage revision: estimator now thinks 2 more calls remain.
    t.register_stage("entities", "m", 0 + 2)
    assert t._stages["entities"].est_calls == 2
    # Only 1 call actually lands.
    t.record_call("entities", 1.0)
    assert t._stages["entities"].completed_calls == 1
    # Stage transition fires close.
    t.mark_stage_finished("entities")
    assert t._stages["entities"].est_calls == 1, (
        f"mark_stage_finished left est={t._stages['entities'].est_calls} "
        f"instead of tightening to completed=1")
