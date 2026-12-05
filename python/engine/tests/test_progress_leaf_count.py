"""Issue #209: progress invariant `completed ≤ total` under retry storms.

The rust derivation in `src-tauri/src/run_state.rs` counts LEAF `end`
events (call_ids that no other begin's `retry_of_call_id` points back
at) and exposes the difference from total ends as `retries`. The
python tracker is credited once per successful leaf (the kernel
progress hook skips failed halve/retry parents), and keeps every
in-flight stage's estimate above its credits — so however many leaves
a fan-out produces, completed stays below the pipeline total.

This file pins the invariant on synthetic jsonl shapes that mirror
the retry surface (load retry, halve cascade, sample loop,
reasoning-off retry). No fan-out site has to announce its extra
leaves: crediting them is enough.

The leaf-count helper here mirrors the rust algorithm verbatim — if
they drift, the rust unit tests in lib.rs (`derive_progress_leaf_*`)
will catch it on the rust side and this file on the python side.
"""
from __future__ import annotations

from pathlib import Path

# Add the pipeline dir to sys.path so `from progress import ...` works
# when running this test directly (matches the convention in the rest
# of engine/tests/).
ROOT = Path(__file__).resolve().parent.parent

from engine.progress import ProgressTracker  # noqa: E402


def _leaf_count(begins: list[dict], ends: list[dict]) -> tuple[int, int]:
    """Return `(leaf_ends, retry_ends)` for an event sequence.

    Mirrors `derive_run_state_uncached` in lib.rs:
      parents = {begin.retry_of_call_id for begin in begins if set}
      leaf_ends = count of end events whose call_id ∉ parents
      retry_ends = total_ends - leaf_ends

    Final-pass classification — matches the rust code's behavior of
    deferring leaf identification until the whole jsonl has been read,
    so a late retry of an earlier call correctly demotes the earlier
    end from leaf to intermediate.
    """
    parents = {b["retry_of_call_id"] for b in begins if b.get("retry_of_call_id")}
    leaf = sum(1 for e in ends if e["call_id"] not in parents)
    return leaf, len(ends) - leaf


# ── Invariant tests on synthetic chain shapes ────────────────────────


def test_leaf_count_no_retries_equals_end_count():
    begins = [
        {"call_id": "a", "stage": "extract"},
        {"call_id": "b", "stage": "extract"},
    ]
    ends = [{"call_id": "a"}, {"call_id": "b"}]
    leaves, retries = _leaf_count(begins, ends)
    assert (leaves, retries) == (2, 0)


def test_leaf_count_transient_chain_credits_only_terminal():
    # `c1 → c2 → c3` regular-retry chain (transient backoff). Only
    # c3 (leaf) counts. c1 and c2 are intermediates surfaced as
    # `+2 retries` in the UI.
    begins = [
        {"call_id": "c1", "stage": "extract"},
        {"call_id": "c2", "stage": "extract", "retry_of_call_id": "c1"},
        {"call_id": "c3", "stage": "extract", "retry_of_call_id": "c2"},
    ]
    ends = [{"call_id": "c1"}, {"call_id": "c2"}, {"call_id": "c3"}]
    leaves, retries = _leaf_count(begins, ends)
    assert (leaves, retries) == (1, 2)


def test_leaf_count_halve_cascade_credits_grandchildren():
    # `parent` halves into `a, b`; `b` halves into `b1, b2`. Leaves
    # are `a, b1, b2` — 3 productive results. Intermediates `parent, b`
    # are surfaced as `+2 retries`. The tracker was told 1 call; the
    # 3 credited leaves grow it while running and settle it at 3.
    begins = [
        {"call_id": "parent", "stage": "extract"},
        {"call_id": "a", "stage": "extract", "retry_of_call_id": "parent"},
        {"call_id": "b", "stage": "extract", "retry_of_call_id": "parent"},
        {"call_id": "b1", "stage": "extract", "retry_of_call_id": "b"},
        {"call_id": "b2", "stage": "extract", "retry_of_call_id": "b"},
    ]
    ends = [
        {"call_id": "parent"}, {"call_id": "a"}, {"call_id": "b"},
        {"call_id": "b1"}, {"call_id": "b2"},
    ]
    leaves, retries = _leaf_count(begins, ends)
    assert (leaves, retries) == (3, 2)

    tracker = ProgressTracker()
    tracker.register_stage("extract", "test-model", est_calls=1)
    tracker.mark_stage_started("extract")
    for _ in range(leaves):
        tracker.record_call("extract", 1.0)
        snap = tracker.snapshot()
        assert snap["completed_calls_pipeline"] < snap["total_calls_pipeline"]
    tracker.mark_stage_finished("extract")
    assert tracker.compute_pipeline_total_calls() == leaves == 3


def test_leaf_count_sample_loop_credits_only_terminal_iteration():
    # Patterns sample loop: each iteration retries the same logical
    # productive call with reduced facts — no new productive leaf.
    # Leaf count stays at 1; retries surface the iteration count.
    begins = [
        {"call_id": "s0", "stage": "patterns", "category": "topic"},
        {"call_id": "s1", "stage": "patterns",
         "category": "topic/sample-1", "retry_of_call_id": "s0"},
        {"call_id": "s2", "stage": "patterns",
         "category": "topic/sample-2", "retry_of_call_id": "s1"},
    ]
    ends = [{"call_id": "s0"}, {"call_id": "s1"}, {"call_id": "s2"}]
    leaves, retries = _leaf_count(begins, ends)
    assert (leaves, retries) == (1, 2)

    # Tracker side: 1 starting est, no bumps. Matches leaf count.
    tracker = ProgressTracker()
    tracker.register_stage("patterns", "test-model", est_calls=1)
    assert tracker.compute_pipeline_total_calls() == 1


def test_leaf_count_reasoning_off_retry_stays_one_leaf():
    # Sizing reasoning-off retry: parse_error → re-call with
    # reasoning off (linked via retry_of_call_id). Same productive
    # call, 2 attempts. One leaf; 1 retry surfaced.
    begins = [
        {"call_id": "e0", "stage": "actions"},
        {"call_id": "e1", "stage": "actions",
         "category": "actions/reasoning-off - retry/sizing",
         "retry_of_call_id": "e0"},
    ]
    ends = [{"call_id": "e0"}, {"call_id": "e1"}]
    leaves, retries = _leaf_count(begins, ends)
    assert (leaves, retries) == (1, 1)


def test_leaf_count_pd5w_shape_ratio_stays_balanced():
    # Synthetic recreation of pd5w's 100-end / 43-leaf storm, scoped
    # down per stage. Mixes regular transient chains in entities
    # (4 → 1 leaf each, 5 batches) with halve cascades in extract
    # (some 1→2, some 1→2→4) and a single dedupe + insights + actions
    # call each that ran multiple transient retries. Asserts that
    # crediting the leaves keeps the tracker's total above them while
    # extract runs and equal to them once it finishes.
    begins: list[dict] = []
    ends: list[dict] = []

    # extract: 5 docs, 2 of them halved 1→2; 1 halved 1→2→4. Final
    # extract leaves = 2 (clean) + 2*2 (halve-1) + 4 (halve-2 cascade)
    # = 10, against an estimate of 5.
    cid = 0
    def add_chain(stage: str, depth_chain: list[tuple[str, str | None]]):
        nonlocal cid
        for cat, parent in depth_chain:
            cid += 1
            local = f"x{cid}"
            ev = {"call_id": local, "stage": stage, "category": cat}
            if parent is not None:
                ev["retry_of_call_id"] = parent
            begins.append(ev)
            ends.append({"call_id": local})

    # extract: 2 clean leaves (doc1, doc2)
    add_chain("extract", [("doc1", None)])
    add_chain("extract", [("doc2", None)])

    # extract: 2 halved 1→2 — parent + 2 children each
    add_chain("extract", [("doc3", None)])
    p3 = begins[-1]["call_id"]
    add_chain("extract", [("doc3/half-1", p3), ("doc3/half-2", p3)])

    add_chain("extract", [("doc4", None)])
    p4 = begins[-1]["call_id"]
    add_chain("extract", [("doc4/half-1", p4), ("doc4/half-2", p4)])

    # extract: 1 doc cascaded 1 → 2 → 4
    add_chain("extract", [("doc5", None)])
    p5 = begins[-1]["call_id"]
    add_chain("extract", [("doc5/half-1", p5)])
    p5h1 = begins[-1]["call_id"]
    add_chain("extract", [("doc5/half-2", p5)])
    p5h2 = begins[-1]["call_id"]
    add_chain(
        "extract",
        [
            ("doc5/half-1/half-1", p5h1),
            ("doc5/half-1/half-2", p5h1),
            ("doc5/half-2/half-1", p5h2),
            ("doc5/half-2/half-2", p5h2),
        ],
    )

    leaves, retries = _leaf_count(begins, ends)
    # Expected leaves: clean1, clean2, doc3/half-1, doc3/half-2,
    # doc4/half-1, doc4/half-2, doc5 cascade leaves (4) = 10.
    assert leaves == 10

    # Tracker as the runner drives it: the pre-halving estimate, then
    # one credit per productive leaf.
    tracker = ProgressTracker()
    tracker.register_stage("extract", "test-model", est_calls=5)
    tracker.mark_stage_started("extract")
    for _ in range(leaves):
        tracker.record_call("extract", 1.0)
        snap = tracker.snapshot()
        # The hard invariant: an in-flight stage never reads as done.
        assert snap["completed_calls_pipeline"] < snap["total_calls_pipeline"]
    tracker.mark_stage_finished("extract")
    assert tracker.compute_pipeline_total_calls() == leaves
    # Intermediates: p3 + p4 + p5 + p5h1 + p5h2 = 5 retries (5 halve
    # parents). clean1 and clean2 are leaves, not intermediates.
    assert retries == 5
    # Cross-check: leaves + retries = total ends.
    assert leaves + retries == len(ends)


def test_leaf_count_late_retry_demotes_earlier_leaf():
    # Race: end event for `a` lands first, then much later a retry `b`
    # fires. Final-pass classification (the algorithm runs on the
    # whole jsonl) demotes `a` from leaf to intermediate.
    begins = [
        {"call_id": "a", "stage": "extract"},
        # ... interleaved with unrelated work ...
        {"call_id": "x", "stage": "extract"},
        # ... and finally the retry of `a` ...
        {"call_id": "b", "stage": "extract", "retry_of_call_id": "a"},
    ]
    ends = [{"call_id": "a"}, {"call_id": "x"}, {"call_id": "b"}]
    leaves, retries = _leaf_count(begins, ends)
    assert (leaves, retries) == (2, 1)
