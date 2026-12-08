"""
Time-based progress estimation for the pipeline runner.

The runner emits a progress tick after every LLM call so the Tauri
shell (App.jsx) can render a progress bar. Per-stage counts once read
67/68 (97%) while four stages were still pending — users assumed the
whole pipeline was almost done.

This module replaces that with two changes:

  - Cumulative pipeline-total LLM-call count (Part 1). The denominator
    becomes the sum across entities + patterns + insights + actions +
    extract + metadata, not the active stage's calls alone. As later
    stages refine their own estimates from inputs they only learn
    mid-run, the cumulative total goes out on the next progress tick.

  - Time-based ETA grounded in historical (stage, model) durations
    from `llm-calls.jsonl` across past runs (Part 2). The bar moves by
    elapsed wall-clock vs. estimated wall-clock, NOT by call counts —
    a 50/100 call count can mean 60% of pipeline time done OR 5%
    depending on which stages are slow. Per-call durations spread 5×
    across stages on the same model.

One call's price is the MEAN duration of the stage's calls: this run's
own and the last `HIST_WINDOW_RUNS` runs' for the same (stage, model),
any model's when that pair has none. With no history at all,
`FALLBACK_SECONDS_PER_CALL` counts as one past call.
Call times are right-skewed, so a stage of n calls takes about n ×
mean, not n × median.
"""
from __future__ import annotations

import json
import math
import statistics
import threading
import time

from engine.common.store_roots import jobs_root as _jobs_root
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

# Stages that issue LLM calls. Keep in sync with runner.py's `_stage`
# assignments. Order is the wall-clock order the runner traverses on a
# fresh run; resumed runs may skip earlier entries. The run config's
# per-stage model map reads this too, which is why entities_dedupe (its
# own model) is listed though the tracker counts its calls as entities.
PIPELINE_STAGES: tuple[str, ...] = (
    "vision",
    "timeprop",
    "extract",
    "entities",
    "entities_dedupe",
    "patterns",
    "insights",
    "actions",
    "embeddings",
)

# Call-log stage labels that credit a differently named tracker stage.
# Vision calls run in the INGESTION_VISION phase, so the call log (and
# the kernel progress hook) label them "ingestion"; the tracker
# registers that work as "vision".
TRACKER_STAGE_ALIAS: dict[str, str] = {"ingestion": "vision"}


# The tracker stages each phase issues its LLM calls into. A phase absent
# here makes no LLM call (normalization, splitter, extraction completion,
# entity grouping). Entity dedupe's calls are logged, credited and
# resumed under `entities`, so its work is part of that row.
PHASE_TRACKER_STAGES: dict[str, tuple[str, ...]] = {
    "INGESTION_VISION": ("vision",),
    "TIMEPROP": ("timeprop",),
    "EXTRACTION_LLM": ("extract",),
    "ENTITY_SUMMARIZE": ("entities",),
    "ENTITY_DEDUPE": ("entities",),
    "PATTERNS": ("patterns",),
    "INSIGHTS": ("insights",),
    "ACTIONS": ("actions",),
    "EMBEDDINGS": ("embeddings",),
}


def tracker_stages_for(phase_names: Iterable) -> frozenset[str]:
    """The tracker stages a job composition (its PhaseNames) does LLM
    work in — the only stages whose estimates belong in its total."""
    out: set[str] = set()
    for pn in phase_names:
        out.update(PHASE_TRACKER_STAGES.get(getattr(pn, "name", str(pn)), ()))
    return frozenset(out)


def tracker_stage(label: str) -> str:
    """Tracker stage credited by a call-log stage label."""
    return TRACKER_STAGE_ALIAS.get(label, label)

# How many past runs (newest by mtime) to consult when building the
# call-duration history. Older runs are stale (a model swap changes
# per-call duration). Tunable; small to bound the cold-path cost of
# scanning all .jsonl files.
HIST_WINDOW_RUNS = 30

# Fallback per-call duration for a stage with no history for any model:
# a fresh install, or a stage no run has reached yet. It counts as one
# past call in the stage's mean price, so it only matters until the
# history has calls for the stage.
#
# How these are computed: the MEAN of successful call durations per
# stage, across models (the price is a mean, so its fallback is too).
# `python -m engine.scripts.refresh_fallback_constants` prints it for a
# jobs folder. Round to whole seconds; stages whose calls take under a
# second keep one decimal.
#
# Snapshot 2026-12-07: synthetic Private Cloud folder drops, 241 jobs:
#                n     mean
#   timeprop    126    0.84s
#   extract     280   18.66s
#   entities     71    3.76s
#   patterns     57    6.83s
#   insights      7    9.78s   ← few calls (one per consolidation run)
#   actions       7    8.80s   ← few calls (one per consolidation run)
#   embeddings  776    0.54s
# vision had no calls in the pool and keeps its earlier value.
#
# timeprop and insights are priced on their current Private Cloud defaults
# instead (the pool ran the earlier ones), from a small synthetic vault's
# live run, the fresh install these prices serve: timeprop on glm-5-3 at its
# floor 3.2s, insights on glm-5-3 reasoning on 17.8s. Like every row, they
# are stage-wide starting prices for any mode and model.
#
# entities_dedupe has no row of its own: its calls are logged as
# `entities` and price as entities calls.
FALLBACK_SECONDS_PER_CALL: dict[str, float] = {
    "vision":           15.0,
    "timeprop":          3.0,
    "extract":          19.0,
    "entities":          4.0,
    "patterns":          7.0,
    "insights":         18.0,
    "actions":           9.0,
    "embeddings":        0.5,
}

# Max worker concurrency per stage. The runner fans out into a
# threadpool for stages that batch by parent / topic / entity-group,
# so wall-clock for `remaining_calls × per_call_seconds` overshoots
# real time by ~stage_parallelism. Without this divider the ETA at
# extract's entry overshoots: 54 calls × 70s/call = 63min, but with
# 16 concurrent workers the actual wall-clock is closer to ~12-15min.
#
# Values mirror budgets.max_workers (16 for cloud) for stages that fan
# out, and 1 for stages that issue a single call. LOCAL mode forces
# 1 across the board via PARALLELISM_LOCAL_OVERRIDE — stage parallelism
# can never exceed the LLM threadpool's max_workers.
PARALLELISM_PER_STAGE: dict[str, int] = {
    "vision":           16,
    "extract":          16,
    "entities":         16,
    "patterns":         16,
    "insights":          1,
    "actions":           1,
    # Batches fan out through one `run_all`, started 0.1 s apart. An
    # 86-batch TEE plan at 1.0 s a batch prices (6 + 1) × 1.0 + 85 × 0.1
    # = 15.5 s on 16 lanes; it ran in 12 s. At 1 lane it read 86 s.
    "embeddings":       16,
}
PARALLELISM_LOCAL_OVERRIDE = 1


# ── Pipeline-scope estimator ────────────────────────────────────────────────
#
# Lives here (not in ingestor) because it's pure workload projection: takes
# a `PipelineStats` dict produced by ingestor's file walkers, returns per-
# stage call counts; the tracker prices them. Was originally
# adjacent to its inputs in ingestor.py; moved here so the "progress / ETA"
# surface is one module.

@dataclass(frozen=True)
class PipelineEstimate:
    """Pipeline scope ahead of live data: per-stage call counts and
    their total. Used by the preflight tick, by ingest registration and
    by the post-ingest re-estimate. What those calls take is the
    tracker's to price (`ProgressTracker.compute_total_eta_seconds`),
    with the same formula before and after the first call."""
    calls_per_stage: dict
    total_calls: int

def _default_n_topics() -> int:
    """Live fallback for `n_topics` when callers don't pass one. Reads
    `len(content_extractor._DEFAULT_TOPICS)` so the pre-ingest bar's
    patterns denominator tracks the actual taxonomy size (currently
    13) instead of a stale magic number. Lazy-imported because
    `content_extractor` imports `ingestor.Document` and `ingestor`
    re-exports this from progress in some paths — top-level
    progress→content_extractor at module load would risk loops as
    the import graph grows."""
    from engine.phases.extraction import _DEFAULT_TOPICS
    return len(_DEFAULT_TOPICS)


def estimate_pipeline(stats: dict) -> PipelineEstimate:
    """SINGLE pipeline estimator. The ONLY place that decides
    per-stage est_calls.
    Pre-ingest, ingest registration, and post-ingest all call this
    with a `PipelineStats` dict from one of `ingestor`'s two stats
    producers (`pipeline_stats_from_paths`, `pipeline_stats_from_docs`).

    ── Design choice: ACCURATE > STABLE ────────────────────────────
    The progress bar's denominator REFINES at phase boundaries:
      - preflight: stats from file stat() walk (cheap, no LLM
        imports). text_bytes is approximated (10kB per binary file,
        real for text), n_splits is None.
      - ingest registration: same stats dict registered with the
        ProgressTracker.
      - post-ingest: stats from parsed Documents + splitter output.
        n_splits is now the real chunk count → drives extract
        est_calls directly. text_bytes is real Document.content
        sizes. chunk_cap is the real `chunk_cap_for_stage` value.
      - any stage whose actuals outrun its estimate (halve cascades,
        embedding batches, retries that land as leaves): every credit
        keeps an in-flight stage's est_calls at least one above its
        completed count, so the denominator grows with the work
        instead of being outrun by it.
    The trade-off: bar denominator MOVES during the run as estimates
    refine. Bar adjusts ~3-5 times. Accepted for accuracy. The
    alternative (register once, never refine) would be smoother but
    persistently inaccurate.

    Call-count heuristic:
      - vision: n_images
      - timeprop: up front, the most of n_input_files,
        ceil(extract / splits per call) and ceil(tokens / batch token
        cap), with timeprop's own two constants. After splitting the
        caller replaces it with the real packed batch count
        (`timeprop_batches`).
      - extract: n_splits if known (post-ingest), else
        max(n_files, ceil(tokens / chunk_cap)) (pre-ingest, floored
        at n_files so small inputs read sensibly regardless of
        splitter packing).
      - entities: ceil(sqrt(n_facts / FACTS_PER_GROUP)), floored at 2,
        plus 1 for the dedupe call (credited to this row).
      - insights / actions: 1 each.
      - patterns: n_topics.
      - embeddings: 1. The stage issues many small batched wire
        calls (ceil(records / batch_size) — ~7 for a ~200-record
        run), but each is sub-second work, not comparable to an
        extract / pattern / insight call (tens of seconds). Counting
        the real batch fan-out in the bar's denominator balloons it:
        the bar gets held back by phantom embedding units through
        the long stages, then lurches when the ~2s burst lands
        (issue #581). For PROGRESS purposes the whole stage counts
        as ONE collective unit — same weight as the other terminal
        single-call stages (insights / actions). As batches complete,
        the in-flight floor (est >= completed + 1) grows the unit with
        them, so the bar creeps forward instead of overshooting; on
        completion `mark_stage_finished` snaps est_calls to the real
        count. Display-only; embeddings throughput is untouched.
    """
    from math import ceil
    n_images = stats.get("n_images", 0)
    n_text_files = stats.get("n_text_files", 0)
    n_input_files = n_images + n_text_files
    text_bytes = stats.get("text_bytes", 0)
    input_tokens = text_bytes // 3
    n_splits = stats.get("n_splits")
    if n_splits is not None and n_splits > 0:
        n_extract = n_splits
    else:
        chunk_cap = max(1, stats.get("chunk_cap", 30_000))
        n_extract = max(
            1,
            n_input_files,
            ceil(input_tokens / chunk_cap),
        )
    facts_size = int(input_tokens * 0.5)
    AVG_TOK_PER_FACT = 80
    FACTS_PER_GROUP = 5
    n_facts = max(1, facts_size // AVG_TOK_PER_FACT)
    n_groups = max(1, n_facts // FACTS_PER_GROUP)
    n_entities = max(2, ceil(n_groups ** 0.5))
    from engine.phases.timeprop import _BATCH_TOKEN_CAP, _SPLITS_PER_CALL
    n_timeprop = max(
        1,
        n_input_files,
        ceil(n_extract / _SPLITS_PER_CALL),
        ceil(input_tokens / _BATCH_TOKEN_CAP),
    )
    calls = {
        "vision": n_images,
        "timeprop": n_timeprop,
        "extract": n_extract,
        "entities": n_entities + 1,
        "patterns": max(
            1,
            stats["n_topics"] if stats.get("n_topics") is not None
            else _default_n_topics(),
        ),
        "insights": 1,
        "actions": 1,
        # One collective unit for the whole stage — see the
        # call-count heuristic in the docstring (issue #581). The
        # real batch fan-out is restored at end-of-run via
        # `mark_stage_finished`.
        "embeddings": 1,
    }
    return PipelineEstimate(
        calls_per_stage=calls,
        total_calls=sum(calls.values()),
    )


def load_historical_durations(
    root: Path | None = None,
    window_runs: int = HIST_WINDOW_RUNS,
    skip_path: Path | None = None,
) -> dict[tuple[str, str], list[float]]:
    """Scan past `llm-calls.jsonl` files and return per-call durations
    in seconds keyed by (stage, model).

    `window_runs` is a soft cap — newest .jsonl files first by mtime.
    `skip_path` is the current run's own .jsonl, excluded so live
    progress doesn't echo through historical lookups during the same
    run.

    Failed calls and `begin`-without-`end` events are skipped — they
    distort the mean by either being a fast 5xx (10ms auth bail) or
    unbounded (still in flight).
    """
    root = root or _jobs_root()
    if not root.exists():
        return {}
    files = list(root.rglob("llm-calls.jsonl"))
    files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    if skip_path is not None:
        try:
            skip_resolved = skip_path.resolve()
        except OSError:
            skip_resolved = None
        if skip_resolved is not None:
            files = [f for f in files if f.resolve() != skip_resolved]
    files = files[:window_runs]

    by_key: dict[tuple[str, str], list[float]] = defaultdict(list)
    for jp in files:
        try:
            text = jp.read_text(encoding="utf-8")
        except OSError:
            continue
        begins: dict[str, dict] = {}
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except Exception:
                continue
            evt = ev.get("event")
            cid = ev.get("call_id")
            if not isinstance(cid, str):
                continue
            if evt == "begin":
                begins[cid] = ev
            elif evt == "end":
                b = begins.pop(cid, None)
                if b is None:
                    continue
                if not ev.get("success"):
                    continue
                stage = b.get("stage")
                model = b.get("model")
                dur_ms = ev.get("duration_ms")
                if not stage or not model:
                    continue
                if (not isinstance(dur_ms, (int, float))
                        or not math.isfinite(dur_ms) or dur_ms <= 0):
                    continue
                by_key[(stage, model)].append(dur_ms / 1000.0)
    return dict(by_key)


def _hist_lookup(
    hist: dict[tuple[str, str], list[float]],
    stage: str,
    model: str,
) -> list[float]:
    """Exact (stage, model) match, with a fallback to all models for
    the stage when the exact key is empty (e.g. a new model variant).
    Returns a list of durations in seconds — never None.
    """
    direct = hist.get((stage, model), [])
    if direct:
        return direct
    aggregated: list[float] = []
    for (s, _m), entries in hist.items():
        if s == stage:
            aggregated.extend(entries)
    return aggregated


def _dispatch_gap_seconds(model: str, local: bool) -> float:
    """The least time between two call starts for `model`: its configured
    dispatch interval (a constant per model, from `engine.models`); 0 for
    local models, which start calls back to back."""
    if local:
        return 0.0
    from engine.models import _interval_for
    return _interval_for(model)


class StageTimings:
    """Live state for one stage in one pipeline run."""

    __slots__ = (
        "stage", "model", "est_calls", "planned_calls",
        "completed_calls",
        "live_samples",  # this run's call durations, in seconds
        "started_at", "finished_at",
    )

    def __init__(self, stage: str, model: str, est_calls: int) -> None:
        self.stage = stage
        self.model = model
        self.est_calls = max(1, int(est_calls))
        # The latest plan, never floored: what the time remaining prices.
        # `est_calls` keeps one call open past it (the count may not
        # read done while running), but that call is no planned work.
        self.planned_calls = max(0, int(est_calls))
        self.completed_calls = 0
        self.live_samples: list[float] = []
        self.started_at: float | None = None
        self.finished_at: float | None = None

    def mark_started(self, now: float | None = None) -> None:
        if self.started_at is None:
            self.started_at = now if now is not None else time.monotonic()

    def mark_finished(self, now: float | None = None) -> None:
        if self.finished_at is None:
            self.finished_at = now if now is not None else time.monotonic()

    def record_call(self, duration_seconds: float) -> None:
        if duration_seconds > 0:
            self.live_samples.append(duration_seconds)
        self.completed_calls += 1
        self.est_calls = max(self.est_calls, self.est_floor())

    def est_floor(self) -> int:
        """Lowest est_calls this stage may carry. An unfinished stage
        always has at least one call left — completed work never
        reaches the estimate while the stage runs, whatever pushed
        actuals past the plan. A finished stage is exactly its
        actuals (`mark_stage_finished` snaps to them)."""
        if self.finished_at is None:
            return self.completed_calls + 1
        return self.completed_calls

    def calls_left_to_price(self) -> int:
        """Planned calls not yet done, and at least one while the stage
        is unfinished: a stage past its plan still has a call to run, as
        `est_floor` counts it. 0 once the stage is finished."""
        if self.finished_at is not None:
            return 0
        return max(1, self.planned_calls - self.completed_calls)


class ProgressTracker:
    """Pipeline-wide progress estimator. One instance per run.

    Thread-safe: every public method holds `self._lock` for any read
    or write of stage state. The runner pokes at it from the
    threadpool worker that just finished an LLM call (`record_call`)
    and from the main thread at stage boundaries
    (`register_stage` / `mark_stage_started` / `mark_stage_finished`).
    """

    def __init__(
        self,
        historical_durations: dict[tuple[str, str], list[float]] | None = None,
        parallelism_per_stage: dict[str, int] | None = None,
        local: bool = False,
    ) -> None:
        self._lock = threading.Lock()
        # Local models start calls back to back; cloud models are paced
        # by their configured dispatch interval (`_dispatch_gap_seconds`).
        self._local = local
        # Historical call durations per (stage, model), in seconds.
        self._hist = historical_durations or {}
        self._stages: dict[str, StageTimings] = {}
        # Insertion order = stage execution order.
        self._order: list[str] = []
        # Per-stage worker fan-out (lanes): a stage with more than one
        # lane is priced in rounds (`_stage_wall_clock_seconds`).
        # Defaults to PARALLELISM_PER_STAGE (cloud mode); callers (e.g.
        # LOCAL mode) override.
        self._parallelism = (
            dict(parallelism_per_stage)
            if parallelism_per_stage is not None
            else dict(PARALLELISM_PER_STAGE)
        )
        # cache_keys already credited. One cache_key is one unit of
        # work: a resumed cycle re-serves the prior cycle's successes
        # from the LLM cache, and those replays must not credit again.
        # Same rule the run-row's leaf count applies to the call log.
        self._credited_cache_keys: set[str] = set()
        # The stages this run's job does LLM work in (None = any). An
        # estimate for a stage outside it is work the run will never do,
        # so it never enters the total.
        self._applicable: frozenset[str] | None = None

    # ── Stage lifecycle ───────────────────────────────────────────────

    def restrict_to(self, stages: Iterable[str]) -> None:
        """Accept estimates only for `stages` from now on, and drop any
        already registered elsewhere that has no credited work."""
        with self._lock:
            self._applicable = frozenset(stages)
            for name in list(self._stages):
                if (name not in self._applicable
                        and self._stages[name].completed_calls == 0):
                    del self._stages[name]
                    self._order.remove(name)

    def applicable(self, stage: str) -> bool:
        return self._applicable is None or stage in self._applicable

    def register_stage(
        self,
        stage: str,
        model: str,
        est_calls: int,
        planned_calls: int | None = None,
    ) -> None:
        """Add or update a stage's call estimate. Called at run start
        with rough estimates for every stage, then re-called at each
        stage's entry point with a refined estimate.

        `planned_calls` is the call count the time remaining prices,
        when it differs from the counted tasks.
        """
        with self._lock:
            if self._applicable is not None and stage not in self._applicable:
                return
            existing = self._stages.get(stage)
            if existing is None:
                existing = self._stages[stage] = StageTimings(
                    stage, model, est_calls)
                self._order.append(stage)
            else:
                # Re-registration adopts the new plan, but never
                # below what the stage has already done (+1 while it
                # is still running).
                existing.est_calls = max(int(est_calls), existing.est_floor())
                # Model can change on resume / TEE-mix routing
                # finalization. Trust the latest caller.
                existing.model = model
            existing.planned_calls = max(0, int(
                est_calls if planned_calls is None else planned_calls))

    def plan_calls_left(self, stage: str, calls_left: int) -> None:
        """Price `calls_left` more calls for a stage, on top of those
        already credited. For a stage whose sendable work is only known
        at dispatch: embeddings counts as one task, and after the record
        cache answers what it can, only the batches left are sent."""
        with self._lock:
            s = self._stages.get(stage)
            if s is not None:
                s.planned_calls = s.completed_calls + max(0, int(calls_left))

    def mark_stage_started(self, stage: str) -> None:
        with self._lock:
            s = self._stages.get(stage)
            if s is None:
                return
            if s.finished_at is not None:
                # Re-entered — a resumed cycle runs a stage its seed
                # marked finished. It is in flight again: reopen it so
                # the in-flight floor applies.
                s.finished_at = None
                s.started_at = None
            s.mark_started()
            s.est_calls = max(s.est_calls, s.est_floor())

    def mark_stage_finished(self, stage: str) -> None:
        """Mark `stage` finished and tighten est_calls down to the
        actual completed count.

        Without the tightening, an over-estimated stage (e.g. entities'
        `sqrt(facts/5)` heuristic predicts 4 batches but actuals only
        run 2) keeps inflating the cumulative denominator forever.
        User instruction: "always compute remaining calls based on
        current and future stages, old ones should no longer be
        relevant" — past stages must contribute 0 to remaining. After
        this snap, `s.est_calls == s.completed_calls`, so
        `s.est_calls - s.completed_calls = 0`.
        """
        with self._lock:
            s = self._stages.get(stage)
            if s is None:
                return
            s.mark_finished()
            s.est_calls = s.completed_calls

    def settle(self) -> None:
        """End of a successful run: every stage is finished and exactly
        its actuals — including one a late re-registration widened after
        it finished — so the total equals the completed calls."""
        with self._lock:
            for s in self._stages.values():
                if s.finished_at is None:
                    s.mark_finished()
                s.est_calls = s.completed_calls

    def record_call(
        self,
        stage: str,
        duration_seconds: float,
        cache_key: str | None = None,
    ) -> None:
        """Credit one successful leaf call to `stage` (a call-log stage
        label; see `tracker_stage`). Auto-marks the stage started if it
        wasn't already — sub-stage work gets no _log_stage call of its
        own in the runner. A stage nobody registered (one no estimate
        covers, e.g. timeprop) gets its row from its first credit:
        completed work always counts, whatever the estimates said.

        This is the credit the run-row bar's numerator is built from
        (the kernel progress hook calls it on every success, cache hits
        included). A `cache_key` already credited — this cycle or a
        prior one, see `seed_credited_cache_keys` — is the same unit of
        work replayed, and is not credited again. Calls without a key
        count individually.
        """
        with self._lock:
            name = tracker_stage(stage)
            if cache_key:
                if cache_key in self._credited_cache_keys:
                    return
                self._credited_cache_keys.add(cache_key)
            s = self._stages.get(name)
            if s is None:
                s = self._stages[name] = StageTimings(name, "?", 0)
                self._order.append(name)
            if s.started_at is None:
                s.mark_started()
            s.record_call(duration_seconds)

    def seed_finished_stage(
        self,
        stage: str,
        model: str,
        count: int,
        samples: Iterable[float] = (),
    ) -> None:
        """On resume: a prior cycle's credited work in `stage`, kept as a
        finished stage at exactly its actuals. Prior work is real work
        whether or not this cycle's job still runs the stage (a full job
        paused with per-file synthesis on and resumed with it off), so
        seeding bypasses the stage restriction; estimates do not."""
        with self._lock:
            s = self._stages.get(stage)
            if s is None:
                s = self._stages[stage] = StageTimings(stage, model, count)
                self._order.append(stage)
            s.model = model
            s.completed_calls = count
            s.est_calls = count
            s.live_samples = list(samples)
            s.mark_started(0.0)
            s.mark_finished(sum(s.live_samples) or 0.001)

    def seed_credited_cache_keys(self, keys: Iterable[str]) -> None:
        """On resume: the prior cycles' successful cache_keys, so their
        cache replays this cycle don't credit a second time (their
        counts are already seeded per stage)."""
        with self._lock:
            self._credited_cache_keys.update(k for k in keys if k)

    # ── Pure estimators ───────────────────────────────────────────────


    def _per_call_seconds_locked(self, stage: str) -> float:
        """One call's price for `stage`: the mean of this run's call
        durations and the history's for (stage, model). With no history,
        `FALLBACK_SECONDS_PER_CALL` stands in for it as one sample, so a
        fresh home's first fast call does not set the price alone.
        Caller holds self._lock."""
        s = self._stages.get(stage)
        model = s.model if s is not None else "?"
        prior = _hist_lookup(self._hist, stage, model) or [
            FALLBACK_SECONDS_PER_CALL.get(stage, 30.0)]
        live = list(s.live_samples) if s is not None else []
        return statistics.fmean(live + list(prior))

    def per_call_seconds(self, stage: str) -> float:
        """One call's price for `stage` (see `_per_call_seconds_locked`)."""
        with self._lock:
            return self._per_call_seconds_locked(stage)

    def _stage_wall_clock_seconds(
        self, stage: str, remaining_calls: int, per_call: float,
    ) -> float:
        """Wall-clock seconds for `stage`'s remaining calls.

        On one lane the calls run one after another: `left × per_call`.
        On more lanes they run in rounds of `lanes` calls:
        `(ceil(left / lanes) + 1) × per_call`. Either way, calls start
        no closer together than the model's dispatch gap, which adds
        `(left − 1) × gap`.

        The estimate is re-priced at every tick and the countdown runs
        between ticks, so a whole-round count does not freeze it inside
        a round. Caller holds self._lock.
        """
        if remaining_calls <= 0:
            return 0.0
        lanes = max(1, self._parallelism.get(stage, 1))
        s = self._stages.get(stage)
        gap = _dispatch_gap_seconds(s.model if s is not None else "?", self._local)
        if lanes > 1:
            # The last round waits on its slowest call, taken as twice the
            # average call, so the rounds count one call more.
            calls = math.ceil(remaining_calls / lanes) + 1
        else:
            calls = remaining_calls
        return calls * per_call + (remaining_calls - 1) * gap

    def estimate_stage_seconds(self, stage: str) -> float:
        """Remaining wall-clock seconds for `stage`: its calls left to
        price, at one call's price, over its parallelism
        (`_stage_wall_clock_seconds`). 0 for an unregistered or
        finished stage."""
        with self._lock:
            s = self._stages.get(stage)
            if s is None:
                return 0.0
            remaining = s.calls_left_to_price()
            if remaining == 0:
                return 0.0
            return self._stage_wall_clock_seconds(
                stage, remaining, self._per_call_seconds_locked(stage))

    def compute_total_eta_seconds(self) -> float:
        with self._lock:
            keys = list(self._order)
        return sum(self.estimate_stage_seconds(k) for k in keys)

    def compute_pipeline_total_calls(self) -> int:
        with self._lock:
            return sum(s.est_calls for s in self._stages.values())

    def snapshot(self) -> dict:
        """One consistent picture of tracker state. `current` is the
        LATEST in-flight stage — e.g. when metadata + extract overlap,
        snapshot reports extract (declared via _log_stage), so the UI
        label tracks the user-visible stage name rather than the
        sub-stage.

        The runner's `emit()` builds each progress tick from ONE
        snapshot: `completed_calls_pipeline` and `total_calls_pipeline`
        are read under the same lock, so the bar's numerator and
        denominator always describe the same instant.
        """
        with self._lock:
            stage_keys = list(self._order)
            in_flight = [
                k for k in stage_keys
                if self._stages[k].started_at is not None
                and self._stages[k].finished_at is None
            ]
            # Pick the latest-started in-flight stage so a sub-stage
            # like metadata doesn't shadow the extract label the user
            # expects to see.
            current = None
            if in_flight:
                current = max(
                    in_flight,
                    key=lambda k: self._stages[k].started_at or 0.0,
                )
            total_completed = sum(s.completed_calls for s in self._stages.values())
            total_est = sum(s.est_calls for s in self._stages.values())
        # compute_total_eta_seconds re-acquires the lock; called outside
        # the with-block above so we don't deadlock.
        return {
            "stage": current,
            "completed_calls_pipeline": total_completed,
            "total_calls_pipeline": total_est,
            "eta_seconds": self.compute_total_eta_seconds(),
        }
