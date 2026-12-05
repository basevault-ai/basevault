"""Which model produced a stage's carried output (spec § Incremental Updates).

Every published stage dir that holds model output carries
``produced_by.json``: the model and reasoning setting of each model stage
whose output lives there. The values are the ones the run's execution env
registered (``engine.env.build_env`` records them per cycle into
``<run_dir>/producers.json``), so the record names what actually ran. A run
resumed under different settings than an earlier cycle marks the stages that
moved as mixed, and a mixed record never matches: the next refresh redoes
them.

The carry lanes compare the record with the current cycle's routing: a stage
whose producer changed is re-derived instead of carried, so refreshing a file
after a model change redoes that model's work and keeps everything else.

State dirs written before the record existed fall back, best effort, to the
start-of-run config snapshot of the newest completed job that produced them.
With neither, the output is carried: an upgrade alone never starts
re-derivation.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from engine import stage_layout

RECORD = "produced_by.json"
RUN_RECORD = "producers.json"

# Stage dir → the model stages whose output it holds.
STAGES_IN_DIR: dict[str, tuple[str, ...]] = {
    stage_layout.EXTRACTION: ("extract",),
    stage_layout.ENTITIES: ("entities", "entities_dedupe"),
    stage_layout.PATTERNS: ("patterns",),
    stage_layout.INSIGHTS: ("insights",),
    stage_layout.ACTIONS: ("actions",),
}
_DIR_OF = {s: d for d, stages in STAGES_IN_DIR.items() for s in stages}
SYNTHESIS_DIRS = tuple(d for d in STAGES_IN_DIR if d != stage_layout.EXTRACTION)

# Synthesis runs in this order and each stage reads the one before it, so a
# changed producer re-derives its own stage and every stage after it.
SYNTHESIS_ORDER = ("entities", "entities_dedupe", "patterns", "insights",
                   "actions")

# Output that no single model produced (or that can't be verified).
MIXED = {"model": None, "reasoning": None}

# Jobs whose output is a file's extraction / a set's synthesis.
_FILE_PRODUCER_KINDS = ("ingestion-full", "full-pipeline")
_SET_PRODUCER_KINDS = ("consolidation",)


def record_cycle(run_dir, routing: dict[str, list[dict]],
                 resumed: bool = False) -> None:
    """Record one cycle's routing (stage → the settings of every phase of
    that stage) into the run dir. ``current`` is this cycle's; ``produced``
    folds in earlier cycles, MIXED wherever they disagree. A resumed run
    with no earlier record (started before the record existed) holds output
    nobody recorded: every stage is MIXED."""
    current = {stage: (entries[0] if all(e == entries[0] for e in entries)
                       else MIXED)
               for stage, entries in routing.items()}
    path = Path(run_dir) / RUN_RECORD
    try:
        earlier = json.loads(path.read_text(encoding="utf-8"))["produced"]
    except (OSError, ValueError, KeyError, TypeError):
        earlier = None
    if earlier is None:
        produced = {s: MIXED for s in current} if resumed else current
    else:
        produced = {s: (current.get(s) if current.get(s) == earlier.get(s)
                        else MIXED)
                    for s in set(current) | set(earlier)}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps({"current": current, "produced": produced},
                              indent=1), encoding="utf-8")
    os.replace(tmp, path)


def _run_record(run_dir, key: str) -> dict[str, dict] | None:
    if not run_dir:
        return None
    try:
        rec = json.loads((Path(run_dir) / RUN_RECORD)
                         .read_text(encoding="utf-8"))[key]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return rec if isinstance(rec, dict) and rec else None


def run_routing(run_dir) -> dict[str, dict] | None:
    """What this run's current cycle executes, per stage; None when the run
    recorded nothing (tests, ad-hoc runs)."""
    return _run_record(run_dir, "current")


def run_producers(run_dir) -> dict[str, dict] | None:
    """What produced this run's output across all its cycles, per stage."""
    return _run_record(run_dir, "produced")


def stamp(stages_dir: Path, producers: dict[str, dict] | None,
          dirs=tuple(STAGES_IN_DIR)) -> None:
    """Write the record into each of ``dirs`` present under ``stages_dir``."""
    if not producers:
        return
    for dir_name in dirs:
        d = Path(stages_dir) / dir_name
        rec = {s: producers[s] for s in STAGES_IN_DIR[dir_name]
               if s in producers}
        if d.is_dir() and rec:
            (d / RECORD).write_text(json.dumps(rec, indent=1),
                                    encoding="utf-8")


def _snapshot_producers(run_dir) -> dict[str, dict] | None:
    """Best effort for runs from before the record: the configured stage
    map in the run's start-of-run snapshot."""
    try:
        snap = json.loads((Path(run_dir) / "config.json")
                          .read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    cfg = snap.get("run_config") if isinstance(snap, dict) else None
    models = (cfg or {}).get("stage_models")
    if not isinstance(models, dict) or not models:
        return None
    reasoning = cfg.get("stage_reasoning") or {}
    return {stage: {"model": model, "reasoning": bool(reasoning.get(stage))}
            for stage, model in models.items()}


def _recorded(state_dir: Path, stage: str) -> dict | None:
    path = Path(state_dir) / "stages" / _DIR_OF[stage] / RECORD
    try:
        rec = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    entry = rec.get(stage) if isinstance(rec, dict) else None
    return entry if isinstance(entry, dict) else None


def _legacy_producers(state_dir: Path) -> dict[str, dict] | None:
    """Best effort for a state dir published before the record: the snapshot
    of the newest completed job that produced it (a file dir: its last full
    ingestion; a set dir: its last consolidation)."""
    from engine import job_ledger
    from engine.common.store_roots import run_dir_for
    from engine.job_ledger import JobState
    from engine.vault import _read_source

    state_dir = Path(state_dir)
    src = _read_source(state_dir)
    if src:
        jobs, kinds = job_ledger.jobs_for_file(src), _FILE_PRODUCER_KINDS
    elif state_dir.name.startswith("set-"):
        jobs = job_ledger.jobs_for_set(state_dir.name[len("set-"):])
        kinds = _SET_PRODUCER_KINDS
    else:
        return None
    for job in jobs:
        if job.state == JobState.COMPLETED and job.kind in kinds:
            return _snapshot_producers(run_dir_for(job.kind, job.job_id))
    return None


def changed(state_dir, stages, current: dict[str, dict] | None) -> bool:
    """True when any of ``stages`` in ``state_dir`` was produced by a
    different model or reasoning setting than ``current``; a MIXED record
    never matches. Unknown on either side → False (carry)."""
    if not current:
        return False
    legacy = None  # read only when a stage dir has no record
    for stage in stages:
        now = current.get(stage)
        if now is None or not (Path(state_dir) / "stages" / _DIR_OF[stage]).is_dir():
            continue
        was = _recorded(state_dir, stage)
        if was is None:
            if legacy is None:
                legacy = _legacy_producers(state_dir) or {}
            was = legacy.get(stage)
        if was is not None and (was.get("model"), bool(was.get("reasoning"))) \
                != (now.get("model"), bool(now.get("reasoning"))):
            return True
    return False
