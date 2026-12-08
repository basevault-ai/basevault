"""
Set-wide consolidation (``consolidation``) job — Job 3 of #618.

Per set (``vault`` included): consolidate the extracted FACTS from
every member file's newest completed extraction-bearing job, rerun
entities → patterns → insights → actions over the merged facts, and
refresh the set db:

- per-file ENTITY rows are wiped — only the set-wide entities remain
  (set_id-tagged rows; the exclusive-provenance column's producer);
- chunks + facts are untouched (identical from either source);
- set-wide patterns / insights / actions are ADDED alongside the
  per-file ones (both levels coexist; duplicates accepted) — but the
  PREVIOUS consolidation's set-wide layer is replaced wholesale, so
  set-wide rows never accumulate across consolidations.

Gate: the set must hold at least 1 file. A lone file consolidates too —
that is where a single-file vault's synthesis comes from, now that per-file
synthesis is off by default; consolidation over one file's facts produces
its entities/patterns/insights/actions. Only a 0-file set has nothing to do.

Trigger (evaluated from the jobs tracker, see
``should_consolidate``): as soon as every member file's ingestion
jobs have ended AND at least one ended after the set's last
consolidation — OR 6 hours after the end of the first file job that
started since that consolidation (the time-driven floor, so one
straggler file can't hold set insights hostage).
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from kernel.enums import PhaseName

from engine.common.store_roots import run_dir_for
from engine.jobs.consolidation_job import JOB_TYPE, ConsolidationJob  # noqa: F401

# A lone file consolidates (that is a single-file vault's only synthesis
# path now that per-file synthesis is off); only a 0-file set is skipped.
GATE_MIN_FILES = 1

# The time-driven floor of the trigger.
MAX_WAIT_HOURS = 6

_INGESTION_KINDS = ("ingestion-fast", "ingestion-full", "full-pipeline")

# Only these produce extraction facts — the input consolidation
# actually consumes. A fast-only job ending is not "new work" for the
# trigger (its auto-chained full will be), so sets whose members have
# only ever been fast-ingested never fire a facts-less consolidation.
_FACTS_KINDS = ("ingestion-full", "full-pipeline")


def _parse_iso(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return None


# ── Facts sources ────────────────────────────────────────────────────────────


def facts_source_job(file_path: str) -> Path | None:
    """The newest completed INGESTION job dir covering `file_path` that carries
    extraction facts (a fast job doesn't; full/legacy do). Restricted to
    ingestion kinds: a consolidation also has a facts dir (it copies members'
    facts) and — now that it records its member files — would otherwise match
    here and feed its own MERGED output (incl. deleted members) back into the
    next consolidation."""
    from engine import job_ledger as jobs_tracker

    for e in jobs_tracker.jobs_for_file(file_path):
        if e.kind not in _FACTS_KINDS:
            continue
        if e.state != jobs_tracker.JobState.COMPLETED:
            continue
        d = run_dir_for(e.kind, e.job_id)
        if (d / "stages" / "03-extraction" / "facts").is_dir():
            return d
    return None


def merged_facts_for_set(set_id: str) -> tuple[dict, list[str], list[Path]]:
    """facts_by_topic merged across every member file's facts source,
    plus the member files that contributed (files with no
    extraction-bearing job yet are skipped — reported by the caller,
    never silent) and the distinct source job dirs the facts came
    from (in member order)."""
    from engine.phases.extraction import _load_facts_by_topic
    from engine import vault as sets_store

    merged: dict[str, list] = {}
    contributed: list[str] = []
    sources: list[Path] = []
    for member in sets_store.files_in_set(set_id):
        src = facts_source_job(member)
        if src is None:
            continue
        contributed.append(member)
        if src in sources:
            continue  # one batch job may cover several members
        sources.append(src)
        for topic, items in _load_facts_by_topic(src).items():
            merged.setdefault(topic, []).extend(items)
    return merged, contributed, sources


def copy_pre_entity_stages(run_dir: Path, sources: list[Path],
                           log_write=lambda *_: None) -> None:
    """Materialize the pre-entity stages in the consolidation run dir
    from the member facts sources, so the app loads a set job like any
    other run: 00-ingestion/documents/* copied over (first source wins
    on a name collision), 03-extraction/facts/<topic>.jsonl
    concatenated across sources — the lines the merge read, without
    those an older vault saved for facts no longer supported."""
    import shutil

    from engine.incremental import no_longer_supported

    docs_out = run_dir / "stages" / "00-ingestion" / "documents"
    facts_out = run_dir / "stages" / "03-extraction" / "facts"
    docs_out.mkdir(parents=True, exist_ok=True)
    facts_out.mkdir(parents=True, exist_ok=True)
    for src in sources:
        for f in sorted((src / "stages" / "00-ingestion" / "documents").glob("*")):
            if not f.is_file() or f.name.startswith("."):
                continue
            dest = docs_out / f.name
            if dest.exists():
                log_write(f"  >> pre-entity copy: {f.name} already "
                          f"present, keeping first")
                continue
            shutil.copy2(f, dest)
        for f in sorted((src / "stages" / "03-extraction" / "facts").glob("*.jsonl")):
            keep = []
            # Records end at "\n" only: splitlines() would also cut a
            # record at a U+2028 inside one of its strings.
            for line in f.read_text(encoding="utf-8").split("\n"):
                if not line.strip():
                    continue
                try:
                    if no_longer_supported(json.loads(line)):
                        continue
                except ValueError:
                    pass  # copied as is; the readers skip it
                keep.append(line + "\n")
            with (facts_out / f.name).open("a", encoding="utf-8") as out:
                out.write("".join(keep))
    log_write(f"  >> pre-entity stages copied from {len(sources)} "
              f"source job(s)")


# ── The segment ──────────────────────────────────────────────────────────────


def _register_synthesis_stages(ctx, n_topics: int) -> None:
    """Register the consolidation synthesis stages so the progress
    tracker has a denominator (call-level credit lands via the live
    hook). Same per-stage call heuristics ``estimate_pipeline`` uses:
    entities floored at 2 plus the dedupe call (credited to entities),
    insights / actions 1 each, patterns one call per topic, embeddings a
    single unit. Refined to actuals by ``record_call`` +
    ``mark_stage_finished``."""
    if ctx.progress_tracker is None:
        return
    est = {
        "entities": 3,
        "patterns": max(1, n_topics),
        "insights": 1,
        "actions": 1,
        "embeddings": 1,
    }
    smap = ctx.extras.get("stage_model_map", {})
    for stage, count in est.items():
        ctx.progress_tracker.register_stage(
            stage, smap.get(stage, "?"), count)


def run_consolidation_segment(set_id: str, subject: str, sentiment: str,
                              seam=None) -> dict:
    """Driven by the runner (which owns scaffolding + wind-down):
    entities → patterns → insights → actions over the merged set
    facts, then embed the set-wide artifacts and refresh the set db
    per the wipe/coexist semantics.

    ``seam`` is the runner's ``StageRunContext`` carrying THE env plus
    the live-progress wiring (progress_tracker / live_hook / log_stage /
    emit); the synthesis phases self-narrate through it exactly as they
    do on the full-job path, so the bar shows real call-level progress
    instead of sitting at 0% "Initializing pipeline" until done. The
    stage informational events route through ``extras['progress_out']``
    (the run's progress sink) rather than a local stdout print, which
    the in-process job host does not relay to the frontend."""
    from engine.phases.embeddings import (
        build_embeddings_plan, card_budget_chars, embed_dispatch_hook,
        embedding_spec_for_run, log_embed_adjustments,
    )
    from engine.rag_vector_store import VectorStore
    from engine import vault as sets_store
    from engine.item_numbers import item_numbers
    from engine.vault import (
        add_set_records, set_state_dir, stamp_set_numbers, wipe_set_kind,
        wipe_set_provenance,
    )

    if seam is None:
        raise RuntimeError(
            "run_consolidation_segment requires the runner's seam "
            "(StageRunContext) — env + progress wiring live on it"
        )
    ctx = seam
    mode = ctx.mode
    run_dir = Path(ctx.run_dir)
    log_write = ctx.log_write
    env = ctx.env
    _progress_out = ctx.extras.get("progress_out")
    if not sets_store.set_exists(set_id):
        # The set was DELETED while this job sat paused/queued (e.g. a
        # resume racing a set removal) → cancel outright, the same rule
        # as file deletion cancelling the file's jobs. Fire the run's own
        # token so the wind-down settles the ledger row CANCELLED and
        # discards the set overlay; stamp the run dir so the panel agrees.
        from engine.job_cancel import RunCancelled as _RC, token_for_env as _tfe
        from engine.job_reconcile import stamp_run_dir_cancelled
        log_write(f"set {set_id!r} no longer exists — cancelling outright")
        _t = _tfe(env)
        if _t is not None:
            _t.request("cancelled")
        stamp_run_dir_cancelled(run_dir.name, reason="set deleted")
        raise _RC()
    members = sets_store.files_in_set(set_id)
    if len(members) < GATE_MIN_FILES:
        raise ValueError(
            f"consolidation gate: set {set_id!r} has {len(members)} file(s); "
            f"needs at least {GATE_MIN_FILES}"
        )
    # The trigger already waits while a member is being replaced; a run
    # started any other way (Resume, explicit dispatch) must too, before it
    # reads any facts.
    from engine.replace import consolidation_held
    if consolidation_held(members):
        raise ValueError(
            f"consolidation of set {set_id!r} waits until a file reloading "
            f"from another has finished")

    def _emit(payload: dict) -> None:
        # Route through the run's progress sink so stage events reach the
        # frontend under the in-process job host; stdout is the CLI
        # fallback (a raw print is not relayed by the host).
        if _progress_out is not None:
            _progress_out(dict(payload))
        else:
            print(json.dumps(payload), flush=True)

    def _dump(rel: str, obj) -> None:
        p = run_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False,
                                  default=str), encoding="utf-8")
        tmp.replace(p)
        log_write(f"  >> wrote {p}")

    def _dump_jsonl(rel: str, obj) -> None:
        p = run_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(json.dumps(obj, ensure_ascii=False, default=str)
                       + "\n", encoding="utf-8")
        tmp.replace(p)

    merged, contributed, fact_sources = merged_facts_for_set(set_id)
    skipped = sorted(set(members) - set(contributed))
    if skipped:
        _emit({"stage": "consolidation", "set": set_id,
               "skipped_no_facts": skipped})
    total_facts = sum(len(v) for v in merged.values())
    log_write(f"consolidation[{set_id}]: {total_facts} fact(s) from "
              f"{len(contributed)}/{len(members)} member file(s)")
    if total_facts == 0:
        # Nothing to consolidate (the trigger shouldn't have fired —
        # defense for e.g. deleted job dirs). Complete as a no-op and,
        # critically, leave the set db's entity rows untouched.
        log_write(f"consolidation[{set_id}]: no facts — no-op")
        _emit({"stage": "consolidation", "set": set_id, "noop": True})
        return {"job_type": JOB_TYPE, "set": set_id, "facts": 0,
                "entities": 0, "patterns": 0, "insights": 0, "actions": 0,
                "noop": True, "output_dir": str(run_dir),
                "run_name": run_dir.name}
    copy_pre_entity_stages(run_dir, fact_sources, log_write)
    _emit({"stage": "entities", "job_type": JOB_TYPE, "set": set_id,
           "facts": total_facts})

    # Augment the runner's seam with this run's persistence closures;
    # its progress wiring (tracker / live_hook / log_stage / emit) is
    # already set. Register the synthesis stages so the bar has a
    # denominator to fill as calls complete.
    ctx.dump = _dump
    ctx.extras.update(
        dump_jsonl_record=_dump_jsonl,
        set_run_subject_resolution=lambda *_: None,
        set_run_bundle_mode=lambda *_: None,
    )
    _register_synthesis_stages(ctx, len(merged))

    # ONE ConsolidationJob.run over the merged facts: entities →
    # patterns → insights → actions → embeddings, with the stage hooks'
    # root persistence at each boundary. The embeddings phase derives
    # its plan from the accumulated artifacts (docs=[] — chunks + facts
    # already live in the set db from the file jobs; the fact records
    # are excluded to match the set-wide layer semantics below).
    from engine.phases.actions import actions_stage_hooks
    from engine.phases.entities import entities_stage_hooks
    from engine.phases.insights import insights_stage_hooks
    from engine.phases.patterns import patterns_stage_hooks

    initial: dict = {
        "facts_by_topic": merged,
        "mode": mode,
        "subject": subject,
        "sentiment": sentiment,
        "run_dir": run_dir,
        "manifest_pos": None,
        "model": None,
        "on_stage_done": {},
        # Per-VAULT revalidation (partial #1121): the synthesis phases
        # revalidate against the SET's own prior consolidated output, read from
        # the set-vault dir (identical stages/ layout as a file dir). The merged
        # facts carry their member-file lineage, so set-level fact-states fall
        # out of the existing per-topic pre-pass — same envelope, set scope.
        # Empty/first consolidation → readers return nothing → full synthesis.
        "prior_state_dirs": [set_state_dir(set_id)],
    }
    for hd in (entities_stage_hooks(ctx, lambda: merged), patterns_stage_hooks(ctx),
               insights_stage_hooks(ctx), actions_stage_hooks(ctx)):
        initial["on_stage_done"].update(hd.pop("on_stage_done", {}))
        initial.update(hd)

    # Incremental publish: mirror the set's stages-so-far into the vault
    # dir after each synthesis stage (entities → patterns → insights →
    # actions), so the set/vault view fills in live instead of only at
    # end-of-run — the same atomic publish_set_state as the end-of-run
    # publish below. Only completed stages fire on_stage_done, so a
    # cancelled stage publishes nothing.
    from engine.jobs.pipeline_job_driver import _stage_publish_hooks
    from engine.vault import publish_set_state as _publish_set_state
    initial["on_stage_done"] = _stage_publish_hooks(
        initial["on_stage_done"],
        # Mid-job → the stages-new overlay; the end-of-run publish below
        # promotes into the canonical `stages` (and a cancel discards the
        # overlay — the revert the spec requires).
        lambda: _publish_set_state(set_id, run_dir, final=False),
    )

    order = [pn for pn, _ in ConsolidationJob({}).phase_specs()]
    # The set-artifact embed runs OUTSIDE the synthesis chain's plan
    # semantics (docs=[], facts excluded, set-retagged rows) — run the
    # job through ACTIONS and do the embed as this job's final phase
    # with explicit records below.
    synth_only = tuple(pn for pn in order if pn != PhaseName.EMBEDDINGS)
    # Cooperative pause/cancel (hosted jobs): bind the run's CancelToken
    # to each ConsolidationJob's kernel CancellationManager for the
    # duration of its run — without the binding, a pause/cancel request
    # fired a token nothing listened to and the consolidation sailed on
    # to completion (the gvj2/cwzs incident; per-call Skip rides the
    # kernel scheduler and worked regardless). Unwind with RunCancelled
    # at each job boundary; the runner's dispatch catches it and winds
    # down (ledger stamp + stages-new overlay discard). No-op for CLI /
    # eval runs (no token on the env).
    from engine.job_cancel import RunCancelled, bound_to, token_for_env
    _token = token_for_env(env)

    def _checkpoint() -> None:
        if _token is not None and _token.cancelled:
            raise RunCancelled()

    _checkpoint()
    job = ConsolidationJob(initial, only=synth_only)
    with bound_to(_token, job.cancellation_manager):
        out = job.run(job.initial_input(), env).data
    _checkpoint()

    entities_output = out["entities_output"]
    patterns_by_topic = out.get("patterns_by_topic", {})
    insight_output = out.get("insight_output")
    action_list = out.get("action_list", [])

    # ── Embed the set-wide artifacts (no docs → no chunk/doc records;
    # chunks + facts already live in the set db from the file jobs).
    # The embed runs as a separate hook-less ConsolidationJob, so move
    # the stage banner here explicitly (the synthesis phases self-narrate
    # their own; this one has no stage hook to do it).
    ctx.log_stage("embeddings")
    _emit({"stage": "embeddings", "job_type": JOB_TYPE, "set": set_id})
    # The set's pages read this run's stages: number from them.
    numbers = item_numbers(run_dir / "stages")
    plan = build_embeddings_plan(
        numbers=numbers,
        docs=[], facts_by_topic=None, entities_output=entities_output,
        patterns_by_topic=patterns_by_topic, insight_output=insight_output,
        action_list=action_list,
        card_chars=card_budget_chars(mode),
    )
    spec = embedding_spec_for_run(mode)
    from dataclasses import replace as _replace
    # Set-derived rows: set_id, no file_id (exclusive provenance).
    # StoredRecord is frozen — tag via replace, never mutate.
    set_records = [_replace(r, set_id=set_id, file_id="")
                   for r in plan.records]
    embed_job = ConsolidationJob(
        {"embed_records": list(set_records), "mode": mode,
         "on_embed_dispatch": embed_dispatch_hook(ctx)},
        only=(PhaseName.EMBEDDINGS,),
    )
    with bound_to(_token, embed_job.cancellation_manager):
        embed_out = embed_job.run(embed_job.initial_input(), env).data
    _checkpoint()
    pairs = embed_out["pairs"]
    log_embed_adjustments(embed_out, log_write)

    store_path = run_dir / "stages" / "08-embeddings" / "vectors.db"
    with VectorStore(store_path, dim=spec.embedding_dim) as store:
        if pairs:
            store.add([r for r, _ in pairs], [v for _, v in pairs])

    # Set-db refresh: the previous consolidation's set-wide layer OUT
    # (stale wholesale — this run regenerates it), per-file entities
    # OUT, fresh set-wide artifacts IN.
    wiped_stale = wipe_set_provenance(set_id, dim=spec.embedding_dim)
    wiped = wipe_set_kind(set_id, "entity", dim=spec.embedding_dim)
    add_set_records(set_id, [r for r, _ in pairs], [v for _, v in pairs],
                    spec.embedding_dim)
    # The member files' fact rows take the numbers of the set's pages.
    renumbered = stamp_set_numbers(set_id, numbers, dim=spec.embedding_dim)
    log_write(f"set db numbers[{set_id}]: {renumbered} row(s) renumbered")
    ctx.record_embeddings_result(embed_out["embed_not_embedded"])
    log_write(f"set db refresh[{set_id}]: wiped {wiped_stale} stale "
              f"set-wide + {wiped} per-file entity row(s); added "
              f"{len(pairs)} set-wide row(s)")

    # End of stages: publish the set's most recent state to the vault
    # dir (whole stages tree, pre-entity copies included; *.db never).
    from engine.vault import publish_set_state
    publish_set_state(set_id, run_dir)
    log_write(f"published set state: set-{set_id}")

    counts = {
        "facts": total_facts,
        "entities": len(entities_output.entities),
        "patterns": sum(len(p) for p in patterns_by_topic.values()),
        "insights": (len(insight_output.cross_domain)
                     + len(insight_output.critical)),
        "actions": len(action_list),
    }
    _dump("stages/08-embeddings/phase_1_marker.json", {
        "job_type": JOB_TYPE, "set": set_id,
        "counts": plan.counts_by_kind(),
        "wiped_entity_rows": wiped,
        "model": spec.model_id, "dim": spec.embedding_dim,
        "store_path": str(store_path.relative_to(run_dir)),
    })
    return {"job_type": JOB_TYPE, "set": set_id, **counts,
            "output_dir": str(run_dir), "run_name": run_dir.name}


# ── Tracker hooks (runner seams) ─────────────────────────────────────────────


def before_pipeline(run_dir: Path, set_id: str) -> None:
    from engine import job_ledger as jobs_tracker
    new_id = Path(run_dir).name
    # Spec: only 1 active Consolidation per set — a new run CANCELS any
    # previous incomplete (running-orphan or PAUSED) consolidation for
    # this set. THIS is the one place a paused consolidation dies; a
    # pause by itself stays resumable. The set's stages-new overlay is
    # discarded unconditionally at cycle start: whatever left it behind
    # (a paused prior now cancelled, a failed prior, an orphan), the old
    # partial records must not mix into this run's "(new)" view — its
    # own publishes rebuild the overlay from scratch. The readiness gate
    # already bars a new run while one is RUNNING, so stamping CANCELLED
    # settles orphans/paused only — a genuinely-live one cannot coexist
    # with this start.
    from engine.job_reconcile import stamp_run_dir_cancelled
    for e in jobs_tracker.jobs_for_set(set_id):
        if e.kind == JOB_TYPE and e.job_id != new_id and not e.is_terminal:
            jobs_tracker.set_job_state(
                e.job_id, jobs_tracker.JobState.CANCELLED)
            stamp_run_dir_cancelled(e.job_id)  # keep the run-status side honest
    from engine.vault import discard_new_set_state, files_in_set
    discard_new_set_state(set_id)
    # Record the members this consolidation covers, so a later delete that drops
    # one of them can be detected as a shrink (the set-vault is then stale and
    # must re-consolidate over the survivors — see should_consolidate).
    jobs_tracker.record_job_start(
        new_id, JOB_TYPE, list(files_in_set(set_id)), set_id=set_id)


def after_pipeline(run_dir: Path, ok: bool) -> None:
    from engine import job_ledger as jobs_tracker
    try:
        jobs_tracker.record_job_finish(
            Path(run_dir).name,
            outcome="completed" if ok else "failed",
        )
    except KeyError:
        pass


# ── Trigger ──────────────────────────────────────────────────────────────────


def should_consolidate(set_id: str, now: datetime | None = None) -> bool:
    """The dual trigger, from the jobs tracker:

    Gate: at least 1 member file.
    Condition A: every member's ingestion jobs have ENDED, and at
      least one FACTS-BEARING job (full/legacy — not fast, which
      carries no extraction) ended after the set's last consolidation
      (no new facts → no re-run).
    Condition B (time floor): 6+ hours since the end of the FIRST
      facts-bearing job that STARTED after the last consolidation —
      one straggler can't hold set insights hostage indefinitely.
    Condition C (startup rebuild): the set's vault store is MISSING
      (the user deleted the vault to rebuild it) while members exist —
      restart consolidation, unless a job for the set is RUNNING (a
      consolidation for the set, or an ingestion covering any member:
      ingestion first, then consolidation — the member jobs' completion
      re-fires this check). Paused jobs never hold the rebuild — they
      are canceled by whichever fresh cycle takes over (a rescheduled
      file's fast cancels paused ingestion priors via
      settle_prior_file_jobs; the new consolidation's cycle start
      cancels paused consolidation priors).
    """
    from engine import job_ledger as jobs_tracker
    from engine import vault as sets_store

    members = sets_store.files_in_set(set_id)
    if len(members) < GATE_MIN_FILES:
        return False
    # A file and its pending successor: consolidate once the old one is
    # removed, never over both versions.
    from engine.replace import consolidation_held
    if consolidation_held(members):
        return False
    now = now or datetime.now(timezone.utc)

    # Condition C. NOT set_db_path/set_state_dir (those mkdir) — a pure
    # existence probe must not fabricate the very dir it checks for.
    set_db = sets_store.vault_dir() / f"set-{set_id}" / "vectors.db"
    if not set_db.exists():
        member_set = set(members)
        running_covers = any(
            e.is_running
            and (
                (e.kind == JOB_TYPE and e.set_id == set_id)
                or (e.kind in _INGESTION_KINDS
                    and member_set & set(e.files))
            )
            for e in jobs_tracker.load_jobs()
        )
        if not running_covers:
            # Spec: paused jobs never hold the rebuild — the spawned
            # consolidation's cycle start cancels paused consolidation
            # priors, and a rescheduled file's fresh fast cancels
            # paused ingestion priors.
            return True
        # Running coverage falls through to the normal triggers: a
        # running member ingestion blocks A via any_open (B's straggler
        # floor stays the designed escape), and a running consolidation
        # is governed by the supersede rule below.

    last_consol = None
    last_consol_members: set = set()
    running_started = None
    for e in jobs_tracker.jobs_for_set(set_id):
        if e.kind != JOB_TYPE:
            continue
        if e.is_running:
            # A running consolidation blocks ONLY work it already covers —
            # if a facts-bearing job ends AFTER it started, its input is
            # stale and the trigger fires anyway (the new run supersedes:
            # Rust cancels the live one before submitting, and
            # before_pipeline settles its row). Checked below once the
            # member endings are known.
            if running_started is None:
                running_started = _parse_iso(e.started_at)
            continue
        if e.state == jobs_tracker.JobState.COMPLETED and last_consol is None:
            last_consol = _parse_iso(e.updated_at)
            last_consol_members = set(e.files)

    member_set = set(members)
    # A member the last consolidation covered is now GONE (deleted, set still
    # ≥2) → the set-vault still reflects it and is stale, so re-consolidate over
    # the survivors even though no new ingestion job ran. A running consolidation
    # started after the deletion already covers it (its recorded members are the
    # survivors), so this only fires when the stale set-vault is the latest.
    if last_consol_members - member_set and running_started is None:
        return True
    ended_after: list[datetime] = []
    first_new_end: datetime | None = None
    any_open = False
    for e in jobs_tracker.load_jobs():
        if e.kind not in _INGESTION_KINDS:
            continue
        if not member_set & set(e.files):
            continue
        if e.is_running:
            any_open = True
            continue
        if not e.is_terminal:
            continue  # a paused straggler neither blocks nor counts as new work
        if e.kind not in _FACTS_KINDS:
            continue  # a fast ending adds no facts — not new work
        ended = _parse_iso(e.updated_at)
        started = _parse_iso(e.started_at)
        if ended and (last_consol is None or ended > last_consol):
            ended_after.append(ended)
            if (started and (last_consol is None or started > last_consol)
                    and (first_new_end is None or ended < first_new_end)):
                first_new_end = ended

    if not ended_after:
        return False  # nothing new since the last consolidation
    if running_started is not None and not any(
            ended > running_started for ended in ended_after):
        # The running consolidation already covers everything that has
        # ended — nothing to supersede it with.
        return False
    if not any_open:
        return True  # condition A: all ingestion jobs ended
    if first_new_end is not None:
        return now - first_new_end > timedelta(hours=MAX_WAIT_HOURS)
    return False


def sets_ready_for_consolidation(now: datetime | None = None) -> list[str]:
    from engine import vault as sets_store
    return [s for s in sorted(sets_store.all_sets())
            if should_consolidate(s, now)]
