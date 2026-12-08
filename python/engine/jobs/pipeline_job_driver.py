"""
Pipeline run driver — the composition-root body between the runner's
scaffolding and the kernel job: compose the run inputs + every stage's
root-persistence hooks + resume seeds into ONE initial, pick the
resume slice, and call ``Job.run(initial, env)`` ONCE. The per-stage
hook builders and resume loaders live beside their stages in
``engine.phases.<stage>`` (pure root persistence — phase logic lives
in the phases); this module only composes them. Convention: every job
type in this package is a ``<name>_job.py`` (the kernel Job
declaration) + ``<name>_job_driver.py`` (its run driver).
"""
from __future__ import annotations

import json
import threading
from dataclasses import dataclass as _dataclass
from typing import Any as _Any

from kernel.enums import PhaseName

from engine.jobs.pipeline_job import PipelineJob
from engine.phases.actions import actions_stage_hooks, load_actions_resume
from engine.phases.embeddings import embeddings_stage_hooks
from engine.phases.entities import entities_stage_hooks, load_entities_resume
from engine.phases.extraction import (
    extraction_stage_hooks,
    load_extract_resume,
)
from engine.phases.ingestion import acquire_documents, ingestion_stage_hooks
from engine.phases.insights import insights_stage_hooks, load_insights_resume
from engine.phases.patterns import patterns_stage_hooks, load_patterns_resume


# ── The one-Job.run pipeline body ───────────────────────────────────────────
#
# The runner owns scaffolding (run dir, config, cycle events, run.log,
# stats wind-down) and hands a StageRunContext here; this composes the
# stage hooks + inputs into ONE initial, picks the resume slice, and
# calls Job.run ONCE — the kernel's only execution door. Imports stay
# in-function to keep the post-cycle_start startup window small (the
# "row but no bar" fix).


@_dataclass
class PipelineArtifacts:
    """Everything the runner's wind-down (totals, done line, shareable
    marker) needs from a completed stage sequence."""
    all_docs: list
    facts_by_topic: dict
    entities_output: _Any
    resolved_subject: str
    patterns_by_topic: dict
    insight_output: _Any
    action_list: list
    embed_result: _Any



# resume_from → the first phase that still has to run. Everything before
# it is seeded from disk by the per-stage resume loaders.
_RESUME_FIRST_PHASE = {
    "start": PhaseName.INGESTION_VISION,
    "entities": PhaseName.ENTITY_GROUPING,
    "patterns": PhaseName.PATTERNS,
    "insights": PhaseName.INSIGHTS,
    "actions": PhaseName.ACTIONS,
    "embeddings": PhaseName.EMBEDDINGS,
}


def _abort_guarded_hooks(hooks: dict, aborted) -> dict:
    """Wrap each ``on_stage_done`` root-persistence callback so it persists
    NOTHING once ``aborted()`` returns True — the run's cancellation manager
    was aborted by a hosted-job pause.

    Why it's needed: the phase in flight when a pause lands still finishes
    its ``run_main`` (an aborted LLM call returns an empty ABORTED response,
    NOT an exception), so it would otherwise fire ``on_stage_done`` and
    persist a PARTIAL completion marker that resume would then SKIP. With the
    guard the interrupted phase writes no marker; every phase AFTER it is
    already a kernel no-op (``Phase.run`` returns empty when the manager is
    aborted). Net: a paused run resumes by RE-RUNNING the interrupted phase,
    matching the old SIGKILL semantics.

    extract-empty is unaffected: its ``_stop_run`` aborts from INSIDE the
    completion hook, so ``aborted()`` is still False when this guard checks
    it — the hook persists extraction's (empty) marker, then downstream
    phases no-op. Only an EXTERNAL (async) cancel trips the guard."""
    def _wrap(cb):
        def _guarded(out_state):
            if aborted():
                return
            cb(out_state)
        return _guarded
    return {pn: _wrap(cb) for pn, cb in hooks.items()}


def _stage_publish_hooks(hooks: dict, publish) -> dict:
    """Wrap each ``on_stage_done`` callback so that AFTER it persists the
    stage's completion marker to the run dir, it also mirrors the run's
    stages-so-far into the vault dir (``publish``). This is what fills a
    file's records into the vault view progressively — facts, then
    entities, … — instead of only at end-of-run. Best-effort: a publish
    failure must never fail the pipeline (the end-of-run publish is the
    durable one), so it's swallowed. Composed INSIDE the abort guard, so
    a paused phase neither persists nor publishes a partial. Serialized
    under the shared vault-publish lock: a stage-done publish can overlap
    the stage's LAST per-call publish (Future.result() can return while a
    done-callback is still running on its executor thread)."""
    def _wrap(cb):
        def _published(out_state):
            cb(out_state)
            try:
                with _VAULT_PUBLISH_LOCK:
                    publish()
            except Exception:
                pass
        return _published
    return {pn: _wrap(cb) for pn, cb in hooks.items()}


# One publish at a time to the (shared) vault dir. The per-call hook below
# fires from Future done-callbacks (extraction_llm.add_done_callback), which
# run on the executor threads that resolve each call — so concurrent calls
# would otherwise mirror to the same vault tree simultaneously and race
# (torn file trees, not merely a dropped publish). publish_states is
# idempotent (it republishes the run's current on-disk state), so
# serializing is lossless — the last writer reflects the newest snapshot.
_VAULT_PUBLISH_LOCK = threading.Lock()


def _split_publish_hook(cb, publish):
    """Wrap the per-call ``on_split_complete`` callback so that AFTER it
    persists a resolved call's facts + entity mentions to the run dir, it
    mirrors the run's state into the vault (``publish``). This is the
    fine-grained twin of ``_stage_publish_hooks``: the stage-done mirror is
    too coarse — a stage where only SOME calls succeed published nothing
    until the whole stage closed, so a successful call's facts sat in the
    run dir invisible to the vault. Firing here means every resolved call
    surfaces the instant it lands, whatever its siblings or the stage do.
    The publish is serialized (see ``_VAULT_PUBLISH_LOCK``) because these
    callbacks fire concurrently on executor threads. Best-effort (the split
    callback is already fire-and-forget); forwards the exact
    (doc, items, summaries) the phase passes."""
    def _published(*a, **k):
        cb(*a, **k)
        try:
            with _VAULT_PUBLISH_LOCK:
                publish()
        except Exception:
            pass
    return _published


def close_extract_empty(ctx, completed_calls: int) -> None:
    """Close out a completed-empty run (nothing left after the split):
    settle the progress ledger to actuals (the aborted stages' estimates
    are work this run will never do), then mark it completed and print
    the done line, as the in-segment exit used to."""
    if ctx.progress_tracker is not None:
        ctx.progress_tracker.settle()
        ctx.emit()
    ctx.mark_run_terminal("completed")
    print(json.dumps({
        "stage": "done",
        "completed": completed_calls,
        "facts": 0, "patterns": 0, "insights": 0, "actions": 0,
        "output_dir": str(ctx.run_dir),
    }), flush=True)


def _driver_stage0(ctx, initial: dict) -> None:
    """Stage 0 for a job with no splitter phase: load the splits into
    ``initial``, then plan timeprop at the batches it will pack from
    them, before its first call (the pre-scan only guessed from size)."""
    from engine.phases.extraction import _register_estimates
    from engine.phases.ingestion_splitter import compute_stage0
    from engine.phases.timeprop import timeprop_batches
    initial.update(compute_stage0(initial))
    _register_estimates(ctx, {"timeprop": max(
        1, len(timeprop_batches(list(initial.get("docs") or []))))})


def run_pipeline_job(
    ctx,
    paths: list[str],
    all_docs: list,
    subject: str,
    sentiment: str,
    pre_estimate,
    completed_calls: int,
    job_cls=None,
    on_stage_published=None,
    acquire_start=None,
):
    """Run the pipeline as ONE ``Job.run`` on the seam.

    ``acquire_start`` (optional): the fresh-run input-acquisition
    callable, invoked with no args for ``resume_from == "start"``.
    Defaults to ``ingestion.acquire_documents`` (parse the raw inputs +
    vision). A job whose phase_specs drop ``INGESTION`` (the full job,
    which reuses the fast job's transcribed docs) passes its own loader
    here so the raw file is never re-parsed and vision never re-runs.

    Returns ``PipelineArtifacts`` on success, ``"extract_empty"`` when
    extraction went terminal on empty-after-split input (the done-line
    is printed here; the runner closes out), or ``"embed_terminal"``
    when the embeddings stage refused a chunkless store (the runner
    returns silently)."""


    if ctx.env is None:
        raise RuntimeError(
            "StageRunContext.env not set — env creation belongs to the "
            "runner (engine.env.build_env)"
        )

    resume_from = ctx.resume_from
    order = [pn for pn, _ in (job_cls or PipelineJob)({}).phase_specs()]
    first = _RESUME_FIRST_PHASE.get(resume_from, PhaseName.INGESTION_VISION)
    if first not in order:
        # The job doesn't declare this resume-first phase — the full job
        # drops INGESTION, so a fresh ("start") run begins at its first
        # phase (the extraction splitter).
        first = order[0]

    # Terminal levers the hooks pull mid-run: extract-empty aborts the
    # job's remaining phases via the cancellation manager and records
    # the reason here.
    terminal: dict = {}
    job_holder: dict = {}

    def _stop_run(reason: str) -> None:
        terminal["reason"] = reason
        job_holder["job"].cancellation_manager.abort()

    # Compose the initial: run inputs + every stage's root hooks. The
    # on_stage_done maps merge; the phase-specific hook keys are
    # disjoint by construction.
    embed_result_holder: dict = {}
    # The entities streaming hooks need the run's facts (produced
    # mid-run by extraction) — thread them through a shared cell the
    # completion boundary fills.
    run_state: dict = {}
    extraction_hooks = extraction_stage_hooks(ctx, _stop_run)
    _completion_done = extraction_hooks["on_stage_done"][
        PhaseName.EXTRACTION_COMPLETION]

    def _completion_done_and_stash(out_state: dict) -> None:
        run_state["facts_by_topic"] = out_state.get("facts_by_topic", {})
        _completion_done(out_state)

    extraction_hooks["on_stage_done"][
        PhaseName.EXTRACTION_COMPLETION] = _completion_done_and_stash
    hook_dicts = [
        ingestion_stage_hooks(ctx),
        extraction_hooks,
        entities_stage_hooks(
            ctx, lambda: run_state.get("facts_by_topic", {})),
        patterns_stage_hooks(ctx),
        insights_stage_hooks(ctx),
        actions_stage_hooks(ctx),
        embeddings_stage_hooks(ctx, embed_result_holder),
    ]
    # The previous successful version of each source (canonical vault
    # dirs): document hashes for the splitter's deterministic diff +
    # fact/marker locations for the extraction preflight's carry (shas of
    # the per-file md snapshots); empty maps on first import.
    from engine.incremental import prior_state_for_sources
    initial: dict = {
        "mode": ctx.mode,
        "subject": subject,
        "sentiment": sentiment,
        "run_dir": ctx.run_dir,
        "prior_state": prior_state_for_sources(paths, run_dir=ctx.run_dir),
        # Source paths for the delta-synthesis lane (item 4): the synthesis
        # stages read each file's prior canonical entity/pattern/... records
        # to carry unaffected records and feed affected ones a keep-or-edit
        # reference. Empty on first import → full synthesis.
        "sources": list(paths),
        "on_stage_done": {},
    }
    for hd in hook_dicts:
        stage_done = hd.pop("on_stage_done", {})
        initial["on_stage_done"].update(stage_done)
        initial.update(hd)

    # Cooperative-cancel persistence guard (#1043 follow-up): a paused
    # phase must persist NO completion marker so resume re-runs it (see
    # _abort_guarded_hooks). Keyed off THIS run's single cancellation
    # manager, set on job_holder just below.
    _sd = initial["on_stage_done"]
    if on_stage_published is not None:
        # Mirror each completed stage into the vault dir (INSIDE the abort
        # guard below, so a paused phase publishes nothing).
        _sd = _stage_publish_hooks(_sd, on_stage_published)
    initial["on_stage_done"] = _abort_guarded_hooks(
        _sd,
        lambda: job_holder["job"].cancellation_manager.aborted(),
    )

    # Per-call vault publish: the mirror above is STAGE-grained
    # (on_stage_done), so a stage where some calls succeed and others don't
    # published NOTHING to the vault until the whole stage closed — a
    # successful extraction call's facts sat in the run dir, invisible to
    # the vault, until (and unless) the stage finished cleanly. Ride the
    # finer per-call channel too: on_split_complete fires as each call
    # resolves (extraction_llm._stream_persist), AFTER that call's facts +
    # entity mentions are appended to disk. So every resolved call mirrors
    # its file's state to the vault the instant it lands, independent of
    # its sibling calls or the stage boundary. Deliberately OUTSIDE the
    # abort guard (unlike the marker persist): mirroring on-disk results to
    # the vault is not a resume-durability decision — the vault is a view of
    # what the job has produced, not a commit point. Best-effort, matching
    # the split callback's own fire-and-forget contract; the stage-done
    # publish stays as the end-of-stage backstop.
    if on_stage_published is not None:
        _osc = initial.get("on_split_complete")
        if _osc is not None:
            initial["on_split_complete"] = _split_publish_hook(
                _osc, on_stage_published)

    # Root input acquisition (fresh runs) / resume seeds (deep runs).
    manifest_pos = None
    if resume_from == "start":
        _acquire = acquire_start or (
            lambda: acquire_documents(ctx, paths, pre_estimate))
        all_docs = _acquire()
        if all_docs is None:
            return "extract_empty"
        initial["all_docs"] = all_docs
    else:
        seeds = load_extract_resume(ctx)
        initial.update(seeds)
        run_state["facts_by_topic"] = seeds["facts_by_topic"]
        all_docs = seeds["all_docs"]
        manifest_pos = seeds["manifest_pos"]
        if resume_from in ("patterns", "insights", "actions", "embeddings"):
            initial.update(load_entities_resume(
                ctx, initial["facts_by_topic"], subject))
        if resume_from in ("insights", "actions", "embeddings"):
            initial.update(load_patterns_resume(ctx))
        if resume_from in ("actions", "embeddings"):
            initial.update(load_insights_resume(ctx))
        if resume_from == "embeddings":
            initial.update(load_actions_resume(ctx))
    initial["manifest_pos"] = manifest_pos

    # Spec § Full Ingestion: Stage 0 belongs to the FAST job. When the
    # job composition carries no splitter phase (full jobs), run the
    # Stage-0 acquisition DRIVER-SIDE on fresh runs: load fast-minted
    # splits from the seeded marker (deterministic re-split only as the
    # fallback) so the phases start at Stage 2 with docs/diffs ready.
    if resume_from == "start" and job_cls is not None:
        from kernel.enums import PhaseName as _PN
        if all(n is not _PN.INGESTION_SPLITTER
               for n, _ in job_cls(dict(initial)).phase_specs()):
            _driver_stage0(ctx, initial)

    # THE run: one job, one env, one Job.run. Resume runs the job's
    # declared order (computed above) from the first still-pending phase.
    job_cls = job_cls or PipelineJob
    job = job_cls(initial, only=tuple(order[order.index(first):]))
    job_holder["job"] = job
    # Bind this run's single kernel CancellationManager to the hosted-job
    # CancelToken (if any) so a pause request aborts the live phase. The
    # local generation owner polls the same manager per token step (an
    # already-dispatched mlx call is in no queue and has no stream, so
    # abort() alone can't reach it); TEE closes its stream automatically.
    from engine.job_cancel import bound_to, token_for_env, RunCancelled
    _cancel_token = token_for_env(ctx.env)
    with bound_to(_cancel_token, job.cancellation_manager):
        out = job.run(job.initial_input(), ctx.env).data
    # A cancel unwinds the whole run (the guard above already suppressed
    # the interrupted phase's marker) — distinct from extract-empty, which
    # is a genuine completed-empty terminal.
    if _cancel_token is not None and _cancel_token.cancelled:
        raise RunCancelled()

    if terminal.get("reason") == "extract_empty":
        # Empty-after-split input: remaining phases were aborted.
        close_extract_empty(ctx, completed_calls)
        return "extract_empty"
    if out.get("embed_refused"):
        return "embed_terminal"

    return PipelineArtifacts(
        all_docs=out.get("all_docs", all_docs),
        facts_by_topic=out.get("facts_by_topic", {}),
        entities_output=out.get("entities_output"),
        resolved_subject=out.get("subject", subject),
        patterns_by_topic=out.get("patterns_by_topic", {}),
        insight_output=out.get("insight_output"),
        action_list=out.get("action_list", []),
        embed_result=embed_result_holder.get("res"),
    )
























