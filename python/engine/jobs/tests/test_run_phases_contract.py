"""Pins for the one-Job.run pipeline root (#1039 dissolution).

Every run is exactly ONE ``Job.run(initial, env)`` — the dead
machinery (``install_run_phases`` / ``ctx.run_phases`` /
``run_pipeline_segments``) must not come back — and the env always
comes from the runner."""
from __future__ import annotations

from kernel.enums import JobName, PhaseName
from kernel.execution_env import ExecutionEnv

from engine.jobs.ingestion_full_job import IngestionFullJob
from engine.jobs.pipeline_job import PipelineJob
from engine.jobs.pipeline_job_driver import run_pipeline_job
from engine.models import Mode
from engine.phases.stage_run import StageRunContext


def test_dead_machinery_stays_dead():
    import engine.jobs.pipeline_job_driver as pj
    from engine.phases import stage_run

    for name in ("install_run_phases", "run_pipeline_segments"):
        assert not hasattr(pj, name), f"{name} resurrected"
    assert "run_phases" not in stage_run.StageRunContext.__dataclass_fields__


def test_run_pipeline_job_requires_runner_env():
    ctx = StageRunContext(mode=Mode.TEE, env=None)
    try:
        run_pipeline_job(ctx, [], [], "the author", "neutral", {}, 0)
    except RuntimeError as e:
        assert "env creation belongs to the runner" in str(e)
    else:
        raise AssertionError("run_pipeline_job accepted a ctx with no env")


def test_resume_slice_runs_declared_order_suffix():
    # The resume map must select a SUFFIX of the job's declared order —
    # phases before the resume point are seeded, never re-run.
    from engine.jobs.pipeline_job_driver import _RESUME_FIRST_PHASE

    order = [pn for pn, _ in PipelineJob({}).phase_specs()]
    for resume_from, first in _RESUME_FIRST_PHASE.items():
        assert first in order, (resume_from, first)


def test_ingestion_full_is_a_real_job(monkeypatch):
    import engine.jobs.ingestion_full_job as ifj

    job = IngestionFullJob({})
    assert job.name() == JobName.FILE_INGESTION_FULL
    assert PhaseName.INGESTION_VISION in PipelineJob({}).phase_names()

    # Default: the LLM synthesis tail is OFF. Grouping stays (non-LLM — it
    # surfaces the per-file entity view with facts + references); summarize/
    # dedupe/patterns/insights/actions are dropped. Set consolidation owns the
    # synthesis layer.
    monkeypatch.setattr(ifj, "_per_file_synthesis_enabled", lambda: False)
    assert IngestionFullJob({}).phase_names() == [
        PhaseName.TIMEPROP,
        PhaseName.EXTRACTION_LLM,
        PhaseName.EXTRACTION_COMPLETION,
        PhaseName.ENTITY_GROUPING,
        PhaseName.EMBEDDINGS,
    ]

    # Flag on restores the full per-file body it shares with the pipeline, but
    # WITHOUT the leading INGESTION phases (Spec § Full Ingestion: Stage 0 —
    # vision + splitter — is the fast job's; the full job starts at timeprop).
    monkeypatch.setattr(ifj, "_per_file_synthesis_enabled", lambda: True)
    full = IngestionFullJob({}).phase_names()
    assert full == [
        pn for pn in PipelineJob({}).phase_names()
        if pn not in (PhaseName.INGESTION_VISION,
                      PhaseName.INGESTION_SPLITTER)
    ]
    assert PhaseName.INGESTION_SPLITTER not in full


def test_composed_job_slices_execute_through_job_run():
    # A deterministic slice driven exactly as the root drives the job:
    # honestly-composed job + Job.run (grouping does no LLM call — a
    # bare env binds nothing).
    job = PipelineJob(
        {"facts_by_topic": {}, "mode": Mode.TEE, "model": None,
         "subject": "the author", "manifest_pos": None},
        only=(PhaseName.ENTITY_GROUPING,),
    )
    out = job.run(job.initial_input(), ExecutionEnv()).data
    assert out["empty"] is True


def test_aborted_phase_produces_no_output_so_resume_reruns():
    """Cooperative-cancel's resume-critical guarantee: a phase whose run
    begins with the cancellation manager ALREADY aborted (a pause landed) is
    a kernel no-op — Phase.run returns empty WITHOUT executing run_main, so it
    produces no output and (with the driver's on_stage_done guard) writes no
    completion marker. Resume then RE-RUNS it. Contrast the same slice run
    normally in test_composed_job_slices_execute_through_job_run, which
    produces {"empty": True}."""
    job = PipelineJob(
        {"facts_by_topic": {}, "mode": Mode.TEE, "model": None,
         "subject": "the author", "manifest_pos": None},
        only=(PhaseName.ENTITY_GROUPING,),
    )
    job.cancellation_manager.abort()  # a pause landed before this phase ran
    out = job.run(job.initial_input(), ExecutionEnv()).data
    assert out.get("empty") is not True  # no-op'd: no work, nothing to persist


def test_abort_guarded_hooks_suppress_persistence_when_aborted():
    """The driver wraps every stage's on_stage_done so a paused run persists
    NO marker for the phase in flight when the pause lands (that phase still
    finishes run_main and would otherwise fire its hook, writing a partial
    marker resume would skip). Not aborted → hooks fire; aborted → suppressed."""
    from engine.jobs.pipeline_job_driver import _abort_guarded_hooks

    fired = []
    flag = {"aborted": False}
    hooks = {
        PhaseName.EXTRACTION_COMPLETION: lambda out: fired.append("extract"),
        PhaseName.EMBEDDINGS: lambda out: fired.append("embed"),
    }
    guarded = _abort_guarded_hooks(hooks, lambda: flag["aborted"])

    guarded[PhaseName.EXTRACTION_COMPLETION]({})       # live run → persists
    assert fired == ["extract"]
    flag["aborted"] = True                  # pause lands
    guarded[PhaseName.EXTRACTION_COMPLETION]({})        # interrupted phase → suppressed
    guarded[PhaseName.EMBEDDINGS]({})        # later phases → suppressed
    assert fired == ["extract"]             # no persistence after the abort


def test_stage_publish_hooks_mirror_after_persist_and_swallow_errors():
    """Workstream A: each stage's on_stage_done is wrapped to publish the
    run's stages-so-far into the vault dir AFTER the marker persists — so
    a file's records fill the vault view progressively. A publish failure
    must NOT fail the pipeline (the end-of-run publish is the durable one)."""
    from engine.jobs.pipeline_job_driver import _stage_publish_hooks

    order = []
    wrapped = _stage_publish_hooks(
        {PhaseName.EXTRACTION_COMPLETION: lambda out: order.append("persist")},
        lambda: order.append("publish"),
    )
    wrapped[PhaseName.EXTRACTION_COMPLETION]({})
    assert order == ["persist", "publish"]   # marker first, THEN mirror

    def _boom():
        raise RuntimeError("vault dir gone")

    w2 = _stage_publish_hooks(
        {PhaseName.EMBEDDINGS: lambda out: order.append("persist2")}, _boom)
    w2[PhaseName.EMBEDDINGS]({})              # publish raises → swallowed, no throw
    assert order[-1] == "persist2"
