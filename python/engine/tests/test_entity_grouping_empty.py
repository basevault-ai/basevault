"""The zero-groups path emits the grouping phase's COMPLETE output schema.

A segment with no detectable entities is a normal fast-ingest outcome;
the early return used to omit ``groups_by_gid``/``candidates_by_gid``,
and EntitySummarizePhase reads them unconditionally — every no-entity
segment crashed the job with KeyError (live: jobs a4ks, tjck).
"""
from kernel.enums import PhaseName

from engine.models import Mode
from engine.jobs.pipeline_job import PipelineJob
from engine.phases.entity_grouping import EntityGroupingPhase
from engine.phases.entity_summarize import EntitySummarizePhase


def _job():
    return PipelineJob({
        "facts_by_topic": {},
        "mode": Mode.LOCAL,
        "model": None,
        "subject": "the author",
        "manifest_pos": None,
        "on_phase_done": None,
    }, only=(PhaseName.ENTITY_GROUPING, PhaseName.ENTITY_SUMMARIZE,
             PhaseName.ENTITY_DEDUPE))


def test_empty_grouping_emits_full_schema_and_summarize_accepts_it():
    job = _job()
    grouping = EntityGroupingPhase(job)
    inp = job.initial_input()
    grouping.init_from_memory(inp)
    result = grouping.run_main(None)
    assert result.data["groups"] == []
    assert result.data["groups_by_gid"] == {}
    assert result.data["candidates_by_gid"] == {}
    assert result.data["empty"] is True
    # the downstream reader that crashed on the old shape
    summarize = EntitySummarizePhase(job)
    assert summarize.init_from_memory(result) is not None  # no KeyError
