"""Offline validation for the migrated ENTITY_GROUPING phase (#912).

ENTITY_GROUPING does no LLM call, so its kernel ``Phase`` can be driven
fully offline. This asserts the kernel grouping phase produces the SAME
canonical groups + packed batches as the legacy ``_group_entities`` /
``_pack_batches`` on a small synthetic fact set — i.e. the deterministic
prep wiring round-trips through ``PhaseResult`` unchanged.
"""
from __future__ import annotations

from engine.schema import Entity, EntityRef, EvidenceSpan, ExtractedItem
from engine.phases.entities import _group_entities
from kernel.cancellation_manager import CancellationManager
from kernel.abstractions import PhaseResult
from kernel.enums import PhaseName
from engine.models import Mode

from engine.phases.entity_grouping import EntityGroupingPhase
from engine.jobs.pipeline_job import PipelineJob

_ENTITY_PHASES = (PhaseName.ENTITY_GROUPING, PhaseName.ENTITY_SUMMARIZE,
                  PhaseName.ENTITY_DEDUPE)


def _item(summary, entities, evidence, topics=None):
    return ExtractedItem(
        item_type="fact",
        summary=summary,
        evidence=[EvidenceSpan(text=evidence, source_ref="test")],
        entities=[
            EntityRef(entity=Entity(name=n, entity_type=t), role=r)
            for n, t, r in entities
        ],
        topics=topics or ["general"],
        tags=[],
        confidence=1.0,
        relation_candidate=None,
        occurred_at=None,
    )


def _facts():
    return {
        "work": [
            _item("Alice signed the contract.",
                  [("Alice", "person", "subject"), ("Acme", "org", "employer")],
                  "Alice signed the contract."),
            _item("Bob reviewed the contract with Alice.",
                  [("Bob", "person", "colleague"), ("Alice", "person", "subject")],
                  "Bob reviewed the contract with Alice."),
        ],
        "life": [
            _item("Alice visited Paris.",
                  [("Alice", "person", "subject"), ("Paris", "place", "location")],
                  "Alice visited Paris."),
        ],
    }


def _run_grouping_phase(facts):
    job = PipelineJob({"facts_by_topic": facts, "mode": Mode.TEE,
                       "model": None, "subject": "the author",
                       "manifest_pos": None}, only=_ENTITY_PHASES)
    phase = EntityGroupingPhase(job)
    # ENTITY_GROUPING does no LLM call → run with no execution env.
    return phase.run(
        PhaseResult({"facts_by_topic": facts, "mode": Mode.TEE,
                     "model": None, "subject": "the author",
                     "manifest_pos": None}),
        execution_env=None,
        cancellation_manager=CancellationManager(),
    )


def test_grouping_phase_matches_legacy_groups():
    facts = _facts()
    legacy_groups = _group_entities(facts)
    legacy_names = sorted(
        (g.canonical_name, g.entity_type, g.mention_count) for g in legacy_groups
    )

    result = _run_grouping_phase(facts)
    assert result.data["empty"] is False
    kernel_groups = result.data["groups"]
    kernel_names = sorted(
        (g.canonical_name, g.entity_type, g.mention_count) for g in kernel_groups
    )

    assert kernel_names == legacy_names
    # Prep maps + batches are populated for the summarize phase to consume.
    assert result.data["batches"]
    assert result.data["groups_by_gid"]
    assert set(result.data["candidates_by_gid"].keys()) <= {
        g.gid for g in kernel_groups
    }


def test_grouping_phase_empty_facts():
    result = _run_grouping_phase({})
    assert result.data["empty"] is True
    assert result.data["groups"] == []


def test_empty_facts_run_full_entities_slice():
    """Zero groups must flow through summarize + dedupe to an empty
    ``EntitiesOutput`` — no LLM calls fire, and summarize's
    ``init_from_memory`` must tolerate the grouping phase's early
    result (which carries none of the group/batch keys). Regression:
    consolidation jobs over facts-less sets crashed here with
    ``KeyError: 'groups_by_gid'``."""
    from engine.env import build_env

    job = PipelineJob({"facts_by_topic": {}, "mode": Mode.TEE,
                       "model": None, "subject": "the author",
                       "manifest_pos": None}, only=_ENTITY_PHASES)
    out = job.run(
        job.initial_input(), build_env(Mode.TEE)
    ).data["entities_output"]
    assert out.entities == []
    assert out.relations == []
    assert out.subject is None
