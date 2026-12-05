"""
Set-wide consolidation (``consolidation``) job — Job 3 of #618: rerun
entities → patterns → insights → actions over a set's merged facts and
refresh the set db. Driven by ``consolidation_job_driver`` (trigger,
merge, one ``Job.run``, set-db writes).
"""
from __future__ import annotations

from typing import override

from kernel.abstractions import PhaseResult
from kernel.enums import JobName, PhaseName

from engine.jobs.base import ComposedJob, P_CONSOLIDATION


JOB_TYPE = "consolidation"


class ConsolidationJob(ComposedJob):
    """The consolidation job as a REAL kernel job type: entities →
    patterns → insights → actions → embeddings over the merged set
    facts. The segment below runs its stages as slices of THIS job
    (its stage sequence is ONE ``Job.run`` of this class)."""

    def __init__(self, initial: dict, only=None):
        super().__init__()
        self._initial = initial
        self._only = only

    @override
    def name(self) -> JobName:
        return JobName.CONSOLIDATION

    @override
    def priority(self) -> int:
        # Derived layer, and patient: yields to ingestion so new facts land
        # before re-synthesis runs over them.
        return P_CONSOLIDATION

    @override
    def phase_specs(self) -> list[tuple[PhaseName, type]]:
        # In-function: keeps this module's import path light — the
        # consolidation trigger evaluation below runs in hot paths.
        from engine.phases.actions import ActionsPhase
        from engine.phases.embeddings import EmbeddingsPhase
        from engine.phases.entity_dedupe import EntityDedupePhase
        from engine.phases.entity_grouping import EntityGroupingPhase
        from engine.phases.entity_summarize import EntitySummarizePhase
        from engine.phases.insights import InsightsPhase
        from engine.phases.patterns import PatternsPhase

        return [
            (PhaseName.ENTITY_GROUPING, EntityGroupingPhase),
            (PhaseName.ENTITY_SUMMARIZE, EntitySummarizePhase),
            (PhaseName.ENTITY_DEDUPE, EntityDedupePhase),
            (PhaseName.PATTERNS, PatternsPhase),
            (PhaseName.INSIGHTS, InsightsPhase),
            (PhaseName.ACTIONS, ActionsPhase),
            (PhaseName.EMBEDDINGS, EmbeddingsPhase),
        ]

    def initial_input(self) -> PhaseResult:
        return PhaseResult(self._initial)
