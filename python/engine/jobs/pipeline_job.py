"""The production pipeline as ONE flat kernel Job (issue #912).

Architecture decision: production is a single ``PipelineJob`` whose
``generate_phases()`` returns ALL phases in pipeline order — there is NO
Stage abstraction. The kernel already decomposed stage concerns to the
phase level (per-phase ``ModelSpec`` + ``RetryPolicy``), so a Stage layer
would be redundant. Phases group for eval / UI via
``PhaseName.stage_name()`` (→ ``StageName``); no per-phase tag is needed.

Stages are not jobs, and phases run ONLY through ``Job.run`` — each
run is exactly one ``Job.run(initial, env)`` call (``run_pipeline_job``
below), with the root's persistence riding phase-boundary hooks in the
initial. Only composition roots (this module, the runner, the other
job modules) construct jobs; THE env comes from the runner
(``engine.env.build_env``); phase code never imports this layer —
enforced by ``engine/tests/test_layering.py``. The ``PipelineJob``
threads ONE
accumulating state dict: every phase reads what it needs from the
prior phase's ``PhaseResult`` and returns ``{**state, <its outputs>}``,
so each downstream phase sees all upstream artifacts (facts_by_topic →
entities_output → patterns_by_topic → insight_output → action_list →
embedding_pairs). Inputs not produced upstream (the embeddings plan, the
pending-vision image set) are derived in the consuming phase from the
accumulated state.

Entity grounding: ``EntityDedupePhase`` derives the run-wide + per-topic
``entities_context`` blocks (``entities.derive_entities_context``, the
runner's verbatim logic) into the state, so patterns / insights / actions
are grounded on the pipeline path exactly as the legacy runner grounds them.
"""
from __future__ import annotations

from typing import override

from kernel.enums import JobName, PhaseName

from engine.jobs.base import ComposedJob, P_FULL_INGEST
from engine.phases.actions import ActionsPhase
from engine.phases.embeddings import EmbeddingsPhase
from engine.phases.entity_dedupe import EntityDedupePhase
from engine.phases.entity_grouping import EntityGroupingPhase
from engine.phases.entity_summarize import EntitySummarizePhase
from engine.phases.extraction_completion import ExtractionCompletionPhase
from engine.phases.extraction_llm import ExtractionPhase
from engine.phases.timeprop import TimePropPhase
from engine.phases.ingestion_splitter import IngestionSplitterPhase
from engine.phases.ingestion import IngestionPhase
from engine.phases.insights import InsightsPhase
from engine.phases.patterns import PatternsPhase


class PipelineJob(ComposedJob):
    @override
    def name(self) -> JobName:
        return JobName.FULL_PIPELINE

    @override
    def priority(self) -> int:
        # The legacy single-job pipeline — same band as the full ingest it became.
        return P_FULL_INGEST

    @override
    def phase_specs(self) -> list[tuple[PhaseName, type]]:
        return [
            (PhaseName.INGESTION_VISION, IngestionPhase),
            (PhaseName.INGESTION_SPLITTER, IngestionSplitterPhase),
            (PhaseName.TIMEPROP, TimePropPhase),
            (PhaseName.EXTRACTION_LLM, ExtractionPhase),
            (PhaseName.EXTRACTION_COMPLETION, ExtractionCompletionPhase),
            (PhaseName.ENTITY_GROUPING, EntityGroupingPhase),
            (PhaseName.ENTITY_SUMMARIZE, EntitySummarizePhase),
            (PhaseName.ENTITY_DEDUPE, EntityDedupePhase),
            (PhaseName.PATTERNS, PatternsPhase),
            (PhaseName.INSIGHTS, InsightsPhase),
            (PhaseName.ACTIONS, ActionsPhase),
            (PhaseName.EMBEDDINGS, EmbeddingsPhase),
        ]
