"""
Full-ingestion (``ingestion-full``) job: the synthesis pipeline
(extract → entities → patterns → insights → actions → embeddings) for a
file batch, as the real ``IngestionFullJob`` (the shared
``run_pipeline_job`` body under its own identity). Driven by
``ingestion_full_job_driver`` + the runner's scaffolding seams.

Unlike the legacy pipeline, the full job does NOT lead with
``INGESTION``: the fast job owns vision and already transcribed +
persisted each file's documents. The full pipeline REUSES those
already-transcribed documents as its extraction input (loaded by the
driver from the fast job's published ``00-ingestion`` stage), so it
never re-parses the raw file and never re-runs vision — the earlier
design inherited the pipeline's leading ingestion phase and duplicated
the fast job's vision on every full run.
"""
from __future__ import annotations

from typing import override

from kernel.enums import JobName, PhaseName

from engine.jobs.base import ComposedJob, P_FULL_INGEST


JOB_TYPE = "ingestion-full"


class IngestionFullJob(ComposedJob):
    """The full-ingestion job as a REAL kernel job type with its OWN
    explicit composition (spec § Full Ingestion: starts at Stage 2).
    NOT a PipelineJob subclass: no concrete job inherits from another
    concrete job — Stage 0 (vision + splitter) is the fast job's, and
    the driver seeds this job with fast's documents and minted
    splits."""

    @override
    def name(self) -> JobName:
        return JobName.FILE_INGESTION_FULL

    @override
    def priority(self) -> int:
        # User-initiated and deeper, but nobody is watching a cursor blink.
        return P_FULL_INGEST

    @override
    def phase_specs(self) -> list[tuple[PhaseName, type]]:
        # EXPLICIT composition (spec § Full Ingestion: starts at Stage
        # 2) — never inherit-and-filter the parent's list, so no phase
        # can sneak back in via PipelineJob.
        from engine.phases.actions import ActionsPhase
        from engine.phases.embeddings import EmbeddingsPhase
        from engine.phases.entity_dedupe import EntityDedupePhase
        from engine.phases.entity_grouping import EntityGroupingPhase
        from engine.phases.entity_summarize import EntitySummarizePhase
        from engine.phases.extraction_completion import (
            ExtractionCompletionPhase)
        from engine.phases.extraction_llm import ExtractionPhase
        from engine.phases.insights import InsightsPhase
        from engine.phases.patterns import PatternsPhase
        from engine.phases.timeprop import TimePropPhase

        # ENTITY_GROUPING does NO LLM call — it buckets the entity mentions the
        # extraction phase already emitted into the per-entity view (entities
        # with their facts + evidence references) that the run-tree's Entities
        # node shows. Keep it ALWAYS: it's what surfaces per-file entities, and
        # it's cheap.
        entity_view = [(PhaseName.ENTITY_GROUPING, EntityGroupingPhase)]

        # The LLM synthesis tail — entity summaries (descriptions), the dedupe
        # fuzzy-merge, patterns, insights, actions — is OFF by default: for any
        # file in a ≥2 set (i.e. any real vault, since every file joins `vault`)
        # it is re-derived wholesale by set consolidation over the merged facts,
        # so running it per file is duplicated LLM work. Extraction + grouping
        # still yield the per-file facts and the entity view (sans the
        # summarize-stage descriptions), and EMBEDDINGS still embeds chunks +
        # facts, so retrieval is intact. The hidden `per_file_synthesis` flag
        # restores the full per-file pipeline (the skipped phases' state keys
        # are all `.get()`-optional in EMBEDDINGS, so skipping needs no other
        # change).
        synthesis = [
            (PhaseName.ENTITY_SUMMARIZE, EntitySummarizePhase),
            (PhaseName.ENTITY_DEDUPE, EntityDedupePhase),
            (PhaseName.PATTERNS, PatternsPhase),
            (PhaseName.INSIGHTS, InsightsPhase),
            (PhaseName.ACTIONS, ActionsPhase),
        ] if _per_file_synthesis_enabled() else []

        return [
            (PhaseName.TIMEPROP, TimePropPhase),
            (PhaseName.EXTRACTION_LLM, ExtractionPhase),
            (PhaseName.EXTRACTION_COMPLETION, ExtractionCompletionPhase),
            *entity_view,
            *synthesis,
            (PhaseName.EMBEDDINGS, EmbeddingsPhase),
        ]


def _per_file_synthesis_enabled() -> bool:
    """Whether full ingestion runs the per-file synthesis tail (entities →
    patterns → insights → actions). OFF by default — set consolidation owns
    that layer. The hidden `per_file_synthesis` config flag opts back in."""
    from engine.config import _read_app_config
    return bool(_read_app_config().get("per_file_synthesis", False))
