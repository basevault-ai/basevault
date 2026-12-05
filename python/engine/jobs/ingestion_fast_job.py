"""
Fast-ingestion (``ingestion-fast``) job: optional vision, the
Stage-0 splitter, and plain-mode embeddings for ONE file's docs.
Composes ``IngestionPhase`` (vision), ``IngestionSplitterPhase``
(split/chunk minting), and the shared ``EmbeddingsPhase`` (which
branches on job name: plain docs-only plan behind a content-hash
reuse filter for this job). Driven per file by
``ingestion_fast_job_driver``.
"""
from __future__ import annotations

from typing import override

from kernel.abstractions import PhaseResult
from kernel.enums import JobName, PhaseName

from engine.jobs.base import ComposedJob, P_FAST_INGEST
from engine.phases.embeddings import EmbeddingsPhase
from engine.phases.ingestion import IngestionPhase
from engine.phases.ingestion_splitter import IngestionSplitterPhase


JOB_TYPE = "ingestion-fast"


class FastIngestJob(ComposedJob):
    def __init__(self, docs: list, model_id: str,
                 prior_vectors: dict[str, list[float]], mode=None,
                 prior_state: dict | None = None):
        super().__init__()
        self.docs = docs
        self.model_id = model_id
        self.prior_vectors = prior_vectors
        self.mode = mode
        self.prior_state = prior_state

    @override
    def name(self) -> JobName:
        return JobName.FILE_INGESTION_FAST

    @override
    def priority(self) -> int:
        # The user just added this file and is watching it become usable.
        return P_FAST_INGEST

    @override
    def phase_specs(self) -> list[tuple[PhaseName, type]]:
        specs: list[tuple[PhaseName, type]] = []
        if self._pending_images():
            specs.append((PhaseName.INGESTION_VISION, IngestionPhase))
        # Spec § Fast Ingestion: the splitter runs in the FAST pipeline
        # (Stage 0 Phase 3) so split/chunk metadata is persisted before
        # fast embeddings; Stage 1 leverages its chunk plan.
        specs.append((PhaseName.INGESTION_SPLITTER, IngestionSplitterPhase))
        # ONE EmbeddingsPhase for both modes: it takes the job and
        # branches on job name (plain plan + reuse filter for fast;
        # enriched plan otherwise) — honest per-job logic, no subclass.
        specs.append((PhaseName.EMBEDDINGS, EmbeddingsPhase))
        return specs

    def initial_input(self) -> PhaseResult:
        # The splitter phase (Stage 0 Phase 3, spec § Fast Ingestion)
        # consumes the file's documents and the standard extract chunk
        # budget — same knobs the full pipeline seeds it with.
        from engine.budgets import SPLIT_BUDGET_TOKENS, chunk_cap_for_stage

        return PhaseResult({
            "images": self._pending_images(),
            "all_docs": self.docs,
            "mode": self.mode,
            # Incremental chunk/split classification vs the last
            # successful ingestion (spec § Splitter inputs) — gives the
            # fast marker true clean flags, aligned with embed reuse.
            "prior_state": self.prior_state or {},
            "budget_tokens": min(chunk_cap_for_stage(self.mode, "extract"),
                                 SPLIT_BUDGET_TOKENS),
        })

    def _pending_images(self) -> list:
        return [d for d in self.docs if d.metadata.get("_pending_vision")]
