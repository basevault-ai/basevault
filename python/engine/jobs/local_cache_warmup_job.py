"""Local cache-warmup job (#1060 prewarm → a job, #1064).

The local-model prewarm — load the resident MLX weights, then prefill the
static chat preamble into the shared ``PromptCacheState`` — modeled as a
kernel ``Job``: ``JobName.LOCAL_CACHE_WARMUP`` composing two tasks,
``LOCAL_MODEL_WARMUP`` then ``LOCAL_CACHE_PREFILL``.

V1 boundary (#1064): this class is the DECLARATIVE source of the job's
identity + task list — it is what the prewarm path stamps into its
``job_records`` entry so the warm shows up in the unified jobs list. The
warm's actual logic still runs in ``mlx_provider.prewarm_chat_prefix`` off
the sidecar's daemon thread, NOT through ``Job.run()`` — routing it through
the phase-execution machinery is a later step. ``generate_phases`` therefore
fails loud rather than pretending to be runnable.
"""
from __future__ import annotations

from typing import override

from kernel.abstractions import Job, Phase
from kernel.enums import JobName, PhaseName

from engine.jobs.base import P_PREWARM


class LocalCacheWarmupJob(Job):
    # Lowercase-dash run-record vocabulary (parallel to "ingestion-fast",
    # "consolidation") — the list-row type badge.
    JOB_TYPE = "local-cache-warmup"
    # The jobs/ subdir the records live in — human's dir naming (#1064),
    # deliberately shorter than the job_type.
    STORE_DIR = "prewarm"

    # A prewarm fires on every local-mode entry, startup, corpus switch, and
    # chat-stop respawn — a high-frequency record. Keep only the newest few
    # in the jobs list (prune-on-write) so the store stays bounded instead of
    # accumulating hundreds of near-identical warm entries.
    RECORD_RETENTION = 3

    # What each non-LLM stage does — surfaced in the jobs-list detail view
    # (#1064). These stages make no LLM call, so a static description is the
    # only "detail" they have (an LLM task's detail is its prompt/tokens).
    _PHASE_DETAILS = {
        PhaseName.LOCAL_MODEL_WARMUP: (
            "Load the resident local model weights into GPU memory (MLX/Metal) "
            "so the first message skips the cold model load."
        ),
        PhaseName.LOCAL_CACHE_PREFILL: (
            "Prefill the static chat preamble (persona + tool protocol) into the "
            "shared prompt cache, so the first turn reuses it instead of "
            "re-encoding it."
        ),
    }

    @override
    def name(self) -> JobName:
        return JobName.LOCAL_CACHE_WARMUP

    @override
    def priority(self) -> int:
        # Pure preparation — yields to every piece of real work. A prewarm
        # that loses its slot has cost nobody anything; the next real call
        # pays the load it would have absorbed.
        return P_PREWARM

    @override
    def phase_names(self) -> list[PhaseName]:
        return [PhaseName.LOCAL_MODEL_WARMUP, PhaseName.LOCAL_CACHE_PREFILL]

    def phase_details(self) -> dict[str, str]:
        """Map each phase's task name → its human description, for the job
        record's per-task ``detail`` (keyed by ``PhaseName.value``)."""
        return {p.value: self._PHASE_DETAILS[p] for p in self.phase_names()}

    @override
    def generate_phases(self) -> list[Phase]:
        raise NotImplementedError(
            "V1 (#1064): local cache warmup runs in mlx_provider.prewarm_"
            "chat_prefix, not via Job.run — this class is representation only."
        )
