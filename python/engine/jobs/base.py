"""Shared scaffolding for the engine's kernel job types.

``ComposedJob`` removes the duplicated phase lists: each job declares
its composition ONCE in ``phase_specs()`` — ordered ``(PhaseName,
phase class)`` pairs — and ``generate_phases()`` / ``phase_names()``
both derive from it, so the two can never drift. Jobs that support
slice runs set ``self._only`` (a tuple of ``PhaseName``) and both views
filter identically.
"""
from __future__ import annotations

from typing import override

from kernel.abstractions import PhaseResult, Job, Phase
from kernel.enums import PhaseName

# ── Scheduling bands ─────────────────────────────────────────────────────────
#
# The value each job returns from ``Job.priority()``. LOWER IS SERVED FIRST —
# the kernel scheduler orders its queue by (priority, retry_tier, seq), so a
# lower band jumps ahead of a higher one and equal bands stay FIFO.
#
# The bands exist because generation is a single lane on LOCAL: without them a
# chat turn queues behind whatever background stage got there first. Ordering
# rationale:
#
#   chat          — interactive; a person is waiting. Preempts everything.
#   fast ingest   — user just added a file and is watching it become usable.
#   full ingest   — user-initiated and deeper, but not latency-urgent.
#   consolidation — derived layer, and patient: yields to ingestion so new
#                   facts land before re-synthesis runs over them.
#   prewarm       — pure preparation; yields to all real work.
#
# Contiguous ints rather than gaps: nothing interpolates between bands, and a
# new job type should have to say where it sits rather than pick a number.
P_CHAT = 0
P_FAST_INGEST = 1
P_FULL_INGEST = 2
P_CONSOLIDATION = 3
P_PREWARM = 4


class ComposedJob(Job):
    # Optional slice: when set, only these phases run (order preserved).
    _only: tuple[PhaseName, ...] | None = None

    def __init__(self, initial: dict | None = None,
                 only: tuple[PhaseName, ...] | None = None):
        super().__init__()
        self._initial = initial or {}
        self._only = only

    def initial_input(self) -> PhaseResult:
        return PhaseResult(self._initial)

    def phase_specs(self) -> list[tuple[PhaseName, type]]:
        """The job's composition, declared once: ordered
        ``(PhaseName, phase class)`` pairs."""
        raise NotImplementedError

    def _selected(self) -> list[tuple[PhaseName, type]]:
        specs = self.phase_specs()
        if self._only is None:
            return specs
        return [(pn, cls) for pn, cls in specs if pn in self._only]

    @override
    def generate_phases(self) -> list[Phase]:
        return [cls(self) for _pn, cls in self._selected()]

    @override
    def phase_names(self) -> list[PhaseName]:
        return [pn for pn, _cls in self._selected()]
