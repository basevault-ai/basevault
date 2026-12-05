"""Attestation job (#1064).

A single Tinfoil-enclave attestation verification, modeled as a kernel
``Job``: ``JobName.ATTESTATION`` composing one ``ATTESTATION`` task.

V1 boundary (#1064): this class is the DECLARATIVE source of the job's
identity + task list — what the attestation view stamps into its
``job_records`` entry so each verification shows up in the unified jobs
list. The verification's actual logic (transport-level enclave pin, the
fail-closed behavior, the three sanctioned trigger sites) is UNCHANGED and
stays in ``attestation_view`` / the app-side verify path — this is a
representation-only add. ``generate_phases`` fails loud rather than
pretending the verify runs through ``Job.run()``.
"""
from __future__ import annotations

from typing import override

from kernel.abstractions import Job, Phase
from kernel.enums import JobName, PhaseName

from engine.jobs.base import P_PREWARM


class AttestationJob(Job):
    # Lowercase-dash run-record vocabulary — the list badge.
    JOB_TYPE = "attestation"
    # The jobs/ subdir the records live in (same as job_type here).
    STORE_DIR = "attestation"

    # What the non-LLM stage does — surfaced in the jobs-list detail view
    # (#1064). Attestation makes no LLM call; this description is its detail.
    _PHASE_DETAILS = {
        PhaseName.ATTESTATION: (
            "Verify the TEE enclave attestation for every backend the current "
            "config routes to — fail-closed if any enclave cannot be proven."
        ),
    }

    @override
    def name(self) -> JobName:
        return JobName.ATTESTATION

    @override
    def priority(self) -> int:
        # Attestation issues no LLM call, so this value never actually ranks
        # against anything on the generation lane. Parked in the prep band
        # rather than invented as its own, so it can't quietly outrank real
        # work if the job ever grows a call.
        return P_PREWARM

    @override
    def phase_names(self) -> list[PhaseName]:
        return [PhaseName.ATTESTATION]

    def phase_details(self) -> dict[str, str]:
        """Map the phase's task name → its human description, for the job
        record's per-task ``detail`` (keyed by ``PhaseName.value``)."""
        return {p.value: self._PHASE_DETAILS[p] for p in self.phase_names()}

    @override
    def generate_phases(self) -> list[Phase]:
        raise NotImplementedError(
            "V1 (#1064): attestation runs in the app-side verify path, not "
            "via Job.run — this class is representation only."
        )
