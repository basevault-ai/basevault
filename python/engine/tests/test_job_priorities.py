"""Scheduling bands per job type.

The kernel scheduler orders its queue by ``(priority, retry_tier, seq)``,
so these numbers decide who gets the single generation lane first. They
are the whole engine-side contract: get one wrong and a background job
quietly outranks a chat turn, with nothing failing loudly.

Ordering is asserted RELATIVELY (chat before ingest before consolidation)
rather than as literal ints, so renumbering the bands stays a one-line
change — while an accidental reshuffle still fails.

Scope: the jobs the APP can put on the lane. The eval harness's
``RawCompletionJob`` also declares a band, but it lives under
``testing/`` and the trust gate forbids anything in ``engine/`` —
tests included — from importing that package, so it cannot be
covered from here.
"""
from __future__ import annotations

import pytest

from engine.jobs.attestation_job import AttestationJob
from engine.jobs.base import (
    ComposedJob,
    P_CHAT,
    P_CONSOLIDATION,
    P_FAST_INGEST,
    P_FULL_INGEST,
    P_PREWARM,
)
from engine.jobs.chat_job import ChatJob
from engine.jobs.consolidation_job import ConsolidationJob
from engine.jobs.ingestion_fast_job import FastIngestJob
from engine.jobs.ingestion_full_job import IngestionFullJob
from engine.jobs.local_cache_warmup_job import LocalCacheWarmupJob
from engine.jobs.pipeline_job import PipelineJob


# Every PRODUCTION engine job, with the band it belongs to. (The eval
# harness's RawCompletionJob is out of reach — see the module docstring.)
_EXPECTED = [
    (ChatJob, P_CHAT),
    (FastIngestJob, P_FAST_INGEST),
    (IngestionFullJob, P_FULL_INGEST),
    (PipelineJob, P_FULL_INGEST),
    (ConsolidationJob, P_CONSOLIDATION),
    (AttestationJob, P_PREWARM),
    (LocalCacheWarmupJob, P_PREWARM),
]


@pytest.mark.parametrize(
    "job_cls,expected", _EXPECTED, ids=lambda v: getattr(v, "__name__", v)
)
def test_each_job_declares_its_band(job_cls, expected):
    # priority() reads nothing off the instance, so an unbound call keeps
    # this test free of every job's constructor signature.
    assert job_cls.priority(object.__new__(job_cls)) == expected


def test_bands_are_ordered_chat_first_prep_last():
    """The ordering IS the feature — a person waiting beats a file being
    ingested, which beats re-synthesis over facts that just landed, which
    beats pure preparation."""
    assert (
        P_CHAT
        < P_FAST_INGEST
        < P_FULL_INGEST
        < P_CONSOLIDATION
        < P_PREWARM
    )


def test_composed_job_forces_new_types_to_choose():
    """ComposedJob deliberately does NOT default priority(). A new job type
    that forgets to declare a band fails at construction rather than
    silently inheriting someone else's — the failure mode this catches is
    a background job landing in the chat band by omission."""
    assert "priority" in ComposedJob.__abstractmethods__

    class BandlessJob(ComposedJob):
        def name(self):
            return None

        def phase_specs(self):
            return []

    with pytest.raises(TypeError, match="priority"):
        BandlessJob()


def test_no_production_job_is_left_abstract_on_priority():
    """Regression on real breakage: when priority() arrived as an
    @abstractmethod with no engine implementations, every one of these
    raised TypeError on construction and the app could not build a job at
    all. The classes that take no constructor arguments are actually
    built here; the rest would need fixture arguments that have nothing
    to do with what's under test, so they're checked structurally."""
    for job_cls, _ in _EXPECTED:
        assert "priority" not in job_cls.__abstractmethods__, job_cls.__name__

    for job_cls in (PipelineJob, AttestationJob, LocalCacheWarmupJob):
        job_cls()  # raises TypeError if any abstract method is unimplemented
