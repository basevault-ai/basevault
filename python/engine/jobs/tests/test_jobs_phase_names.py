"""Every engine Job's phase_names() matches its generated phases —
the declaration powers run-config stage rows (#1052), so drift would
put wrong stages back on job details."""
from kernel.enums import JobName, PhaseName

from engine.jobs.chat_job import ChatJob
from engine.jobs.ingestion_fast_job import FastIngestJob
from engine.jobs.pipeline_job import PipelineJob


def _names(job):
    return [p.name() for p in job.generate_phases()]


def test_pipeline_job_full_and_sliced():
    full = PipelineJob({})
    assert full.phase_names() == _names(full)
    assert full.name() == JobName.FULL_PIPELINE
    sliced = PipelineJob({}, only=(PhaseName.EMBEDDINGS,))
    assert sliced.phase_names() == [PhaseName.EMBEDDINGS] == _names(sliced)


def test_fast_ingest_declares_conditional_vision():
    from types import SimpleNamespace

    def doc(pending_vision):
        return SimpleNamespace(metadata={"_pending_vision": pending_vision})

    with_images = FastIngestJob([doc(True)], "m", {})
    assert with_images.name() == JobName.FILE_INGESTION_FAST
    text_only = FastIngestJob([doc(False)], "m", {})
    assert with_images.phase_names() == _names(with_images)
    assert PhaseName.INGESTION_VISION in with_images.phase_names()
    assert text_only.phase_names() == _names(text_only)
    assert text_only.phase_names() == [
        PhaseName.INGESTION_SPLITTER, PhaseName.EMBEDDINGS]


def test_chat_job_names():
    job = ChatJob(ctx=None, mode=None)
    assert job.name() == JobName.CHAT
    assert job.phase_names() == [PhaseName.CHAT] == _names(job)
