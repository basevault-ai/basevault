"""Extract-call output room on the production pipeline path.

A dense chunk's extraction can legitimately run far past 32k tokens
(output scales with facts extracted, not input size). The call must be
given the model's output window minus the prompt actually sent, so a
genuine answer finishes instead of being cut off, discarded and halved.
"""
from __future__ import annotations

import json

import pytest

from engine import models
from engine.jobs.pipeline_job import PipelineJob
from engine.jobs.pipeline_job_driver import run_pipeline_job
from engine.models import Mode
from engine.phases.stage_run import StageRunContext
from engine.schema import Document, SourceType
from engine.tokens import estimate_prompt_tokens
from kernel.abstractions import InferenceProvider, LlmResponse
from kernel.enums import PhaseName
from kernel.execution_env import ExecutionEnv

_ENVELOPE = json.dumps({
    "split_summaries": [{"id": "d", "summary": "s"}],
    "items": [{
        "type": "fact", "summary": "Alice signed",
        "evidence": [{"text": "Alice signed", "source_ref": "d"}],
        "topics": ["work"], "affect": [], "confidence": 0.9,
    }],
})


class _RecordingProvider(InferenceProvider):
    def __init__(self):
        self.max_tokens: list[int] = []
        self.messages: list = []

    def name(self):
        return "Tinfoil TEE"

    def run(self, call, execution_env) -> LlmResponse:
        self.max_tokens.append(call.max_tokens)
        self.messages.append(call.messages)
        return LlmResponse(None, _ENVELOPE, None, 10, 20, 0, 0, 0.01, 0.1)

    def inject_errors(self, phase, errors):
        pass

    def attestations(self, models):
        return []


class _Stop(Exception):
    pass


def _production_extract_state(tmp_path) -> dict:
    """The state the pipeline driver hands the extraction phase."""
    captured: dict = {}

    class _Capture(PipelineJob):
        def __init__(self, initial, only=None):
            captured.update(initial)
            super().__init__(initial, only=only)

        def run(self, input, execution_env):
            raise _Stop

    ctx = StageRunContext(mode=Mode.TEE, env=ExecutionEnv(), run_dir=tmp_path)
    with pytest.raises(_Stop):
        run_pipeline_job(ctx, [], [], "Alex", "neutral", {}, 0,
                         job_cls=_Capture, acquire_start=lambda: [])
    return {k: captured[k] for k in ("mode", "max_tokens") if k in captured}


@pytest.mark.parametrize("model_id", ["deepseek-v4-1-flash", "glm-5-3"])
def test_dense_chunk_gets_output_window_room(tmp_path, monkeypatch, model_id):
    provider = _RecordingProvider()
    monkeypatch.setattr(models, "_tee_provider", lambda: provider)
    monkeypatch.setattr(models, "_SPEC_CACHE", {})
    spec = models._tee_spec_for_model(model_id)

    env = ExecutionEnv()
    env.register_spec(PhaseName.EXTRACTION_LLM, spec, spec, thinking=False)
    doc = Document(
        id="d", source_path="d.md", source_type=SourceType.MD_FILE,
        content="- 08:10 called Ana Doutesk about the boiler quote.\n" * 600,
        title="d", date="", file_id="d",
    )
    state = {**_production_extract_state(tmp_path), "docs": [doc]}
    job = PipelineJob(state, only=(PhaseName.EXTRACTION_LLM,))
    job.run(job.initial_input(), env)

    assert len(provider.max_tokens) == 1
    assert provider.max_tokens[0] > 400_000
    assert provider.max_tokens[0] == (
        spec.output_window() - estimate_prompt_tokens(provider.messages[0]))


def test_halves_are_sized_from_their_own_prompt():
    """A halved call recomputes its room from its own prompt instead of
    inheriting the parent's reservation."""
    from types import SimpleNamespace

    from engine.models import PipelineModelSpec
    from kernel.abstractions import LlmCall

    spec = PipelineModelSpec(_RecordingProvider(), "m", 128_000,
                             max_parallelism=1, output_window=131_072)
    doc = Document(id="d", source_path="d.md", source_type=SourceType.MD_FILE,
                   content="para one.\n\npara two.\n\n" * 400, title="d",
                   date="", file_id="d")
    job = PipelineJob({"docs": [doc], "mode": Mode.TEE},
                      only=(PhaseName.EXTRACTION_LLM,))
    phase = job.generate_phases()[0]
    phase.init_from_memory(job.initial_input())
    phase._env = SimpleNamespace(model_spec=spec, cancellation_manager=None)

    halves = phase.halve_llm_call(LlmCall("p", [], 1_000, "", doc, None))

    assert len(halves) == 2
    for h in halves:
        assert h.max_tokens == (spec.output_window()
                                - estimate_prompt_tokens(h.messages))
        assert h.max_tokens != 1_000
