"""Extraction stops an answer that starts repeating itself; the provider
reports the stop as a cap hit and the kernel halves the call — through the
real phase, kernel retry ladder and a provider that streams like Tinfoil's."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from engine.common.repeat_guard import StreamGuardHook, stop_status
from engine.jobs.pipeline_job import PipelineJob
from engine.models import Mode, PipelineModelSpec
from engine.schema import Document, SourceType
from kernel.abstractions import InferenceProvider, LlmResponse
from kernel.enums import LlmStatus, PhaseName
from kernel.execution_env import ExecutionEnv

_LOOP_FIXTURES = Path(__file__).resolve().parents[4] / "data" / "eval" / "loops"
_FENCE = re.compile(r"BEGIN PAYLOAD: DOCUMENT \[[^\]]*\][^\n]*\n(.*?)\n[^\n]*END PAYLOAD", re.S)


def _item(summary: str, quote: str) -> dict:
    return {"type": "fact", "summary": summary,
            "evidence": [{"text": quote, "source_ref": "d"}],
            "topics": ["work"], "affect": [], "confidence": 0.9}


def _answer(items: list[dict]) -> str:
    return json.dumps({"split_summaries": [{"id": "d", "summary": "errands"}],
                       "items": items}, indent=2)


def _one_fact_per_line(prompt: str) -> str:
    """A well-behaved answer: one fact for every line of the prompt's document."""
    doc = _FENCE.search(prompt).group(1)
    return _answer([_item(f"Fact from: {line}", line)
                    for line in doc.splitlines() if line.strip()])


class _StreamingProvider(InferenceProvider):
    """Plays `script` in call order: an answer string, "LOAD" (a transient
    failure) or "LINES" (one fact per line of the call's document). Streams
    in small chunks through the call's handler and ends a skipped call the
    way the engine's providers do (`stop_status`); `drop_payload_on_skip`
    models a transport that returns nothing for a closed stream."""

    def __init__(self, script: list[str], drop_payload_on_skip=False):
        self._script = script
        self._drop = drop_payload_on_skip
        self.prompts: list[str] = []
        self.streamed: list[int] = []
        self.call_ids: list[str] = []
        self.statuses: list = []

    def name(self):
        return "Tinfoil TEE"

    def run(self, call, execution_env) -> LlmResponse:
        step = self._script[min(len(self.prompts), len(self._script) - 1)]
        self.prompts.append(call.messages[-1]["content"])
        self.call_ids.append(call.id)
        if step == "LOAD":
            self.streamed.append(0)
            self.statuses.append(LlmStatus.LOAD)
            return LlmResponse(LlmStatus.LOAD, None, None, 0, 0, 0, 0, None, 0.1)
        answer = _one_fact_per_line(self.prompts[-1]) if step == "LINES" else step
        pieces, status = [], None
        for i in range(0, len(answer), 40):
            pieces.append(answer[i:i + 40])
            if call.stream_handler:
                call.stream_handler(pieces[-1])
            if execution_env.cancellation_manager.is_skipped(call):
                status = stop_status(call) or LlmStatus.SKIPPED
                break
        self.streamed.append(sum(map(len, pieces)))
        self.statuses.append(status)
        # As the engine's providers: a repeat-guard stop keeps no payload.
        payload = (None if stop_status(call) or (status and self._drop)
                   else "".join(pieces))
        return LlmResponse(status, payload, None, 10, 20, 0, 0, 0.01, 0.1)

    def inject_errors(self, phase, errors):
        pass

    def attestations(self, models):
        return []


def _extract(doc: Document, provider: _StreamingProvider, cache=None,
             hooks=()) -> list:
    spec = PipelineModelSpec(provider, "deepseek-v4-1-flash", 256_000,
                             max_parallelism=4, output_window=500_000)
    env = ExecutionEnv()
    env.register_spec(PhaseName.EXTRACTION_LLM, spec, spec, thinking=False)
    env.register_llm_hook(StreamGuardHook())
    for hook in hooks:
        env.register_llm_hook(hook)
    if cache is not None:
        env.register_caching_hook(cache)
    job = PipelineJob({"docs": [doc], "mode": Mode.TEE},
                      only=(PhaseName.EXTRACTION_LLM,))
    return list(job.run(job.initial_input(), env).data.get("items", []))


_NOUNS = ["boiler", "lease", "kiln", "van", "violin", "gutter", "thesis",
          "passport", "fridge", "bike", "deposit", "claim", "lens", "shed",
          "laptop", "toast", "visa", "piano", "garden", "roof", "grant",
          "tax", "camera", "ferry", "loom", "atlas", "anchor", "barrel",
          "candle", "drum", "easel", "flute", "globe", "harp", "ink", "jar",
          "kettle", "lamp", "mirror", "needle"]
_LINES = [f"Line {i:02d}: paid Ana {100 + i} pounds for the {_NOUNS[i]} repair."
          for i in range(40)]
_DOC = Document(id="d", source_path="d.md", source_type=SourceType.MD_FILE,
                content="\n".join(_LINES), title="d", date="", file_id="d")


def _looping(first: list[str], repeated: str) -> str:
    return _answer([_item(f"Fact from: {q}", q) for q in first]
                   + [_item("Ana is the author's sister.", repeated)] * 300)


def _assert_every_line_once(items):
    assert sorted(it.evidence[0].text for it in items) == sorted(_LINES)


def test_loop_is_stopped_as_a_cap_hit_and_halved():
    looping = _looping(_LINES[:13], _LINES[6])
    provider = _StreamingProvider([looping, "LINES"])

    items = _extract(_DOC, provider)

    assert provider.streamed[0] < len(looping) / 5
    assert provider.statuses[0] == LlmStatus.CAP_HIT
    assert len(provider.prompts) == 3           # stopped call + two halves
    _assert_every_line_once(items)


def test_the_call_log_marks_the_stopped_call_as_a_repeat_guard_stop(tmp_path):
    """The stop is a cap hit to the kernel; the call log says which cap hits
    were repeat-guard stops, so reports can count loops apart from long
    answers."""
    from engine import llm_log
    from engine.llm_log import KernelTelemetryHook
    from engine.run_stats import _classify_outcome, _materialize_calls_from_jsonl

    jsonl = tmp_path / "llm-calls.jsonl"
    llm_log.reset_stat_records()
    llm_log.set_calls_jsonl_path(jsonl)
    try:
        provider = _StreamingProvider([_looping(_LINES[:13], _LINES[6]), "LINES"])
        _extract(_DOC, provider, hooks=[KernelTelemetryHook()])
    finally:
        llm_log.set_calls_jsonl_path(None)

    recs = _materialize_calls_from_jsonl(jsonl, "2026-12-05T00:00:00Z")
    assert [bool(r.get("repeat_guard")) for r in recs] == [True, False, False]
    assert _classify_outcome(recs[0]).startswith("cap_hit")


def test_salience_ordered_answer_loses_no_lines():
    # The model leads with the last line's fact, then loops: the halves
    # re-extract the whole slice, whatever the stopped answer covered.
    provider = _StreamingProvider([_looping([_LINES[39]], _LINES[39]), "LINES"])
    _assert_every_line_once(_extract(_DOC, provider))


def test_retry_attempt_is_stopped_not_the_first_attempt():
    looping = _looping(_LINES[:13], _LINES[6])
    provider = _StreamingProvider(["LOAD", looping, "LINES"])

    items = _extract(_DOC, provider)

    # The retry (second attempt, new call id) is the one cut short.
    assert provider.streamed[1] < len(looping) / 5
    assert provider.call_ids[0] != provider.call_ids[1]
    _assert_every_line_once(items)


def test_stopped_transport_without_payload_still_recovers():
    provider = _StreamingProvider([_looping(_LINES[:13], _LINES[6]), "LINES"],
                                  drop_payload_on_skip=True)
    _assert_every_line_once(_extract(_DOC, provider))


def test_stop_the_kernel_cannot_halve_publishes_nothing_and_is_not_replayed(
        tmp_path, monkeypatch):
    # A split below the halving floor: the stopped call is the leaf. Its
    # looping text must not become facts, and a warm cache must not replay
    # it — the next run asks the model again.
    from engine.llm_cache import KernelDiskCache

    monkeypatch.setenv("BASEVAULT_LLM_CACHE_DIR", str(tmp_path))
    monkeypatch.delenv("BASEVAULT_LLM_CACHE_BYPASS", raising=False)
    short = Document(id="s", source_path="s.md", source_type=SourceType.MD_FILE,
                     content="Line 00: paid Ana 100 pounds.\nLine 01: paid Ben 5.",
                     title="s", date="", file_id="s")
    assert len(short.content) < 200
    looping = _looping([], "Line 00: paid Ana 100 pounds.")

    first = _StreamingProvider([looping])
    assert _extract(short, first, KernelDiskCache()) == []
    assert first.statuses == [LlmStatus.CAP_HIT]

    second = _StreamingProvider([_answer([_item("Paid Ana", "Line 00: paid Ana 100 pounds.")])])
    items = _extract(short, second, KernelDiskCache())
    assert len(second.prompts) == 1                          # not replayed
    assert [it.summary for it in items] == ["Paid Ana"]


def test_tee_provider_reports_a_guard_stop_as_cap_hit_without_payload(monkeypatch):
    from types import SimpleNamespace

    from kernel.tinfoil_provider import TinfoilProvider

    from engine import models
    from engine.common.repeat_guard import RepeatGuard
    from kernel.abstractions import LlmCall

    partial = _looping(_LINES[:13], _LINES[6])[:4000]
    monkeypatch.setattr(TinfoilProvider, "run", lambda self, call, env: LlmResponse(
        LlmStatus.SKIPPED, partial, None, 10, 20, 0, 0, 0.01, 0.1))
    monkeypatch.setattr(TinfoilProvider, "_get_client", staticmethod(
        lambda: pytest.fail("the Tinfoil SDK must not be reached")))
    # Bypass the constructor: it starts the Tinfoil SDK's warm-up, and this
    # test exercises only `run` (stubbed above).
    cls = models._guarded_tinfoil_class()
    provider = cls.__new__(cls)
    assert isinstance(provider, TinfoilProvider)

    user_skip = LlmCall("u", [], 1000, "", _DOC, None)
    assert provider.run(user_skip, None).status == LlmStatus.SKIPPED

    stopped = LlmCall("g", [], 1000, "", _DOC, None)
    guard = RepeatGuard(stopped, SimpleNamespace(cancellation_manager=None))
    stopped.stream_handler = guard
    guard(_looping(_LINES[:13], _LINES[6]))
    assert guard.tripped
    response = provider.run(stopped, None)
    assert (response.status, response.payload) == (LlmStatus.CAP_HIT, None)


@pytest.mark.skipif(not (_LOOP_FIXTURES / "barbellion_split15_deepseek.json").exists(),
                    reason="local data dir absent")
def test_real_barbellion_loop():
    rec = json.loads((_LOOP_FIXTURES / "barbellion_split15_deepseek.json").read_text())
    doc = Document(id=rec["doc_id"], source_path="input.txt",
                   source_type=SourceType.MD_FILE, content=rec["doc_content"],
                   title="input.txt", date="", file_id="input.txt")
    provider = _StreamingProvider([rec["response"], "LINES"])

    items = _extract(doc, provider)

    # Stopped within ~1% of the 1.8 MB the model actually emitted; the two
    # halves cover the whole split.
    assert provider.streamed[0] < len(rec["response"]) / 50
    assert len(provider.prompts) == 3
    lines = [x.strip() for x in doc.content.splitlines() if x.strip()]
    assert sorted(it.evidence[0].text.strip() for it in items) == sorted(lines)
