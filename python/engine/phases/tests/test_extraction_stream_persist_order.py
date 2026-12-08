"""A topic's fact file is whole and sorted after extraction completes.

Each split's facts are appended to ``facts/<topic>.jsonl`` by a done-callback
on that split's call future, on the thread that resolves the call.
Completion then reads, sorts and replaces every topic file. A future hands
its result to ``.result()`` before its done-callbacks run, so without a wait
completion could sort while the last appends were still landing: a line
written after the read was lost or left as an unsorted tail, and the marker
counted only what the sort saw.

The test fixes the order it depends on rather than leaving it to thread
timing. No call resolves until every future has its done-callback, so each
write runs on the resolving thread, never inline at registration. Every
write is held until completion has finished, with a short timeout. If the
phase returns before its writes finish, completion runs first and the writes
land after the sort. If the phase waits for them, the hold times out, the
writes land, and only then does completion run.
"""
from __future__ import annotations

import json
import threading

from kernel.abstractions import InferenceProvider, LlmResponse
from kernel.enums import PhaseName
from kernel.execution_env import BoundExecutionEnv, ExecutionEnv

from engine.jobs.pipeline_job import PipelineJob
from engine.models import Mode, PipelineModelSpec
from engine.phases.extraction import _fact_sort_key, extraction_stage_hooks
from engine.phases.stage_run import StageRunContext
from engine.schema import Document, SourceType

EXTRACTION_STAGE_PHASES = (
    PhaseName.INGESTION_SPLITTER,
    PhaseName.EXTRACTION_LLM,
    PhaseName.EXTRACTION_COMPLETION,
)

# Long enough that, without the wait, completion always finishes inside it.
_HOLD_SECONDS = 1.5


def _fact(summary: str, quote: str) -> dict:
    return {
        "type": "fact",
        "summary": summary,
        "evidence": [{"text": quote, "source_ref": "d"}],
        "topics": ["finance"],
        "affect": [],
        "confidence": 0.9,
    }


class _Scripted(InferenceProvider):
    """Two facts per doc, all under one topic, keyed on the doc's text."""

    def __init__(self, by_content: dict, release: threading.Event):
        self._by_content = by_content
        self._release = release
        self._inj = {p: [] for p in PhaseName}

    def name(self):
        return "scripted-extract"

    def run(self, call, execution_env) -> LlmResponse:
        self._release.wait(timeout=10)
        user = call.messages[-1]["content"]
        for needle, facts in self._by_content.items():
            if needle in user:
                payload = json.dumps({
                    "split_summaries": [{"id": "d", "summary": "gist"}],
                    "items": facts,
                })
                return LlmResponse(None, payload, None, 0, 0, 0, 0, 0.0, 0.0)
        return LlmResponse(None, "[]", None, 0, 0, 0, 0, 0.0, 0.0)

    def inject_errors(self, phase, errors):
        self._inj[phase] += errors

    def attestations(self, models):
        return []


def _doc(doc_id: str, content: str) -> Document:
    return Document(
        id=doc_id, source_path=doc_id, source_type=SourceType.MD_FILE,
        content=content, title=doc_id, date="", file_id=doc_id,
    )


def test_completion_sorts_after_every_streamed_write(tmp_path, monkeypatch):
    dumps: dict = {}
    ctx = StageRunContext(
        run_dir=tmp_path / "run", mode=Mode.TEE, resume_from="start",
        dump=lambda rel, payload: dumps.update({rel: payload}),
        log_write=lambda *a: None, log_stage=lambda *a: None,
        emit=lambda *a, **k: None,
        reemit_total=lambda *a: None, progress_tracker=None,
        live_hook=None, mark_run_terminal=lambda *a, **k: None,
        env=None,
    )
    hooks = extraction_stage_hooks(ctx, lambda reason: None)
    persist_split = hooks["on_split_complete"]
    completion_done = hooks["on_stage_done"][PhaseName.EXTRACTION_COMPLETION]

    order: list[str] = []
    completion_finished = threading.Event()
    writes_left = threading.Semaphore(0)

    def _held_persist(doc, items, summaries=None):
        completion_finished.wait(timeout=_HOLD_SECONDS)
        persist_split(doc, items, summaries)
        order.append(f"write {doc.id}")
        writes_left.release()

    def _completion(out_state):
        order.append("completion")
        completion_done(out_state)
        completion_finished.set()

    docs = [
        _doc("ledger-a", "Alice paid the rent in March. " * 5),
        _doc("ledger-b", "Bob refunded the deposit in July. " * 5),
    ]
    # Count done-callbacks on the futures extraction gets back; calls resolve
    # only once every one is registered.
    registered = threading.Event()
    n_registered = 0
    count_lock = threading.Lock()
    real_run = BoundExecutionEnv.run

    def _counting_run(self, call):
        fut = real_run(self, call)
        real_add = fut.add_done_callback

        def _add(cb):
            nonlocal n_registered
            real_add(cb)
            with count_lock:
                n_registered += 1
                if n_registered == len(docs):
                    registered.set()
        fut.add_done_callback = _add
        return fut

    monkeypatch.setattr(BoundExecutionEnv, "run", _counting_run)

    provider = _Scripted({
        "paid the rent": [_fact("rent paid", "Alice paid"),
                          _fact("march rent", "the rent")],
        "refunded the deposit": [_fact("deposit refunded", "Bob refunded"),
                                 _fact("july refund", "the deposit")],
    }, release=registered)
    spec = PipelineModelSpec(provider, "gpt-oss-120b", 131_000,
                             max_parallelism=4)
    env = ExecutionEnv()
    env.register_spec(PhaseName.EXTRACTION_LLM, spec, spec, thinking=False)

    job = PipelineJob({
        "all_docs": docs, "mode": Mode.TEE, "budget_tokens": 16000,
        "combine_small": False, "carve_first": False,
        "on_split_complete": _held_persist,
        "on_stage_done": {PhaseName.EXTRACTION_COMPLETION: _completion},
    }, only=EXTRACTION_STAGE_PHASES)
    job.run(job.initial_input(), env)

    # Let any write that came after completion land before reading the file,
    # so a late line shows up as a wrong count rather than not at all.
    for _ in docs:
        assert writes_left.acquire(timeout=10)
    assert registered.is_set()

    assert order[-1] == "completion", order

    path = ctx.run_dir / "stages" / "03-extraction" / "facts" / "finance.jsonl"
    lines = [json.loads(s) for s in path.read_text().splitlines() if s.strip()]
    marker = dumps["stages/03-extraction/phase_2_marker.json"]

    assert len(lines) == 4
    assert marker["topics"].get("finance") == 4
    assert lines == sorted(lines, key=_fact_sort_key)
