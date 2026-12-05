"""Embeddings are cached one record at a time.

A batch's cache key hashes every text in it, so one changed record would miss
all of its batch. The embeddings phase looks each record up first and sends
only the misses; the cache hook no longer writes batch entries, so a vector is
never stored twice.
"""
from __future__ import annotations

import json
import math
import time

import pytest

from kernel.abstractions import InferenceProvider, LlmResponse
from kernel.enums import LlmStatus, PhaseName
from kernel.execution_env import ExecutionEnv

from engine import llm_cache
from engine.jobs.pipeline_job import PipelineJob
from engine.models import Mode, PipelineModelSpec
from engine.phases.embeddings import embedding_spec_for_run
from engine.rag_vector_store import StoredRecord


@pytest.fixture(autouse=True)
def cache_dir(tmp_path, monkeypatch):
    """A live cache in tmp (the suite runs with the cache bypassed)."""
    monkeypatch.setenv("BASEVAULT_LLM_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.delenv("BASEVAULT_LLM_CACHE_BYPASS", raising=False)
    return tmp_path / "cache"


DIM = embedding_spec_for_run(Mode.TEE).embedding_dim


def _unit_for(text: str) -> list[float]:
    angle = (sum(ord(c) for c in text) % 360) * math.pi / 180.0
    return [math.cos(angle), math.sin(angle)] + [0.0] * (DIM - 2)


class _Provider(InferenceProvider):
    """One vector per input text; records every text it was sent."""

    def __init__(self, name="scripted-embed", reject_over: int | None = None,
                 status: LlmStatus | None = None):
        self._name = name
        self._reject_over = reject_over
        self._status = status
        self.sent: list[list[str]] = []
        self._inj = {p: [] for p in PhaseName}

    def name(self):
        return self._name

    def run(self, call, execution_env) -> LlmResponse:
        texts = [m["content"] for m in call.messages]
        self.sent.append(texts)
        if self._reject_over and any(len(t) > self._reject_over for t in texts):
            return LlmResponse(None, None,
                               ValueError("input exceeds the context length"),
                               0, 0, 0, 0, 0.0, 0.0)
        return LlmResponse(self._status, [_unit_for(t) for t in texts], None,
                           0, 0, 0, 0, 0.0, 0.0)

    def inject_errors(self, phase, errors):
        self._inj[phase] += errors

    def attestations(self, models):
        return []


def _run(records, provider, *, cache=True):
    spec = PipelineModelSpec(provider, "nomic-embed-text", 8192,
                             max_parallelism=4)
    env = ExecutionEnv()
    env.register_spec(PhaseName.EMBEDDINGS, spec, spec, thinking=False)
    if cache:
        env.register_caching_hook(llm_cache.KernelDiskCache())
    job = PipelineJob({"embed_records": records, "mode": Mode.TEE},
                      only=(PhaseName.EMBEDDINGS,))
    return job.run(job.initial_input(), env).data


def _rec(rid, text):
    return StoredRecord(kind="chunk", record_id=rid, text=text)


def _texts(n, changed=None):
    return [_rec(str(i), f"chunk {i} " + ("edited" if i == changed else "text"))
            for i in range(n)]


def test_a_changed_record_sends_only_itself():
    """40 records (two batches). Run again with one edited: only it is sent,
    and every record still gets its own vector."""
    first = _Provider()
    _run(_texts(40), first)
    assert sum(len(b) for b in first.sent) == 40

    again = _Provider()
    out = _run(_texts(40, changed=7), again)
    assert again.sent == [["chunk 7 edited"]]
    assert (out["embed_cache_hits"], out["embed_sent"]) == (39, 1)
    assert {r.record_id: v for r, v in out["pairs"]} == {
        str(i): _unit_for(f"chunk {i} " + ("edited" if i == 7 else "text"))
        for i in range(40)}


def test_an_unchanged_run_sends_nothing():
    _run(_texts(5), _Provider())
    again = _Provider()
    out = _run(_texts(5), again)
    assert again.sent == []
    assert len(out["pairs"]) == 5


def test_no_batch_entry_is_written(cache_dir):
    """Only per-record entries land in the embeddings bucket."""
    _run(_texts(3), _Provider())
    names = sorted(p.name for p in (cache_dir / "embeddings").iterdir())
    assert len(names) == 3 and all(n.startswith("record-") for n in names)


def test_another_model_never_takes_the_vector():
    """The key names the model spec (provider::model): LOCAL and TEE vectors
    of the same text stay apart."""
    _run(_texts(2), _Provider(name="provider-a"))
    other = _Provider(name="provider-b")
    _run(_texts(2), other)
    assert sum(len(b) for b in other.sent) == 2


def test_no_cache_hook_means_no_lookup_and_no_write(cache_dir):
    _run(_texts(2), _Provider(), cache=False)
    assert not (cache_dir / "embeddings").exists()


def test_bypass_reads_and_writes_nothing(cache_dir, monkeypatch):
    _run(_texts(2), _Provider())
    monkeypatch.setenv("BASEVAULT_LLM_CACHE_BYPASS", "1")
    again = _Provider()
    _run(_texts(3), again)
    assert sum(len(b) for b in again.sent) == 3
    assert len(list((cache_dir / "embeddings").iterdir())) == 2


def test_an_expired_entry_is_a_miss_and_removed(cache_dir):
    _run(_texts(1), _Provider())
    [path] = (cache_dir / "embeddings").iterdir()
    rec = json.loads(path.read_text())
    rec["computed_at"] = time.time() - llm_cache.CACHE_TTL_S - 1
    path.write_text(json.dumps(rec))
    again = _Provider()
    _run(_texts(1), again)
    assert again.sent == [["chunk 0 text"]]


def test_a_shrunk_record_is_not_cached_as_its_full_text():
    """A size rejection makes the phase send a shorter prefix: that vector is
    not of the record's text, so it is not cached under it."""
    long_text = "word " * 200
    rec = _rec("long", long_text)
    first = _Provider(reject_over=600)
    out = _run([rec], first)
    assert len(out["pairs"]) == 1                    # embedded from a prefix
    assert any(len(t) < len(long_text) for b in first.sent for t in b)
    again = _Provider(reject_over=600)
    _run([_rec("long", long_text)], again)
    assert again.sent[0] == [long_text]               # not answered by cache


@pytest.mark.parametrize("bad", [
    [1.0],                                   # wrong dimension
    ["x"] + [0.0] * (DIM - 1),               # not a number
    [float("nan")] + [0.0] * (DIM - 1),      # not finite
    [0.5] + [0.0] * (DIM - 1),               # not unit norm
])
def test_a_malformed_entry_is_a_miss_and_is_repaired(cache_dir, bad):
    _run(_texts(1), _Provider())
    [path] = (cache_dir / "embeddings").iterdir()
    rec = json.loads(path.read_text())
    rec["vector"] = bad
    path.write_text(json.dumps(rec))
    again = _Provider()
    out = _run(_texts(1), again)
    assert again.sent == [["chunk 0 text"]]
    assert [v for _, v in out["pairs"]] == [_unit_for("chunk 0 text")]
    assert json.loads(path.read_text())["vector"] == _unit_for("chunk 0 text")


def test_a_vector_from_a_failed_response_is_not_cached(cache_dir):
    """A response that did not succeed may still carry vectors; they are
    used as before, but never cached."""
    _run(_texts(2), _Provider(status=LlmStatus.SKIPPED))
    assert not (cache_dir / "embeddings").exists()
    again = _Provider()
    _run(_texts(2), again)
    assert sum(len(b) for b in again.sent) == 2


def _dispatched(records, provider):
    seen: list[int] = []
    spec = PipelineModelSpec(provider, "nomic-embed-text", 8192,
                             max_parallelism=4)
    env = ExecutionEnv()
    env.register_spec(PhaseName.EMBEDDINGS, spec, spec, thinking=False)
    env.register_caching_hook(llm_cache.KernelDiskCache())
    job = PipelineJob({"embed_records": records, "mode": Mode.TEE,
                       "on_embed_dispatch": seen.append},
                      only=(PhaseName.EMBEDDINGS,))
    out = job.run(job.initial_input(), env).data
    assert "on_embed_dispatch" not in out
    return seen


def test_the_dispatch_hook_counts_only_batches_sent():
    """The time remaining prices the batches the phase will send, not the
    records it planned: cache hits are answered locally."""
    assert _dispatched(_texts(40), _Provider()) == [2]
    assert _dispatched(_texts(40, changed=7), _Provider()) == [1]
    assert _dispatched(_texts(40, changed=7), _Provider()) == [0]
