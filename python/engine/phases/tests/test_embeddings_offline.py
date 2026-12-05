"""Offline validation for the migrated EMBEDDINGS phase (#912).

EMBEDDINGS is BATCHED — records are grouped into DEFAULT_BATCH_SIZE chunks,
one kernel call per batch carrying N texts, one LlmResponse carrying N
vectors. This drives the migrated phase with a scripted provider that returns
a distinct unit vector per input text and asserts: batching (one call per
batch, not per record), POSITIONAL mapping (vector[i] <-> record[i], no
swaps), empty-text records skipped, the unit-norm invariant enforced, and the
wrong-sized-batch backoff (re-embed one record at a time).
"""
from __future__ import annotations

import math

import pytest

from kernel.abstractions import InferenceProvider, LlmResponse
from kernel.enums import PhaseName
from kernel.execution_env import ExecutionEnv

from engine.phases.embeddings import DEFAULT_BATCH_SIZE
from engine.jobs.pipeline_job import PipelineJob
from engine.models import PipelineModelSpec
from engine.rag_vector_store import StoredRecord


def _unit_for(text: str) -> list[float]:
    """A distinct deterministic UNIT vector per text — lets the test detect a
    record<->vector swap (identical vectors would hide ordering bugs)."""
    angle = (sum(ord(c) for c in text) % 360) * math.pi / 180.0
    return [math.cos(angle), math.sin(angle)]  # L2 norm == 1.0


class _Scripted(InferenceProvider):
    """Returns one vector per input message (the batch contract): payload is a
    list[list[float]] of len(call.messages). ``fail_multi`` makes a >1-message
    batch come back wrong-sized so the phase's backoff path fires."""

    def __init__(self, vecfn=_unit_for, fail_multi: bool = False):
        self._vecfn = vecfn
        self._fail_multi = fail_multi
        self.call_count = 0
        self.batch_sizes: list[int] = []
        self.seen_models: list[str] = []
        self._inj = {p: [] for p in PhaseName}

    def name(self):
        return "scripted-embed"

    def run(self, call, execution_env) -> LlmResponse:
        self.call_count += 1
        self.batch_sizes.append(len(call.messages))
        self.seen_models.append(execution_env.model_spec.model())
        if self._fail_multi and len(call.messages) > 1:
            return LlmResponse(None, [], None, 0, 0, 0, 0, 0.0, 0.0)  # wrong-sized
        payload = [self._vecfn(m["content"]) for m in call.messages]
        return LlmResponse(None, payload, None, 0, 0, 0, 0, 0.0, 0.0)

    def inject_errors(self, phase, errors):
        self._inj[phase] += errors


    def attestations(self, models):
        return []

def _run(records, **kw):
    provider = _Scripted(**kw)
    spec = PipelineModelSpec(provider, "nomic-embed-text", 8192, max_parallelism=4
    )
    env = ExecutionEnv()
    env.register_spec(PhaseName.EMBEDDINGS, spec, spec, thinking=False)
    job = PipelineJob({"embed_records": records}, only=(PhaseName.EMBEDDINGS,))
    out = job.run(job.initial_input(), env)
    return out.data["pairs"], provider


def _rec(rid, text):
    return StoredRecord(kind="chunk", record_id=rid, text=text)


def test_embeddings_batches_into_one_call():
    # Fewer than DEFAULT_BATCH_SIZE records => a single batched wire call,
    # not one-per-record. Pairs come back in record order with each record's
    # own vector (positional mapping).
    records = [_rec("a", "alpha text"), _rec("b", "beta text"), _rec("c", "gamma")]
    pairs, provider = _run(records)
    assert provider.call_count == 1
    assert provider.batch_sizes == [3]
    assert [r.record_id for r, _v in pairs] == ["a", "b", "c"]
    assert [v for _r, v in pairs] == [_unit_for(r.text) for r in records]
    assert provider.seen_models == ["nomic-embed-text"]  # one call, embed model


def test_embeddings_positional_mapping_no_swap():
    # Distinct per-text vectors => a record must carry ITS text's vector.
    records = [_rec(str(i), f"text-{i}") for i in range(5)]
    pairs, _ = _run(records)
    for r, v in pairs:
        assert v == _unit_for(r.text)


def test_embeddings_multiple_batches():
    # More than DEFAULT_BATCH_SIZE records => ceil(n / batch_size) wire calls.
    n = DEFAULT_BATCH_SIZE * 2 + 3
    records = [_rec(str(i), f"text-{i}") for i in range(n)]
    pairs, provider = _run(records)
    expected_calls = (n + DEFAULT_BATCH_SIZE - 1) // DEFAULT_BATCH_SIZE
    assert provider.call_count == expected_calls
    assert len(pairs) == n
    assert [r.record_id for r, _v in pairs] == [str(i) for i in range(n)]


def test_embeddings_skips_empty_text():
    records = [_rec("a", "alpha"), _rec("empty", ""), _rec("c", "gamma")]
    pairs, provider = _run(records)
    assert provider.batch_sizes == [2]  # empty record never reaches a call
    assert [r.record_id for r, _v in pairs] == ["a", "c"]


def test_embeddings_wrong_sized_batch_backs_off_per_record():
    # A batch that returns the wrong vector count is re-embedded one record at
    # a time (parity with the legacy batch-too-large backoff). No record drops.
    records = [_rec("a", "alpha"), _rec("b", "beta"), _rec("c", "gamma")]
    pairs, provider = _run(records, fail_multi=True)
    assert [r.record_id for r, _v in pairs] == ["a", "b", "c"]
    assert [v for _r, v in pairs] == [_unit_for(r.text) for r in records]
    # The doomed multi-record batch (after the kernel's own transient-failure
    # retries of it) falls back to one call per record — every record still
    # embedded, in order. Assert the outcome, not the policy-dependent count of
    # batch retries that precede the backoff.
    assert provider.batch_sizes.count(1) == 3  # one single-record call each


def test_embeddings_unit_norm_enforced():
    # A non-unit vector must fail loud (#784 invariant).
    records = [_rec("a", "alpha")]
    with pytest.raises(ValueError, match="unit-norm"):
        _run(records, vecfn=lambda _t: [0.5, 0.5, 0.5])


# ── The chat job's query-embed step (the chatbot dispatch seam) ─────────────


def _scripted_embed_step(**kw):
    """The chat job's injected query-embed step, backed by the scripted
    embed provider — the seam ``chatbot_dispatch`` receives per turn."""
    from engine.jobs.chat_job import ChatJob

    provider = _Scripted(**kw)
    spec = PipelineModelSpec(provider, "nomic-embed-text", 8192, max_parallelism=4)
    env = ExecutionEnv()
    env.register_spec(PhaseName.EMBEDDINGS, spec, spec, thinking=False)
    step = ChatJob(None, None).bind_query_embed(env)
    return step, provider


def test_query_embed_step_returns_vectors_in_input_order():
    # The chatbot dispatch contract: vectors[i] is the embedding of texts[i].
    embed_texts, provider = _scripted_embed_step()
    texts = ["who is alice", "show me beta", "gamma notes"]
    vectors = embed_texts(texts)
    assert vectors == [_unit_for(t) for t in texts]
    assert provider.call_count == 1  # one batched wire call for the queries


def test_query_embed_step_empty_input_short_circuits():
    embed_texts, provider = _scripted_embed_step()
    assert embed_texts([]) == []
    assert provider.call_count == 0  # no wire call for an empty query set


# ── Inputs over the model's token window ────────────────────────────────────


class _WindowLimited(_Scripted):
    """A provider that rejects any input longer than ``limit_chars`` with
    ``error`` (the provider's per-input token-window rejection) and records
    every text it was sent."""

    def __init__(self, limit_chars: int, error: str, reject_marker: str = ""):
        super().__init__()
        self._limit = limit_chars
        self._error = error
        self._marker = reject_marker
        self.sent: list[str] = []

    def run(self, call, execution_env) -> LlmResponse:
        texts = [m["content"] for m in call.messages]
        self.sent.extend(texts)
        self.call_count += 1
        if self._marker and any(self._marker in t for t in texts):
            return LlmResponse(None, None, RuntimeError("upstream unavailable"),
                               0, 0, 0, 0, 0.0, 0.0)
        if any(len(t) > self._limit for t in texts):
            return LlmResponse(None, None, ValueError(self._error),
                               0, 0, 0, 0, 0.0, 0.0)
        return LlmResponse(None, [_unit_for(t) for t in texts], None,
                           0, 0, 0, 0, 0.0, 0.0)


_VLLM_TOO_LONG = ("Error code: 400 - This model's maximum context length is "
                  "8192 tokens. However, your prompt contains at least 8193 "
                  "input tokens")
_TEI_TOO_LONG = ("Error code: 413 - Input validation error: `inputs` must "
                 "have less than 8192 tokens. Given: 9521")


def _run_limited(records, provider, window: int):
    spec = PipelineModelSpec(provider, "nomic-embed-text", window,
                             max_parallelism=4)
    env = ExecutionEnv()
    env.register_spec(PhaseName.EMBEDDINGS, spec, spec, thinking=False)
    job = PipelineJob({"embed_records": records}, only=(PhaseName.EMBEDDINGS,))
    return job.run(job.initial_input(), env).data


def _lines(n: int, width: int = 40) -> str:
    return "\n".join(f"line {i:04d} ".ljust(width, "x") for i in range(n))


def test_record_over_the_window_is_trimmed_and_embedded():
    # Any record kind can outgrow the window (here an entity with a huge
    # alias list): the guard trims its embed input to the model's window
    # instead of letting the provider reject it.
    big = StoredRecord(kind="entity", record_id="e-1", text="\n".join(
        f"alias {i}: the walker by the marsh path" for i in range(3000)))
    records = [_rec("a", "alpha"), big]
    window = 8192
    provider = _WindowLimited(limit_chars=window * 4, error=_VLLM_TOO_LONG)
    out = _run_limited(records, provider, window)

    assert [r.record_id for r, _ in out["pairs"]] == ["a", "e-1"]
    assert max(len(t) for t in provider.sent) <= window * 3
    assert [n["record_id"] for n in out["embed_trimmed"]] == ["e-1"]
    assert out["embed_not_embedded"] == []


def test_size_rejected_record_is_shrunk_and_never_resent_unchanged():
    # The estimate passes the text, the provider still rejects it for size:
    # each retry sends a strictly shorter prefix until one fits.
    record = _rec("long", _lines(40))
    provider = _WindowLimited(limit_chars=300, error=_VLLM_TOO_LONG)
    out = _run_limited([record], provider, window=4096)

    assert [r.record_id for r, _ in out["pairs"]] == ["long"]
    lengths = [len(t) for t in provider.sent]
    assert lengths == sorted(set(lengths), reverse=True)
    assert lengths[-1] <= 300
    assert out["embed_trimmed"][0]["sent_chars"] == lengths[-1]


def test_size_rejection_in_tei_wording_is_recognised():
    record = _rec("long", _lines(40))
    provider = _WindowLimited(limit_chars=300, error=_TEI_TOO_LONG)
    out = _run_limited([record], provider, window=4096)
    assert [r.record_id for r, _ in out["pairs"]] == ["long"]


def test_record_that_cannot_be_embedded_is_reported_not_dropped():
    records = [_rec("a", "alpha"), _rec("bad", "beta MARKER"), _rec("c", "gamma")]
    provider = _WindowLimited(limit_chars=10_000, error=_VLLM_TOO_LONG,
                              reject_marker="MARKER")
    out = _run_limited(records, provider, window=8192)

    assert [r.record_id for r, _ in out["pairs"]] == ["a", "c"]
    [missing] = out["embed_not_embedded"]
    assert missing["record_id"] == "bad"
    assert "upstream unavailable" in missing["error"]


class _RateLimited(Exception):
    status_code = 429


def test_rate_limit_with_token_wording_is_not_treated_as_a_size_miss():
    # Throttling is not fixed by shorter input: no shrunk retry is sent.
    record = _rec("a", _lines(10))
    provider = _WindowLimited(limit_chars=10_000, error="")
    provider.run = lambda call, env: (
        provider.sent.extend(m["content"] for m in call.messages)
        or LlmResponse(None, None, _RateLimited("Too many tokens per minute"),
                       0, 0, 0, 0, 0.0, 0.0))
    out = _run_limited([record], provider, window=8192)

    assert set(provider.sent) == {record.text}
    assert [n["record_id"] for n in out["embed_not_embedded"]] == ["a"]


def test_shrink_stops_before_an_empty_input():
    # A provider that rejects every length for size: the shrink sends
    # strictly shorter nonempty prefixes, then reports the record.
    record = _rec("a", "abcd")
    provider = _WindowLimited(limit_chars=0, error=_VLLM_TOO_LONG)
    out = _run_limited([record], provider, window=8192)

    assert provider.sent == ["abcd", "ab", "a"]
    assert [n["record_id"] for n in out["embed_not_embedded"]] == ["a"]
