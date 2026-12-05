"""Offline round-trip for KernelDiskCache (engine/llm_cache.py).

The disk cache backs string content (chat / synthesis); a batched
embedding's vectors are cached per record by the embeddings phase instead, so
the hook neither stores nor serves them. Assert save -> has -> load
round-trips a string RESPONSE, that the call/messages are NOT stored (load
returns a ``None`` call — legacy parity), that an empty payload is not cached,
and that bypass disables the hook.
"""
from __future__ import annotations

import json
import time

import pytest

from kernel.abstractions import LlmCall, LlmResponse
from kernel.enums import LlmStatus

from engine.llm_cache import KernelDiskCache


def _call(messages):
    return LlmCall("c", messages, 0, "", None, None)


@pytest.fixture(autouse=True)
def _isolated_cache(monkeypatch, tmp_path):
    # Redirect the cache root + disable bypass so the test owns the dir.
    monkeypatch.setenv("BASEVAULT_LLM_CACHE_DIR", str(tmp_path))
    monkeypatch.delenv("BASEVAULT_LLM_CACHE_BYPASS", raising=False)


def test_a_vector_payload_is_not_stored():
    """A batch's vectors are cached per record by the embeddings phase
    (``save_embedding``), never as a batch entry, so nothing is stored
    twice."""
    cache = KernelDiskCache(stage="embeddings")
    key = "embed-key-1"
    vectors = [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]  # a 2-record batch's vectors
    call = _call([{"role": "user", "content": "a"}, {"role": "user", "content": "b"}])
    resp = LlmResponse(LlmStatus.OK, vectors, None, 7, 0, 0, 0, None, 0.0)

    cache.save(key, call, resp)
    assert cache.has(key) is False
    assert cache.load(key) is None


def test_an_old_batch_entry_is_not_served(tmp_path):
    """Entries written before the per-record cache hold a batch's vectors;
    they are a miss, so a record is never answered twice over."""
    cache = KernelDiskCache(stage="embeddings")
    key = "embed-key-old"
    path = cache._path_in("embeddings", key)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"kernel_key": key, "status": "OK",
                                "payload": [[1.0, 0.0]], "response": None,
                                "computed_at": time.time()}))
    assert cache.load(key) is None


def test_string_payload_still_round_trips():
    cache = KernelDiskCache(stage="extract")
    key = "chat-key-1"
    call = _call([{"role": "user", "content": "hi"}])
    resp = LlmResponse(LlmStatus.OK, "the answer", None, 3, 2, 0, 0, None, 0.0)

    cache.save(key, call, resp)
    loaded = cache.load(key)
    assert loaded is not None
    assert loaded[0] is None  # call not stored
    assert loaded[1].payload == "the answer"


def test_empty_payload_not_cached():
    cache = KernelDiskCache(stage="embeddings")
    call = _call([{"role": "user", "content": "a"}])
    cache.save("k-empty-list", call, LlmResponse(LlmStatus.OK, [], None, 0, 0, 0, 0, None, 0.0))
    cache.save("k-empty-str", call, LlmResponse(LlmStatus.OK, "", None, 0, 0, 0, 0, None, 0.0))
    assert cache.has("k-empty-list") is False
    assert cache.has("k-empty-str") is False


def test_bypass_disables_hook(monkeypatch):
    cache = KernelDiskCache(stage="embeddings")
    key = "embed-key-2"
    call = _call([{"role": "user", "content": "a"}])
    cache.save(key, call, LlmResponse(LlmStatus.OK, [[1.0, 0.0]], None, 0, 0, 0, 0, None, 0.0))
    monkeypatch.setenv("BASEVAULT_LLM_CACHE_BYPASS", "1")
    assert cache.has(key) is False
    assert cache.load(key) is None


# ── Phase-aware mode (stage=None): the ONE-env-per-job cache ─────────────────
#
# One hook spans every phase a job runs. save derives the stage bucket
# from the call id (``<job>-<phase_value>-NNNN``); has/load scan the
# stage buckets. Pinned mode (stage="...") keeps the old single-bucket
# semantics for ad-hoc/test callers.


def _phase_call(phase_value: str, messages):
    # The kernel's call-id shape: {job_perma_id}-{phase.value}-{count:04d}.
    return LlmCall(f"job-uuid-1234-{phase_value}-0001", messages, 0, "", None, None)


def test_phase_aware_save_buckets_by_calling_phase(tmp_path):
    cache = KernelDiskCache()
    resp = LlmResponse(LlmStatus.OK, "answer", None, 1, 1, 0, 0, None, 0.0)
    cache.save("k-pat", _phase_call("patterns", [{"role": "user", "content": "p"}]), resp)
    cache.save("k-ext", _phase_call("extraction_llm", [{"role": "user", "content": "e"}]), resp)

    from engine.llm_cache import cache_entry_id
    assert (tmp_path / "patterns" / f"{cache_entry_id('k-pat')}.json").exists()
    # extraction_llm buckets under the "extract" stage alias — the same
    # bucket build_stage_env's pinned hook used, so pre-existing entries
    # and the run-details Copy/Delete-cache buttons keep working.
    assert (tmp_path / "extract" / f"{cache_entry_id('k-ext')}.json").exists()


def test_phase_aware_load_finds_entries_across_stage_buckets():
    cache = KernelDiskCache()
    resp = LlmResponse(LlmStatus.OK, "cached", None, 1, 1, 0, 0, None, 0.0)
    cache.save("k-x", _phase_call("insights", [{"role": "user", "content": "i"}]), resp)

    assert cache.has("k-x") is True
    loaded = cache.load("k-x")
    assert loaded is not None
    assert loaded[1].payload == "cached"


def test_phase_aware_reads_entries_written_by_a_pinned_hook():
    # Migration compat: entries saved by the old per-stage pinned hooks
    # must stay visible to the phase-aware hook (same buckets, same ids).
    pinned = KernelDiskCache(stage="entities")
    resp = LlmResponse(LlmStatus.OK, "old-entry", None, 1, 1, 0, 0, None, 0.0)
    pinned.save("k-old", _call([{"role": "user", "content": "o"}]), resp)

    aware = KernelDiskCache()
    assert aware.has("k-old") is True
    assert aware.load("k-old")[1].payload == "old-entry"


def test_phase_aware_unparseable_call_id_falls_back_to_unknown(tmp_path):
    cache = KernelDiskCache()
    resp = LlmResponse(LlmStatus.OK, "answer", None, 1, 1, 0, 0, None, 0.0)
    cache.save("k-adhoc", _call([{"role": "user", "content": "a"}]), resp)  # id "c"

    from engine.llm_cache import cache_entry_id
    assert (tmp_path / "_unknown" / f"{cache_entry_id('k-adhoc')}.json").exists()
    assert cache.load("k-adhoc")[1].payload == "answer"


def test_pinned_mode_stays_bucket_isolated():
    # The pre-existing contract for pinned hooks is unchanged: a key saved
    # under one pinned stage is invisible to a hook pinned to another.
    resp = LlmResponse(LlmStatus.OK, "iso", None, 1, 1, 0, 0, None, 0.0)
    KernelDiskCache(stage="extract").save("k-iso", _call([{"role": "user", "content": "x"}]), resp)
    assert KernelDiskCache(stage="patterns").has("k-iso") is False
