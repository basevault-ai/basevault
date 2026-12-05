"""Unit tests for THE disk cache (engine/llm_cache.py).

Covers the kernel ``CachingHook`` (``KernelDiskCache``) plus the shared
plumbing every entry rides on: bypass switch, TTL eviction, per-stage
bucketing, corrupt-entry handling, hit/miss/store accounting, and
``bust``. Round-trip shape tests (str + embedding payloads, ``has()``)
live in test_llm_cache_hook.py.
"""
from __future__ import annotations

import json
import time

import pytest

from engine import llm_cache
from engine.llm_cache import KernelDiskCache, cache_entry_id
from kernel.abstractions import LlmResponse
from kernel.enums import LlmStatus


@pytest.fixture(autouse=True)
def _fresh_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("BASEVAULT_LLM_CACHE_DIR", str(tmp_path))
    monkeypatch.delenv("BASEVAULT_LLM_CACHE_BYPASS", raising=False)
    llm_cache.reset_cache_stats()
    yield tmp_path
    llm_cache.reset_cache_stats()


def _resp(payload="cached-response") -> LlmResponse:
    return LlmResponse(LlmStatus.OK, payload, None, 10, 42, 0, 0, 0.01, 1.0)


def test_save_load_round_trip_and_stats():
    cache = KernelDiskCache(stage="extract")
    assert cache.load("key-1") is None            # miss
    cache.save("key-1", None, _resp())
    hit = cache.load("key-1")                     # hit
    assert hit is not None
    call, response = hit
    assert call is None                           # prompt never stored
    assert response.payload == "cached-response"
    stats = llm_cache.get_cache_stats()
    assert stats["hits"] == 1
    assert stats["misses"] == 1
    assert stats["stores"] == 1
    assert stats["by_stage"]["extract"] == {"hits": 1, "misses": 1, "stores": 1}


def test_per_stage_isolation(tmp_path):
    """Same key bytes in two stages bucket separately on disk — the
    file path includes the stage, keeping per-stage invalidation
    (rm -rf cache/<stage>/) viable without leaking across stages."""
    KernelDiskCache(stage="extract").save("shared-key", None, _resp())
    assert KernelDiskCache(stage="patterns").load("shared-key") is None
    assert (tmp_path / "extract").exists()
    assert not (tmp_path / "patterns" / f"{cache_entry_id('shared-key')}.json").exists()


def test_bypass_env_var_routes_around_disk(monkeypatch):
    cache = KernelDiskCache(stage="extract")
    cache.save("key-b", None, _resp())
    assert cache.load("key-b") is not None

    monkeypatch.setenv("BASEVAULT_LLM_CACHE_BYPASS", "1")
    assert llm_cache.cache_bypass_enabled() is True
    assert cache.load("key-b") is None            # act as if no cache
    assert cache.has("key-b") is False
    cache.save("key-b", None, _resp("should-not-write"))

    monkeypatch.delenv("BASEVAULT_LLM_CACHE_BYPASS")
    hit = cache.load("key-b")
    # Original entry untouched; bypass-mode save didn't overwrite.
    assert hit is not None and hit[1].payload == "cached-response"


def test_bypass_truthiness_variants(monkeypatch):
    for val in ("1", "true", "TRUE", "yes", "on"):
        monkeypatch.setenv("BASEVAULT_LLM_CACHE_BYPASS", val)
        assert llm_cache.cache_bypass_enabled() is True, val
    for val in ("0", "false", "off", "no", ""):
        monkeypatch.setenv("BASEVAULT_LLM_CACHE_BYPASS", val)
        assert llm_cache.cache_bypass_enabled() is False, val


def test_corrupt_cache_file_is_treated_as_miss(tmp_path):
    cache = KernelDiskCache(stage="extract")
    cache.save("key-c", None, _resp())
    entry = tmp_path / "extract" / f"{cache_entry_id('key-c')}.json"
    assert entry.exists()
    entry.write_text("not valid json", encoding="utf-8")
    assert cache.load("key-c") is None
    assert llm_cache.get_cache_stats()["misses"] >= 1


def test_ttl_expired_entry_is_evicted(tmp_path):
    cache = KernelDiskCache(stage="extract")
    cache.save("key-t", None, _resp())
    entry = tmp_path / "extract" / f"{cache_entry_id('key-t')}.json"
    rec = json.loads(entry.read_text(encoding="utf-8"))
    rec["computed_at"] = time.time() - (llm_cache.CACHE_TTL_S + 60)
    entry.write_text(json.dumps(rec), encoding="utf-8")
    assert cache.load("key-t") is None            # expired → miss
    assert not entry.exists()                     # and evicted from disk


def test_bust_removes_hook_entry():
    """`bust(stage, cache_key)` operates on the per-call record's
    cache_key column — which is `cache_entry_id(kernel_key)`, the
    on-disk filename. Parse-error hygiene: a stored response that
    doesn't survive parsing must not short-circuit the next run."""
    cache = KernelDiskCache(stage="extract")
    cache.save("key-x", None, _resp())
    assert llm_cache.bust("extract", cache_entry_id("key-x")) is True
    assert cache.load("key-x") is None
    assert llm_cache.bust("extract", cache_entry_id("key-x")) is False  # idempotent
    assert llm_cache.bust("extract", "") is False


def test_reset_cache_stats_clears_counters():
    cache = KernelDiskCache(stage="extract")
    cache.load("nope")
    cache.save("key-r", None, _resp())
    assert llm_cache.get_cache_stats()["misses"] >= 1
    llm_cache.reset_cache_stats()
    stats = llm_cache.get_cache_stats()
    assert stats == {
        "hits": 0, "misses": 0, "stores": 0,
        "by_stage": {}, "bypass": False,
    }
