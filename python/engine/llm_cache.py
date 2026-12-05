"""
THE disk cache for LLM calls — one module, one keyspace convention.

``KernelDiskCache`` is the kernel ``CachingHook``: the kernel computes
the key (``BoundExecutionEnv._cache_key``: model + thinking +
max_tokens + sha256(messages)) and gates writes by
``RetryPolicy.cache_policy``; this module persists/replays the response
and accounts hits/misses/stores. Entries live under
``~/.basevault/cache/<stage>/<sha256>.json`` (override root via
``BASEVAULT_LLM_CACHE_DIR``), carry a 30-day TTL, and honor the
``BASEVAULT_LLM_CACHE_BYPASS=1`` act-as-if-no-cache switch. The hook
round-trips str payloads (chat / synthesis). Embeddings are cached one
record at a time instead (``load_embedding`` / ``save_embedding``): a batch's
kernel key hashes every text in it, so one changed record would miss the
whole batch.

Only the response is stored, never the prompt: the key already encodes
the messages, and prompt bytes are captured by the dev-tab / failure
payload paths when needed — cache files stay shareable-safe.

Hit/miss accounting is module-global, thread-safe, reset by
`reset_cache_stats()` at run start; the runner reads `get_cache_stats()`
at run end into the llm-stats.json rollup. ``bust`` removes an entry
whose stored response later proved unusable (parse_error hygiene).
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from typing import override

from kernel.abstractions import CachingHook, LlmCall, LlmResponse
from kernel.enums import LlmStatus
from pathlib import Path


# Issue #190: every cache entry has a 30-day TTL. Lookup checks the
# entry's `computed_at` timestamp; if `now > computed_at + CACHE_TTL_S`,
# the lookup treats the entry as a miss AND deletes the file so the
# eviction is permanent (the next miss → store cycle replaces it with
# a fresh entry). Pre-#190 the cache had no TTL and entries persisted
# indefinitely — fine for short-lived dev runs, problematic for
# long-running setups where a model's output drifts over months.
CACHE_TTL_S: int = 30 * 24 * 3600  # 30 days


# ── Configuration ────────────────────────────────────────────────────────────

def _cache_root() -> Path:
    override = os.environ.get("BASEVAULT_LLM_CACHE_DIR")
    if override:
        return Path(override).expanduser()
    return Path.home() / ".basevault" / "cache"


def cache_bypass_enabled() -> bool:
    raw = os.environ.get("BASEVAULT_LLM_CACHE_BYPASS", "").strip().lower()
    return raw in {"1", "true", "yes", "on"}




# ── Hash key ─────────────────────────────────────────────────────────────────



def _cache_path(stage: str | None, key: str) -> Path:
    # Bucket by stage for human navigability and to make per-stage
    # invalidation a `rm -rf <stage>/` away. `<unknown>` covers ad-hoc
    # / test calls that didn't go through llm_log.set_stage(...).
    bucket = stage if stage else "_unknown"
    # Defensive: stage names are internal, but keep the directory
    # component shell-safe.
    safe_bucket = "".join(c if c.isalnum() or c in ("-", "_") else "_"
                          for c in bucket)
    return _cache_root() / safe_bucket / f"{key}.json"


# ── Embeddings: one entry per record ────────────────────────────────────────

EMBED_BUCKET = "embeddings"


def _embedding_path(model: str, text: str) -> Path:
    key = hashlib.sha256(f"embed-record\0{model}\0{text}".encode()).hexdigest()
    return _cache_root() / EMBED_BUCKET / f"record-{key}.json"


def load_embedding(model: str, text: str) -> list[float] | None:
    """The cached vector of exactly ``text`` under ``model`` (the model
    spec's provider::model name), or None. Honors bypass and the TTL."""
    if cache_bypass_enabled():
        return None
    p = _embedding_path(model, text)
    try:
        rec = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        _record(_misses, EMBED_BUCKET)
        return None
    at = rec.get("computed_at") if isinstance(rec, dict) else None
    vector = rec.get("vector") if isinstance(rec, dict) else None
    if not isinstance(at, (int, float)) or time.time() - at > CACHE_TTL_S:
        try:
            p.unlink()
        except OSError:
            pass
        _record(_misses, EMBED_BUCKET)
        return None
    if not (isinstance(vector, list) and vector):
        _record(_misses, EMBED_BUCKET)
        return None
    _record(_hits, EMBED_BUCKET)
    return vector


def save_embedding(model: str, text: str, vector: list[float]) -> None:
    """Cache the vector of exactly ``text`` (the text that was sent)."""
    if cache_bypass_enabled() or not vector:
        return
    p = _embedding_path(model, text)
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"model": model, "vector": list(vector),
                                 "computed_at": time.time()}),
                     encoding="utf-8")
        _record(_stores, EMBED_BUCKET)
    except OSError:
        pass  # best-effort, like every cache write


# ── Hit/miss counters ────────────────────────────────────────────────────────

_stats_lock = threading.Lock()
_hits: dict[str, int] = {}
_misses: dict[str, int] = {}
_stores: dict[str, int] = {}


def reset_cache_stats() -> None:
    with _stats_lock:
        _hits.clear()
        _misses.clear()
        _stores.clear()


def get_cache_stats() -> dict:
    with _stats_lock:
        hits = dict(_hits)
        misses = dict(_misses)
        stores = dict(_stores)
    by_stage = {}
    all_stages = set(hits) | set(misses) | set(stores)
    for stage in all_stages:
        by_stage[stage] = {
            "hits": hits.get(stage, 0),
            "misses": misses.get(stage, 0),
            "stores": stores.get(stage, 0),
        }
    return {
        "hits": sum(hits.values()),
        "misses": sum(misses.values()),
        "stores": sum(stores.values()),
        "by_stage": by_stage,
        "bypass": cache_bypass_enabled(),
    }


def _record(counter: dict[str, int], stage: str | None) -> None:
    bucket = stage if stage else "_unknown"
    with _stats_lock:
        counter[bucket] = counter.get(bucket, 0) + 1


# ── Lookup / store ───────────────────────────────────────────────────────────



def bust(stage: str | None, cache_key: str) -> bool:
    """Remove a cache entry. Used by stage parsers when a previously
    stored response turns out to be unusable (parse_error). Returns
    True if a file was removed, False otherwise (already absent, missing
    key, IO error). Best-effort; never raises.

    Issue #190 cache hygiene: combined with the success-only gates in
    `complete()`, `bust` lets the parse_error code path in stage code
    keep the cache free of model outputs that look fine on the wire but
    don't survive parsing. Without this the next run of an identical
    prompt would short-circuit on the bad cache entry."""
    if not cache_key:
        return False
    p = _cache_path(stage, cache_key)
    try:
        if p.exists():
            p.unlink()
            return True
    except OSError:
        pass
    return False


# ── Embedding cache (per-input) ──────────────────────────────────────────────
#
# Chat-side cache keys on the full (messages, model, temperature, kwargs)
# payload — one call's worth of bytes. Embeddings are different: one wire
# call carries N independent inputs, each independently embeddable. Caching
# per-batch would miss every time the batch composition shifts; caching
# per-input means an identical record's vector is reused across runs
# (extraction is deterministic, so the same fact text → same embed input
# → same vector).
#
# Same storage primitives, same TTL, same bypass env var; only the key
# shape and bucket differ.

# ═══ The kernel caching hook ═════════════════════════════════════════════════


def cache_entry_id(kernel_key: str) -> str:
    """sha256-hex of the kernel cache key — the on-disk filename AND the
    per-call record's ``cache_key`` column. Single source so the cache file
    and the run-details Copy/Delete-cache buttons agree."""
    return hashlib.sha256(kernel_key.encode("utf-8")).hexdigest()


def _safe_bucket_name(bucket: str) -> str:
    return "".join(
        c if c.isalnum() or c in ("-", "_") else "_" for c in bucket
    )


def _stage_buckets() -> list[str]:
    """Every stage bucket a phase-aware hook may have written to, in
    PhaseName order, plus the ad-hoc fallback."""
    from kernel.enums import PhaseName
    from engine.llm_log import stage_label

    buckets: list[str] = []
    for pn in PhaseName:
        b = _safe_bucket_name(stage_label(pn))
        if b not in buckets:
            buckets.append(b)
    buckets.append("_unknown")
    return buckets


class KernelDiskCache(CachingHook):
    def __init__(self, stage: str | None = None):
        # ``stage`` given: pinned single-bucket mode (ad-hoc / test callers).
        # ``stage=None``: phase-aware — the ONE per-job env registers one
        # hook spanning all its phases; ``save`` derives the bucket from the
        # call id (which embeds the phase name: ``<job>-<phase>-NNNN``),
        # ``has``/``load`` scan the stage buckets for the key. Keys are
        # model+thinking+max_tokens+sha256(messages), so cross-stage key
        # collisions do not occur in practice; the per-stage layout (and the
        # run-details Copy/Delete-cache buttons keyed on it) is preserved.
        self._pinned = _safe_bucket_name(stage) if stage else None

    def _bucket_for_call(self, call: LlmCall | None) -> str:
        if self._pinned:
            return self._pinned
        try:
            phase_value = call.id.rsplit("-", 2)[1]
            from kernel.enums import PhaseName
            from engine.llm_log import stage_label

            return _safe_bucket_name(stage_label(PhaseName(phase_value)))
        except Exception:
            return "_unknown"

    def _path_in(self, bucket: str, key: str) -> Path:
        # Store under <cache_root>/<stage>/<entry_id>.json — the SAME layout
        # llm_cache._cache_path uses (no "kernel/" subdir) so the run-details
        # Copy/Delete-cache buttons work: they call read_llm_cache_entry /
        # bust_llm_cache_entry(stage, cache_key) which compute exactly this
        # path, and the per-call record's cache_key == entry_id (set by the
        # telemetry hook). Coexists with legacy entries — different key
        # derivations never collide as sha256 filenames.
        return _cache_root() / bucket / f"{cache_entry_id(key)}.json"

    def _find(self, key: str) -> tuple[Path, str] | None:
        """The entry's (path, bucket): the pinned bucket, or the first
        stage bucket holding the key in phase-aware mode."""
        buckets = [self._pinned] if self._pinned else _stage_buckets()
        eid_name = f"{cache_entry_id(key)}.json"
        for bucket in buckets:
            p = _cache_root() / bucket / eid_name
            if p.exists():
                return p, bucket
        return None

    @override
    def has(self, key: str) -> bool:
        # Cheap existence check (no deserialize) — CombinedSpec dispatch uses
        # it to prefer a constituent model that already has a cached entry.
        if cache_bypass_enabled():
            return False
        return self._find(key) is not None

    @override
    def load(self, key: str) -> tuple[LlmCall, LlmResponse] | None:
        miss_bucket = self._pinned or "_unknown"
        if cache_bypass_enabled():
            _record(_misses, miss_bucket)
            return None
        found = self._find(key)
        if found is None:
            # Phase-aware misses can't name their stage (load only gets the
            # key); per-stage cache attribution stays authoritative in
            # llm-calls.jsonl (the telemetry hook's cached column).
            _record(_misses, miss_bucket)
            return None
        p, hit_bucket = found
        try:
            rec = json.loads(p.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, ValueError, OSError):
            _record(_misses, hit_bucket)
            return None
        computed_at = rec.get("computed_at")
        if isinstance(computed_at, (int, float)):
            if (time.time() - computed_at) > CACHE_TTL_S:
                try:
                    p.unlink()
                except OSError:
                    pass
                _record(_misses, hit_bucket)
                return None
        payload = rec.get("payload")
        status_name = rec.get("status")
        # Only str payloads (chat / synthesis content) are served. A batch's
        # vectors (entries written before embeddings were cached per record)
        # are a miss: the phase answers each record from its own entry.
        if not isinstance(payload, str):
            _record(_misses, hit_bucket)
            return None
        try:
            status = LlmStatus[status_name]
        except (KeyError, TypeError):
            return None
        response = LlmResponse(
            status,
            payload,
            None,
            int(rec.get("prompt_tokens") or 0),
            int(rec.get("completion_tokens") or 0),
            int(rec.get("reasoning_tokens") or 0), 0,
            None,
            0.0,
        )
        # The call (messages) is intentionally NOT stored: the prompt is
        # captured by other mechanisms (dev prompt logging / payload
        # capture) and the cache KEY already encodes the messages (the
        # kernel hashes call.messages into it), so a stored copy is
        # redundant. Return a None call — the kernel replays the response
        # against the LIVE call and skips the messages-equality assertion
        # when cached_call is None (BoundExecutionEnv: ``if cached_call``).
        _record(_hits, hit_bucket)
        return None, response

    @override
    def save(self, key: str, call: LlmCall, response: LlmResponse) -> None:
        # Bypass means "act as if the cache doesn't exist" — never "still
        # seed it for next time" — so writes are skipped too. (The
        # legacy store() honored this; the hook originally didn't, so a
        # bypass run could silently overwrite entries.)
        if cache_bypass_enabled():
            return
        # Cache successful str payloads (chat / synthesis content). A batched
        # embedding's vectors are not cached here: the embeddings phase caches
        # each record's (``save_embedding``), so they are never stored twice.
        # The kernel already gates this call by cache_policy; guard against
        # empty payloads.
        if not isinstance(response.payload, str) or not response.payload:
            return
        if response.status is None:
            return
        bucket = self._bucket_for_call(call)
        p = self._path_in(bucket, key)
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(
                json.dumps(
                    {
                        # The call (messages / max_tokens) is intentionally NOT
                        # stored — mirroring legacy llm_cache, the prompt is
                        # captured elsewhere (dev prompt logging / payload
                        # capture) and the cache key already encodes it. Persist
                        # only the response; load returns a None call.
                        "kernel_key": key,
                        "status": response.status.name,
                        "payload": response.payload,
                        # `response` mirrors the legacy llm_cache shape so the
                        # run-details "Copy cache payload" button (which reads
                        # this field) works on kernel entries too. Only string
                        # content is copyable; a vector payload has no text form.
                        "response": (
                            response.payload
                            if isinstance(response.payload, str)
                            else None
                        ),
                        "prompt_tokens": response.prompt_tokens,
                        "completion_tokens": response.completion_tokens,
                        "reasoning_tokens": response.reasoning_tokens,
                        "computed_at": time.time(),
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            _record(_stores, bucket)
        except OSError:
            pass  # cache write is best-effort; never break the call
