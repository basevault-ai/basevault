"""
Fixtures for ingestor tests.

Run pytest from the repo root:
    pytest python/engine/tests/
"""
import pytest


# ── Issue #264: helper for fakes that return a string ───────────────────────
# Pre-#264 fakes returned `str`; post-#264 the wrapper expects a
# `CompletionResult`. `_wrap` lets a fake stay terse while paying for
# the new return contract: `return _wrap(json.dumps(...), **kwargs)`.
# Threads `_call_id` from the wrapper-supplied kwargs back so callers
# reading `result.call_id` see the rec id the wrapper just begun.
from engine.llm_log import CompletionResult as _CR


def _wrap(content: str, **kwargs) -> _CR:
    cid = kwargs.get("_call_id")
    return _CR(
        content=content, call_id=cid,
        cache_key=f"k-{cid}" if cid else None, cached=False,
        finish_reason="stop", model="m", mode="test",
        prompt_tokens=10, completion_tokens=20,
        reasoning_tokens=0, reasoning_tokens_source=None,
        content_tokens=20, ttft_ms=5, ttfr_ms=None,
        last_token_ms=5, max_tokens_reserved=4096,
    )


@pytest.fixture
def wrap_completion():
    """Expose `_wrap` as a fixture for tests that prefer the
    fixture style. Tests can also import `_wrap` directly via
    `from .conftest import _wrap`."""
    return _wrap




# ── Raw content samples ────────────────────────────────────────────────────────



# ── File fixtures ──────────────────────────────────────────────────────────────





