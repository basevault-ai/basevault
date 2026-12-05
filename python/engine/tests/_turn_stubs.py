"""Shared stubs for chatbot turn-loop tests: a minimal
``CompletionResult`` factory and a scripted ``tracked_complete`` that
replays a fixed reply sequence."""
from __future__ import annotations

from engine.llm_log import CompletionResult


def completion(content: str) -> CompletionResult:
    return CompletionResult(
        content=content, call_id=None, cache_key=None, cached=False,
        finish_reason="stop", model="m", mode="tinfoil",
        prompt_tokens=3, completion_tokens=2, reasoning_tokens=0,
        reasoning_tokens_source=None, content_tokens=2, ttft_ms=1,
        ttfr_ms=1, last_token_ms=1, max_tokens_reserved=64,
    )


def scripted_complete(replies: list[str]):
    """Sequentially returns the next reply on each call. No on_chunk
    fired — the gate's non-streamed fallback covers UI emission, which
    isn't what the turn tests are measuring."""
    seq = iter(replies)

    def _complete(messages, **kwargs):
        return completion(next(seq))

    return _complete
