"""Stops a streamed list answer that has started repeating itself.

A model sometimes stops making progress and emits the same item, or a cycle
of items, until its output ceiling — hundreds of thousands of tokens. The
guard reads items as they stream and trips on duplication genuine output
never shows, by two measures:

- The last 20 items (`is_repeating`): few distinct summaries, one quote
  restated, or near-duplicate paraphrases. This catches one item or a short
  cycle within ~10-25 items of the loop starting, but a cycle of 6 or more
  distinct items can run to the ceiling without crossing these lines.
- The whole answer: items that are the third or later appearance of the same
  (summary, quote, occurred_at). The date is part of it because a batch of
  dated entries legitimately repeats a fact's wording on each date. A cycle of p items starting at item s trips at item
  s + 2p + MAX_THIRD_APPEARANCES, whatever p is. The third appearance, not
  the second, because genuine answers sometimes repeat a block of their own
  earlier items once (up to ~90 in a row) and then finish.

Thresholds are calibrated on every logged extract answer: no genuine answer
came near any of them (at most 4 third appearances in one answer), and every
real loop crossed one.

A stopped answer is reported to the kernel as a cap hit with no payload
(`stop_status`, read by the providers), so the kernel's halving ladder
recovers it the way it recovers an answer cut off by max_tokens — just far
earlier — and the looping text never becomes facts or a cache entry, even
where the kernel cannot halve.

Kernel retries reuse a call's stream handler (`Phase.new_call` copies it),
so the guard keeps per-attempt state: `StreamGuardHook` tells it which
attempt is streaming.
"""
from __future__ import annotations

import json
import re
from collections import deque
from typing import Any, Callable

from kernel.abstractions import LlmCall, LlmHook, LlmResponse
from kernel.enums import LlmStatus, RetryType

WINDOW = 20
MAX_DISTINCT_SUMMARIES = 4     # few distinct summaries: identical items, short cycles
MAX_ONE_QUOTE = 10             # one evidence quote dominates: same fact restated
MAX_NEAR_DUPLICATES = 15       # paraphrases of earlier items
NEAR_DUPLICATE_JACCARD = 0.8   # over character trigrams (script-agnostic)
MAX_THIRD_APPEARANCES = 10     # whole answer: items seen twice before (long cycles)

_WORD = re.compile(r"\w+")
# Structural characters outside strings; inside strings, the end or an escape.
_STRUCT = re.compile(r'[{}\[\]",:]')
_IN_STRING = re.compile(r'["\\]')
# Captured strings (keys, summaries, quotes) are kept up to this many chars;
# a longer value is compared by its prefix.
_MAX_CAPTURE = 8_192


def _decode(raw: str) -> str:
    """A captured JSON string value as text (escapes such as \\uXXXX
    resolved)."""
    try:
        return json.loads(f'"{raw}"')
    except ValueError:
        return raw


def normalize_summary(s: str) -> str:
    """The form two summaries are compared in: case, punctuation and spacing
    ignored, any script."""
    return " ".join(_WORD.findall(s.casefold()))


def _trigrams(s: str) -> frozenset[str]:
    return frozenset(s[i:i + 3] for i in range(max(1, len(s) - 2)))


def is_repeating(window: list[tuple[str, str]]) -> bool:
    """True when a full window of (summary, first evidence quote) items shows
    repetition."""
    if len(window) < WINDOW:
        return False
    summaries = [normalize_summary(s) for s, _ in window]
    if len(set(summaries)) <= MAX_DISTINCT_SUMMARIES:
        return True
    quotes = [normalize_summary(q) for _, q in window if q]
    if quotes and max(quotes.count(q) for q in set(quotes)) >= MAX_ONE_QUOTE:
        return True
    grams = [_trigrams(s) for s in summaries]
    near = sum(
        1 for i in range(1, len(grams))
        if any(len(grams[i] & grams[j]) / max(1, len(grams[i] | grams[j]))
               >= NEAR_DUPLICATE_JACCARD for j in range(i))
    )
    return near >= MAX_NEAR_DUPLICATES


class _Frame:
    """One open JSON container in the scan."""
    __slots__ = ("kind", "role", "key", "expect_key", "index")

    def __init__(self, kind: str, role: str):
        self.kind = kind            # "{" or "["
        self.role = role            # items | item | evidence | quote | other
        self.key: str | None = None
        self.expect_key = kind == "{"
        self.index = 0


class RepeatGuard:
    """A call's ``stream_handler``. When the streaming attempt's answer
    starts repeating it stops that attempt (``skip_call``); the provider then
    reports it as a cap hit (`stop_status`). Every chunk is forwarded to
    ``downstream`` (the telemetry hook's live-progress emitter).

    Items are read with an incremental JSON scan — string, escape and
    container state carried across chunks, each character visited once —
    as the objects directly inside the answer's ``items`` array (or a bare
    top-level array), each with its ``summary`` and first evidence ``text``.
    Text before the first container (a code fence, a preamble) is skipped."""

    def __init__(self, call: LlmCall, execution_env: Any,
                 log: Callable[[str], None] = lambda _m: None):
        self.downstream: Callable[[str], None] | None = None
        self._log = log
        # Until a hook names the streaming attempt, the call it was made for.
        self._call, self._env = call, execution_env
        self._reset()

    def _reset(self) -> None:
        self.tripped = False
        self.items_seen = 0
        self.chars_seen = 0
        self._window: deque[tuple[str, str]] = deque(maxlen=WINDOW)
        self._appearances: dict[tuple[str, str, str], int] = {}
        self._third_appearances = 0
        self._stack: list[_Frame] = []
        self._in_string = self._escape = False
        self._capture: list[str] | None = None   # raw chars of a wanted string
        self._captured = 0
        self._summary: str | None = None         # of the item being read
        self._quote: str | None = None
        self._date: str | None = None

    def begin_attempt(self, call: LlmCall, execution_env: Any) -> None:
        self._call, self._env = call, execution_env
        self._reset()

    def end_attempt(self) -> None:
        # The next attempt's telemetry installs its own emitter.
        self.downstream = None

    def __call__(self, piece: str) -> None:
        self.chars_seen += len(piece)
        if self.downstream is not None:
            self.downstream(piece)
        if not self.tripped:
            self._scan(piece)

    # ── incremental JSON scan ──────────────────────────────────────────

    def _scan(self, piece: str) -> None:
        i, n = 0, len(piece)
        while i < n and not self.tripped:
            if self._in_string:
                if self._escape:
                    self._keep(piece[i])
                    self._escape = False
                    i += 1
                    continue
                m = _IN_STRING.search(piece, i)
                if m is None:
                    self._keep(piece[i:])
                    return
                self._keep(piece[i:m.start()])
                i = m.end()
                if m.group() == "\\":
                    self._keep("\\")
                    self._escape = True
                else:
                    self._in_string = False
                    self._string_done()
                continue
            m = _STRUCT.search(piece, i)
            if m is None:
                return
            i = m.end()
            ch = m.group()
            if not self._stack and ch not in "{[":
                continue                      # before the answer's first container
            if ch == '"':
                self._in_string = True
                self._capture = [] if self._wants_string() else None
                self._captured = 0
            elif ch in "{[":
                self._open(ch)
            elif ch in "}]":
                self._close()
            elif ch == ",":
                top = self._stack[-1]
                if top.kind == "{":
                    top.expect_key, top.key = True, None
                else:
                    top.index += 1

    def _keep(self, chars: str) -> None:
        if self._capture is not None and self._captured < _MAX_CAPTURE:
            chars = chars[:_MAX_CAPTURE - self._captured]
            self._capture.append(chars)
            self._captured += len(chars)

    def _wants_string(self) -> bool:
        top = self._stack[-1]
        if top.kind != "{":
            return False
        if top.expect_key:
            return True
        return ((top.role == "item" and top.key in ("summary", "occurred_at"))
                or (top.role == "quote" and top.key == "text"))

    def _string_done(self) -> None:
        raw = "".join(self._capture) if self._capture is not None else None
        self._capture = None
        top = self._stack[-1]
        if top.kind == "{" and top.expect_key:
            top.key, top.expect_key = (_decode(raw) if raw is not None else ""), False
        elif raw is not None and top.role == "item" and top.key == "summary":
            self._summary = _decode(raw)
        elif raw is not None and top.role == "item" and top.key == "occurred_at":
            self._date = _decode(raw)
        elif raw is not None and top.role == "quote" and self._quote is None:
            self._quote = _decode(raw)

    def _open(self, ch: str) -> None:
        parent = self._stack[-1] if self._stack else None
        if parent is None:
            role = "items" if ch == "[" else "other"
        elif ch == "[" and parent.role == "other" and len(self._stack) == 1 \
                and parent.key == "items":
            role = "items"
        elif ch == "{" and parent.role == "items":
            role = "item"
            self._summary = self._quote = self._date = None
        elif ch == "[" and parent.role == "item" and parent.key == "evidence":
            role = "evidence"
        elif ch == "{" and parent.role == "evidence" and parent.index == 0:
            role = "quote"
        else:
            role = "none"
        self._stack.append(_Frame(ch, role))

    def _close(self) -> None:
        if not self._stack:
            return
        frame = self._stack.pop()
        if frame.role == "item" and self._summary is not None:
            self._window.append((self._summary, self._quote or ""))
            self.items_seen += 1
            key = (normalize_summary(self._summary),
                   normalize_summary(self._quote or ""), (self._date or "").strip())
            seen = self._appearances[key] = self._appearances.get(key, 0) + 1
            if seen >= 3:
                self._third_appearances += 1
            if (self._third_appearances >= MAX_THIRD_APPEARANCES
                    or is_repeating(list(self._window))):
                self._trip()

    def _trip(self) -> None:
        self.tripped = True
        doc_id = getattr(self._call.context, "id", "?")
        self._log(f"  [loop-guard] {doc_id}: answer started repeating; "
                  f"stopped after {self.items_seen} items")
        cm = getattr(self._env, "cancellation_manager", None)
        if cm is not None:
            cm.skip_call(self._call.id)


def stop_status(call: LlmCall) -> LlmStatus | None:
    """For a provider ending a skipped stream: ``CAP_HIT`` when the call's
    repeat guard stopped it (the provider then returns no payload, and the
    kernel halves it as an over-long answer), None for any other skip (a
    user's skip stays SKIPPED)."""
    guard = call.stream_handler
    if isinstance(guard, RepeatGuard) and guard.tripped:
        return LlmStatus.CAP_HIT
    return None


class StreamGuardHook(LlmHook):
    """Tells a call's `RepeatGuard` which attempt is streaming."""

    def hook_llm_queued(self, call: LlmCall, execution_env: Any) -> None:
        pass

    def hook_llm_started(self, call: LlmCall, execution_env: Any) -> None:
        if isinstance(call.stream_handler, RepeatGuard):
            call.stream_handler.begin_attempt(call, execution_env)

    def hook_llm_completed(self, call: LlmCall, execution_env: Any,
                           response: LlmResponse, retry: RetryType,
                           from_cache: bool, should_cache: bool) -> None:
        if isinstance(call.stream_handler, RepeatGuard):
            call.stream_handler.end_attempt()
