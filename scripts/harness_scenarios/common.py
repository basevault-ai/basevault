"""Shared steps for app-harness scenarios (see scripts/app_harness.py).

Every scenario runs against the REAL data folder and declares the write
classes it needs; it fails rather than changing anything else.
"""

from __future__ import annotations

import argparse
import sys
from typing import List
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app_harness import Harness, HarnessError  # noqa: E402,F401  (re-exported)

Q = '[data-testid="chatbot-helper-q"]'
A = '[data-testid="chatbot-helper-a"]'
# Any of these appearing after a send shows the app dispatched the question
# (true even with no working model: the error surface counts).
DISPATCHED = ", ".join(f'[data-testid="chatbot-helper-{t}"]' for t in ("thinking", "retrieving", "a", "error"))


def parser(doc: str) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=doc)
    # The single switch for answer-rendered assertions. Off until working
    # model ids land; nothing else in a scenario changes when it flips.
    ap.add_argument("--expect-answer", action="store_true",
                    help="also require a rendered, non-error answer (needs a working model)")
    ap.add_argument("--keep", action="store_true", help="leave the app running at the end")
    ap.add_argument("--home", help="run against this HOME instead of the real one (isolated fixture)")
    return ap


def open_chat(h: Harness) -> None:
    """Make sure the chat panel is open (it can be collapsed to a pill)."""
    if not h.count('[data-testid="chatbot-helper-panel"]'):
        h.click('[data-testid="chatbot-helper-pill"]')
    h.wait(selector='[data-testid="chatbot-helper-input"]', timeout=15)


TURN = ".chatbot-helper-turn"
CHIP = ".chatbot-helper-suggestion"
NEW = '[data-testid="chatbot-helper-threadnew"]'


def conversation_settled(h: Harness) -> bool:
    """The open conversation has loaded: "+ New" is enabled (the app disables
    it while a conversation loads or switches) and the transcript shows
    either turns or the suggested questions."""
    try:
        if h.query(NEW).get("disabled"):
            return False
    except HarnessError as e:
        if "no visible element" not in str(e):
            raise
        # older builds keep "+ New" inside the conversation picker
    return h.count(TURN) > 0 or h.count(CHIP) > 0


def ensure_empty_conversation_with_chips(h: Harness, timeout: float = 60) -> None:
    """Wait for the conversation to settle; if it already has turns, start a
    new one; then wait for the suggested questions."""
    h.wait_for(lambda: conversation_settled(h), "the conversation to load", timeout)
    if h.count(TURN) > 0:
        try:
            h.click(NEW)
        except HarnessError as e:
            if "no visible element" not in str(e):
                raise
            h.click('[data-testid="chatbot-helper-threadtoggle"]')  # older builds
            h.click(NEW)
        h.wait_for(lambda: conversation_settled(h) and h.count(TURN) == 0, "a new, empty conversation", timeout)
    h.wait_for(lambda: h.count(CHIP) > 0, "the suggested questions", timeout)


def turn_ids(h: Harness) -> List[str]:
    """Ids of the conversation turns on screen, in order."""
    return [t for t in h.attrs(TURN, "data-turn-id") if t]


def _in_turn(turn_id: str, selector: str) -> str:
    scope = f'{TURN}[data-turn-id="{turn_id.replace(chr(92), "").replace(chr(34), "")}"]'
    return ", ".join(f"{scope} {part.strip()}" for part in selector.split(","))


def assert_question_sent(h: Harness, question: str, expect_answer: bool, before: List[str],
                         timeout: float = 30, answer_timeout: float = 180) -> str:
    """A NEW turn appeared after `before` (the turn ids captured just before
    sending), it holds `question`, and the app dispatched it. With
    `expect_answer`, THAT turn's answer finished with text and THAT turn shows
    no error. Every check is scoped to the new turn, so neither an earlier
    run's turn nor an earlier error can decide the result. Returns its id."""
    known = set(before)
    fresh = h.wait_for(lambda: [t for t in turn_ids(h) if t not in known], "a new conversation turn", timeout)
    tid = fresh[-1]
    asked = [t.strip() for t in h.texts(_in_turn(tid, Q))]
    if asked != [question]:
        raise HarnessError(f"the new turn asks {asked!r}, expected {question!r}")
    h.wait_for(lambda: h.count(_in_turn(tid, DISPATCHED)) > 0, "the new turn to be dispatched", timeout)
    if expect_answer:
        # Finished, not just started: streaming is over (no stop button)
        # and this turn's answer has text.
        h.wait_for(lambda: h.count('[data-testid="chatbot-helper-stop"]') == 0
                   and any(t.strip() for t in h.texts(_in_turn(tid, A))), "the new turn's finished answer",
                   answer_timeout)
        err = h.text(_in_turn(tid, '[data-testid="chatbot-helper-error"]'))
        if err:
            raise HarnessError(f"the new turn shows an error: {err[:300]}")
    return tid


def run(fn, allow, doc: str, a: argparse.Namespace = None) -> int:
    a = a or parser(doc).parse_args()
    try:
        h = Harness.start(allow=allow, home=a.home)
    except HarnessError as e:
        print(f"NOT RUN: {e}", file=sys.stderr)
        return 2
    ok = False
    try:
        fn(h, a)
        h.finish_steps()
        ok = True
    except HarnessError as e:
        print(f"FAIL: {e}", file=sys.stderr)
        try:
            print(f"failure screenshot (local only): {h.snap('failure')}", file=sys.stderr)
        except HarnessError:
            pass
    finally:
        if not a.keep:
            h.stop()
    if ok:
        try:
            h.raise_late_failures()  # found while stopping
        except HarnessError as e:
            print(f"FAIL: {e}", file=sys.stderr)
            ok = False
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1
