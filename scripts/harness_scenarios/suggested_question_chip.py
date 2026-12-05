#!/usr/bin/env python3
"""Scenario: readiness beat + suggested-question chip sends the question.

Expected to pass ONLY on a build that contains the first-file UX work
(readiness beat and suggested-question chips); on main the beat never
appears and the scenario fails at that wait.

WRITES TO THE VAULT (declared: chat): sends the chip's question; if the open
conversation already has turns, first starts a new one (chips only render on
an empty conversation).

    scripts/harness_scenarios/suggested_question_chip.py [--expect-answer]
"""

from __future__ import annotations

from common import CHIP, Harness, assert_question_sent, ensure_empty_conversation_with_chips, open_chat, run, turn_ids


def scenario(h: Harness, a) -> None:
    open_chat(h)
    ensure_empty_conversation_with_chips(h)
    h.wait(selector='[data-testid="chatbot-helper-beat-full"]', timeout=60)
    h.wait(selector=CHIP, timeout=30)
    h.snap("chips")
    question = h.query(CHIP, nth=0)["text"].strip()
    before = turn_ids(h)
    h.click(CHIP, nth=0)
    assert_question_sent(h, question, a.expect_answer, before)
    h.wait_for(lambda: h.count('[data-testid="chatbot-helper-suggestions"]') == 0, "suggestions to disappear", 15)
    h.snap("chip-sent")


if __name__ == "__main__":
    raise SystemExit(run(scenario, allow={"chat"}, doc=__doc__))
