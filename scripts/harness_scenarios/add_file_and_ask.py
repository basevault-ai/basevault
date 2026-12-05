#!/usr/bin/env python3
"""Scenario: add a synthetic file, see it in the vault tree, ask a question.

Runs on main. WRITES TO THE VAULT (declared: files, chat, settings): the
invented note below becomes a vault input and the question a saved
conversation turn; adding a file also persists the inputs list and import
folder to config.json (the settings class). Remove the note and the turn in
the app afterwards if they shouldn't stay.

    scripts/harness_scenarios/add_file_and_ask.py [--expect-answer]
"""

from __future__ import annotations

import time
from pathlib import Path

from common import Harness, assert_question_sent, open_chat, run, turn_ids

# Invented people, org and place — never real data.
NOTE = """# Harbor Street walkthrough

Dana Whitfield walked the Harbor Street warehouse and said the loading dock,
not the floor space, is the bottleneck. Northwind Logistics quoted a
three-week fit-out; Dana asked for a revised quote that separates the dock
work from the racking. Decide by December so a January start still works.
"""
QUESTION = "What did Dana Whitfield ask Northwind Logistics for?"


def scenario(h: Harness, a) -> None:
    # The file must outlive the run (the vault keeps a reference to it), so
    # it lives in the run's local-only folder, not a temp dir.
    note = Path(h.state["run_dir"]) / f"harness-note-{time.strftime('%H%M%S')}.md"
    note.write_text(NOTE)
    h.drop([str(note)])
    h.wait(text=note.stem, timeout=60)  # the file shows up in the vault tree
    h.snap("file-in-tree")
    open_chat(h)
    h.type(QUESTION, into='[data-testid="chatbot-helper-input"]')
    before = turn_ids(h)
    h.press("Enter")
    assert_question_sent(h, QUESTION, a.expect_answer, before)
    h.snap("question-sent")


if __name__ == "__main__":
    raise SystemExit(run(scenario, allow={"files", "chat", "settings"}, doc=__doc__))
