"""The engine's item numbers against the shared fixture the app's page
ordering is also held to (src/itemNumbers.test.jsx reads the same
files and expected.json; src-tauri's run_read tests read its fact rows).
"""
from __future__ import annotations

import json
from pathlib import Path

from engine import item_numbers as N

FIXTURE = Path(__file__).parent / "fixtures" / "item_numbers"
EXPECTED = json.loads((FIXTURE / "expected.json").read_text())


def test_facts_files_yield_the_rows_the_app_reads():
    facts_dir = FIXTURE / "stages" / "03-extraction" / "facts"
    rows = {p.stem: [r.get("id") for r in N._jsonl(p)] for p in sorted(facts_dir.glob("*.jsonl"))}
    assert rows == EXPECTED["fact_rows"]


def test_numbers_match_the_page_order():
    got = N.item_numbers(FIXTURE / "stages")
    assert sorted([k, t, i, n] for (k, t, i), n in got.items()) == sorted(EXPECTED["numbers"])


def test_missing_stages_number_nothing(tmp_path):
    assert N.item_numbers(tmp_path / "stages") == {}


def test_labels_read_as_the_app_writes_them():
    # The app's titleCaseSlug: underscores to spaces, hyphens kept.
    assert N.title_case_slug("mental_health") == "Mental Health"
    assert N.title_case_slug("cross-domain") == "Cross-Domain"
    assert N.item_label("fact", "mental_health", 12) == "Mental Health fact 12"
    assert N.item_label("pattern", "work", 2) == "Work pattern 2"
    assert N.item_label("insight", "", 5) == "Insight 5"
    assert N.item_label("action", "", 3) == "Action 3"
    assert N.item_label("chunk", "", 1) is None


def test_typed_references_resolve_to_kind_topic_and_number():
    assert N.parse_item_ref("insight 5") == (("insight",), "", 5)
    assert N.parse_item_ref("Insights 5") == (("insight",), "", 5)
    assert N.parse_item_ref("critical insight 2") == (("insight",), "", 2)
    assert N.parse_item_ref("Action #3") == (("action",), "", 3)
    assert N.parse_item_ref("Finance fact 12") == (("fact",), "finance", 12)
    assert N.parse_item_ref("Mental Health pattern 2") == (("pattern",), "mental_health", 2)
    # A topic and a number: that topic's fact or pattern with the number.
    assert N.parse_item_ref("finance 12") == (("fact", "pattern"), "finance", 12)
    assert N.parse_item_ref("fact 4") == (("fact",), "", 4)
    assert N.parse_item_ref("Insight 999999") == (("insight",), "", 999999)
    # Only a plain decimal a page could show: no other digits, no
    # number too long for one.
    for bad in ("insight", "12", "#4", "action 0", "finance twelve", "",
                "Health fact \u00b2", "Insight \u0663", "Insight 9223372036854775808",
                "Insight 1000000", "Insight -3", "Insight 4.0"):
        assert N.parse_item_ref(bad) is None, bad
