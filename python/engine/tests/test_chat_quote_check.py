"""Unit tests for the inexact-quote check on a finished chat answer."""
from __future__ import annotations

import unicodedata

from engine.chat_quote_check import MIN_QUOTE_WORDS, inexact_quotes
from engine.chatbot import build_resources, resources_for_emit
from engine.rag_vector_store import StoredRecord
from engine.retrieval import RetrievedRecord

SOURCE = (
    "When things get hard, embodiment is the first sacrifice. Sleep and "
    "movement are the first to go, and I stop noticing my body at all."
)
NOON = "The meeting starts at noon in the north room."


def _marks(answer: str, bodies: list[str]) -> dict[int, list[int]]:
    return {
        n: [m["at"] for m in marks]
        for n, marks in inexact_quotes(answer, bodies).items()
    }


# ── what counts as exact ─────────────────────────────────────────────────


def test_word_for_word_quote_is_exact():
    answer = 'You wrote "sleep and movement are the first to go" [1].'
    assert inexact_quotes(answer, [SOURCE]) == {}


def test_punctuation_case_quote_marks_and_spacing_do_not_count():
    answer = (
        "You wrote “Embodiment is the first sacrifice — sleep   AND "
        "movement” [1]."
    )
    assert inexact_quotes(answer, [SOURCE]) == {}


def test_apostrophes_hyphens_and_unicode_composition_do_not_count():
    source = unicodedata.normalize(
        "NFD", "Don't skip the well-being check at the café on Fridays.")
    for quote in (
        "Dont skip the well-being check",
        "Don’t skip the wellbeing check",
        unicodedata.normalize("NFC", "the well-being check at the café"),
    ):
        assert inexact_quotes(f'"{quote}" [1]', [source]) == {}, quote


def test_separate_words_do_not_merge():
    source = "She spotted a black bird near the pond."
    assert _marks('"She spotted a blackbird near the pond" [1]', [source]) == {
        1: [0]}


def test_a_contraction_is_one_word_toward_the_minimum():
    assert inexact_quotes('"Don\'t skip it" [1]', [SOURCE]) == {}


def test_a_quote_needs_whole_words_not_part_of_one():
    source = "We started the art class on Monday morning."
    assert _marks('"tarted the art class" [1]', [source]) == {1: [0]}


def test_quote_found_in_another_retrieved_record_is_exact():
    """A real quote under the wrong number is not called inexact; this
    also covers a carried-over record at any position of the turn's
    records."""
    other = "Completely unrelated notes about the garden and tomatoes."
    answer = 'You wrote "sleep and movement are the first to go" [1].'
    assert inexact_quotes(answer, [other, SOURCE]) == {}


def test_web_record_is_checked_against_its_title_and_snippet():
    web = (
        "(web) Sleep guide — Adults need seven or more hours a night. "
        "[https://example.org/sleep]"
    )
    assert inexact_quotes(
        'It says "adults need seven or more hours" [1].', [web]) == {}
    assert _marks(
        'It says "adults need at least nine hours of sleep" [1].', [web],
    ) == {1: [0]}


def test_checked_against_the_text_the_model_was_shown():
    """Words only in the embedding-only graph prefix are not evidence:
    the model never saw them, so a quote of them is marked."""
    rec = StoredRecord(
        kind="chunk", record_id="a",
        text="Summary: the board approved the new budget today. Notes follow.",
        display_text="Notes follow.",
    )
    hit = RetrievedRecord(record=rec, distance=0.5, rerank_score=None)
    res = build_resources('"the board approved the new budget" [1]', [hit])
    assert res[0]["inexact_quotes"][0]["at"] == 0


# ── what gets marked ─────────────────────────────────────────────────────


def test_drifted_tail_is_marked_with_the_nearest_passage():
    answer = (
        'The pattern says "embodiment is the first sacrifice — sleep and '
        'movement go first" [1].'
    )
    (mark,) = inexact_quotes(answer, [SOURCE])[1]
    assert mark["at"] == 0
    assert "embodiment is the first sacrifice" in mark["source"]
    assert "are the first to go" in mark["source"]


def test_skipped_words_cut_short_and_translated_quotes_are_marked():
    skipped = '"embodiment is the sacrifice. Sleep and movement" [1]'
    joined = '"the first sacrifice … the first to go" [1]'
    translated = '"el sueño y el movimiento son lo primero" [1]'
    for answer in (skipped, joined, translated):
        assert _marks(answer, [SOURCE]) == {1: [0]}, answer


def test_exact_quote_plain_and_translation_in_guillemets_marked():
    """The shape a real turn produced: the exact quote in double quotes,
    its French translation in guillemets, both citing the note."""
    note = (
        "Mira Okonkwo kept the greenhouse log this year. The tomatoes do "
        "best when the vents stay open after nine in the morning."
    )
    answer = (
        "From your greenhouse note, word for word:\n\n"
        '"The tomatoes do best when the vents stay open after nine in the '
        'morning." [1]\n\nAnd in French:\n\n'
        "« Les tomates se portent mieux lorsque les évents restent ouverts "
        "après neuf heures du matin. » [1]"
    )
    assert _marks(answer, [note]) == {1: [1]}


def test_low_high_quote_does_not_swallow_the_next_quote():
    answer = (
        "„The meeting starts at noon“ [1] and “this never came from "
        "here” [1]."
    )
    assert _marks(answer, [NOON]) == {1: [1]}


def test_short_quotes_are_not_checked():
    short = " ".join(["word"] * (MIN_QUOTE_WORDS - 1))
    assert inexact_quotes(f'You call it "{short}" [1].', [SOURCE]) == {}


def test_block_quote_line_is_checked():
    exact = "> Sleep and movement are the first to go. [1]"
    drifted = "> Sleep and movement are always the first to go. [1]"
    assert inexact_quotes(exact, [SOURCE]) == {}
    assert _marks(drifted, [SOURCE]) == {1: [0]}


# ── which citation carries the mark ──────────────────────────────────────


def test_quote_without_a_citation_is_not_checked():
    answer = 'You asked "what does my journal say about sleep" — here it is.'
    assert inexact_quotes(answer, [SOURCE]) == {}


def test_stacked_citations_after_an_inexact_quote_are_all_marked():
    answer = 'It says "sleep goes first and movement after" [1][2].'
    assert _marks(answer, [SOURCE, "nothing here"]) == {1: [0], 2: [0]}


def test_a_later_citation_in_the_sentence_is_not_attached():
    answer = '"movement and sleep are the last to go" [1], unlike [2].'
    assert _marks(answer, [SOURCE, "Other notes."]) == {1: [0]}


def test_preceding_citation_in_the_same_sentence():
    answer = 'As [1] puts it, "movement and sleep are the last to go".'
    assert _marks(answer, [SOURCE]) == {1: [0]}


def test_an_earlier_quotes_citation_is_not_borrowed():
    answer = (
        '"The meeting starts at noon" [1] and "this is a separate quote".'
    )
    assert inexact_quotes(answer, [NOON]) == {}


def test_a_second_quote_keeps_its_own_fresh_attribution():
    answer = (
        '"The meeting starts at noon" [1], and as [2] puts it, '
        '"it ends at sunrise every day".'
    )
    assert _marks(answer, [NOON, "It ends at dawn every day."]) == {2: [0]}


def test_an_uncited_quote_does_not_take_the_next_quotes_attribution():
    answer = (
        '"The doors were open before breakfast", but as [1] puts it, '
        '"the meeting starts at {}".'
    )
    assert inexact_quotes(answer.format("noon"), [NOON]) == {}
    both = "The doors were open before breakfast. " + NOON
    assert _marks(answer.format("midnight"), [both]) == {1: [0]}


def test_a_citation_after_other_prose_is_not_the_quotes():
    answer = '"movement and sleep are the last to go," she wrote [1].'
    assert inexact_quotes(answer, [SOURCE]) == {}


def test_bracket_inside_an_inline_quote_is_quoted_text():
    answer = '"The checklist [1] says to cancel everything" [2]'
    bodies = [NOON, "The checklist [1] says to postpone everything."]
    assert _marks(answer, bodies) == {2: [0]}
    bodies[1] = "The checklist [1] says to cancel everything."
    assert inexact_quotes(answer, bodies) == {}


def test_a_literal_trailing_bracket_is_quoted_text():
    """``arr[2]`` is not a citation, so it stays in the quoted words and
    its change from ``arr[1]`` counts."""
    answer = '"The next result is in arr[2]" [1]'
    assert _marks(answer, ["The next result is in arr[1]."]) == {1: [0]}


def test_the_citation_after_the_quote_wins_over_one_closing_its_text():
    answer = '"Keep only the November version [1]" [2]'
    bodies = [NOON, "Keep only the October version."]
    assert _marks(answer, bodies) == {2: [0]}


def test_a_citation_closing_the_quotes_own_text_counts_when_alone():
    answer = '"movement and sleep are the last to go [1]"'
    assert _marks(answer, [SOURCE]) == {1: [0]}


def test_citation_in_another_sentence_is_not_attached():
    answer = 'See [1]. Then "movement and sleep are the last to go".'
    assert inexact_quotes(answer, [SOURCE]) == {}


def test_citation_after_the_closing_period():
    answer = '"Movement and sleep are the last to go". [1]'
    assert _marks(answer, [SOURCE]) == {1: [0]}


def test_only_the_occurrence_after_the_inexact_quote_is_marked():
    answer = (
        'First, "sleep and movement are the first to go" [1]. Later, '
        '"movement and sleep are the last to go" [1].'
    )
    assert _marks(answer, [SOURCE]) == {1: [1]}


def test_occurrences_count_ascii_digit_citations_like_the_ui():
    answer = 'Earlier [１]. "The meeting starts at midnight" [1].'
    assert _marks(answer, [NOON]) == {1: [0]}


def test_out_of_range_citation_is_ignored():
    answer = '"movement and sleep are the last to go" [4]'
    assert inexact_quotes(answer, [SOURCE]) == {}


# ── the nearest passage ──────────────────────────────────────────────────


def test_nearest_passage_is_a_bounded_window_not_the_record():
    long_source = " ".join(f"w{i}" for i in range(2000))
    answer = '"w1000 w1001 w1002 w1003 different ending here" [1]'
    (mark,) = inexact_quotes(answer, [long_source])[1]
    words = mark["source"].strip("…").split()
    assert words[0] == "w996"
    assert "w1003" in words and len(words) < 30
    assert mark["source"].startswith("…") and mark["source"].endswith("…")


def test_nearest_passage_shows_the_match_after_a_changed_lead_in():
    long_source = " ".join(f"w{i}" for i in range(2000))
    lead = " ".join(f"x{i}" for i in range(70))
    answer = f'"{lead} w500 w501 w502" [1]'
    (mark,) = inexact_quotes(answer, [long_source])[1]
    assert "w500 w501 w502" in mark["source"]


def test_nearest_passage_has_a_character_ceiling():
    source = "alpha beta " + "-" * 5000 + " gamma delta epsilon"
    answer = '"alpha beta gamma delta zeta" [1]'
    (mark,) = inexact_quotes(answer, [source])[1]
    assert len(mark["source"]) <= 300
    assert "alpha beta" in mark["source"]


def test_no_meaningful_overlap_gives_an_empty_passage():
    answer = '"completely different words entirely here" [1]'
    assert inexact_quotes(answer, [SOURCE])[1][0]["source"] == ""


# ── carried on the resources payload ─────────────────────────────────────


def _hit(text: str, record_id: str) -> RetrievedRecord:
    return RetrievedRecord(
        record=StoredRecord(
            kind="chunk", record_id=record_id, text=text, display_text=text,
        ),
        distance=0.5, rerank_score=None,
    )


def test_build_resources_carries_the_mark_only_on_flagged_sources():
    hits = [_hit(SOURCE, "a"), _hit("Other notes.", "b")]
    answer = '"movement and sleep are the last to go" [1], and see [2].'
    res = build_resources(answer, hits)
    assert [r["index"] for r in res] == [1, 2]
    assert res[0]["inexact_quotes"][0]["at"] == 0
    assert "inexact_quotes" not in res[1]


def test_resources_for_emit_carries_the_mark():
    answer = '"movement and sleep are the last to go" [1]'
    res = resources_for_emit(
        answer, [_hit(SOURCE, "a")], refused=False, lookup_fired=True)
    assert "inexact_quotes" in res[0]
