"""Unit tests for the chat-ingest content core (pure: no store/model)."""
from __future__ import annotations

from engine.chat_ingest import (
    CHAT_FILE_PREFIX,
    QUESTION_ANCHOR_TOKENS,
    TURN_CHUNK_TOKENS,
    ChatRef,
    chat_documents,
    chunk_payload,
    consolidate_turns,
    convo_title,
    enrich_chunk,
    load_convo,
    question_anchor,
    render_reference,
    turn_payload,
)
from engine.schema import SourceType
from engine.tokens import CHARS_PER_TOKEN, count_tokens


def _turn(id, q, a, **extra):
    t = {"id": id, "q": q, "a": a, "ts": 1000 + id, "status": "done"}
    t.update(extra)
    return t


# ── title ────────────────────────────────────────────────────────────────────

def test_title_prefers_alias_then_label_then_id():
    assert convo_title({"alias": "cli-chat-3", "label": "L", "cid": "C"}) == "cli-chat-3"
    assert convo_title({"label": "L", "short_id": "abcd"}) == "L"
    assert convo_title({"short_id": "abcd"}) == "abcd"
    assert convo_title({"cid": "2026-07-20T01-36-34Z-34v9"}) == "2026-07-20T01-36-34Z-34v9"
    assert convo_title({}) == ""


def test_no_generated_title_from_question():
    # A turn's question must never become the title.
    title = convo_title({"alias": "cli-chat-9", "turns": [_turn(1, "who is Alice", "a")]})
    assert title == "cli-chat-9"


# ── date ─────────────────────────────────────────────────────────────────────

def test_date_from_cid_prefix():
    convo = load_convo({"cid": "2026-07-20T01-36-34Z-34v9", "turns": []})
    assert convo.date == "2026-07-20"


def test_date_empty_when_cid_not_iso():
    convo = load_convo({"cid": "weird-id", "short_id": "weird-id", "turns": []})
    assert convo.date == ""


# ── consolidation of orphan questions ────────────────────────────────────────

def test_answered_turn_is_one_record():
    turns = consolidate_turns([_turn(1, "hi", "hello")])
    assert len(turns) == 1
    assert turns[0].questions == ("hi",)
    assert turns[0].answer == "hello"


def test_consecutive_unanswered_questions_roll_into_next_turn():
    raw = [
        _turn(1, "first q", "", status="error"),
        _turn(2, "second q", "", refused=True),
        _turn(3, "third q", "the answer"),
    ]
    turns = consolidate_turns(raw)
    assert len(turns) == 1
    # All three questions consolidated into the one answered turn.
    assert turns[0].questions == ("first q", "second q", "third q")
    assert turns[0].answer == "the answer"
    assert turns[0].index == 3


def test_trailing_unanswered_questions_dropped_until_answered():
    raw = [
        _turn(1, "answered", "yes"),
        _turn(2, "dangling", "", status="error"),
    ]
    turns = consolidate_turns(raw)
    assert len(turns) == 1
    assert turns[0].questions == ("answered",)


def test_consolidated_identical_questions_deduped():
    # An errored turn whose question the user re-asked on the next answered
    # turn must not double the question in the payload.
    raw = [
        _turn(1, "who won 2026 world cup", "", status="error"),
        _turn(2, "who won 2026 world cup", "France did"),
    ]
    turns = consolidate_turns(raw)
    assert turns[0].questions == ("who won 2026 world cup",)
    payload = turn_payload(turns[0])
    assert payload.count("User: who won 2026 world cup") == 1


def test_refused_answer_not_embedded_but_question_kept():
    raw = [_turn(1, "q1", "refusal text", refused=True), _turn(2, "q2", "real")]
    turns = consolidate_turns(raw)
    assert len(turns) == 1
    assert turns[0].questions == ("q1", "q2")
    assert turns[0].answer == "real"


# ── payload ──────────────────────────────────────────────────────────────────

def test_turn_payload_has_user_and_assistant():
    turns = consolidate_turns([_turn(1, "who is Alice", "She is your cousin")])
    p = turn_payload(turns[0])
    assert "User: who is Alice" in p
    assert "Assistant: She is your cousin" in p


def test_turn_payload_joins_consolidated_questions():
    raw = [_turn(1, "q1", "", status="error"), _turn(2, "q2", "ans")]
    p = turn_payload(consolidate_turns(raw)[0])
    assert "User: q1" in p and "User: q2" in p


# ── chunking ─────────────────────────────────────────────────────────────────

def test_small_payload_is_one_chunk():
    assert chunk_payload("short text") == ["short text"]


def test_large_payload_is_windowed():
    # Build a payload comfortably over the 1000-token threshold.
    big = "word " * (TURN_CHUNK_TOKENS * CHARS_PER_TOKEN)
    chunks = chunk_payload(big)
    assert len(chunks) > 1
    # Every window is within the 512-token size budget (+slack for strip).
    from engine.rag_chunker import CHUNK_TOKENS
    for c in chunks:
        assert count_tokens(c) <= CHUNK_TOKENS + 1


def test_empty_payload_no_chunks():
    assert chunk_payload("") == []
    assert chunk_payload("   ") == []


# ── question anchor ──────────────────────────────────────────────────────────

def test_question_anchor_is_bounded_tail():
    long_q = "x " * 500
    turns = consolidate_turns([_turn(1, long_q, "a")])
    anchor = question_anchor(turns[0])
    assert len(anchor) <= QUESTION_ANCHOR_TOKENS * CHARS_PER_TOKEN
    assert anchor  # non-empty


# ── reference rendering ──────────────────────────────────────────────────────

def test_render_reference_is_kind_plus_preview():
    # Every kind renders as "<kind>: <preview>" using the record's preview
    # (the stable content build_resources provides), newlines collapsed.
    r = render_reference(ChatRef(kind="entity", record_id="alice",
                                 summary="Alice\nperson · person\nthe cousin"))
    assert r == "entity: Alice person · person the cousin"
    assert render_reference(ChatRef(kind="fact", record_id="other:8",
                                    summary="Alice is a person.")) \
        == "fact: Alice is a person."


def test_render_reference_falls_back_to_record_id_without_preview():
    assert render_reference(ChatRef(kind="pattern", record_id="p:1")) \
        == "pattern: p:1"


def test_render_reference_unknown_kind():
    assert render_reference(ChatRef(kind="mystery", record_id="x", summary="y")) \
        == "mystery: y"


# ── enrichment ───────────────────────────────────────────────────────────────

def test_enrich_chunk_layers_anchor_refs_body():
    refs = (ChatRef(kind="entity", record_id="alice", summary="Alice the cousin"),)
    out = enrich_chunk("the bare chunk", anchor="who is Alice", refs=refs)
    assert out.startswith("Type: chat")
    assert "Question: who is Alice" in out
    assert "entity: Alice the cousin" in out
    assert out.endswith("the bare chunk")


def test_enrich_chunk_without_anchor_or_refs():
    out = enrich_chunk("body", anchor="", refs=())
    assert out.startswith("Type: chat")
    assert out.endswith("body")


# ── documents ────────────────────────────────────────────────────────────────

def test_chat_documents_ids_and_provenance():
    transcript = {
        "cid": "2026-07-20T01-36-34Z-34v9",
        "alias": "cli-chat-3",
        "turns": [_turn(1, "q1", "a1"), _turn(2, "q2", "a2")],
    }
    convo = load_convo(transcript)
    docs = chat_documents(convo)
    assert len(docs) == 2
    file_id = f"{CHAT_FILE_PREFIX}2026-07-20T01-36-34Z-34v9"
    assert all(d.file_id == file_id for d in docs)
    assert docs[0].id == f"{file_id}@1"
    assert docs[1].id == f"{file_id}@2"
    assert all(d.source_type == SourceType.BASEVAULT_CHAT for d in docs)
    assert all(d.title == "cli-chat-3" for d in docs)
    assert all(d.date == "2026-07-20" for d in docs)
    assert docs[0].metadata["cid"] == "2026-07-20T01-36-34Z-34v9"
    assert docs[0].metadata["turn_index"] == 1


def test_chat_documents_skip_unanswered_and_empty():
    transcript = {
        "cid": "c",
        "short_id": "c",
        "turns": [_turn(1, "q", "", status="error"), _turn(2, "", "")],
    }
    docs = chat_documents(load_convo(transcript))
    assert docs == []


def test_refs_parsed_from_resources():
    transcript = {
        "cid": "c", "short_id": "c",
        "turns": [_turn(1, "who is Alice", "answer", resources=[
            {"index": 1, "kind": "entity", "record_id": "alice",
             "label": "entity · alice", "preview": "Alice\nperson"},
            {"index": 2, "kind": "fact", "record_id": "other:8",
             "label": "fact · other:8", "preview": "Alice is a person."},
        ])],
    }
    convo = load_convo(transcript)
    refs = convo.turns[0].refs
    assert len(refs) == 2
    assert refs[0].kind == "entity" and refs[0].record_id == "alice"
    assert refs[1].kind == "fact" and refs[1].record_id == "other:8"
