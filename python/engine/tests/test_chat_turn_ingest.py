"""Tests for the after-every-response ingest trigger: transcript overlay,
respawn robustness (prior turns from disk), canonical cid, and scope gating.

Realistic identity: a convo dir is ``<20-char-iso-z>-<short_id>``; the
canonical cid the vault keys on (and the app deletes/navigates by) is the
20-char ISO-Z prefix, carried in the transcript's ``cid`` field."""
from __future__ import annotations

import json

import pytest

from engine import vault
from engine.chat_turn_ingest import ingest_turn
from engine.rag_vector_store import open_store

DIM = 8
ISO = "2026-07-20T01-36-34Z"          # 20-char canonical cid
DIRNAME = f"{ISO}-34v9"                # on-disk convo dir name


@pytest.fixture(autouse=True)
def _isolated_vault(tmp_path, monkeypatch):
    monkeypatch.setenv("BASEVAULT_VAULT_DIR", str(tmp_path / "vault"))


def _fake_embed(texts):
    return [[float((len(t) + i + k + 1) % 7 + 1) for k in range(DIM)]
            for i, t in enumerate(texts)]


def _convo_dir(tmp_path, dirname=DIRNAME, transcript=None):
    d = tmp_path / dirname
    d.mkdir(parents=True, exist_ok=True)
    if transcript is not None:
        (d / "transcript.json").write_text(json.dumps(transcript))
    return d


def _chat_rows(cid=ISO):
    path = vault.set_db_path(vault.VAULT)
    if not path.exists():
        return []
    with open_store(path, dim=DIM) as store:
        return store.filter_select(limit=100, kinds=("chat",),
                                   file_ids=(f"chat:{cid}",))


def test_no_convo_dir_is_noop():
    assert ingest_turn(None, query="q", answer="a",
                       resources=[], embed_fn=_fake_embed, now_ms=1, dim=DIM) == 0


def test_first_turn_uses_canonical_iso_cid_from_dirname(tmp_path):
    # No transcript yet: cid derives from the dir name's 20-char ISO-Z
    # prefix, NOT the full <iso>-<short> dir name.
    d = _convo_dir(tmp_path)  # named f"{ISO}-34v9", no transcript
    n = ingest_turn(d, query="who is Alice", answer="cousin",
                    resources=[], embed_fn=_fake_embed, now_ms=1000, dim=DIM)
    assert n == 1
    rows = _chat_rows(ISO)
    assert {r.record_id for r in rows} == {f"chat:{ISO}@1"}
    # The full dir name must NOT be used as the key.
    assert _chat_rows(DIRNAME) == []


def test_first_turn_and_later_turn_agree_on_file_id(tmp_path):
    # First turn (no transcript) then a later turn (frontend has since
    # written transcript with the 20-char cid) must share file_id=chat:ISO
    # — otherwise the first turn's rows orphan.
    d = _convo_dir(tmp_path)
    ingest_turn(d, query="q1", answer="a1", resources=[],
                embed_fn=_fake_embed, now_ms=1, dim=DIM)
    _convo_dir(tmp_path, transcript={"cid": ISO, "turns": [
        {"id": 1, "q": "q1", "a": "a1", "ts": 1, "status": "done"}]})
    ingest_turn(d, query="q2", answer="a2", resources=[],
                embed_fn=_fake_embed, now_ms=2, dim=DIM)
    rows = _chat_rows(ISO)
    assert {r.record_id for r in rows} == {f"chat:{ISO}@1", f"chat:{ISO}@2"}


def test_prior_turns_read_from_disk_survive_respawn(tmp_path):
    # Respawn: turns 1..2 on disk, in-memory state gone, ingest turn 3.
    # All three must survive (the replace must not drop earlier turns).
    transcript = {"cid": ISO, "alias": "cli-chat-2", "turns": [
        {"id": 1, "q": "q1", "a": "a1", "ts": 1, "status": "done"},
        {"id": 2, "q": "q2", "a": "a2", "ts": 2, "status": "done"},
    ]}
    d = _convo_dir(tmp_path, transcript=transcript)
    ingest_turn(d, query="q3", answer="a3", resources=[],
                embed_fn=_fake_embed, now_ms=3, dim=DIM)
    rows = _chat_rows(ISO)
    assert {r.record_id for r in rows} == {
        f"chat:{ISO}@1", f"chat:{ISO}@2", f"chat:{ISO}@3"}


def test_current_turn_overlays_partial_transcript(tmp_path):
    # Frontend hasn't persisted turn 2 yet; we still ingest it immediately.
    transcript = {"cid": ISO, "turns": [
        {"id": 1, "q": "q1", "a": "a1", "ts": 1, "status": "done"}]}
    d = _convo_dir(tmp_path, transcript=transcript)
    ingest_turn(d, query="q2", answer="a2", resources=[],
                embed_fn=_fake_embed, now_ms=2, dim=DIM)
    rows = _chat_rows(ISO)
    assert {r.record_id for r in rows} == {f"chat:{ISO}@1", f"chat:{ISO}@2"}


def test_same_state_reingest_is_idempotent(tmp_path):
    # Re-ingesting the same turn against the SAME transcript state (the
    # current turn not yet persisted, as when the host ingests) is a no-op:
    # maxId+1 is stable, so the record id is identical and reused.
    d = _convo_dir(tmp_path)
    ingest_turn(d, query="q", answer="a", resources=[],
                embed_fn=_fake_embed, now_ms=1, dim=DIM)
    ingest_turn(d, query="q", answer="a", resources=[],
                embed_fn=_fake_embed, now_ms=1, dim=DIM)
    assert len(_chat_rows(ISO)) == 1


def test_repeated_same_question_appends_new_turn(tmp_path):
    # Regression: asking the SAME question again on a new answered turn must
    # APPEND @2, never overwrite the earlier answered turn's @1 row. (The
    # host ingests before persistence, so turn 1 is on disk when turn 2's
    # ingest runs.)
    transcript = {"cid": ISO, "turns": [
        {"id": 1, "q": "same", "a": "old answer", "ts": 1, "status": "done"}]}
    d = _convo_dir(tmp_path, transcript=transcript)
    ingest_turn(d, query="same", answer="new answer", resources=[],
                embed_fn=_fake_embed, now_ms=2, dim=DIM)
    rows = _chat_rows(ISO)
    assert {r.record_id for r in rows} == {f"chat:{ISO}@1", f"chat:{ISO}@2"}
    assert any("old answer" in r.display_text for r in rows)
    assert any("new answer" in r.display_text for r in rows)


def test_app_persisted_streaming_turn_keys_on_actual_id(tmp_path):
    # The React app persists the STREAMING current turn (id 2, no answer
    # yet) BEFORE the host ingests. With the client's actual turn id
    # threaded in (turn_id=2), the row keys on @2 — the UI's turn — not @3;
    # the streaming placeholder is overlaid with the final answer.
    transcript = {"cid": ISO, "turns": [
        {"id": 1, "q": "q1", "a": "a1", "ts": 1, "status": "done"},
        {"id": 2, "q": "q2", "a": "", "ts": 2, "status": "streaming"}]}
    d = _convo_dir(tmp_path, transcript=transcript)
    ingest_turn(d, query="q2", answer="the final answer", resources=[],
                embed_fn=_fake_embed, now_ms=2, turn_id=2, dim=DIM)
    rows = _chat_rows(ISO)
    assert {r.record_id for r in rows} == {f"chat:{ISO}@1", f"chat:{ISO}@2"}
    row2 = next(r for r in rows if r.record_id == f"chat:{ISO}@2")
    assert "the final answer" in row2.display_text


def test_repeated_same_question_app_persisted_appends(tmp_path):
    # Reviewer's case: the app persisted turn 2 (streaming) whose question
    # equals answered turn 1's. Threading turn_id=2 keys on @2 — turn 1's
    # @1 row is preserved, not overwritten.
    transcript = {"cid": ISO, "turns": [
        {"id": 1, "q": "same", "a": "old", "ts": 1, "status": "done"},
        {"id": 2, "q": "same", "a": "", "ts": 2, "status": "streaming"}]}
    d = _convo_dir(tmp_path, transcript=transcript)
    ingest_turn(d, query="same", answer="new", resources=[],
                embed_fn=_fake_embed, now_ms=2, turn_id=2, dim=DIM)
    rows = _chat_rows(ISO)
    assert {r.record_id for r in rows} == {f"chat:{ISO}@1", f"chat:{ISO}@2"}
    assert any("old" in r.display_text for r in rows)
    assert any("new" in r.display_text for r in rows)


def test_orphan_question_consolidated_from_transcript(tmp_path):
    # A prior errored turn (no answer) on disk; its question rolls into the
    # current answered turn's payload.
    transcript = {"cid": ISO, "turns": [
        {"id": 1, "q": "orphan q", "a": "", "status": "error"}]}
    d = _convo_dir(tmp_path, transcript=transcript)
    ingest_turn(d, query="answered q", answer="the answer",
                resources=[], embed_fn=_fake_embed, now_ms=2, dim=DIM)
    rows = _chat_rows(ISO)
    assert {r.record_id for r in rows} == {f"chat:{ISO}@2"}
    assert "orphan q" in rows[0].display_text
    assert "answered q" in rows[0].display_text


def test_host_hook_fires_with_turn_args(tmp_path, monkeypatch):
    """The shared engine-host seam calls ingest_turn with the finished
    turn's convo dir + query + answer + resources, and reuses the turn's
    embedder. Conversation scope comes from the rebind-set _CONVO_DIR, not
    an env var. Verifies wiring without a live embed model (ingest_turn is
    spied)."""
    from engine import host

    convo = tmp_path / DIRNAME
    monkeypatch.setattr(host, "_CONVO_DIR", convo)

    captured = {}

    def _spy(convo_dir, *, query, answer, resources, embed_fn,
             now_ms, turn_id=None, dim=None):
        captured.update(convo_dir=str(convo_dir), query=query, answer=answer,
                        resources=resources, turn_id=turn_id)
        return 1

    monkeypatch.setattr("engine.chat_turn_ingest.ingest_turn", _spy)

    class _Result:
        answer = "your cousin"

    class _Job:
        def bind_query_embed(self, env):
            return lambda texts: [[0.0] for _ in texts]

    monkeypatch.setattr("engine.jobs.chat_job.ChatJob", lambda *a, **k: _Job())

    res = [{"index": 1, "kind": "entity", "record_id": "alice"}]
    host._ingest_answered_turn(
        ctx=object(), mode=None, exec_env=None,
        query="who is Alice", result=_Result(), resources=res,
        convo_turn_id=7)

    assert captured["convo_dir"] == str(convo)
    assert captured["query"] == "who is Alice"
    assert captured["answer"] == "your cousin"
    assert captured["resources"] == res
    # The client's transcript turn id threads through to the ingest.
    assert captured["turn_id"] == 7


def test_host_hook_noop_without_llm_message(tmp_path, monkeypatch):
    """No ingest when the turn produced no LLM message — only ingest once a
    message actually comes back from the model."""
    from engine import host
    monkeypatch.setattr(host, "_CONVO_DIR", tmp_path / DIRNAME)
    called = []
    monkeypatch.setattr("engine.chat_turn_ingest.ingest_turn",
                        lambda *a, **k: called.append(1))

    class _Empty:
        answer = "   "  # whitespace-only = no message

    host._ingest_answered_turn(
        ctx=object(), mode=None, exec_env=None,
        query="q", result=_Empty(), resources=[])
    assert called == []


def test_host_hook_noop_without_convo_dir(monkeypatch):
    from engine import host
    monkeypatch.setattr(host, "_CONVO_DIR", None)
    called = []
    monkeypatch.setattr("engine.chat_turn_ingest.ingest_turn",
                        lambda *a, **k: called.append(1))

    class _Result:
        answer = "a"

    host._ingest_answered_turn(
        ctx=object(), mode=None, exec_env=None,
        query="q", result=_Result(), resources=[])
    assert called == []


def test_resources_become_reference_enrichment(tmp_path):
    d = _convo_dir(tmp_path)
    ingest_turn(d, query="who is Alice", answer="your cousin",
                resources=[{"index": 1, "kind": "entity", "record_id": "alice",
                            "label": "entity · alice", "preview": "Alice\nperson"}],
                embed_fn=_fake_embed, now_ms=1, dim=DIM)
    rows = _chat_rows(ISO)
    assert "entity: entity · alice" in rows[0].text or "alice" in rows[0].text.lower()
