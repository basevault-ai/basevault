"""Store-layer tests for chat ingestion: embed+write into set:vault,
idempotent re-ingest, and delete cascade. Exercises a real sqlite-vec db
under the self-homed vault dir (root conftest reroots BASEVAULT_VAULT_DIR)."""
from __future__ import annotations

import pytest

from engine import vault
from engine.chat_ingest import load_convo
from engine.chat_vault import build_chat_records, delete_convo, ingest_convo
from engine.rag_vector_store import open_store

DIM = 8


@pytest.fixture(autouse=True)
def _isolated_vault(tmp_path, monkeypatch):
    """Each store-writing test gets its own BASEVAULT_VAULT_DIR so it can
    never leak chat rows into the session-wide self-homed vault the rest
    of the suite (runner/pipeline tests) reads from."""
    monkeypatch.setenv("BASEVAULT_VAULT_DIR", str(tmp_path / "vault"))


def _fake_embed(texts):
    # Deterministic non-degenerate vectors: vary by text length so no two
    # identical-length texts collide, and never all-zero.
    out = []
    for i, t in enumerate(texts):
        v = [float((len(t) + i + k + 1) % 7 + 1) for k in range(DIM)]
        out.append(v)
    return out


def _transcript(cid="2026-07-20T01-36-34Z-34v9", turns=None):
    return {"cid": cid, "alias": "cli-chat-1", "turns": turns or []}


def _turn(id, q, a, **extra):
    t = {"id": id, "q": q, "a": a, "ts": 1000 + id, "status": "done"}
    t.update(extra)
    return t


def _chat_rows(cid):
    path = vault.set_db_path(vault.VAULT)
    if not path.exists():
        return []
    with open_store(path, dim=DIM) as store:
        return store.filter_select(
            limit=100, kinds=("chat",), file_ids=(f"chat:{cid}",))


# ── build ────────────────────────────────────────────────────────────────────

def test_build_records_provenance_and_kind():
    convo = load_convo(_transcript(turns=[_turn(1, "who is Alice", "your cousin")]))
    recs = build_chat_records(convo)
    assert len(recs) == 1
    r = recs[0]
    assert r.kind == "chat"
    assert r.file_id == "chat:2026-07-20T01-36-34Z-34v9"
    assert r.set_id == ""  # exclusive provenance for the per-file path
    assert r.record_id == "chat:2026-07-20T01-36-34Z-34v9@1"
    assert r.extra["cid"] == "2026-07-20T01-36-34Z-34v9"
    assert r.extra["turn_index"] == 1
    assert r.extra["chat_date"] == "2026-07-20"
    # display_text is the bare payload; text carries the enriched prefix.
    assert "who is Alice" in r.display_text
    assert r.text.startswith("Type: chat")


def test_multi_chunk_turn_gets_suffixed_ids():
    big_answer = "sentence. " * 2000  # well over the 1000-token turn threshold
    convo = load_convo(_transcript(turns=[_turn(1, "q", big_answer)]))
    recs = build_chat_records(convo)
    assert len(recs) > 1
    assert recs[0].record_id.endswith("@1")
    assert recs[1].record_id.endswith("@1#1")


# ── ingest + delete against a real store ─────────────────────────────────────

def test_ingest_writes_rows_to_vault_set():
    cid = "2026-07-20T01-36-34Z-aaaa"
    convo = load_convo(_transcript(cid=cid, turns=[
        _turn(1, "q1", "a1"), _turn(2, "q2", "a2")]))
    n = ingest_convo(convo, _fake_embed, dim=DIM)
    assert n == 2
    rows = _chat_rows(cid)
    assert {r.record_id for r in rows} == {f"chat:{cid}@1", f"chat:{cid}@2"}


def test_reingest_is_idempotent():
    cid = "2026-07-20T01-36-34Z-bbbb"
    convo = load_convo(_transcript(cid=cid, turns=[_turn(1, "q1", "a1")]))
    ingest_convo(convo, _fake_embed, dim=DIM)
    ingest_convo(convo, _fake_embed, dim=DIM)  # again — must not duplicate
    rows = _chat_rows(cid)
    assert len(rows) == 1


def test_grown_convo_adds_new_turn_without_dup():
    cid = "2026-07-20T01-36-34Z-cccc"
    ingest_convo(load_convo(_transcript(cid=cid, turns=[_turn(1, "q1", "a1")])),
                 _fake_embed, dim=DIM)
    ingest_convo(load_convo(_transcript(cid=cid, turns=[
        _turn(1, "q1", "a1"), _turn(2, "q2", "a2")])), _fake_embed, dim=DIM)
    rows = _chat_rows(cid)
    assert {r.record_id for r in rows} == {f"chat:{cid}@1", f"chat:{cid}@2"}


def test_incremental_only_embeds_new_or_changed_turns():
    cid = "2026-07-20T01-36-34Z-incr"
    calls = []

    def _counting_embed(texts):
        calls.append(list(texts))
        return _fake_embed(texts)

    # Turn 1 → embeds 1 record.
    ingest_convo(load_convo(_transcript(cid=cid, turns=[_turn(1, "q1", "a1")])),
                 _counting_embed, dim=DIM)
    assert len(calls[-1]) == 1
    # Grow to turn 2 → embeds ONLY turn 2 (turn 1 is reused, not re-embedded).
    ingest_convo(load_convo(_transcript(cid=cid, turns=[
        _turn(1, "q1", "a1"), _turn(2, "q2", "a2")])), _counting_embed, dim=DIM)
    assert len(calls[-1]) == 1
    # Re-ingest unchanged → embeds nothing (embed_fn not called at all).
    before = len(calls)
    n = ingest_convo(load_convo(_transcript(cid=cid, turns=[
        _turn(1, "q1", "a1"), _turn(2, "q2", "a2")])), _counting_embed, dim=DIM)
    assert n == 0
    assert len(calls) == before
    # A regenerated turn-1 answer changes its text → re-embeds just turn 1.
    ingest_convo(load_convo(_transcript(cid=cid, turns=[
        _turn(1, "q1", "a1 EDITED"), _turn(2, "q2", "a2")])),
        _counting_embed, dim=DIM)
    assert len(calls[-1]) == 1
    rows = _chat_rows(cid)
    assert {r.record_id for r in rows} == {f"chat:{cid}@1", f"chat:{cid}@2"}
    assert any("a1 EDITED" in r.display_text for r in rows)


def test_dropped_turn_rows_are_removed():
    cid = "2026-07-20T01-36-34Z-drop"
    ingest_convo(load_convo(_transcript(cid=cid, turns=[
        _turn(1, "q1", "a1"), _turn(2, "q2", "a2")])), _fake_embed, dim=DIM)
    # Turn 2 removed (e.g. edited away) → its row is dropped.
    ingest_convo(load_convo(_transcript(cid=cid, turns=[_turn(1, "q1", "a1")])),
                 _fake_embed, dim=DIM)
    rows = _chat_rows(cid)
    assert {r.record_id for r in rows} == {f"chat:{cid}@1"}


def test_delete_convo_cascades():
    cid = "2026-07-20T01-36-34Z-dddd"
    convo = load_convo(_transcript(cid=cid, turns=[_turn(1, "q1", "a1")]))
    ingest_convo(convo, _fake_embed, dim=DIM)
    assert _chat_rows(cid)
    removed = delete_convo(cid, dim=DIM)
    assert removed >= 1
    assert _chat_rows(cid) == []


def test_emptied_convo_clears_rows():
    cid = "2026-07-20T01-36-34Z-eeee"
    ingest_convo(load_convo(_transcript(cid=cid, turns=[_turn(1, "q1", "a1")])),
                 _fake_embed, dim=DIM)
    # Re-ingest with no answered turns (all errored) → rows cleared.
    n = ingest_convo(load_convo(_transcript(cid=cid, turns=[
        _turn(1, "q1", "", status="error")])), _fake_embed, dim=DIM)
    assert n == 0
    assert _chat_rows(cid) == []


def test_demote_set_keep_chats_preserves_file_and_chat_rows():
    # The vault set holds three row classes; a below-gate demotion drops
    # only the set-wide (consolidation) layer, keeping per-file + chat rows
    # and the db itself (#1181 — file delete must not destroy chat history).
    from engine.rag_vector_store import StoredRecord

    cid = "2026-07-20T01-36-34Z-demo"
    ingest_convo(load_convo(_transcript(cid=cid, turns=[_turn(1, "q", "a")])),
                 _fake_embed, dim=DIM)
    # A per-file row (file_id set, no set_id) and a set-wide row (set_id).
    vault.propagate_file(
        "file-x", [StoredRecord(kind="fact", record_id="f:0", text="t",
                                file_id="file-x")], [_fake_embed(["t"])[0]], DIM)
    vault.add_set_records(
        vault.VAULT, [StoredRecord(kind="insight", record_id="i:0", text="t",
                                   set_id="vault")], [_fake_embed(["t"])[0]], DIM)

    assert vault.set_has_kind(vault.VAULT, "chat") is True
    assert vault.demote_set_keep_chats(vault.VAULT) is True

    path = vault.set_db_path(vault.VAULT)
    assert path.exists()  # db survives (not rmtree'd)
    with open_store(path, dim=DIM) as store:
        # Chat rows kept.
        assert store.filter_select(limit=50, kinds=("chat",),
                                   file_ids=(f"chat:{cid}",))
        # Per-file row kept.
        assert store.filter_select(limit=50, file_ids=("file-x",))
        # Set-wide (consolidation) rows gone.
        (n_set,) = store.conn.execute(
            "SELECT COUNT(*) FROM records WHERE set_id = ?", ("vault",)).fetchone()
        assert n_set == 0


def test_runner_delete_chat_subcommand(monkeypatch, capsys):
    """`engine.runner --delete-chat <cid>` cascades via delete_convo and
    prints the JSON result the app's delete command logs."""
    from engine import runner

    seen = {}

    def _spy_delete(cid):
        seen["cid"] = cid
        return 7

    monkeypatch.setattr("engine.chat_vault.delete_convo", _spy_delete)
    monkeypatch.setattr(runner.sys, "argv",
                        ["engine.runner", "--delete-chat", "2026-07-20T01-36-34Z"])
    runner.main()
    assert seen["cid"] == "2026-07-20T01-36-34Z"
    out = capsys.readouterr().out
    assert '"rows_removed": 7' in out
    assert "2026-07-20T01-36-34Z" in out


def test_ingest_isolated_to_vault_dir(tmp_path, monkeypatch):
    # The write target must follow BASEVAULT_VAULT_DIR — a relocated root
    # (CLI session / test) never touches another vault.
    monkeypatch.setenv("BASEVAULT_VAULT_DIR", str(tmp_path / "relocated"))
    cid = "2026-07-20T01-36-34Z-ffff"
    convo = load_convo(_transcript(cid=cid, turns=[_turn(1, "q", "a")]))
    ingest_convo(convo, _fake_embed, dim=DIM)
    assert (tmp_path / "relocated" / "set-vault" / "vectors.db").exists()
