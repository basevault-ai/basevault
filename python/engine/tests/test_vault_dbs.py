"""
Tests for the live per-set vector DBs: propagation to every member
set (vault always), idempotent per-file replacement, exclusive
provenance enforcement, unassign/delete cascade, and the set_id
column's additive migration.
"""
from __future__ import annotations

import json

import pytest

from engine.rag_vector_store import StoredRecord, VectorStore
from engine import vault as D

DIM = 4


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("BASEVAULT_VAULT_DIR", str(tmp_path / "vault"))


def _rec(file_id: str, n: int) -> tuple[list[StoredRecord], list[list[float]]]:
    recs = [
        StoredRecord(kind="chunk", record_id=f"{file_id}@{i}",
                     text=f"chunk {i} of {file_id}", file_id=file_id)
        for i in range(n)
    ]
    return recs, [[float(i)] * DIM for i in range(n)]


def _rows(set_id: str) -> list[tuple]:
    with VectorStore(D.set_db_path(set_id), dim=DIM) as s:
        return s.conn.execute(
            "SELECT file_id, record_id, set_id FROM records ORDER BY record_id"
        ).fetchall()


def test_propagate_writes_vault_and_member_sets():
    recs, vecs = _rec("a.md", 2)
    # Caller resolves membership (config-backed sets are path-keyed);
    # vault is always included even when not passed.
    assert D.propagate_file("a.md", recs, vecs, DIM,
                            set_ids=["golden"]) == ["golden", "vault"]
    assert len(_rows("vault")) == 2
    assert len(_rows("golden")) == 2
    # Every row carries its file identity; none carry a set_id (the
    # db file itself is the set scope for file-derived rows).
    assert all(r[0] == "a.md" and r[2] == "" for r in _rows("vault"))


def test_file_update_replaces_rows_idempotently():
    recs, vecs = _rec("a.md", 3)
    D.propagate_file("a.md", recs, vecs, DIM)
    # Re-embed after an edit: fewer chunks now — rows replaced, not appended.
    recs2, vecs2 = _rec("a.md", 1)
    D.propagate_file("a.md", recs2, vecs2, DIM)
    assert len(_rows("vault")) == 1
    # Other files' rows are untouched by a's replacement.
    rb, vb = _rec("b.md", 2)
    D.propagate_file("b.md", rb, vb, DIM)
    D.propagate_file("a.md", recs2, vecs2, DIM)
    assert len(_rows("vault")) == 3
    assert sum(1 for r in _rows("vault") if r[0] == "b.md") == 2


def test_exclusive_provenance_enforced():
    recs, vecs = _rec("a.md", 1)
    wrong_file = [StoredRecord(kind="chunk", record_id="x", text="t",
                               file_id="other.md")]
    with pytest.raises(ValueError):
        D.replace_file_rows("vault", "a.md", wrong_file, vecs, DIM)
    set_tagged = [StoredRecord(kind="insight", record_id="y", text="t",
                               file_id="a.md", set_id="golden")]
    with pytest.raises(ValueError):
        D.replace_file_rows("vault", "a.md", set_tagged, vecs, DIM)
    with pytest.raises(ValueError):
        D.set_db_path("No Spaces/Or:Weird")


def test_unassign_and_delete_cascade():
    recs, vecs = _rec("a.md", 2)
    D.propagate_file("a.md", recs, vecs, DIM, set_ids=["golden"])
    # Unassign from golden: rows leave golden.db only.
    assert D.remove_file("a.md", set_id="golden", dim=DIM) == 2
    assert _rows("golden") == []
    assert len(_rows("vault")) == 2
    # Full deletion cascade: gone everywhere; missing dbs no-op.
    assert D.remove_file("a.md", dim=DIM) == 2
    assert _rows("vault") == []
    assert D.remove_file("ghost.md", dim=DIM) == 0


def test_set_id_column_migrates_onto_existing_db(tmp_path):
    """A db minted without the set_id column picks it up at open —
    the additive migration that keeps per-job dbs compatible."""
    import sqlite3

    p = tmp_path / "legacy.db"
    conn = sqlite3.connect(str(p))
    conn.execute(
        """CREATE TABLE records(
               rowid INTEGER PRIMARY KEY, kind TEXT NOT NULL,
               record_id TEXT NOT NULL, text TEXT NOT NULL,
               file_id TEXT NOT NULL DEFAULT '',
               source_ref TEXT NOT NULL DEFAULT '',
               section_path TEXT NOT NULL DEFAULT '',
               topic TEXT NOT NULL DEFAULT '',
               char_offset INTEGER NOT NULL DEFAULT 0,
               extra_json TEXT NOT NULL DEFAULT '{}',
               display_text TEXT NOT NULL DEFAULT '')"""
    )
    conn.commit()
    conn.close()
    with VectorStore(p, dim=DIM) as s:
        cols = [c for (_, c, *_ ) in s.conn.execute(
            "PRAGMA table_info(records)").fetchall()]
        assert "set_id" in cols
        s.add(*_rec("a.md", 1))
        assert s.count() == 1


def test_flat_dbs_location_is_dead(tmp_path, monkeypatch):
    # The pre-vault flat ~/.basevault/dbs/ is never read, written, or
    # migrated — set dbs live only in the vault dir. HOME is pinned so
    # even a regression can't reach the real home.
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    legacy = tmp_path / "home" / ".basevault" / "dbs" / "set-golden.db"
    legacy.parent.mkdir(parents=True)
    recs, vecs = _rec("a.md", 1)
    with VectorStore(legacy, dim=DIM) as store:
        store.add(recs, vecs)

    p = D.set_db_path("golden")
    assert p == tmp_path / "vault" / "set-golden" / "vectors.db"
    assert legacy.exists() and not p.exists()
    # The all-dbs cascade doesn't reach it either.
    assert D.remove_file("a.md") == 0
    assert legacy.exists()


def test_a_set_numbers_its_own_rows_and_keeps_their_vectors():
    """Fact rows arrive from each file without the file's own number (it
    counts the file's page, not the set's); the consolidation then gives
    every fact, pattern, insight and action row the number on the set's
    pages, by item id and topic, and clears it from items no longer
    shown. Two files' facts sharing the label `work:0` each get their
    own. Vectors and other kinds stay as they are."""
    def fact(file_id, fact_id, n):
        return StoredRecord(kind="fact", record_id="work:0", text=fact_id, topic="work",
                            file_id=file_id, extra={"fact_id": fact_id, "number": n})
    D.propagate_file("a.md", [fact("a.md", "f-a", 7)], [[1.0] * DIM], DIM)
    D.propagate_file("b.md", [fact("b.md", "f-b", 1)], [[2.0] * DIM], DIM)
    set_rows = [
        StoredRecord(kind="pattern", record_id="work:0", text="p", topic="work",
                     set_id="vault", extra={"pattern_id": "p-1"}),
        StoredRecord(kind="insight", record_id="critical:0", text="i", set_id="vault",
                     extra={"insight_id": "i-gone", "number": 9}),
        StoredRecord(kind="action", record_id="0", text="a", set_id="vault",
                     extra={"action_id": "a-1", "number": 1}),
        StoredRecord(kind="entity", record_id="e", text="e", set_id="vault", extra={"number": 5}),
    ]
    D.add_set_records("vault", set_rows, [[3.0] * DIM, [4.0] * DIM, [5.0] * DIM, [6.0] * DIM], DIM)

    def state():
        with VectorStore(D.set_db_path("vault"), dim=DIM) as s:
            rows = s.conn.execute(
                "SELECT r.kind, r.file_id, r.extra_json, v.embedding FROM records r "
                "JOIN vectors v ON v.rowid = r.rowid ORDER BY r.rowid").fetchall()
        return [(k, f, json.loads(e).get("number"), emb) for k, f, e, emb in rows]

    before = state()
    assert [n for k, _, n, _ in before if k == "fact"] == [None, None]

    numbers = {("fact", "work", "f-a"): 2, ("fact", "work", "f-b"): 1,
               ("pattern", "work", "p-1"): 1, ("action", "", "a-1"): 1}
    assert D.stamp_set_numbers("vault", numbers, dim=DIM) == 4  # f-a, f-b, p-1 set; i-gone cleared
    after = state()
    assert [(k, f, n) for k, f, n, _ in after] == [
        ("fact", "a.md", 2), ("fact", "b.md", 1), ("pattern", "", 1),
        ("insight", "", None), ("action", "", 1), ("entity", "", 5)]
    assert [emb for *_, emb in after] == [emb for *_, emb in before]
    assert D.stamp_set_numbers("vault", numbers, dim=DIM) == 0


def test_no_writer_can_replace_a_row_while_the_set_is_renumbered():
    """Renumbering holds the set db's write lock from its read to its
    last update: another writer that tries to replace a row in between
    (deleting it and reusing its rowid) waits, so it can never inherit
    the old row's item. Each update changes only ``number``."""
    import sqlite3

    D.propagate_file("a.md", [StoredRecord(
        kind="fact", record_id="work:0", text="old", topic="work", file_id="a.md",
        extra={"fact_id": "f-old", "summary": "old"})], [[1.0] * DIM], DIM)
    attempts = []

    class Numbers(dict):
        def get(self, key, default=None):
            # Runs between the renumbering's read and its updates.
            if not attempts:
                other = sqlite3.connect(D.set_db_path("vault"), timeout=0)
                try:
                    other.execute("DELETE FROM records WHERE record_id = 'work:0'")
                    other.execute(
                        "INSERT INTO records(kind, record_id, text, file_id, topic, extra_json) "
                        "VALUES ('fact', 'work:0', 'new', 'a.md', 'work', ?)",
                        (json.dumps({"fact_id": "f-new"}),))
                    other.commit()
                    attempts.append("written")
                except sqlite3.OperationalError as e:
                    attempts.append(str(e))
                finally:
                    other.close()
            return super().get(key, default)

    assert D.stamp_set_numbers("vault", Numbers({("fact", "work", "f-old"): 3}), dim=DIM) == 1
    assert attempts == ["database is locked"]
    with VectorStore(D.set_db_path("vault"), dim=DIM) as s:
        rows = s.conn.execute("SELECT text, extra_json FROM records").fetchall()
    assert [(t, json.loads(e)) for t, e in rows] == [
        ("old", {"fact_id": "f-old", "summary": "old", "number": 3, "numbers": {"work": 3}})]


def test_a_fact_on_several_set_pages_carries_its_number_on_each():
    """A fact filed under two topics has one row, under one of them. It
    arrives without its file's page numbers; the set's renumbering gives
    it ``number`` for its own topic and ``numbers`` for every page it is
    on, and keeps the two current when the pages change."""
    D.propagate_file("a.md", [StoredRecord(
        kind="fact", record_id="work:0", text="t", topic="work", file_id="a.md",
        extra={"fact_id": "f-1", "number": 4, "numbers": {"work": 4, "health": 9}})],
        [[1.0] * DIM], DIM)

    def extra():
        with VectorStore(D.set_db_path("vault"), dim=DIM) as s:
            (e,) = s.conn.execute("SELECT extra_json FROM records").fetchone()
        return json.loads(e)

    assert extra() == {"fact_id": "f-1"}
    numbers = {("fact", "work", "f-1"): 2, ("fact", "health", "f-1"): 5}
    assert D.stamp_set_numbers("vault", numbers, dim=DIM) == 1
    assert extra() == {"fact_id": "f-1", "number": 2, "numbers": {"work": 2, "health": 5}}
    assert D.stamp_set_numbers("vault", numbers, dim=DIM) == 0
    assert D.stamp_set_numbers("vault", {("fact", "health", "f-1"): 1}, dim=DIM) == 1
    assert extra() == {"fact_id": "f-1", "numbers": {"health": 1}}
