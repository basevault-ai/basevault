"""
Tests for the live per-set vector DBs: propagation to every member
set (vault always), idempotent per-file replacement, exclusive
provenance enforcement, unassign/delete cascade, and the set_id
column's additive migration.
"""
from __future__ import annotations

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
