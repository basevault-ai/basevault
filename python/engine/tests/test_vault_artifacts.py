"""
Tests for the vault artifacts dir: per-file / per-set dir allocation
(basename collisions, marker-keyed stability), publish filtering
(per-file docs + facts, synthesis gating, db exclusion), replace
semantics, and the delete cascade.
"""
from __future__ import annotations

import json

import pytest

from engine import vault as A


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("BASEVAULT_VAULT_DIR", str(tmp_path / "vault"))


def test_file_dir_allocation_and_collision(tmp_path):
    d1 = A.file_state_dir("/in/a/notes.md")
    assert d1.name == "file-notes.md"
    # Same source → same dir (marker-keyed, not name-keyed).
    assert A.file_state_dir("/in/a/notes.md") == d1
    # Different source, same basename → " (2)", then " (3)", before the
    # suffix; the dir's name is the key its records carry.
    d2 = A.file_state_dir("/in/b/notes.md")
    assert d2.name == "file-notes (2).md"
    d3 = A.file_state_dir("/in/c/notes.md")
    assert d3.name == "file-notes (3).md"
    assert A.file_state_dir("/in/b/notes.md") == d2
    marker = json.loads((d2 / ".source.json").read_text())
    assert marker == {"source_path": "/in/b/notes.md"}
    assert [A.file_key(d) for d in (d1, d2, d3)] == [
        "notes.md", "notes (2).md", "notes (3).md"]
    # Lookup without create.
    assert A.file_state_dir("/in/nope.md", create=False) is None


def test_a_numbered_key_skips_keys_another_file_could_clash_with():
    # A file literally named like the Day One year a "journal (2).json"
    # would split into: the second journal.json takes "(3)" instead.
    A.file_state_dir("/in/a/journal.json")
    A.file_state_dir("/in/c/journal (2)-2024.json")
    d = A.file_state_dir("/in/b/journal.json")
    assert A.file_key(d) == "journal (3).json"


def test_a_name_another_file_could_derive_is_not_taken_as_a_key():
    # The other order: the second journal.json already holds "journal (2)",
    # so a file literally named like one of its Day One years is numbered.
    A.file_state_dir("/in/a/journal.json")
    A.file_state_dir("/in/b/journal.json")
    d = A.file_state_dir("/in/c/journal (2)-2024.json")
    assert A.file_key(d) == "journal (2)-2024 (2).json"


def _job_dir(tmp_path, name="job"):
    run = tmp_path / name
    docs = run / "stages" / "00-ingestion" / "documents"
    facts = run / "stages" / "03-extraction" / "facts"
    ents = run / "stages" / "04-entities"
    emb = run / "stages" / "08-embeddings"
    for p in (docs, facts, ents, emb):
        p.mkdir(parents=True)
    docs.joinpath("a.md.md").write_text("A")
    docs.joinpath("b.md.md").write_text("B")
    fact = {"summary": "s", "evidence": [{"file_path": "a.md"}]}
    other = {"summary": "o", "evidence": [{"file_path": "b.md"}]}
    facts.joinpath("work.jsonl").write_text(
        json.dumps(fact) + "\n" + json.dumps(other) + "\n")
    facts.joinpath("travel.jsonl").write_text(json.dumps(other) + "\n")
    ents.joinpath("phase_1_marker.json").write_text("{}")
    emb.joinpath("phase_1_marker.json").write_text("{}")
    emb.joinpath("vectors.db").write_text("not-a-real-db")
    return run


def test_publish_file_state_filters_batch(tmp_path):
    run = _job_dir(tmp_path)
    d = A.publish_file_state("/in/a.md", run, {"a.md"},
                             single_file_job=False)
    got_docs = sorted(p.name for p in
                      (d / "stages" / "00-ingestion" / "documents").iterdir())
    assert got_docs == ["a.md.md"]
    work = (d / "stages" / "03-extraction" / "facts" / "work.jsonl")
    assert [json.loads(l)["summary"]
            for l in work.read_text().splitlines()] == ["s"]
    # b-only topic dropped entirely; batch synthesis stages omitted.
    assert not (d / "stages" / "03-extraction" / "facts"
                / "travel.jsonl").exists()
    assert not (d / "stages" / "04-entities").exists()
    assert not (d / "stages" / "08-embeddings").exists()


def test_publish_file_state_single_file_includes_synthesis(tmp_path):
    run = _job_dir(tmp_path)
    d = A.publish_file_state("/in/a.md", run, {"a.md"},
                             single_file_job=True)
    assert (d / "stages" / "04-entities" / "phase_1_marker.json").exists()
    # Live dbs are never published.
    assert (d / "stages" / "08-embeddings" / "phase_1_marker.json").exists()
    assert not (d / "stages" / "08-embeddings" / "vectors.db").exists()


def test_publish_replaces_per_stage_others_survive(tmp_path):
    # Replacement is PER STAGE: a stage the new run produced is replaced
    # wholesale (stale files inside it vanish), but stages the new run
    # did NOT produce survive — a fast job (00 + 06 only) must not wipe
    # the previous full job's extraction/entities off the file dir.
    run = _job_dir(tmp_path)
    d = A.publish_file_state("/in/a.md", run, {"a.md"},
                             single_file_job=True)
    stale_inside = d / "stages" / "04-entities" / "leftover.json"
    stale_inside.write_text("{}")
    other_stage = d / "stages" / "05-patterns" / "patterns" / "work.json"
    other_stage.parent.mkdir(parents=True)
    other_stage.write_text("[]")
    A.publish_file_state("/in/a.md", run, {"a.md"}, single_file_job=True)
    # Republished stage: rebuilt wholesale — the stale file is gone.
    assert not stale_inside.exists()
    assert (d / "stages" / "04-entities" / "phase_1_marker.json").exists()
    # Stage absent from this run (the run dir has no 05-patterns):
    # the previous records stand.
    assert other_stage.exists()


def test_publish_set_state_copies_all_but_dbs(tmp_path):
    run = _job_dir(tmp_path)
    d = A.publish_set_state("golden", run)
    assert d.name == "set-golden"
    docs = sorted(p.name for p in
                  (d / "stages" / "00-ingestion" / "documents").iterdir())
    assert docs == ["a.md.md", "b.md.md"]
    assert (d / "stages" / "03-extraction" / "facts" / "travel.jsonl").exists()
    assert (d / "stages" / "04-entities" / "phase_1_marker.json").exists()
    assert not (d / "stages" / "08-embeddings" / "vectors.db").exists()


def test_set_dir_id_validation():
    with pytest.raises(ValueError):
        A.set_state_dir("Bad Set!")


def test_remove_file_state(tmp_path):
    run = _job_dir(tmp_path)
    d = A.publish_file_state("/in/a.md", run, {"a.md"},
                             single_file_job=True)
    assert d.exists()
    assert A.remove_file_state("/in/a.md") is True
    assert not d.exists()
    assert A.remove_file_state("/in/a.md") is False


# ── stages-new overlay (spec: revert to last successful on cancel) ───────────


def test_incremental_publish_lands_in_overlay_stages_untouched(tmp_path):
    run = _job_dir(tmp_path)
    # Last successful state first (a completed prior job).
    d = A.publish_file_state("/in/a.md", run, {"a.md"}, single_file_job=True)
    assert (d / "stages").is_dir() and not (d / "stages-new").exists()
    prior_docs = sorted(p.name for p in
                        (d / "stages" / "00-ingestion" / "documents").iterdir())

    # A new job's mid-run publish → overlay only; `stages` untouched.
    run2 = _job_dir(tmp_path, "job2")
    (run2 / "stages" / "00-ingestion" / "documents" / "a.md.md").write_text("A2")
    A.publish_file_state("/in/a.md", run2, {"a.md"},
                         single_file_job=True, final=False)
    assert (d / "stages-new").is_dir()
    assert (d / "stages-new" / "00-ingestion" / "documents" / "a.md.md"
            ).read_text() == "A2"
    assert (d / "stages" / "00-ingestion" / "documents" / "a.md.md"
            ).read_text() == "A"          # old state intact
    assert sorted(p.name for p in
                  (d / "stages" / "00-ingestion" / "documents").iterdir()) \
        == prior_docs


def test_final_publish_promotes_and_drops_overlay(tmp_path):
    run = _job_dir(tmp_path)
    d = A.publish_file_state("/in/a.md", run, {"a.md"},
                             single_file_job=True, final=False)
    assert (d / "stages-new").is_dir() and not (d / "stages").exists()
    A.publish_file_state("/in/a.md", run, {"a.md"}, single_file_job=True)
    assert (d / "stages").is_dir()
    assert not (d / "stages-new").exists()   # overlay collapsed on success


def test_discard_new_file_state_reverts(tmp_path):
    run = _job_dir(tmp_path)
    d = A.publish_file_state("/in/a.md", run, {"a.md"}, single_file_job=True)
    A.publish_file_state("/in/a.md", run, {"a.md"},
                         single_file_job=True, final=False)
    assert (d / "stages-new").is_dir()
    assert A.discard_new_file_state("/in/a.md") is True
    assert not (d / "stages-new").exists()
    assert (d / "stages").is_dir()           # last successful survives
    assert A.discard_new_file_state("/in/a.md") is False  # idempotent


def test_set_overlay_publish_and_discard(tmp_path):
    run = _job_dir(tmp_path)
    d = A.publish_set_state("golden", run, final=False)
    assert (d / "stages-new").is_dir() and not (d / "stages").exists()
    assert A.discard_new_set_state("golden") is True
    assert not (d / "stages-new").exists()
    # Final publish promotes + clears any overlay.
    A.publish_set_state("golden", run, final=False)
    A.publish_set_state("golden", run)
    assert (d / "stages").is_dir() and not (d / "stages-new").exists()
