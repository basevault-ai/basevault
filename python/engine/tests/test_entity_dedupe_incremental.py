"""Incremental dedupe: only re-judge merge pairs where a description changed
(delta synthesis, item 4)."""
from __future__ import annotations

import json

import engine.phases.entity_dedupe as ED
from engine.models import Mode
from engine.phases.entity_dedupe import EntityDedupePhase
from engine.schema import EntityRecord


def _rec(cid, desc, etype="person"):
    return EntityRecord(canonical_id=cid, canonical_name=cid.title(),
                        entity_type=etype, description=desc)


def _seed_prior(fdir, entities):
    m = fdir / "stages" / "04-entities" / "phase_3_marker.json"
    m.parent.mkdir(parents=True)
    m.write_text(json.dumps({"entities": entities}), encoding="utf-8")


def _phase(records, sources=("x",)):
    ph = EntityDedupePhase.__new__(EntityDedupePhase)
    ph._data = {"sources": list(sources), "mode": Mode.TEE}
    ph._records = records
    ph._mode = Mode.TEE
    ph._model = "test-model"
    return ph


def test_record_states_none_without_prior(monkeypatch):
    monkeypatch.setattr("engine.vault.file_state_dir",
                        lambda src, create=False: None)
    ph = _phase([_rec("alice", "Alice leads Product.")])
    assert ph._record_states() is None   # fresh run → consider every pair, flat


def test_record_states_classifies_new_updated_unchanged(tmp_path, monkeypatch):
    fdir = tmp_path / "file-x"
    _seed_prior(fdir, [
        {"canonical_id": "alice", "canonical_name": "Alice",
         "description": "Alice leads Product."},
        {"canonical_id": "bob", "canonical_name": "Bob",
         "description": "Bob is an engineer."},
    ])
    monkeypatch.setattr("engine.vault.file_state_dir",
                        lambda src, create=False: fdir)
    ph = _phase([
        _rec("alice", "Alice leads Product."),      # desc same → unchanged
        _rec("bob", "Bob now manages the team."),   # desc edited → updated
        _rec("carol", "Carol just joined."),        # no prior → new
    ])
    assert ph._record_states() == {
        "alice": "unchanged", "bob": "updated", "carol": "new"}


def test_skips_call_when_nothing_changed(tmp_path, monkeypatch):
    fdir = tmp_path / "file-x"
    _seed_prior(fdir, [{"canonical_id": "alice", "canonical_name": "Alice",
                        "description": "Alice leads Product."}])
    monkeypatch.setattr("engine.vault.file_state_dir",
                        lambda src, create=False: fdir)
    ph = _phase([_rec("alice", "Alice leads Product.")])   # description matches
    captured = {}
    ph._finalize = lambda merges: captured.setdefault("merges", merges)

    class BoomEnv:
        def run(self, call):
            raise AssertionError("dedupe LLM called when nothing changed")

    ph.run_main(BoomEnv())
    assert captured["merges"] == []   # skipped call, inherited prior (no merges)


def test_drops_both_unchanged_merge_pairs(tmp_path, monkeypatch):
    fdir = tmp_path / "file-x"
    _seed_prior(fdir, [
        {"canonical_id": "alice", "canonical_name": "Alice",
         "description": "Alice leads Product."},
        {"canonical_id": "alicia", "canonical_name": "Alicia",
         "description": "Alicia leads Product."},
        {"canonical_id": "bob", "canonical_name": "Bob",
         "description": "Bob is an engineer."},
        {"canonical_id": "bobby", "canonical_name": "Bobby",
         "description": "Bobby is an engineer."},
    ])
    monkeypatch.setattr("engine.vault.file_state_dir",
                        lambda src, create=False: fdir)
    ph = _phase([
        _rec("alice", "Alice now runs Product and Design."),  # changed
        _rec("alicia", "Alicia leads Product."),              # unchanged
        _rec("bob", "Bob is an engineer."),                   # unchanged
        _rec("bobby", "Bobby is an engineer."),               # unchanged
    ])
    captured = {}
    ph._finalize = lambda merges: captured.setdefault("merges", merges)
    monkeypatch.setattr(ED, "set_call_category", lambda *a, **k: None)
    ph._build_call = lambda step, prev: "CALL"

    class FakeResp:
        payload = json.dumps({"merges": [
            {"a_id": "alice", "b_id": "alicia", "confidence": 0.9},
            {"a_id": "bob", "b_id": "bobby", "confidence": 0.9},
        ]})

    class FakeFuture:
        def result(self):
            return [FakeResp()]

    class FakeEnv:
        def run(self, call):
            return FakeFuture()

    # _filter_dedupe_merges passes both through (quality gates satisfied);
    # the changed-pair gate must drop bob↔bobby (both unchanged) and keep
    # alice↔alicia (alice's description moved).
    monkeypatch.setattr(ED, "_filter_dedupe_merges",
                        lambda raw, recs, mode, model, execution_env=None: [
                            dict(m) for m in raw])
    ph.run_main(FakeEnv())
    kept = {(m["a_id"], m["b_id"]) for m in captured["merges"]}
    assert kept == {("alice", "alicia")}
