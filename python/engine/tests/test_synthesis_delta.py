"""Delta-synthesis foundation (spec § Incremental Updates, item 4)."""
from __future__ import annotations

import json

from engine import synthesis_delta as SD
from engine.schema import EvidenceSpan, ExtractedItem


def _item(lineage="new"):
    it = ExtractedItem(item_type="fact", summary="s",
                       evidence=[EvidenceSpan(text="q", source_ref="")])
    it.lineage = lineage
    return it


def test_is_changed_fact():
    assert SD.is_changed_fact(_item("new"))
    assert SD.is_changed_fact(_item("altered"))
    assert not SD.is_changed_fact(_item("same"))
    # Missing lineage defaults to new (a fresh/full run has no lineage).
    bare = ExtractedItem(item_type="fact", summary="s", evidence=[])
    assert SD.is_changed_fact(bare)


def test_group_is_affected():
    facts = {"work": [_item("same"), _item("altered"), _item("same")],
             "health": [_item("same")]}
    # Cites only unchanged facts → not affected.
    assert not SD.group_is_affected([("work", 0), ("health", 0)], facts)
    # Cites the altered fact → affected.
    assert SD.group_is_affected([("work", 0), ("work", 1)], facts)
    # Out-of-range / malformed refs are ignored, never crash.
    assert not SD.group_is_affected([("work", 99), ("nope", 0), 5], facts)
    assert not SD.group_is_affected(None, facts)


def test_prior_entities_for_sources(tmp_path, monkeypatch):
    import engine.vault as _vault
    fdir = tmp_path / "file-x"
    m = fdir / "stages" / "04-entities" / "phase_3_marker.json"
    m.parent.mkdir(parents=True)
    m.write_text(json.dumps({"entities": [
        {"canonical_id": "alice", "canonical_name": "Alice",
         "description": "Alice leads Product.", "role": "lead",
         "evidence_fact_refs": [["work", 0]]},
        {"canonical_id": "bob", "canonical_name": "Bob",
         "description": "Bob is an engineer."},
    ]}), encoding="utf-8")
    monkeypatch.setattr(_vault, "file_state_dir",
                        lambda src, create=False: fdir)

    prior = SD.prior_entities_for_sources(["x"])
    assert set(prior) == {"alice", "bob"}
    assert prior["alice"].description == "Alice leads Product."
    assert prior["alice"].evidence_fact_refs == [("work", 0)]
    # No canonical dir → empty (first import → full run).
    monkeypatch.setattr(_vault, "file_state_dir",
                        lambda src, create=False: None)
    assert SD.prior_entities_for_sources(["x"]) == {}


def _entity_fact(name, lineage):
    from engine.schema import Entity, EntityRef
    it = ExtractedItem(
        item_type="fact", summary="%s does something durable." % name,
        evidence=[EvidenceSpan(text="q", source_ref="")],
        entities=[EntityRef(entity=Entity(name=name, entity_type="person"),
                            role="subject")])
    it.lineage = lineage
    return it


def test_entity_grouping_carries_unaffected_entities(tmp_path, monkeypatch):
    """An entity whose facts are ALL unchanged AND that existed in prior
    canonical output is carried (prior annotation, out of the LLM batch);
    an entity touched by a new/altered fact is re-summarized."""
    from engine.models import Mode
    from engine.phases.entities import _slugify
    from engine.phases.entity_grouping import EntityGroupingPhase
    import engine.phases.entity_grouping as EG
    import engine.vault as _vault

    facts = {"work": [_entity_fact("Alice", "same"),
                      _entity_fact("Bob", "new")]}
    fdir = tmp_path / "file-x"
    m = fdir / "stages" / "04-entities" / "phase_3_marker.json"
    m.parent.mkdir(parents=True)
    m.write_text(json.dumps({"entities": [
        {"canonical_id": "alice", "canonical_name": "Alice",
         "description": "Alice leads Product.", "role": "lead"}]}),
        encoding="utf-8")
    monkeypatch.setattr(_vault, "file_state_dir",
                        lambda src, create=False: fdir)
    monkeypatch.setattr(EG, "fire_stage_done", lambda *a, **k: None)

    ph = EntityGroupingPhase.__new__(EntityGroupingPhase)
    ph._data = {"facts_by_topic": facts, "mode": Mode.TEE, "sources": ["x"]}
    out = ph.run_main(None).data

    by_slug = {_slugify(g.canonical_name): g.gid for g in out["groups"]}
    carried = out["carried_annotations"]
    batch_gids = {g.gid for b in out["batches"] for g in b}

    # Alice: unaffected (its fact is 'same') + prior → carried, NOT batched.
    assert by_slug["alice"] in carried
    assert carried[by_slug["alice"]]["description"] == "Alice leads Product."
    assert by_slug["alice"] not in batch_gids
    # Bob: new fact / no prior → re-summarized.
    assert by_slug["bob"] in batch_gids
    assert by_slug["bob"] not in carried


def test_entity_grouping_fresh_run_carries_nothing(tmp_path, monkeypatch):
    """No prior canonical entities → nothing carried, every entity batched
    (full synthesis, the no-precedent invariant)."""
    from engine.models import Mode
    from engine.phases.entity_grouping import EntityGroupingPhase
    import engine.phases.entity_grouping as EG
    import engine.vault as _vault

    facts = {"work": [_entity_fact("Alice", "same"),
                      _entity_fact("Bob", "same")]}
    monkeypatch.setattr(_vault, "file_state_dir",
                        lambda src, create=False: None)   # no prior
    monkeypatch.setattr(EG, "fire_stage_done", lambda *a, **k: None)
    ph = EntityGroupingPhase.__new__(EntityGroupingPhase)
    ph._data = {"facts_by_topic": facts, "mode": Mode.TEE, "sources": ["x"]}
    out = ph.run_main(None).data
    assert out["carried_annotations"] == {}
    batch_gids = {g.gid for b in out["batches"] for g in b}
    assert {g.gid for g in out["groups"]} <= batch_gids


def test_topic_is_affected():
    assert SD.topic_is_affected([_item("same"), _item("new")])
    assert SD.topic_is_affected([_item("altered")])
    assert not SD.topic_is_affected([_item("same"), _item("same")])
    assert not SD.topic_is_affected([])


def test_patterns_carries_unaffected_topics(tmp_path, monkeypatch):
    """A topic whose facts are all unchanged carries its prior canonical
    patterns (seeded into `_existing`, out of `_pending`); a topic with a
    changed fact re-synthesizes. Fresh run seeds nothing."""
    from kernel.abstractions import PhaseResult

    from engine.models import Mode
    from engine.phases.patterns import PatternsPhase
    import engine.vault as _vault

    fdir = tmp_path / "file-x"
    pdir = fdir / "stages" / "05-patterns" / "patterns"
    pdir.mkdir(parents=True)
    (pdir / "work.json").write_text(
        json.dumps([{"name": "Work P", "description": "prior work"}]),
        encoding="utf-8")
    (pdir / "health.json").write_text(
        json.dumps([{"name": "Health P", "description": "prior health"}]),
        encoding="utf-8")
    monkeypatch.setattr(_vault, "file_state_dir",
                        lambda src, create=False: fdir)

    facts = {"work": [_item("same"), _item("same")],   # unaffected → carry
             "health": [_item("altered")]}             # affected → synthesize
    ph = PatternsPhase.__new__(PatternsPhase)
    ph.init_from_memory(PhaseResult(
        {"mode": Mode.TEE, "facts_by_topic": facts, "sources": ["x"],
         "run_dir": None}))
    assert "work" in ph._existing and "work" not in ph._pending
    assert "health" in ph._pending and "health" not in ph._existing

    # Fresh run: no prior → both topics pending.
    monkeypatch.setattr(_vault, "file_state_dir",
                        lambda src, create=False: None)
    ph2 = PatternsPhase.__new__(PatternsPhase)
    ph2.init_from_memory(PhaseResult(
        {"mode": Mode.TEE, "facts_by_topic": facts, "sources": ["x"],
         "run_dir": None}))
    assert set(ph2._pending) == {"work", "health"}


def _patterns_phase(facts, sources=("x",)):
    from kernel.abstractions import PhaseResult
    from engine.models import Mode
    from engine.phases.patterns import PatternsPhase
    ph = PatternsPhase.__new__(PatternsPhase)
    ph.init_from_memory(PhaseResult(
        {"mode": Mode.TEE, "facts_by_topic": facts, "sources": list(sources),
         "run_dir": None}))
    return ph


def test_patterns_carries_a_topic_last_answered_with_no_patterns(tmp_path, monkeypatch):
    """A topic the model answered with no patterns has no topic file; the
    marker records it, and while its facts are unchanged it is not asked
    again (nor shown: it stays out of the carried patterns)."""
    import engine.vault as _vault
    fdir = tmp_path / "file-x"
    m = fdir / "stages" / "05-patterns" / "phase_1_marker.json"
    m.parent.mkdir(parents=True)
    m.write_text(json.dumps({"topics": {}, "empty_topics": ["housing"]}),
                 encoding="utf-8")
    monkeypatch.setattr(_vault, "file_state_dir",
                        lambda src, create=False: fdir)
    ph = _patterns_phase({"housing": [_item("same")] * 3})
    assert ph._pending == {} and "housing" not in ph._existing
    assert ph._carried_empty == {"housing"}
    # A changed fact asks again.
    ph = _patterns_phase({"housing": [_item("same"), _item("new"), _item("same")]})
    assert "housing" in ph._pending and ph._carried_empty == set()


def test_patterns_records_an_empty_answer_but_not_a_failed_call(monkeypatch):
    """Only a literal empty answer from a call that succeeded is recorded as
    empty. A call that came back with nothing, with something unparseable,
    with patterns that validation discarded (they cite no fact the prompt
    held), or with a ``[]`` left by a capped or skipped call is not: it is
    asked again next run. None reaches the patterns output, and a carried
    empty topic is recorded again."""
    from kernel.enums import LlmStatus as S
    import engine.phases.patterns as PP
    monkeypatch.setattr(PP, "set_call_category", lambda *a, **k: None)
    monkeypatch.setattr(PP, "record_call_counts", lambda *a, **k: None)
    monkeypatch.setattr(PP, "fire_stage_done", lambda *a, **k: None)
    facts = {t: [_item("new")] * 3
             for t in ("housing", "work", "travel", "finance", "capped",
                       "skipped")}
    ph = _patterns_phase(facts)
    ph._carried_empty = {"health"}
    ph._topic_maps, ph._reval_by_topic = {}, {}   # set by __init__
    ungrounded = ('[{"name": "Rent", "description": "x", "count": 2,'
                  ' "sources": [{"id": 999, "confidence": 0.9}]}]')
    payloads = {"housing": ("[]", S.SUCCESS_EMPTY),
                "work": ("not json", S.PARSE_ERROR), "travel": (None, S.OTHER),
                "finance": (ungrounded, S.OK),
                "capped": ("[]", S.CAP_HIT), "skipped": ("[]", S.SKIPPED)}

    class Call:
        def __init__(self, topic):
            self.topic, self.context = topic, {}

    ph._prep_topic = lambda topic, facts: {"topic": topic}
    ph._build_call = lambda ctx, prev: (
        ph._topic_maps.__setitem__(ctx["topic"], []) or Call(ctx["topic"]))

    class Resp:
        def __init__(self, payload, status):
            self.payload, self.status = payload, status

    class Fut:
        def __init__(self, call):
            self.call = call

        def result(self):
            return [Resp(*payloads[self.call.topic])]

        def add_done_callback(self, fn):
            fn(self)

    class Env:
        def run(self, call):
            return Fut(call)

    out = ph.run_main(Env()).data
    assert out["empty_pattern_topics"] == ["health", "housing"]
    assert not set(out["patterns_by_topic"]) & {
        "health", "housing", "work", "travel", "finance", "capped", "skipped"}


def test_patterns_marker_records_empty_topics_without_a_topic_file(tmp_path):
    """The run tree lists the topic files: an empty topic gets none, only a
    line in the stage marker."""
    from engine.phases.patterns import patterns_stage_hooks
    dumped = {}

    class Ctx:
        def dump(self, rel, data):
            dumped[rel] = data

        def log_write(self, *_a, **_k):
            pass

    hooks = patterns_stage_hooks(Ctx())
    hooks["on_topic_done"]("housing", [])
    from kernel.enums import PhaseName
    hooks["on_stage_done"][PhaseName.PATTERNS](
        {"patterns_by_topic": {}, "empty_pattern_topics": ["housing"]})
    assert list(dumped) == ["stages/05-patterns/phase_1_marker.json"]
    assert dumped["stages/05-patterns/phase_1_marker.json"] == {
        "topics": {}, "total_patterns": 0, "empty_topics": ["housing"]}


def test_any_fact_changed():
    assert SD.any_fact_changed({"work": [_item("same"), _item("new")]})
    assert SD.any_fact_changed({"a": [_item("same")], "b": [_item("altered")]})
    assert not SD.any_fact_changed({"work": [_item("same"), _item("same")]})
    assert not SD.any_fact_changed({})
    assert not SD.any_fact_changed(None)


def test_render_entity_block_keep_or_edit(tmp_path):
    """A prior summary + fact_states add the keep-or-edit line and section
    the facts by state (words, no glyphs); without them the block is flat."""
    from engine.phases.entities import _Group, _render_entity_block

    g = _Group(gid="g1", canonical_name="Alice", entity_type="person",
               mention_count=2)
    g.facts = [("work", 0, "Alice shipped v2.", None),
               ("work", 1, "Alice hired Bob.", None)]

    plain = _render_entity_block(g, [], {"g1": g})
    assert "prior description" not in plain
    assert "UPDATED" not in plain   # flat on the full path

    fed = _render_entity_block(
        g, [], {"g1": g},
        prior_summary="Alice leads Product.",
        fact_states={("work", 0): "unchanged", ("work", 1): "updated"})
    assert 'prior description' in fed
    assert '"Alice leads Product."' in fed
    # Sectioned by state; the moved fact under UPDATED, the other UNCHANGED.
    assert "UPDATED:" in fed and "UNCHANGED:" in fed
    assert "(work/1)" in fed and "(work/0)" in fed


def test_entity_grouping_keep_or_edit_feed(tmp_path, monkeypatch):
    """An entity that existed before AND is touched by a changed fact goes
    to summarize WITH its prior description + the moved fact marked."""
    from engine.models import Mode
    from engine.phases.entities import _slugify
    from engine.phases.entity_grouping import EntityGroupingPhase
    import engine.phases.entity_grouping as EG
    import engine.vault as _vault

    facts = {"work": [_entity_fact("Alice", "altered")]}   # Alice's fact moved
    fdir = tmp_path / "file-x"
    m = fdir / "stages" / "04-entities" / "phase_3_marker.json"
    m.parent.mkdir(parents=True)
    m.write_text(json.dumps({"entities": [
        {"canonical_id": "alice", "canonical_name": "Alice",
         "description": "Alice leads Product.", "role": "lead"}]}),
        encoding="utf-8")
    monkeypatch.setattr(_vault, "file_state_dir",
                        lambda src, create=False: fdir)
    monkeypatch.setattr(EG, "fire_stage_done", lambda *a, **k: None)

    ph = EntityGroupingPhase.__new__(EntityGroupingPhase)
    ph._data = {"facts_by_topic": facts, "mode": Mode.TEE, "sources": ["x"]}
    out = ph.run_main(None).data

    gid = {_slugify(g.canonical_name): g.gid for g in out["groups"]}["alice"]
    # Affected → NOT carried, but fed its prior description + fact states.
    assert gid not in out["carried_annotations"]
    assert out["prior_summaries"][gid] == "Alice leads Product."
    assert out["fact_states_by_gid"][gid][("work", 0)] == "updated"


def test_patterns_build_prompt_keep_or_edit():
    """prior_patterns → delta-sectioned facts (UNCHANGED/NEW/UPDATED) + a
    keep-or-edit block, in words not glyphs; ids preserved. None (full
    path) → flat list, no sections (byte-identical)."""
    from engine.schema import Pattern
    from engine.phases.patterns import _build_prompt

    facts = [_item("altered"), _item("same"), _item("altered")]
    plain = _build_prompt(facts, "work", 5)
    assert "PRIOR PATTERNS" not in plain
    assert "UPDATED facts" not in plain   # no sections on the full path

    prior = [Pattern(name="Ships fast", description="X ships weekly.",
                     domain="work")]
    fed = _build_prompt(facts, "work", 5, prior)
    assert "PRIOR PATTERNS" in fed
    assert '"Ships fast": X ships weekly.' in fed
    # Sectioned by state; the altered facts [1],[3] sit under UPDATED, the
    # 'same' [2] under UNCHANGED — ids kept, no glyphs.
    assert "UPDATED facts" in fed and "UNCHANGED facts" in fed
    assert "[1]" in fed and "[2]" in fed and "[3]" in fed
    assert "UNCHANGED" in fed.split("UPDATED")[0]   # unchanged section first


def test_insights_build_prompt_keep_or_edit():
    """prior_output appends the keep-or-edit block; None → no block."""
    from engine.schema import Insight, InsightOutput
    from engine.phases.insights import _build_prompt

    patterns = {}   # empty patterns render fine; we only assert the block
    plain, _ = _build_prompt(patterns, 3, 2)
    assert "PRIOR INSIGHTS" not in plain

    prior = InsightOutput(cross_domain=[Insight(
        name="Overcommits", description="Takes on too much at once.",
        mechanism="m", implication="i", domains=["work"])])
    fed, _ = _build_prompt(patterns, 3, 2, None, prior)
    assert "PRIOR INSIGHTS" in fed
    assert "Overcommits: Takes on too much at once." in fed


def _action(rec):
    from engine.schema import Action
    return Action(recommendation=rec, objective="o", why="w",
                  immediate_action="a", habit="h", success_metric="s",
                  horizon="short", review_date="2026-01-01")


def test_actions_build_prompt_keep_or_edit():
    """prior_actions appends the keep-or-edit block; None → no block."""
    from engine.schema import Insight, InsightOutput
    from engine.phases.actions import _build_prompt

    io = InsightOutput(cross_domain=[Insight(
        name="I", description="d", mechanism="m", implication="i",
        domains=["work"])])
    plain, _ = _build_prompt(io, 5)
    assert "PRIOR ACTIONS" not in plain

    fed, _ = _build_prompt(io, 5, [_action("Block deep-work mornings")])
    assert "PRIOR ACTIONS" in fed
    assert "- Block deep-work mornings" in fed


def test_prior_readers_none_on_partial_canonical(tmp_path, monkeypatch):
    """Canonical dir EXISTS (fast ran) but the synthesis markers don't yet
    (first full run) → readers return None, never crash. Regression: the
    live first-full-run FileNotFoundError from unguarded _load_insights/
    _load_actions."""
    import engine.vault as _vault
    fdir = tmp_path / "file-x"
    (fdir / "stages" / "00-ingestion").mkdir(parents=True)   # dir exists, no synth markers
    monkeypatch.setattr(_vault, "file_state_dir",
                        lambda src, create=False: fdir)
    assert SD.prior_insights_for_sources(["x"]) is None
    assert SD.prior_actions_for_sources(["x"]) is None
    assert SD.prior_patterns_for_sources(["x"]) == {}
    assert SD.prior_entities_for_sources(["x"]) == {}


def test_patterns_deletion_forces_resynth(tmp_path, monkeypatch):
    """A topic whose current facts are all unchanged but that LOST a fact
    (deletion_affected) must re-synthesize, not carry its prior patterns —
    otherwise a pattern grounded in the deleted fact survives stale."""
    from kernel.abstractions import PhaseResult
    from engine.models import Mode
    from engine.phases.patterns import PatternsPhase
    import engine.vault as _vault

    fdir = tmp_path / "file-x"
    pdir = fdir / "stages" / "05-patterns" / "patterns"
    pdir.mkdir(parents=True)
    (pdir / "work.json").write_text(
        json.dumps([{"name": "Work P", "description": "prior work"}]),
        encoding="utf-8")
    monkeypatch.setattr(_vault, "file_state_dir",
                        lambda src, create=False: fdir)

    facts = {"work": [_item("same"), _item("same")]}   # survivors all unchanged
    ph = PatternsPhase.__new__(PatternsPhase)
    ph.init_from_memory(PhaseResult({
        "mode": Mode.TEE, "facts_by_topic": facts, "sources": ["x"],
        "run_dir": None,
        "deletion_affected": {"topics": ["work"], "entity_names": [], "any": True},
    }))
    # Lost a fact → re-synthesize, not carried.
    assert "work" in ph._pending and "work" not in ph._existing


def test_entity_grouping_deletion_forces_resummarize(tmp_path, monkeypatch):
    """An entity whose facts are all unchanged but that a DELETED fact named
    must re-summarize (not carry a description grounded in the removed fact)."""
    from engine.models import Mode
    from engine.phases.entities import _slugify
    from engine.phases.entity_grouping import EntityGroupingPhase
    import engine.phases.entity_grouping as EG
    import engine.vault as _vault

    facts = {"work": [_entity_fact("Alice", "same")]}   # Alice's fact unchanged
    fdir = tmp_path / "file-x"
    m = fdir / "stages" / "04-entities" / "phase_3_marker.json"
    m.parent.mkdir(parents=True)
    m.write_text(json.dumps({"entities": [
        {"canonical_id": "alice", "canonical_name": "Alice",
         "description": "Alice leads Product.", "role": "lead"}]}),
        encoding="utf-8")
    monkeypatch.setattr(_vault, "file_state_dir",
                        lambda src, create=False: fdir)
    monkeypatch.setattr(EG, "fire_stage_done", lambda *a, **k: None)

    ph = EntityGroupingPhase.__new__(EntityGroupingPhase)
    ph._data = {"facts_by_topic": facts, "mode": Mode.TEE, "sources": ["x"],
                "deletion_affected": {"topics": [], "entity_names": ["Alice"],
                                      "any": True}}
    out = ph.run_main(None).data
    gid = {_slugify(g.canonical_name): g.gid for g in out["groups"]}["alice"]
    batch_gids = {g.gid for b in out["batches"] for g in b}
    # Lost a fact → re-summarized (batched), NOT carried.
    assert gid in batch_gids
    assert gid not in out["carried_annotations"]


def test_patterns_build_prompt_shows_deleted_tombstones():
    """deleted_facts render a DELETED section (words, no citable ids); absent
    without them (flat full path)."""
    from engine.phases.patterns import _build_prompt

    facts = [_item("same")]
    deleted = [{"summary": "Old trip to Rome.", "topics": ["travel"],
                "entities": ["Alex"], "occurred_at": "2024-01-01",
                "item_type": "event"}]
    plain = _build_prompt(facts, "travel", 5)
    assert "DELETED since last run" not in plain
    fed = _build_prompt(facts, "travel", 5, None, deleted)
    assert "DELETED since last run" in fed
    assert "Old trip to Rome." in fed


def test_render_entity_block_shows_deleted_tombstones():
    from engine.phases.entities import _Group, _render_entity_block

    g = _Group(gid="g1", canonical_name="Alice", entity_type="person")
    g.facts = [("work", 0, "Alice ships.", None)]
    deleted = [{"summary": "Alice left the board.", "occurred_at": "2023-01-01"}]
    plain = _render_entity_block(g, [], {"g1": g})
    assert "DELETED" not in plain          # full path has no tombstone section
    fed = _render_entity_block(g, [], {"g1": g}, deleted_facts=deleted)
    assert "DELETED since last run" in fed
    assert "Alice left the board." in fed


def test_entity_keep_signal_copies_prior_description_verbatim():
    """Per-stage revalidation: keep:true + a prior summary → the prior
    description is copied byte-for-byte; a fresh description is used as-is."""
    from engine.phases.entities import _Group, _parse_per_entity_response

    g = _Group(gid="g1", canonical_name="Alex", entity_type="person")
    gid_map = {"g1": g}
    prior = {"g1": "Alex is the subject's climbing partner."}

    kept, err = _parse_per_entity_response(
        '{"entities":[{"group_id":"g1","canonical_name":"Alex",'
        '"role":"friend","keep":true,"is_subject_likelihood":0.0}]}',
        [g], gid_map, prior_summaries=prior)
    assert err is False
    assert kept["g1"]["description"] == "Alex is the subject's climbing partner."

    fresh, _ = _parse_per_entity_response(
        '{"entities":[{"group_id":"g1","canonical_name":"Alex",'
        '"role":"friend","description":"Alex now co-leads the trips.",'
        '"is_subject_likelihood":0.0}]}',
        [g], gid_map, prior_summaries=prior)
    assert fresh["g1"]["description"] == "Alex now co-leads the trips."

    # keep:true with NO prior (fresh entity) → falls back to the emitted text.
    nofallback, _ = _parse_per_entity_response(
        '{"entities":[{"group_id":"g1","canonical_name":"Alex",'
        '"role":"friend","keep":true,"description":"d",'
        '"is_subject_likelihood":0.0}]}',
        [g], gid_map, prior_summaries={})
    assert nofallback["g1"]["description"] == "d"


def test_entity_render_block_documents_keep_signal():
    from engine.phases.entities import _Group, _render_entity_block

    g = _Group(gid="g1", canonical_name="Alex", entity_type="person")
    g.facts = [("work", 0, "Alex ships.", None)]
    fed = _render_entity_block(g, [], {"g1": g},
                               prior_summary="Alex is the lead.")
    assert '"keep": true' in fed          # the keep instruction is shown
    assert "Alex is the lead." in fed


def test_entity_grouping_threads_deleted_tombstones(tmp_path, monkeypatch):
    """A deleted fact naming an entity rides deleted_facts_by_gid to the
    summarize block."""
    from engine.models import Mode
    from engine.phases.entities import _slugify
    from engine.phases.entity_grouping import EntityGroupingPhase
    import engine.phases.entity_grouping as EG
    import engine.vault as _vault

    facts = {"work": [_entity_fact("Alice", "same")]}
    monkeypatch.setattr(_vault, "file_state_dir",
                        lambda src, create=False: None)
    monkeypatch.setattr(EG, "fire_stage_done", lambda *a, **k: None)
    ph = EntityGroupingPhase.__new__(EntityGroupingPhase)
    ph._data = {"facts_by_topic": facts, "mode": Mode.TEE, "sources": ["x"],
                "deletion_affected": {
                    "topics": ["work"], "entity_names": ["Alice"], "any": True,
                    "facts": [{"summary": "Alice left the board.",
                               "topics": ["work"], "entities": ["Alice"],
                               "occurred_at": "2023-01-01", "item_type": "fact"}]}}
    out = ph.run_main(None).data
    gid = {_slugify(g.canonical_name): g.gid for g in out["groups"]}["alice"]
    assert gid in out["deleted_facts_by_gid"]
    assert out["deleted_facts_by_gid"][gid][0]["summary"] == "Alice left the board."


def test_classify_by_content():
    cur = [("a", "X"), ("b", "Y2"), ("c", "Z")]
    prior = [("a", "X"), ("b", "Y1"), ("d", "W")]
    states, deleted = SD.classify_by_content(
        cur, prior, key_of=lambda t: t[0], content_of=lambda t: t[1])
    assert states == {"a": "unchanged", "b": "updated", "c": "new"}
    assert [d[0] for d in deleted] == ["d"]
    # No prior → all new, nothing deleted.
    states2, deleted2 = SD.classify_by_content(
        cur, [], key_of=lambda t: t[0], content_of=lambda t: t[1])
    assert set(states2.values()) == {"new"} and deleted2 == []


def test_insights_build_prompt_sections_patterns():
    from engine.schema import Pattern
    from engine.phases.insights import _build_prompt

    patterns = {"work": [Pattern(name="P1", description="d1", domain="work"),
                         Pattern(name="P2", description="d2", domain="work")]}
    flat, _ = _build_prompt(patterns, 3, 2)
    assert "UNCHANGED patterns" not in flat

    states = {("work", "P1"): "unchanged", ("work", "P2"): "updated"}
    deleted = [Pattern(name="Old", description="gone", domain="work")]
    prompt, imap = _build_prompt(patterns, 3, 2, None, None, states, deleted)
    assert "UNCHANGED patterns" in prompt and "UPDATED patterns" in prompt
    assert "DELETED patterns" in prompt and "Old: gone" in prompt
    assert "[1]" in prompt and "[2]" in prompt       # ids preserved
    assert imap == [("work", 0), ("work", 1)]        # map unchanged


def test_actions_build_prompt_sections_insights():
    from engine.schema import Insight, InsightOutput
    from engine.phases.actions import _build_prompt

    io = InsightOutput(cross_domain=[Insight(
        name="I1", description="d1", mechanism="m", implication="i",
        domains=["work"])])
    states = {("cross_domain", "I1"): "updated"}
    deleted = [Insight(name="Old", description="gone", mechanism="",
                       implication="", domains=[])]
    prompt, _ = _build_prompt(io, 5, None, states, deleted)
    assert "UPDATED insights" in prompt
    assert "DELETED insights" in prompt and "Old: gone" in prompt


def test_context_block_sections_entities():
    from engine.schema import (EntityRecord, EntitiesOutput,
                               build_context_block)
    ents = [EntityRecord(canonical_id="alice", canonical_name="Alice",
                         entity_type="person", description="leads"),
            EntityRecord(canonical_id="bob", canonical_name="Bob",
                         entity_type="person", description="eng")]
    out = EntitiesOutput(subject=None, entities=ents, relations=[])
    flat = build_context_block(out)
    assert "UNCHANGED:" not in flat

    states = {"alice": "unchanged", "bob": "new"}
    deleted = [EntityRecord(canonical_id="carol", canonical_name="Carol",
                            entity_type="person", description="left the team")]
    block = build_context_block(out, entity_states=states,
                                deleted_entities=deleted)
    assert "UNCHANGED:" in block and "NEW:" in block
    assert "DELETED (removed since last run):" in block and "carol" in block


def test_dedupe_rows_sectioned():
    from engine.schema import EntityRecord
    from engine.phases.entities import _render_dedupe_rows
    recs = [EntityRecord(canonical_id="a", canonical_name="A",
                         entity_type="person"),
            EntityRecord(canonical_id="b", canonical_name="B",
                         entity_type="person")]
    flat = _render_dedupe_rows(recs)
    assert "UNCHANGED entities" not in flat
    out = _render_dedupe_rows(recs, states={"a": "unchanged", "b": "updated"})
    assert "UNCHANGED entities" in out and "UPDATED entities" in out
    assert "a | A" in out and "b | B" in out   # rows still carry canonical ids


def test_prior_dirs_from_data_prefers_set_override(tmp_path, monkeypatch):
    """The per-vault chokepoint: `prior_state_dirs` (consolidation/set path)
    wins over `sources` (per-file path); absent it, dirs resolve from sources."""
    from engine import synthesis_delta as SD
    import engine.vault as _vault

    setdir = tmp_path / "set-vault"
    setdir.mkdir()
    # explicit override → used verbatim, sources ignored
    dirs = SD.prior_dirs_from_data(
        {"prior_state_dirs": [setdir], "sources": ["/some/file.md"]})
    assert dirs == [setdir]

    # no override → resolve from sources via file_state_dir
    fdir = tmp_path / "file-x"
    fdir.mkdir()
    monkeypatch.setattr(_vault, "file_state_dir",
                        lambda src, create=True: str(fdir) if src == "x.md" else None)
    dirs2 = SD.prior_dirs_from_data({"sources": ["x.md", "missing.md"]})
    assert dirs2 == [fdir]                       # resolved one, skipped the miss

    assert SD.prior_dirs_from_data({}) == []     # nothing → empty


def test_carried_topics_are_persisted_to_disk():
    """Delta-synthesis carry (#1136) drops the patterns of UNCHANGED topics: it
    seeds them into `_existing` in-memory but the plan hook only persists
    SYNTHESIZED topics, so the wholesale stage-swap publish deletes the carried
    topic's per-topic file. The plan hook must dump the carried topics too."""
    from engine.phases.patterns import patterns_stage_hooks
    from engine.schema import Pattern

    dumped: dict = {}

    class _Ctx:
        def log_stage(self, *a): pass
        def log_write(self, *a): pass
        def reemit_total(self, *a): pass
        def emit(self): pass
        def dump(self, rel, obj): dumped[rel] = obj

    hooks = patterns_stage_hooks(_Ctx())
    carried = [Pattern(name="Strict shutdown", description="d", domain="work",
                       id="pattern-abc", fact_deps=["f1"],
                       source_facts=[(0, 1.0)])]
    existing = {"work": carried}                 # an UNCHANGED topic, carried
    pending = {"health": [object(), object(), object()]}  # a changed topic
    hooks["on_patterns_planned"](existing, pending)

    # The carried 'work' topic MUST be written to its per-topic file, or the
    # publish drops it. (Fails before the fix — only synthesized topics persist.)
    assert "stages/05-patterns/patterns/work.json" in dumped
    rec = dumped["stages/05-patterns/patterns/work.json"][0]
    assert rec["id"] == "pattern-abc" and rec["fact_deps"] == ["f1"]
