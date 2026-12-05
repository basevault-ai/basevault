"""Patterns revalidation parse (spec § Per-stage revalidation)."""
from __future__ import annotations

from engine import revalidation as RV
from engine.schema import ExtractedItem, EvidenceSpan, Pattern
from engine.phases.patterns import _parse_patterns_reval


def _fact(fid, lineage="same"):
    it = ExtractedItem(item_type="fact", summary="s",
                       evidence=[EvidenceSpan(text="q", source_ref="")])
    it.fact_id, it.lineage = fid, lineage
    return it


def _run(env_json, prior, fact_states, facts, cap=6):
    return _parse_patterns_reval(
        env_json, "travel", prior, fact_states,
        dedup_to_orig=[[i] for i in range(len(facts))], facts=facts, cap=cap)


def test_keep_is_verbatim_and_edit_is_field_delta():
    prior = [Pattern(name="Guarantor role overload", description="da",
                     domain="travel", id="p1", fact_deps=["f1"],
                     source_facts=[(0, 1.0)]),
             Pattern(name="Advance travel", description="db", domain="travel",
                     id="p2", fact_deps=["f2"], source_facts=[(1, 1.0)])]
    facts = [_fact("f1", "same"), _fact("f2", "altered")]
    states = {"f1": RV.UNCHANGED, "f2": RV.ALTERED}
    pats, needs = _run(
        '{"keep":["p1"],"edit":[{"id":"p2","description":"db-new"}]}',
        prior, states, facts)
    by = {p.id: p for p in pats}
    assert by["p1"].name == "Guarantor role overload" and by["p1"].description == "da"
    assert by["p2"].name == "Advance travel"        # NAME untouched
    assert by["p2"].description == "db-new"          # only field changed
    assert needs == []          # nothing left unmentioned → no retry


def test_new_resolves_cited_facts_and_mints_id():
    prior = [Pattern(name="A", description="da", domain="travel", id="p1",
                     fact_deps=["f1"], source_facts=[(0, 1.0)])]
    facts = [_fact("f1", "same"), _fact("f2", "new")]
    states = {"f1": RV.UNCHANGED, "f2": RV.NEW}
    pats, _ = _run(
        '{"keep":["p1"],"new":[{"name":"New pat","description":"d",'
        '"sources":[{"id":2,"confidence":0.9}]}]}',
        prior, states, facts)
    new = [p for p in pats if p.name == "New pat"][0]
    assert new.id.startswith("pattern-")             # minted
    assert new.fact_deps == ["f2"]                   # cited [2] → f2


def test_drop_and_dep_reconcile():
    prior = [Pattern(name="A", description="da", domain="travel", id="p1",
                     fact_deps=["f1", "f2"], source_facts=[(0, 1.0), (1, 1.0)]),
             Pattern(name="B", description="db", domain="travel", id="p2",
                     fact_deps=["f3"], source_facts=[(2, 1.0)])]
    facts = [_fact("f1", "same"), _fact("f2", "same"), _fact("f3", "same")]
    states = {"f1": RV.UNCHANGED, "f2": RV.DELETED, "f3": RV.UNCHANGED}
    pats, _ = _run('{"keep":["p1"],"drop":["p2"]}', prior, states, facts)
    by = {p.id: p for p in pats}
    assert "p2" not in by                            # dropped
    assert by["p1"].fact_deps == ["f1"]              # f2 (deleted) reconciled out


def test_new_pattern_requires_a_fresh_fact():
    """A new pattern must cite >=1 NEW/ALTERED fact; one resting only on an
    UNCHANGED fact is dropped."""
    facts = [_fact("f1", "same"), _fact("f2", "new")]
    states = {"f1": RV.UNCHANGED, "f2": RV.NEW}
    pats, _ = _run(
        '{"new":['
        '{"name":"stale","description":"d","sources":[{"id":1,"confidence":0.9}]},'
        '{"name":"fresh","description":"d","sources":[{"id":2,"confidence":0.9}]}]}',
        [], states, facts)
    names = {p.name for p in pats}
    assert "fresh" in names and "stale" not in names
