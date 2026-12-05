"""Insights revalidation parse (spec § Per-stage revalidation)."""
from __future__ import annotations

from engine import revalidation as RV
from engine.schema import Insight, Pattern
from engine.phases.insights import _parse_insights_reval


def _ins(scope, iid, name, desc, deps):
    return (scope, Insight(name=name, description=desc, mechanism="m",
                           implication="i", domains=["a", "b"], id=iid,
                           pattern_deps=deps))


def test_keep_verbatim_edit_delta_new_and_scope():
    prior = [_ins("cross_domain", "i1", "Advance scheduling", "d1", ["p1"]),
             _ins("critical", "i2", "Guarantor overload", "d2", ["p2"])]
    # p3 is NEW — it's what justifies minting the new insight below.
    pattern_states = {"p1": RV.UNCHANGED, "p2": RV.ALTERED, "p3": RV.NEW}
    pbt = {"work": [Pattern(name="P1", description="pd1", domain="work",
                            id="p3")]}
    index_map = [("work", 0)]          # prompt [1] → work[0] = pattern p3
    env = ('{"keep":["i1"],'
           '"edit":[{"id":"i2","description":"d2-new"}],'
           '"new":[{"name":"New ins","description":"nd","mechanism":"m",'
           '"implication":"i","domains":["x"],"scope":"critical",'
           '"sources":[{"id":1,"confidence":0.9}]}]}')
    out, _needs = _parse_insights_reval(env, prior, pattern_states, index_map,
                                        pbt, cross_cap=3, critical_cap=3)
    by = {i.id: i for i in out.cross_domain + out.critical}
    assert by["i1"].name == "Advance scheduling" and by["i1"].description == "d1"
    assert by["i2"].name == "Guarantor overload"      # name untouched
    assert by["i2"].description == "d2-new"            # field delta only
    new = [i for i in out.critical if i.name == "New ins"][0]
    assert new.id.startswith("insight-") and new.pattern_deps == ["p3"]
    # scope preserved from prior: i1 cross-domain, i2 critical
    assert "i1" in {i.id for i in out.cross_domain}
    assert "i2" in {i.id for i in out.critical}


def test_kept_insights_survive_shrunk_per_scope_cap():
    """A per-scope cap that shrank between runs (critical_cap 2→1) must NOT
    truncate a KEPT insight — the total cap governs, scope is only routing."""
    prior = [_ins("critical", "i1", "A", "da", ["p1"]),
             _ins("critical", "i2", "B", "db", ["p2"])]
    pattern_states = {"p1": RV.UNCHANGED, "p2": RV.ALTERED}
    out, _ = _parse_insights_reval(
        '{"keep":["i1","i2"]}', prior, pattern_states, [], {},
        cross_cap=1, critical_cap=1)          # total cap 2, both critical
    ids = {i.id for i in out.cross_domain + out.critical}
    assert ids == {"i1", "i2"}                # neither kept insight dropped


def test_drop_and_dep_reconcile():
    prior = [_ins("critical", "i1", "A", "da", ["p1", "p2"]),
             _ins("critical", "i2", "B", "db", ["p3"])]
    pattern_states = {"p1": RV.UNCHANGED, "p2": RV.DELETED, "p3": RV.UNCHANGED}
    out, _ = _parse_insights_reval(
        '{"keep":["i1"],"drop":["i2"]}', prior, pattern_states, [], {},
        cross_cap=3, critical_cap=3)
    by = {i.id: i for i in out.critical}
    assert "i2" not in by                              # dropped
    assert by["i1"].pattern_deps == ["p1"]             # p2 (deleted) reconciled


def test_new_insight_requires_a_fresh_pattern():
    """A new insight must cite >=1 NEW/ALTERED pattern; one resting only on an
    UNCHANGED pattern is dropped."""
    pattern_states = {"p1": RV.UNCHANGED, "p2": RV.ALTERED}
    pbt = {"work": [Pattern(name="P1", description="d", domain="work", id="p1"),
                    Pattern(name="P2", description="d", domain="work", id="p2")]}
    index_map = [("work", 0), ("work", 1)]
    env = ('{"new":['
           '{"name":"stale","description":"d","scope":"critical",'
           '"sources":[{"id":1,"confidence":0.9}]},'
           '{"name":"fresh","description":"d","scope":"critical",'
           '"sources":[{"id":2,"confidence":0.9}]}]}')
    out, _ = _parse_insights_reval(env, [], pattern_states, index_map, pbt,
                                   cross_cap=3, critical_cap=3)
    names = {i.name for i in out.cross_domain + out.critical}
    assert "fresh" in names and "stale" not in names
