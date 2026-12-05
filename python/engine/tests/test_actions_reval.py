"""Actions revalidation parse (spec § Per-stage revalidation)."""
from __future__ import annotations

from datetime import date

from engine import revalidation as RV
from engine.schema import Action, Insight, InsightOutput
from engine.phases.actions import _parse_actions_reval


def _ins(iid, name):
    return Insight(name=name, description="d", mechanism="m", implication="i",
                   domains=["a"], id=iid)


def _act(aid, rec, deps, srcs):
    return Action(recommendation=rec, objective="o", why="w",
                  immediate_action="ia", habit="h", success_metric="sm",
                  horizon="short", review_date="", id=aid, insight_deps=deps,
                  source_insights=srcs)


def _io():
    # prompt [1] → critical[0]=i1, [2] → critical[1]=i2
    return InsightOutput(cross_domain=[], critical=[_ins("i1", "A"),
                                                    _ins("i2", "B")])


def test_keep_verbatim_edit_delta_and_new_mints_id():
    io = _io()
    prior = [_act("action-1", "Book flights early", ["i1"],
                  [("critical", 0, 1.0)]),
             _act("action-2", "Split guarantor load", ["i2"],
                  [("critical", 1, 1.0)])]
    states = {"i1": RV.UNCHANGED, "i2": RV.ALTERED}
    index_map = [("critical", 0), ("critical", 1)]
    env = ('{"keep":["action-1"],'
           '"edit":[{"id":"action-2","why":"w-new"}],'
           '"new":[{"recommendation":"New move","objective":"o2","why":"w2",'
           '"immediate_action":"ia2","habit":"h2","success_metric":"sm2",'
           '"horizon":"medium","sources":[{"id":2,"confidence":0.9}]}]}')
    acts, needs = _parse_actions_reval(env, prior, states, index_map, io,
                                       date(2026, 7, 18), max_actions=6)
    by = {a.id: a for a in acts}
    assert by["action-1"].recommendation == "Book flights early"
    assert by["action-2"].recommendation == "Split guarantor load"  # untouched
    assert by["action-2"].why == "w-new"                            # field delta
    new = [a for a in acts if a.recommendation == "New move"][0]
    assert new.id.startswith("action-") and new.insight_deps == ["i2"]
    assert needs == []          # nothing left unmentioned → no retry


def test_drop_and_dep_reconcile():
    io = _io()
    prior = [_act("action-1", "A", ["i1", "i2"],
                  [("critical", 0, 1.0), ("critical", 1, 1.0)]),
             _act("action-2", "B", ["i2"], [("critical", 1, 1.0)])]
    states = {"i1": RV.UNCHANGED, "i2": RV.DELETED}
    acts, _ = _parse_actions_reval(
        '{"keep":["action-1"],"drop":["action-2"]}', prior, states,
        [("critical", 0), ("critical", 1)], io, date(2026, 7, 18), 6)
    by = {a.id: a for a in acts}
    assert "action-2" not in by                    # dropped
    assert by["action-1"].insight_deps == ["i1"]   # i2 (deleted) reconciled out


def test_source_only_edit_updates_source_insights_and_deps():
    """Blocker: an edit that changes ONLY sources must re-point source_insights
    + insight_deps (previously reparsed through _parse_output, which requires
    objective/immediate_action, so a source-only edit was silently dropped)."""
    io = _io()  # critical = [i1 "A", i2 "B"]
    prior = [_act("action-1", "Book flights early", ["i1"],
                  [("critical", 0, 1.0)])]
    states = {"i1": RV.UNCHANGED, "i2": RV.ALTERED}
    index_map = [("critical", 0), ("critical", 1)]
    env = '{"edit":[{"id":"action-1","sources":[{"id":2,"confidence":0.8}]}]}'
    acts, _ = _parse_actions_reval(env, prior, states, index_map, io,
                                   date(2026, 7, 18), max_actions=6)
    a = {x.id: x for x in acts}["action-1"]
    assert a.recommendation == "Book flights early"      # text untouched
    assert a.insight_deps == ["i2"]                       # re-pointed
    assert a.source_insights == [("critical", 1, 0.8)]


def test_new_action_requires_a_fresh_insight():
    """Blocker: a new action must cite >=1 NEW/ALTERED insight; one resting
    only on UNCHANGED insights is dropped deterministically."""
    io = _io()
    states = {"i1": RV.UNCHANGED, "i2": RV.ALTERED}
    index_map = [("critical", 0), ("critical", 1)]

    def _full(rec, sid):
        return {"recommendation": rec, "objective": "o", "why": "w",
                "immediate_action": "ia", "habit": "h", "success_metric": "sm",
                "horizon": "short", "sources": [{"id": sid, "confidence": 0.9}]}

    import json as _json
    env = _json.dumps({"new": [_full("stale", 1), _full("fresh", 2)]})
    acts, _ = _parse_actions_reval(env, [], states, index_map, io,
                                   date(2026, 7, 18), max_actions=6)
    recs = {a.recommendation for a in acts}
    assert "fresh" in recs and "stale" not in recs       # i1 UNCHANGED → dropped
