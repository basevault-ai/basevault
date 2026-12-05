"""Shared per-stage revalidation core (spec § Per-stage revalidation)."""
from __future__ import annotations

from dataclasses import dataclass, replace

from engine import revalidation as RV


@dataclass
class Rec:
    id: str
    name: str
    description: str
    deps: list  # dep ids
    rank: int = 0


def _states(recs, state_by_id):
    return {r.id: RV.dep_states(r.deps, state_by_id) for r in recs}


def test_dep_state_helpers():
    assert RV.dep_states(["a", "b"], {"a": RV.ALTERED}) == [RV.ALTERED, RV.UNCHANGED]
    assert RV.auto_drop([RV.DELETED, RV.DELETED]) is True
    assert RV.auto_drop([RV.DELETED, RV.UNCHANGED]) is False
    assert RV.auto_drop([]) is False
    assert RV.must_adjudicate([RV.UNCHANGED, RV.ALTERED]) is True
    assert RV.must_adjudicate([RV.UNCHANGED, RV.DELETED]) is True
    assert RV.must_adjudicate([RV.UNCHANGED]) is False


def test_parse_envelope():
    e = RV.parse_envelope('{"keep":[1,"p2"],"drop":["p3"],'
                          '"edit":[{"id":"p4","name":"X"}],"new":[{"name":"Y"}]}')
    assert e.keep == ["1", "p2"] and e.drop == ["p3"]
    assert e.edit == [{"id": "p4", "name": "X"}] and e.new == [{"name": "Y"}]
    assert e.mentioned == {"1", "p2", "p3", "p4"}
    assert RV.parse_envelope("not json") is None
    assert RV.parse_envelope("[1,2,3]") is None


def _assemble(prior, env, state_by_id, cap=None):
    by_id = {r.id: r for r in prior}
    return RV.assemble(
        by_id, _states(prior, state_by_id), env,
        apply_edit=lambda r, f: replace(r, **{k: v for k, v in f.items()
                                              if k in ("name", "description", "rank")}),
        build_new=lambda f: Rec(id="new", name=f.get("name", ""),
                                description=f.get("description", ""),
                                deps=f.get("deps", []), rank=f.get("rank", 99)),
        reconcile_deps=lambda r, dd: r.deps.__setitem__(
            slice(None), [d for d in r.deps if d not in dd]),
        rank_of=lambda r: r.rank,
        deleted_dep_ids={d for d, s in state_by_id.items() if s == RV.DELETED},
        cap=cap)


def test_keep_verbatim_and_edit_field_delta():
    prior = [Rec("p1", "Guarantor role overload", "desc1", ["f1"], rank=0),
             Rec("p2", "Advance travel", "desc2", ["f2"], rank=1)]
    # f2 altered → p2 must be adjudicated; model keeps p1 (unchanged), edits p2's
    # description ONLY (name must stay verbatim).
    env = RV.parse_envelope('{"keep":["p1"],'
                           '"edit":[{"id":"p2","description":"desc2-new"}]}')
    out = _assemble(prior, env, {"f2": RV.ALTERED})
    got = {r.id: r for r in out.records}
    assert got["p1"].name == "Guarantor role overload"      # verbatim
    assert got["p2"].name == "Advance travel"               # NAME untouched
    assert got["p2"].description == "desc2-new"             # only field changed
    assert out.retry is False


def test_default_keep_all_unchanged_but_retry_on_moved():
    prior = [Rec("p1", "A", "da", ["f1"], rank=0),      # f1 unchanged → silent keep ok
             Rec("p2", "B", "db", ["f2"], rank=1)]      # f2 altered → must adjudicate
    env = RV.parse_envelope('{"keep":["p1"]}')          # p2 unmentioned!
    out = _assemble(prior, env, {"f2": RV.ALTERED})
    assert out.retry is True                            # moved-dep record omitted
    # both still present (nothing dropped), p1 kept by silence-default too
    assert {r.id for r in out.records} == {"p1", "p2"}

    env2 = RV.parse_envelope('{}')                      # nothing mentioned
    out2 = _assemble(prior, env2, {})                   # all deps unchanged
    assert out2.retry is False and {r.id for r in out2.records} == {"p1", "p2"}


def test_drop_new_reconcile_and_cap():
    prior = [Rec("p1", "A", "da", ["f1"], rank=0),
             Rec("p2", "B", "db", ["f2", "f3"], rank=1)]
    # f2 deleted → reconcile drops it from p2's deps (content kept); add a new
    # record; drop nothing; cap to 2 keeps the two best-ranked.
    env = RV.parse_envelope('{"keep":["p1"],'
                           '"edit":[{"id":"p2"}],'
                           '"new":[{"name":"C","description":"dc","deps":["f9"],"rank":2}]}')
    out = _assemble(prior, env, {"f2": RV.DELETED}, cap=2)
    got = {r.id: r for r in out.records}
    assert "f2" not in got["p2"].deps and "f3" in got["p2"].deps   # reconciled
    assert len(out.records) == 2                                   # capped
    assert [r.rank for r in out.records] == [0, 1]                 # sorted, new (rank2) cut


def test_input_states_from_lineage():
    pairs = [("f1", "same"), ("f2", "altered"), ("f3", "new"), ("f4", "same")]
    st = RV.input_states_from_lineage(pairs, deleted_ids=["f9"])
    assert st == {"f1": RV.UNCHANGED, "f2": RV.ALTERED, "f3": RV.NEW,
                  "f4": RV.UNCHANGED, "f9": RV.DELETED}
    # a record depending on f1(unchanged)+f9(deleted) must be adjudicated;
    # one on f1+f4 only may be kept silently.
    assert RV.must_adjudicate(RV.dep_states(["f1", "f9"], st)) is True
    assert RV.must_adjudicate(RV.dep_states(["f1", "f4"], st)) is False


def test_envelope_signal_and_shape_detection():
    # whitespace → empty; malformed → parse_error; any parseable dict → ok
    assert RV.envelope_signal("") == "empty"
    assert RV.envelope_signal("   \n") == "empty"
    assert RV.envelope_signal("not json {{{") == "parse_error"
    assert RV.envelope_signal("[1,2,3]") == "parse_error"          # not a dict
    assert RV.envelope_signal('{"keep":["x"],"drop":[]}') == "ok"
    assert RV.envelope_signal('{"keep":[],"drop":[],"edit":[],"new":[]}') == "ok"  # all-empty IS a verdict
    # looks_like_envelope: only true when an envelope verb key is present
    assert RV.looks_like_envelope('{"keep":["x"]}') is True
    assert RV.looks_like_envelope('{"new":[{"name":"n"}]}') is True
    assert RV.looks_like_envelope('{"patterns":[{"name":"p"}]}') is False  # fresh output
    assert RV.looks_like_envelope('{"cross_domain":[],"critical":[]}') is False
    assert RV.looks_like_envelope("garbage") is False


def test_needs_verdict_lists_unmentioned_moved_dep_records():
    prior = [Rec("p1", "A", "da", ["f1"]), Rec("p2", "B", "db", ["f2"])]
    # f1 UNCHANGED (implicit), f2 ALTERED → p2 rests on a moved dep.
    state_by_id = {"f2": RV.ALTERED}
    # envelope mentions neither: p1 (all-UNCHANGED) is kept silently; p2 (a
    # moved dep) MUST be adjudicated → surfaces in needs_verdict for the retry.
    env = RV.parse_envelope('{"keep":[],"drop":[],"edit":[],"new":[]}')
    out = _assemble(prior, env, state_by_id)
    assert out.needs_verdict == ["p2"]
    assert out.retry is True
    assert {r.id for r in out.records} == {"p1", "p2"}   # both kept (fail-safe)
    # the nudge names exactly the omitted record
    assert "p2" in RV.retry_nudge("pattern", out.needs_verdict)


def test_new_record_requires_a_fresh_dep():
    # has_fresh_dep: only NEW/ALTERED deps count.
    assert RV.has_fresh_dep(["f1"], {"f1": RV.NEW}) is True
    assert RV.has_fresh_dep(["f1"], {"f1": RV.ALTERED}) is True
    assert RV.has_fresh_dep(["f1", "f2"], {"f1": RV.UNCHANGED, "f2": RV.DELETED}) is False
    assert RV.has_fresh_dep([], {}) is False
    # assemble drops a `new` whose deps are all UNCHANGED, keeps one with a
    # NEW/ALTERED dep. build_new stamps the record's deps from the envelope.
    prior = [Rec("p1", "A", "da", ["f1"])]
    env = RV.parse_envelope(
        '{"keep":["p1"],'
        '"new":[{"name":"stale","deps":["f1"]},'          # f1 UNCHANGED → dropped
        '{"name":"fresh","deps":["f2"]}]}')                # f2 NEW → kept
    by_id = {r.id: r for r in prior}
    res = RV.assemble(
        by_id, _states(prior, {}), env,
        apply_edit=lambda r, f: r,
        build_new=lambda f: Rec(id="new-" + f["name"], name=f["name"],
                                description="", deps=f.get("deps", [])),
        reconcile_deps=lambda r, dd: None,
        rank_of=lambda r: r.name,
        deleted_dep_ids=set(),
        input_states={"f1": RV.UNCHANGED, "f2": RV.NEW},
        deps_of=lambda r: r.deps)
    names = {r.name for r in res.records}
    assert "fresh" in names and "stale" not in names
    assert any("no-fresh-dep" in d for d in res.dropped)
