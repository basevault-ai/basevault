"""Delta synthesis foundation (spec § Incremental Updates, item 4).

The synthesis stages (entities → patterns → insights → actions) re-run their
DETERMINISTIC grouping/derivation over the current facts every time — that is
cheap and keeps ids stable. What is made incremental is the EXPENSIVE
per-record LLM annotation: a record whose backing facts are all unchanged
carries its prior output verbatim; only records touched by a delta fact
(new / altered / deleted) are re-annotated, with their prior output fed back
as a keep-or-edit reference.

Fresh run (no prior canonical state) → every record is "affected" → full
synthesis, byte-for-byte as today. That no-precedent path is the invariant
every stage must preserve.
"""
from __future__ import annotations

import json
from pathlib import Path

# A fact perturbs downstream synthesis only when THIS run created or edited
# it (its lineage, stamped by the extraction lane). SAME facts carried
# verbatim leave every entity/pattern/insight/action derived from them
# untouched.
_CHANGED_LINEAGE = {"new", "altered"}

# ── Delta-marked prompt sections ─────────────────────────────────────────
# Every synthesis prompt that lists the records it consumes groups them by
# delta-state since the last run — UNCHANGED / NEW / UPDATED, plus a DELETED
# tombstone list — so each group can carry its own instruction (keep vs
# revise vs drop). Words, not glyphs: the same NEW/EDITED/DELETED vocabulary
# the extraction marked-context already feeds these models, self-describing
# with no legend. The caller keeps each record's own citable id (grouping is
# display-only), so id→source mappings never move.

# Render order — unchanged first (the bulk to keep), then the deltas.
DELTA_STATE_ORDER = ("unchanged", "new", "updated")


def lineage_to_state(lineage) -> str:
    """Map a fact's extraction lineage to a prompt delta-state."""
    return {"same": "unchanged", "new": "new",
            "altered": "updated"}.get(lineage or "new", "new")


def classify_by_content(current, prior, *, key_of, content_of):
    """Classify ``current`` records against ``prior`` by delta-state, keyed by
    ``key_of`` and compared by ``content_of``. Returns
    ``(states: {key: 'new'|'unchanged'|'updated'}, deleted: [prior unmatched])``.

    Lineage is by the record's OWN content, NOT its inputs: a pattern that
    absorbed a new fact but kept its name+description is UNCHANGED for the
    stages that consume it (insights/actions) — it only reads as UPDATED when
    its own text moves. ``prior`` empty → every record is 'new', nothing
    deleted (fresh run → the consumer renders flat)."""
    prior_by_key = {key_of(p): p for p in prior or ()}
    states: dict = {}
    for c in current or ():
        k = key_of(c)
        p = prior_by_key.get(k)
        states[k] = ("new" if p is None
                     else "unchanged" if content_of(c) == content_of(p)
                     else "updated")
    matched = {key_of(c) for c in current or ()}
    deleted = [p for p in prior or () if key_of(p) not in matched]
    return states, deleted


def sectioned_records(
    rendered: list[tuple[str, str]],
    notes: dict[str, str],
    *,
    deleted_lines: list[str] | None = None,
    deleted_note: str = "",
) -> str:
    """Assemble a delta-sectioned block.

    ``rendered`` is ``[(state, line)]`` in the caller's display order, each
    ``line`` already carrying its own id/label; ``state`` is one of
    ``DELTA_STATE_ORDER``. Non-empty sections are emitted in that order, each
    preceded by ``notes[state]`` (the group's instruction). ``deleted_lines``
    (pre-rendered, unnumbered tombstones) become a trailing DELETED section
    headed by ``deleted_note``. Empty sections are omitted."""
    out: list[str] = []
    for st in DELTA_STATE_ORDER:
        lines = [ln for s, ln in rendered if s == st]
        if not lines:
            continue
        out.append(notes[st])
        out.extend(lines)
        out.append("")
    if deleted_lines:
        out.append(deleted_note)
        out.extend(deleted_lines)
        out.append("")
    return "\n".join(out).strip("\n")


def is_changed_fact(item) -> bool:
    """True when this fact entered the run as new or altered — the facts
    that can perturb a record derived from them. A carried-unchanged fact
    (lineage 'same') is inert for the delta."""
    return getattr(item, "lineage", "new") in _CHANGED_LINEAGE


def group_is_affected(evidence_fact_refs, facts_by_topic) -> bool:
    """True when any fact a grouped record cites is a delta fact. Refs are
    ``(topic, idx)`` into the CURRENT ``facts_by_topic`` (the grouping just
    produced them), so the lineage lookup is on this run's facts."""
    for ref in evidence_fact_refs or ():
        try:
            topic, idx = ref
        except (TypeError, ValueError):
            continue
        items = facts_by_topic.get(topic) or []
        if 0 <= idx < len(items) and is_changed_fact(items[idx]):
            return True
    return False


def topic_is_affected(items) -> bool:
    """A topic re-synthesizes (patterns/insights/actions) when any of its
    facts changed this run. All-unchanged → the topic carries its prior
    output. (Deleted-only topics — a fact removed with none added/edited —
    are a known residual: deleted facts aren't in ``facts_by_topic``.)"""
    return any(is_changed_fact(it) for it in items or ())


def any_fact_changed(facts_by_topic) -> bool:
    """True when this run created or edited ANY fact. The signal a
    single-call synthesis stage (insights, actions) uses: no change → its
    aggregate input is unchanged → carry the prior output, skip the call.
    Fresh run (facts default to lineage 'new') → True → full synthesis."""
    return any(is_changed_fact(it)
               for items in (facts_by_topic or {}).values()
               for it in items or ())


def _dirs_for_sources(paths):
    """Source paths → their canonical per-file state dirs (unresolved skipped).
    The `_for_dirs` readers below take state dirs directly, so the SET path
    (consolidation) reuses them by passing ``[set_state_dir(set_id)]`` — the
    set-vault carries the identical ``stages/…`` layout as a file dir."""
    from engine.vault import prior_state_dir

    for src in paths or ():
        fdir = prior_state_dir(src)
        if fdir is not None:
            yield Path(fdir)


def prior_dirs_from_data(d, stage: str | None = None) -> list:
    """The state dir(s) a synthesis phase reads its prior canonical output from,
    for revalidation. The consolidation (per-VAULT) path sets
    ``prior_state_dirs`` = ``[set_state_dir(set_id)]`` so the phases revalidate
    against the SET's own prior consolidated synthesis; the per-FILE path leaves
    it unset and the dirs resolve from ``sources``. One chokepoint → every
    stage revalidates the same way at both scopes.

    ``stage`` (the calling synthesis stage) drops a dir whose output for that
    stage, or any stage before it, came from a different model or reasoning
    setting than this run's: the stage then starts fresh instead of carrying
    (engine.produced_by)."""
    override = d.get("prior_state_dirs")
    if override:
        dirs = [Path(x) for x in override]
    else:
        dirs = list(_dirs_for_sources(d.get("sources") or []))
    if stage is None:
        return dirs
    from engine import produced_by
    current = produced_by.run_routing(d.get("run_dir"))
    upto = produced_by.SYNTHESIS_ORDER[
        :produced_by.SYNTHESIS_ORDER.index(stage) + 1]
    return [x for x in dirs if not produced_by.changed(x, upto, current)]


def prior_insights_for_dirs(dirs):
    """Prior canonical ``InsightOutput`` from the first state dir that has one,
    or None. Carried whole when no fact changed this run."""
    from engine.phases.insights import _load_insights

    for d in dirs or ():
        io = _load_insights(Path(d))
        if io is not None:
            return io
    return None


def prior_insights_for_sources(paths):
    return prior_insights_for_dirs(_dirs_for_sources(paths))


def prior_actions_for_dirs(dirs):
    """Prior canonical action list from the first state dir that has one, or
    None. Carried whole when no fact changed this run."""
    from engine.phases.actions import _load_actions

    for d in dirs or ():
        acts = _load_actions(Path(d))
        if acts is not None:
            return acts
    return None


def prior_actions_for_sources(paths):
    return prior_actions_for_dirs(_dirs_for_sources(paths))


def prior_patterns_for_dirs(dirs) -> dict:
    """Prior canonical patterns keyed by topic, unioned across the state dirs.
    Empty on first import."""
    from engine.phases.patterns import _load_patterns

    out: dict = {}
    for d in dirs or ():
        for topic, pats in (_load_patterns(Path(d)) or {}).items():
            out.setdefault(topic, []).extend(pats)
    return out


def prior_empty_pattern_topics(dirs) -> set[str]:
    """Topics the model last answered with no patterns (the patterns
    stage marker's ``empty_topics``; they have no topic file)."""
    out: set[str] = set()
    for d in dirs or ():
        try:
            m = json.loads((Path(d) / "stages" / "05-patterns"
                            / "phase_1_marker.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(m, dict):
            out.update(t for t in m.get("empty_topics") or [] if isinstance(t, str))
    return out


def prior_patterns_for_sources(paths) -> dict:
    return prior_patterns_for_dirs(_dirs_for_sources(paths))


def prior_entities_for_dirs(dirs) -> dict:
    """Prior canonical ``EntityRecord``s keyed by ``canonical_id`` — the record
    an UNAFFECTED entity carries and the AFFECTED entity feeds back as a
    keep-or-edit reference. Empty on first import (no prior synthesis)."""
    from engine.phases.entities import _load_entities

    out: dict = {}
    for d in dirs or ():
        eo = _load_entities(Path(d))
        if eo is None:
            continue
        for e in eo.entities:
            out[e.canonical_id] = e
    return out


def prior_entities_for_sources(paths) -> dict:
    return prior_entities_for_dirs(_dirs_for_sources(paths))
