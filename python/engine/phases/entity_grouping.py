"""Entity grouping phase on the kernel (issue #912).

ENTITY_GROUPING does NO LLM call (``PhaseName.ENTITY_GROUPING`` is absent
from ``does_llm_call``). It holds all the DETERMINISTIC prep the legacy
the legacy entities stage ran before the per-entity LLM batches:

  * ``_group_entities``      — bucket entity mentions into canonical groups
  * ``_resolve_candidates``  — resolve extract's relation candidates to gids
  * ``_build_other_catalogs``/``_build_name_key_map`` — per-group context
  * ``_pack_batches``        — greedy-pack groups into per-call batches

All reused VERBATIM from ``entities`` — the migration changes none of the
grouping logic. The phase emits the packed batches + the candidate / group
maps as its ``PhaseResult`` for ``EntitySummarizePhase`` to consume.
"""
from __future__ import annotations

from typing import override

from kernel.abstractions import Job, LlmCall, Phase, PhaseResult
from kernel.enums import PhaseName
from kernel.execution_env import BoundExecutionEnv

from engine.schema import _is_bundle
from engine.phases.stage_run import fire_stage_done
from engine.phases.entities import (
    _build_name_key_map,
    _build_other_catalogs,
    _group_entities,
    _pack_batches,
    _resolve_candidates,
)
from engine.models import Mode


class EntityGroupingPhase(Phase):
    def __init__(self, job: Job):
        super().__init__(job)
        self._data: dict = {}

    @override
    def name(self) -> PhaseName:
        return PhaseName.ENTITY_GROUPING

    @override
    def init_from_memory(self, input: PhaseResult) -> bool:
        self._data = dict(input.data)
        return True

    @override
    def init_from_disk(self) -> None:
        raise NotImplementedError("EntityGroupingPhase always inits from memory")

    @override
    def validate(self, payload):  # no LLM call
        return None

    @override
    def halve_llm_call(self, call: LlmCall) -> list[LlmCall]:
        raise NotImplementedError("grouping does no LLM call")

    @override
    def sample_llm_call(self, call: LlmCall) -> LlmCall | None:
        raise NotImplementedError("grouping does no LLM call")

    @override
    def checkpoint(self) -> None:
        pass

    @override
    def run_main(self, execution_env: BoundExecutionEnv | None) -> PhaseResult:
        facts_by_topic = self._data["facts_by_topic"]
        mode: Mode = self._data["mode"]
        manifest_pos = self._data.get("manifest_pos")

        groups = _group_entities(facts_by_topic, manifest_pos=manifest_pos)
        if not groups:
            # The empty path still emits the phase's COMPLETE output schema:
            # downstream phases (summarize) read these keys unconditionally,
            # and a no-entities segment is a normal fast-ingest outcome, not
            # an abbreviated one.
            out_state = {
                **self._data,
                "groups": [],
                "groups_by_gid": {},
                "candidates_by_gid": {},
                "empty": True,
            }
            fire_stage_done(self._data, PhaseName.ENTITY_GROUPING, out_state)
            return PhaseResult(out_state)

        candidates_by_gid, n_resolved, n_dropped = _resolve_candidates(
            facts_by_topic, groups
        )
        _build_other_catalogs(facts_by_topic, groups)
        by_key = _build_name_key_map(groups)
        groups_by_gid = {g.gid: g for g in groups}

        # ── Delta synthesis (item 4): only entities TOUCHED by a changed
        # fact (or NEW, with no prior record) go to the summarize LLM. An
        # unaffected entity that existed before carries its prior
        # annotation verbatim, OUT of the batch. Grouping stays fully
        # deterministic (ids stable); only the expensive per-entity call is
        # skipped. Fresh run (no prior) → nothing carried → full synthesis.
        from engine.phases.entities import _slugify
        from engine.synthesis_delta import (
            group_is_affected,
            lineage_to_state,
            prior_dirs_from_data,
            prior_entities_for_dirs,
        )
        # Prior canonical entities to carry / feed back — the per-file dirs or,
        # on the consolidation path, the set-vault dir (`prior_state_dirs`).
        prior_entities = prior_entities_for_dirs(
            prior_dirs_from_data(self._data, "entities"))
        # A deleted fact is ghosted out of facts_by_topic, so an entity that
        # lost a supporting fact reads as unaffected via evidence_fact_refs.
        # Mark entities a deleted fact named as affected so they re-summarize
        # instead of carrying a description grounded in the removed fact.
        _deletion = self._data.get("deletion_affected") or {}
        _del_ent_keys = {
            _slugify(n) for n in _deletion.get("entity_names") or []
        }
        # name-slug → tombstones, so each affected entity's block can show
        # the deleted facts that named it (→ drop-if-only-support).
        _del_by_name: dict[str, list] = {}
        for _df in _deletion.get("facts") or []:
            for _n in _df.get("entities") or []:
                _del_by_name.setdefault(_slugify(_n), []).append(_df)
        carried_annotations: dict[str, dict] = {}
        # Keep-or-edit feed for affected-but-preexisting entities: the prior
        # description the summarize call may keep verbatim, and its facts'
        # delta-states (UNCHANGED/NEW/UPDATED) so the block can group them.
        # New entities get no prior — plain full synthesis.
        prior_summaries: dict[str, str] = {}
        fact_states_by_gid: dict[str, dict] = {}
        to_summarize = []
        for g in groups:
            prior = prior_entities.get(_slugify(g.canonical_name))
            _lost_fact = _slugify(g.canonical_name) in _del_ent_keys
            if prior is not None and not _lost_fact and not group_is_affected(
                    g.evidence_fact_refs, facts_by_topic):
                carried_annotations[g.gid] = {
                    "canonical_name": prior.canonical_name,
                    "role": prior.role,
                    "description": prior.description,
                }
                continue
            to_summarize.append(g)
            if prior is not None and prior.description:
                prior_summaries[g.gid] = prior.description
                states = {}
                for (t, i, _s, _d) in g.facts:
                    items = facts_by_topic.get(t) or []
                    if 0 <= i < len(items):
                        states[(t, i)] = lineage_to_state(
                            getattr(items[i], "lineage", "new"))
                if states:
                    fact_states_by_gid[g.gid] = states

        batches = _pack_batches(
            to_summarize,
            candidates_by_gid,
            groups_by_gid,
            mode,
            facts_by_topic=facts_by_topic,
            manifest_pos=manifest_pos,
            by_key=by_key,
        )

        # Live persistence: fire the phase_1 (grouping) marker so the runner
        # writes the per-entity grouping view mid-stage (the run-tree's
        # Entities node fills in before the summarize LLM batches run), same
        # as the prior driver. Guarded — a raising callback must not
        # break the phase.
        on_phase_done = self._data.get("on_phase_done")
        if on_phase_done is not None:
            try:
                from engine.phases.entities import build_phase1_marker_payload
                on_phase_done("phase_1", build_phase1_marker_payload(
                    groups, candidates_by_gid, groups_by_gid,
                    n_resolved, n_dropped, len(batches),
                ))
            except Exception:
                pass

        out_state = {
            **self._data,
            "empty": False,
            "groups": groups,
            "candidates_by_gid": candidates_by_gid,
            "groups_by_gid": groups_by_gid,
            "by_key": by_key,
            "batches": batches,
            "carried_annotations": carried_annotations,
            "prior_summaries": prior_summaries,
            "fact_states_by_gid": fact_states_by_gid,
            "deleted_facts_by_gid": {
                g.gid: _del_by_name[_slugify(g.canonical_name)]
                for g in groups
                if _slugify(g.canonical_name) in _del_by_name
            },
            "is_bundle": _is_bundle(facts_by_topic),
            "n_resolved": n_resolved,
            "n_dropped": n_dropped,
        }
        fire_stage_done(self._data, PhaseName.ENTITY_GROUPING, out_state)
        return PhaseResult(out_state)
