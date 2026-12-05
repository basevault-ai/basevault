"""Entity dedupe phase on the kernel (issue #912).

ENTITY_DEDUPE is the degrading LLM fuzzy-merge step: a deterministic
collapse floor (applied by ``EntitySummarizePhase``), then ONE LLM call
proposing alias merges, sized down by SAMPLE-step on a sizing failure
(``_render_dedupe_rows`` renders the bottom fraction of rows minimally —
identity head only — never dropping a row). The kept merges are applied;
subject selection + final sort produce the ``EntitiesOutput``.

KERNEL-NATIVE: the LLM call routes through ``execution_env.run`` (kernel
scheduling + the degrading ``RetryPolicy``); ``sample_llm_call`` rebuilds the
rows at ``sample_step + 1``. The prompt (``_DEDUPE_SYSTEM`` / ``_DEDUPE_TASK``
/ ``_render_dedupe_rows``), the merge filter (``_filter_dedupe_merges`` —
confidence floor + name-overlap gate + cross-type rule), ``_apply_merges_to_records``
and the subject resolution are reused VERBATIM from ``entities``.
"""
from __future__ import annotations

import json
from typing import override

from kernel.abstractions import Job, LlmCall, Phase, PhaseResult
from kernel.enums import LlmStatus, PhaseName
from kernel.execution_env import BoundExecutionEnv

from engine.llm_log import set_call_category

from engine.schema import EntitiesOutput
from engine.phases.entities import (
    _apply_merges_to_records,
    _DEDUPE_SYSTEM,
    _DEDUPE_TASK,
    _filter_dedupe_merges,
    _normalize_entities_output,
    _render_dedupe_rows,
    _resolve_subject,
    _scrub_bundle_subject,
    derive_entities_context,
)
from engine.phases.stage_run import fire_stage_done
from engine.budgets import (
    _resolve_stage_override as _llm_resolve_stage_override,
    dynamic_max_tokens,
)
from engine.common.utils import strip_fences as _strip_fences
from engine.tokens import count_tokens


class EntityDedupePhase(Phase):
    def __init__(self, job: Job):
        super().__init__(job)
        self._data: dict = {}
        self._records: list = []
        self._model: str = ""

    @override
    def name(self) -> PhaseName:
        return PhaseName.ENTITY_DEDUPE

    @override
    def init_from_memory(self, input: PhaseResult) -> bool:
        self._data = dict(input.data)
        # Control hook (consumed by the upstream grouping/summarize
        # phases): pop it here — dedupe is the stage's last phase, so the
        # non-serializable callable never reaches the output PhaseResult.
        self._data.pop("on_phase_done", None)
        self._records = self._data.get("records", [])
        self._mode = self._data["mode"]
        spec, _ = _llm_resolve_stage_override(self._mode, "entities_dedupe")
        self._model = spec.model()
        return True

    @override
    def init_from_disk(self) -> None:
        raise NotImplementedError("EntityDedupePhase always inits from memory")

    @override
    def validate(self, payload) -> LlmStatus | None:
        # Mirrors the legacy dedupe parser: empty / empty-merges →
        # success-empty (the intended false-success guard → one retry);
        # non-empty-unparseable / wrong-shape → parse-error.
        if not isinstance(payload, str) or not payload.strip():
            return LlmStatus.SUCCESS_EMPTY
        try:
            data = json.loads(_strip_fences(payload))
        except (json.JSONDecodeError, ValueError):
            return LlmStatus.PARSE_ERROR
        if not isinstance(data, dict) or not isinstance(data.get("merges") or [], list):
            return LlmStatus.PARSE_ERROR
        if not (data.get("merges") or []):
            return LlmStatus.SUCCESS_EMPTY
        return None

    def _build_call(self, sample_step: int, previous: LlmCall | None) -> LlmCall:
        states = getattr(self, "_states", None)
        rows = _render_dedupe_rows(self._records, sample_step=sample_step,
                                   states=states)
        user = _DEDUPE_TASK.format(n=len(self._records), rows=rows)
        if states is not None:
            user = user + (
                "\n\nEntities are grouped by change since the last run. "
                "UNCHANGED entities were already deduped against each other — "
                "do NOT propose a merge between two UNCHANGED entities. Only "
                "propose a merge where at least one side is NEW or UPDATED.")
        max_tokens = dynamic_max_tokens(
            count_tokens(user), self._mode, stage="entities_dedupe"
        )
        return self.new_call(
            [
                {"role": "system", "content": _DEDUPE_SYSTEM},
                {"role": "user", "content": user},
            ],
            max_tokens,
            previous,
            context=sample_step,
        )

    @override
    def halve_llm_call(self, call: LlmCall) -> list[LlmCall]:
        raise NotImplementedError("entity dedupe samples; it never halves")

    @override
    def sample_llm_call(self, call: LlmCall) -> LlmCall | None:
        # Sample-step monotonically increases; the kernel's degrading cap
        # bounds depth. Rows shed detail (never drop a row).
        return self._build_call(call.context + 1, call)

    @override
    def checkpoint(self) -> None:
        pass

    def _finalize(self, merges: list[dict]) -> PhaseResult:
        records = self._records
        relations = self._data.get("relations", [])
        likelihoods = dict(self._data.get("likelihoods", {}))
        subject = self._data.get("subject", "the author")
        is_bundle = self._data.get("is_bundle", False)

        if merges:
            records, relations, id_remap = _apply_merges_to_records(
                records, merges, relations, self._mode
            )
            remapped: dict[str, float] = {}
            for cid, lk in likelihoods.items():
                new_id = id_remap.get(cid, cid)
                remapped[new_id] = max(remapped.get(new_id, 0.0), lk)
            likelihoods = remapped

        subject_ref = _resolve_subject(records, likelihoods, subject)
        records.sort(key=lambda r: (-r.mention_count, r.canonical_name.lower()))
        if subject_ref is not None:
            records.sort(
                key=lambda r: (
                    r.canonical_id != subject_ref.canonical_id,
                    -r.mention_count,
                    r.canonical_name.lower(),
                )
            )
            for r in records:
                if r.canonical_id == subject_ref.canonical_id and not r.role:
                    r.role = "subject"

        out = _scrub_bundle_subject(
            EntitiesOutput(subject=subject_ref, entities=records, relations=relations),
            is_bundle,
        )
        # Phase logic lives IN the phase: canonicalize ordering (#339 —
        # marker writes, prompt embedding order and cache keys are all
        # order-load-bearing) BEFORE deriving the grounding blocks, so
        # segment path and flat one-Job.run path see identical output.
        out = _normalize_entities_output(out)
        # Entity delta-states so the entities-reference block (patterns /
        # insights / actions) groups by change since last run + shows removed
        # entities as tombstones. Computed on the FINAL (post-merge) records.
        from engine.synthesis_delta import (
            classify_by_content, prior_dirs_from_data, prior_entities_for_dirs)
        _pe = prior_entities_for_dirs(
            prior_dirs_from_data(self._data, "entities_dedupe"))
        _estates, _edeleted = None, None
        if _pe:
            _estates, _edeleted = classify_by_content(
                out.entities, list(_pe.values()),
                key_of=lambda e: e.canonical_id,
                content_of=lambda e: getattr(e, "description", ""))
        resolved_subject, entities_context, entities_context_by_topic = (
            derive_entities_context(
                out, self._data.get("facts_by_topic", {}), subject,
                entity_states=_estates, deleted_entities=_edeleted)
        )
        out_state = {
            **self._data,
            "entities_output": out,
            "subject": resolved_subject,
            "entities_context": entities_context,
            "entities_context_by_topic": entities_context_by_topic,
        }
        fire_stage_done(self._data, PhaseName.ENTITY_DEDUPE, out_state)
        return PhaseResult(out_state)

    def _record_states(self) -> dict[str, str] | None:
        """Canonical id → delta-state (new / unchanged / updated) vs the prior
        canonical (delta synthesis, item 4). ``None`` on a fresh run (no prior)
        → dedupe considers every pair and renders flat, as today.

        Conservative by construction: an id that doesn't resolve in the prior
        map (e.g. disambiguation drift) reads as ``new`` (changed), so a
        genuinely needed merge is never skipped — only unchanged↔unchanged
        pairs are."""
        from engine.synthesis_delta import (
            prior_dirs_from_data, prior_entities_for_dirs)

        prior = prior_entities_for_dirs(
            prior_dirs_from_data(self._data, "entities_dedupe"))
        if not prior:
            return None
        states: dict[str, str] = {}
        for r in self._records:
            p = prior.get(r.canonical_id)
            states[r.canonical_id] = (
                "new" if p is None
                else "updated" if p.description != r.description
                else "unchanged")
        return states

    @override
    def run_main(self, execution_env: BoundExecutionEnv | None) -> PhaseResult:
        assert execution_env is not None
        if not self._records:
            return self._finalize([])

        # Delta synthesis (item 4): only re-judge merge pairs where at least
        # one entity's description changed. A both-unchanged pair was already
        # judged (and not merged) by the prior canonical dedupe and nothing
        # about it moved, so re-judging is redundant AND lets a
        # nondeterministic merge drift the canonical set. If NOTHING changed,
        # skip the call entirely and inherit the prior merges.
        self._states = self._record_states()
        changed_ids = (None if self._states is None else
                       {i for i, s in self._states.items() if s != "unchanged"})
        if changed_ids is not None and not changed_ids:
            return self._finalize([])

        _dedupe_call = self._build_call(0, None)
        # Mark the dedupe call so run-details distinguishes it from the
        # entity summarize batches (legacy used a separate "entities_dedupe"
        # stage; the kernel collapses entity phases to one stage, so the
        # distinction lives in the per-call category column).
        set_call_category(execution_env, _dedupe_call, "entities_dedupe")
        responses = execution_env.run(_dedupe_call).result()
        raw = None
        for response in responses:
            if isinstance(response.payload, str) and response.payload.strip():
                raw = response.payload
        merges: list[dict] = []
        if raw is not None:
            try:
                data = json.loads(_strip_fences(raw))
                raw_merges = data.get("merges") or [] if isinstance(data, dict) else []
            except (json.JSONDecodeError, ValueError):
                raw_merges = []
            if raw_merges:
                merges = _filter_dedupe_merges(
                    raw_merges, self._records, self._mode, self._model,
                    execution_env=execution_env,
                )
                # Keep only merges touching an entity whose description
                # changed this run; drop both-unchanged pairs (prior canonical
                # already judged them). None → fresh run → keep all.
                if changed_ids is not None:
                    merges = [
                        m for m in merges
                        if m["a_id"] in changed_ids or m["b_id"] in changed_ids
                    ]
        return self._finalize(merges)


