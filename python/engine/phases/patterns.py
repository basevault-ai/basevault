"""Patterns phase on the kernel (issue #912).

PATTERNS is a per-topic DEGRADING stage: one LLM call PER TOPIC turns that
topic's grounded facts into patterns, and on a sizing failure the kernel
SAMPLES via ``_confidence_prioritized_halving`` (drop the lowest-confidence
half of the facts, keeping the ``dedup_to_orig`` map in step). The dedup
pre-pass (``_dedup_facts``), the fit-sampling (``_sample_to_fit`` + ``_cap``
+ ``chunk_cap_for_stage``), the prompt build (``_build_messages``), the
parser (``_validate_patterns_or_raise`` / ``_parse_patterns``) and the
sampler (``_confidence_prioritized_halving``) are reused VERBATIM from
``patterns``.

Concurrency: topics are independent, so the phase pre-passes all topics
then fans their root calls out via ``execution_env.run_all(calls)`` (each
topic's sample cascade still ladders per-call internally). All per-topic
state a sample retry needs travels in ``call.context`` (topic, sampled
facts + map, hard_cap, entities_context), and the terminal dedup→orig map
for parsing is recovered from a per-topic dict (distinct key per topic →
safe under concurrent chains), so no mutable phase state is shared across
topic chains.
"""
from __future__ import annotations

from pathlib import Path

from typing import override

from kernel.abstractions import Job, LlmCall, Phase, PhaseResult
from kernel.enums import LlmStatus, PhaseName
from kernel.execution_env import BoundExecutionEnv

from engine.llm_log import record_call_counts, set_call_category
from engine.phases.stage_run import fire_stage_done

from engine.budgets import chunk_cap_for_stage, dynamic_max_tokens
from engine import revalidation
from engine.revalidation import mint_id
from engine.synthesis_delta import lineage_to_state, sectioned_records
from engine.tokens import count_tokens


class PatternsPhase(Phase):
    def __init__(self, job: Job):
        super().__init__(job)
        self._data: dict = {}
        # Per-topic chain state (set before each topic's run).
        self._subject: str = "the author"
        # Per-topic terminal dedup→orig map for parse time. Keyed by topic
        # so concurrent topic chains (run_all) never collide — each topic's
        # sample chain is sequential internally, so the last write per topic
        # is its terminal map.
        self._topic_maps: dict[str, list] = {}
        # Per-topic revalidation context (prior patterns + fact states +
        # sampled facts), set in _build_call, consumed by _parse_topic.
        self._reval_by_topic: dict[str, dict] = {}

    @override
    def name(self) -> PhaseName:
        return PhaseName.PATTERNS

    @override
    def init_from_memory(self, input: PhaseResult) -> bool:
        d = dict(input.data)
        self._data = d
        # Control hooks, not phase data: pop them so the non-serializable
        # callables never propagate into the output PhaseResult splat.
        self._on_topic_done = d.pop("on_topic_done", None)
        on_planned = d.pop("on_patterns_planned", None)
        self._mode = d["mode"]
        self._facts_by_topic = d["facts_by_topic"]
        self._subject = d.get("subject", "the author")
        self._entities_context_by_topic = d.get("entities_context_by_topic") or {}
        # Intra-stage checkpoint (phase logic lives in the phase): topics
        # already on disk from a prior aborted run load here and only the
        # missing ones synthesize; ``run_dir`` is state-carried and absent
        # for offline/one-shot runs (→ everything is pending).
        run_dir = d.get("run_dir")
        self._existing = _load_patterns(Path(run_dir)) if run_dir else {}
        # Delta synthesis (item 4): a topic whose facts are ALL unchanged
        # carries its prior canonical patterns instead of re-synthesizing —
        # seed those into `_existing` so they drop out of `_pending`. Fresh
        # run (no prior) → nothing seeded → every topic synthesizes.
        from engine.synthesis_delta import (
            prior_dirs_from_data,
            prior_empty_pattern_topics,
            prior_patterns_for_dirs,
            topic_is_affected,
        )
        # Prior canonical patterns to revalidate against — the per-file dirs
        # (from `sources`) or, on the consolidation path, the set-vault dir
        # (`prior_state_dirs`). Same envelope, either scope.
        prior_dirs = prior_dirs_from_data(d, "patterns")
        prior_patterns = prior_patterns_for_dirs(prior_dirs)
        # Topics the model last answered with no patterns: unaffected, they
        # carry that answer (staying out of the output) instead of asking
        # again on every run.
        prior_empty = prior_empty_pattern_topics(prior_dirs)
        self._carried_empty: set[str] = set()
        # A deleted fact is ghosted out of facts_by_topic, so a topic that
        # lost a fact but kept its others reads as unaffected — carry it and
        # its prior patterns keep grounding that's gone. Treat a topic that
        # lost a fact as affected so it re-synthesizes over the survivors.
        _del_topics = set((d.get("deletion_affected") or {}).get("topics") or [])
        for topic, items in self._facts_by_topic.items():
            if topic in self._existing or topic_is_affected(items) \
                    or topic in _del_topics:
                continue
            if topic in prior_patterns:
                self._existing[topic] = prior_patterns[topic]
            elif topic in prior_empty:
                self._carried_empty.add(topic)
        self._pending = {
            t: f for t, f in self._facts_by_topic.items()
            if t not in self._existing and t not in self._carried_empty
        }
        # Keep-or-edit feed: an AFFECTED domain that existed before (so it
        # re-synthesizes, hence in `_pending`) gets its prior patterns fed
        # back as a keep-or-edit reference. A brand-new domain has no prior.
        self._prior_pending = {
            t: prior_patterns[t] for t in self._pending if t in prior_patterns
        }
        # Deleted-fact tombstones grouped by topic (item 4): shown in the
        # affected domain's prompt so a pattern that stood only on a removed
        # fact can be dropped.
        self._deleted_by_topic: dict[str, list] = {}
        for _df in (d.get("deletion_affected") or {}).get("facts") or []:
            for _t in _df.get("topics") or []:
                self._deleted_by_topic.setdefault(_t, []).append(_df)
        if on_planned is not None:
            on_planned(self._existing, self._pending)
        return True

    @override
    def init_from_disk(self) -> None:
        raise NotImplementedError("PatternsPhase always inits from memory")

    @override
    def validate(self, payload) -> LlmStatus | None:
        from engine.parse_signals import _EmptyResponse, _ParseError, _SuccessEmpty

        if not isinstance(payload, str):
            return LlmStatus.PARSE_ERROR
        # Patterns mixes reval (affected topics) and fresh (new topics) calls in
        # one run, so route by the PAYLOAD shape, not phase state: a keep/edit/
        # drop/new envelope is accepted as valid rather than misread as empty
        # and resampled by the kernel.
        if self._reval_by_topic and revalidation.looks_like_envelope(payload):
            return None
        try:
            _validate_patterns_or_raise(payload)
        except _ParseError:
            return LlmStatus.PARSE_ERROR
        except (_SuccessEmpty, _EmptyResponse):
            return LlmStatus.SUCCESS_EMPTY
        return None

    def _build_call(self, ctx: dict, previous: LlmCall | None) -> LlmCall:
        """Build a patterns call from a per-topic context dict. ALL state a
        sample retry needs travels in ``call.context`` (topic, sampled facts
        + map, hard_cap, entities_context) so parallel topic chains don't
        share mutable phase state."""
        topic = ctx["topic"]
        if ctx.get("fact_states") is not None:
            # Revalidation envelope path (spec): same system prompt, but the
            # user prompt asks for keep/edit/drop/new over the prior patterns.
            user_prompt = _build_reval_prompt(
                ctx["sampled"], topic, ctx["hard_cap"],
                ctx["prior_patterns"], ctx.get("deleted_facts"))
            if ctx["entities_context"]:
                user_prompt = ctx["entities_context"] + "\n\n" + user_prompt
            if ctx.get("nudge"):                 # retry-once re-issue
                user_prompt = user_prompt + ctx["nudge"]
            call_messages = [
                {"role": "system", "content": _reval_system(self._subject)},
                {"role": "user", "content": user_prompt}]
            self._reval_by_topic[topic] = {
                "prior": ctx["prior_patterns"],
                "fact_states": ctx["fact_states"],
                "sampled": ctx["sampled"],
                "s2o": ctx["sampled_to_orig"],
                "cap": ctx["hard_cap"]}
        else:
            messages = _build_messages(
                ctx["sampled"], topic, ctx["hard_cap"], self._subject,
                ctx["entities_context"], ctx.get("prior_patterns"),
                ctx.get("deleted_facts"),
            )
            call_messages = list(messages)
            user_prompt = messages[1]["content"]
        # Per-topic terminal map for parse time (distinct key per topic →
        # safe under concurrent run_all).
        self._topic_maps[topic] = ctx["sampled_to_orig"]
        max_tokens = dynamic_max_tokens(
            count_tokens(user_prompt), self._mode, stage="patterns"
        )
        return self.new_call(call_messages, max_tokens, previous, context=ctx)

    @override
    def halve_llm_call(self, call: LlmCall) -> list[LlmCall]:
        raise NotImplementedError("patterns samples; it never halves")

    @override
    def sample_llm_call(self, call: LlmCall) -> LlmCall | None:
        ctx = call.context
        new_sampled, new_to_orig = _confidence_prioritized_halving(
            ctx["sampled"], ctx["sampled_to_orig"]
        )
        if len(new_sampled) >= len(ctx["sampled"]):
            # Fact floor reached (can't shed further) — return None to stop
            # (kernel resolves with the last response), mirroring halve's [].
            return None
        next_ctx = {**ctx, "sampled": new_sampled, "sampled_to_orig": new_to_orig}
        return self._build_call(next_ctx, call)

    @override
    def checkpoint(self) -> None:
        pass

    def _prep_topic(self, topic: str, facts) -> dict | None:
        """Deterministic pre-pass for one topic: dedup → fit-sample → build
        the root context dict. Returns None when the topic has too little to
        synthesize."""
        if not facts or len(facts) < 3:
            return None
        deduped, dedup_to_orig = _dedup_facts(facts)
        if len(deduped) < 3:
            return None
        hard_cap = _cap(len(deduped))
        entities_context = self._entities_context_by_topic.get(topic)
        cap = chunk_cap_for_stage(self._mode, "patterns")
        sampled_idx = _sample_to_fit(
            deduped, topic, hard_cap, self._subject, entities_context, cap,
        )
        if len(sampled_idx) < 3:
            return None
        # Per-stage revalidation (spec): if this affected domain has prior
        # patterns WITH ids, revalidate them (keep/edit/drop/new) instead of
        # re-synthesizing. A prior fact_dep absent from the current facts is
        # DELETED; the rest take their extraction lineage state.
        prior_pats = self._prior_pending.get(topic)
        fact_states = None
        if prior_pats and any(getattr(p, "id", "") for p in prior_pats):
            cur_ids = {f.fact_id for f in facts if getattr(f, "fact_id", None)}
            prior_deps = {d for p in prior_pats for d in p.fact_deps}
            fact_states = revalidation.input_states_from_lineage(
                [(f.fact_id, getattr(f, "lineage", "new")) for f in facts
                 if getattr(f, "fact_id", None)],
                deleted_ids=prior_deps - cur_ids)
        return {
            "topic": topic,
            "sampled": [deduped[i] for i in sampled_idx],
            "sampled_to_orig": [dedup_to_orig[i] for i in sampled_idx],
            "hard_cap": hard_cap,
            "entities_context": entities_context,
            # Keep-or-edit reference: prior patterns for an affected domain
            # that existed before (None for a fresh domain → full synthesis).
            "prior_patterns": prior_pats,
            # Tombstones: facts deleted from this domain since the last run.
            "deleted_facts": self._deleted_by_topic.get(topic),
            # Non-None → run the revalidation envelope for this topic.
            "fact_states": fact_states,
        }

    @override
    def run_main(self, execution_env: BoundExecutionEnv | None) -> PhaseResult:
        assert execution_env is not None
        # Each topic is an INDEPENDENT call-chain — pre-pass all topics, then
        # fan their root calls out via run_all (each topic's own sample
        # cascade still ladders per-call internally). results[i] <-> topic[i].
        topics: list[str] = []
        calls: list[LlmCall] = []
        for topic, facts in self._pending.items():
            ctx = self._prep_topic(topic, facts)
            if ctx is None:
                continue
            topics.append(topic)
            call = self._build_call(ctx, None)
            # Per-call category column = the topic (the legacy patterns label).
            set_call_category(execution_env, call, topic)
            calls.append(call)

        # Per-topic parse memo: `_parse_topic` mints a fresh random id per
        # pattern (line below), so it is NOT idempotent. It is invoked from
        # BOTH the streaming-persist done-callback AND the ordered main loop;
        # without memoization the persisted patterns and the ones that flow
        # downstream would carry DIFFERENT ids, and the next run's insight/
        # pattern-dep links would all read as "gone". Parse once per topic;
        # whichever caller reaches it first wins, the other reuses. Locked
        # because the done-callback fires on the executor thread.
        import threading as _threading
        _parsed_by_topic: dict = {}
        _needs_by_topic: dict = {}   # topic -> unmentioned moved-dep pattern ids
        _parse_lock = _threading.Lock()

        def _parse_topic_memo(topic, responses):
            with _parse_lock:
                if topic not in _parsed_by_topic:
                    _parsed_by_topic[topic] = _parse_topic_uncached(topic, responses)
                return _parsed_by_topic[topic]

        # Topics the model answered with a literal empty list — told apart
        # from every other way of ending with no patterns (a failed call, an
        # unparseable answer, patterns all discarded by validation, a
        # revalidation that dropped them): only the former is recorded, so
        # the next run can carry it. The rest are asked again.
        _answered_empty: set[str] = set()

        def _parse_topic_uncached(topic, responses):
            raw = None
            answered = None   # the response raw came from
            for response in responses:
                if isinstance(response.payload, str) and response.payload.strip():
                    raw, answered = response.payload, response
            if raw is None:
                return []
            rv = self._reval_by_topic.get(topic)
            if rv is not None:
                # Revalidation envelope path: keep/edit/drop/new → ids + deps
                # are handled inside (kept records preserve theirs). Any
                # unmentioned moved-dep patterns are recorded for the single
                # retry-once re-issue below; unmentioned ones are kept as-is.
                pats, needs = _parse_patterns_reval(
                    raw, topic, rv["prior"], rv["fact_states"],
                    rv["s2o"], rv["sampled"], rv["cap"])
                _needs_by_topic[topic] = needs
                return pats
            parsed, _parse_error = _parse_patterns(
                raw, topic, self._topic_maps[topic]
            )
            parsed = parsed or []
            if _is_empty_answer(raw, getattr(answered, "status", None)):
                _answered_empty.add(topic)
            # Fresh-domain synthesis: stamp a stable id + fact_id deps so the
            # NEXT run can revalidate this pattern instead of re-typing it.
            facts = self._facts_by_topic.get(topic) or []
            for p in parsed:
                if not p.id:
                    p.id = mint_id("pattern")
                p.fact_deps = [
                    facts[i].fact_id for i, _c in p.source_facts
                    if 0 <= i < len(facts) and getattr(facts[i], "fact_id", None)]
            return parsed

        # STREAM per-topic persistence: write each topic's patterns file as its
        # call resolves so the run-tree's Patterns node fills in live (legacy
        # did this via on_topic_done). Fire-and-forget + guarded — a raising
        # Future done-callback would be swallowed and orphan the run. Ordered
        # results are collected below off the blocking results, not callbacks.
        on_topic_done = self._on_topic_done

        def _stream_persist(topic, fut):
            if on_topic_done is None:
                return
            try:
                on_topic_done(topic, _parse_topic_memo(topic, fut.result()))
            except Exception:
                pass

        futures = [execution_env.run(c) for c in calls]
        for topic, fut in zip(topics, futures):
            fut.add_done_callback(lambda f, t=topic: _stream_persist(t, f))

        results = [fut.result() for fut in futures]
        out: dict[str, list] = {}
        ctx_by_topic: dict = {}
        for call, topic, responses in zip(calls, topics, results):
            parsed = _parse_topic_memo(topic, responses)
            if parsed:
                out[topic] = parsed
            if isinstance(call.context, dict):
                ctx_by_topic[topic] = call.context
            # Per-call counts (facts sampled in → patterns out), parity with
            # legacy patterns' record_stage_counts.
            sampled = call.context.get("sampled", []) if isinstance(call.context, dict) else []
            record_call_counts(
                execution_env, call,
                {"facts": len(sampled)}, {"patterns": len(parsed)},
            )
        # Retry-once OUTSIDE the kernel (spec): for each topic whose first
        # envelope omitted a verdict on a moved-dep pattern, re-issue exactly
        # ONE call with a nudge naming the omitted ids. The second parse is
        # final (its own `needs` ignored — omitted patterns are kept, never a
        # second parse-error). Re-persist so the streamed topic file matches.
        for topic, needs in _needs_by_topic.items():
            if not needs or topic not in ctx_by_topic:
                continue
            rv = self._reval_by_topic.get(topic)
            if rv is None:
                continue
            retry_ctx = {**ctx_by_topic[topic],
                         "nudge": revalidation.retry_nudge("pattern", needs)}
            raw2 = None
            for resp in execution_env.run(self._build_call(retry_ctx, None)).result():
                if isinstance(resp.payload, str) and resp.payload.strip():
                    raw2 = resp.payload
            if not raw2:
                continue
            pats2, _ = _parse_patterns_reval(
                raw2, topic, rv["prior"], rv["fact_states"],
                rv["s2o"], rv["sampled"], rv["cap"])
            out[topic] = pats2
            if on_topic_done is not None:
                try:
                    on_topic_done(topic, pats2)
                except Exception:
                    pass
        # Phase logic lives IN the phase: union the disk-checkpointed
        # topics with the fresh ones and canonicalize the ordering (#339
        # phase-boundary normalization) before the output leaves
        # run_main — segment path and flat one-Job.run path alike.
        merged = _normalize_patterns_by_topic({**self._existing, **out})
        out_state = {**self._data, "patterns_by_topic": merged,
                     "empty_pattern_topics": sorted(
                         (self._carried_empty | _answered_empty) - set(merged))}
        fire_stage_done(self._data, PhaseName.PATTERNS, out_state)
        return PhaseResult(out_state)


# ═══ Patterns stage logic (dissolved from engine/patterns.py) ═══
# (imports carried from the dissolved monolith, deduped below)
import json
import re
from engine.schema import ExtractedItem, Pattern
from engine.common.utils import strip_fences as _strip_fences
from engine.tokens import estimate_prompt_tokens as _llm_estimate_prompt_tokens


# Set by runner._patch_llm_calls so per-stage exception tracebacks land
# in run.log alongside the wrapper-level logging. Stays None when the
# module runs outside the runner (tests, CLI, scripts) — `_log_info`
# falls back to stdout.
_runner_log = None


def _log_info(msg: str) -> None:
    """Runner-aware logger. Mirrors content_extractor._log_info shape."""
    if _runner_log is not None:
        try:
            _runner_log(msg)
            return
        except Exception:
            pass
    try:
        print(msg, flush=True)
    except BrokenPipeError:
        pass


def _log_exception(stage: str, ctx: str, exc: BaseException) -> None:
    """Log a stage-level exception with full traceback. Used at every
    `except Exception` site near a `complete()` call so root cause stays
    visible — the silent fallbacks here have been throwing exception
    data away for months."""
    import traceback
    head = f"  [{stage}] LLM call raised ({ctx}): {type(exc).__name__}: {exc}"
    _log_info(head)
    for line in traceback.format_exc().rstrip().splitlines():
        _log_info(f"    {line}")


# ── IR ────────────────────────────────────────────────────────────────────────

PATTERN_KINDS = [
    "principle", "fear", "behavior", "goal", "constraint",
]




# ── Defaults ──────────────────────────────────────────────────────────────────



# ── Pre-pass: deterministic dedup ─────────────────────────────────────────────

def _normalize(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^\w\s]", "", text)
    return text


def _dedup_facts(facts: list[ExtractedItem]) -> tuple[list[ExtractedItem], list[list[int]]]:
    """Drop exact duplicates by normalized summary. Keeps first occurrence.
    Returns (deduped, orig_indices) where orig_indices[i] is the list of
    original indices that map to deduped[i]."""
    seen: dict[str, int] = {}
    out: list[ExtractedItem] = []
    orig: list[list[int]] = []
    for i, f in enumerate(facts):
        key = _normalize(f.summary)
        if not key:
            continue
        if key in seen:
            orig[seen[key]].append(i)
            continue
        seen[key] = len(out)
        out.append(f)
        orig.append([i])
    return out, orig


# ── Adaptive cap ──────────────────────────────────────────────────────────────

# Hard ceiling on patterns per topic regardless of corpus size. Above this,
# downstream stages start blurring rather than synthesizing — and a single
# topic with >75 patterns is almost always a sign the topic should have
# been split. Worth revisiting once we see how Pepys's densest topics
# behave under the new formula.
_PATTERN_CAP_CEILING = 75


def _cap(n_facts: int) -> int:
    """Sub-linear cap on pattern count. n^0.6 picked as the empirical
    middle between sqrt (too conservative on rich topics) and cube root
    (over-extracts). No floor — degenerate small topics legitimately
    have fewer patterns; the prompt already says "emit zero if no
    recurrence." Reference points: 100→16, 500→42, 1000→63, ceiling
    hit around 1500 facts."""
    if n_facts <= 0:
        return 0
    return min(_PATTERN_CAP_CEILING, round(n_facts ** 0.6))


# ── Prompt ────────────────────────────────────────────────────────────────────

_SYSTEM = """\
You synthesize durable patterns from a list of grounded facts about a \
single person within one life domain. Be aggressive in merging. Drop \
trivia. A pattern names a concept that is visible across multiple facts — \
a constraint, a fear, a goal, a principle, a behavior, or an untyped \
recurring theme.

Output format hard rules (CRITICAL — violations break downstream parsing):
- Respond with a single JSON array. Nothing else.
- DO NOT emit chain-of-thought, reasoning, analysis, or explanation.
- DO NOT prefix the output with phrases like "Let me", "I'll", "Here is", "Analyzing", etc.
- DO NOT narrate the domain before the JSON.
- The very first character of your response MUST be `[`.
- The very last character of your response MUST be `]`.
- Use ONLY the fields named in the schema below. Do not add any other
  fields. If you would naturally include extra metadata, omit it.

Content hard rules:
- DO NOT list atomic facts one by one.
- DO NOT summarize the domain itself.
- DO NOT restate facts in cleaner language.
- Name patterns the way a thoughtful friend or therapist would — plain
  language, common human tendencies. Avoid novel or abstract formulations
  that are not grounded in the source material.
- Source fidelity: if source facts name an operational threshold (cadence,
  time limit, count, frequency — "daily", "72h", "only 1 at a time"),
  carry it into the pattern EXACTLY. Do not soften thresholds.
- Source fidelity: if source facts name a structure (gate, prerequisite,
  sequence, dependency, bottleneck), preserve it in the pattern.

Two-subject conflation — negative example (DO NOT emit patterns shaped like
this):
  BAD: {"name": "Avoids confrontation in close relationships",
        "description": "John and Alex both withdraw when conflict escalates;
        he processes it alone before returning."}
Why bad: the description binds two distinct named parties ("John and Alex")
into one "he", then asserts a behavior as if the pronoun resolves to a single
subject. This is the exact failure mode — when two people appear in the facts,
the pattern must attribute behavior to ONE subject and treat the other as
context. Pronouns resolve to the subject only.\
"""


_SUBJECT_DISCIPLINE = """\
Subject discipline — the subject of these patterns is {subject}:
- Every pattern must describe {subject}'s behavior, decisions, emotional
  loops, constraints, or identity-level drivers — NOT other parties'
  traits, strategy, or intent.
- Other parties in the source may appear as context, events, or
  constraints that {subject} operates within. They may NOT appear as the
  driver of a pattern unless there is explicit repeated evidence across
  multiple distinct contexts/times that the behavior is genuinely theirs
  and materially shapes {subject}'s loops.
- A single message, one-line question, or short exchange from a non-subject
  party is a quoted fact — not a window into that party's psyche.

Core invariant: a claim may not be more stable, strategic, or identity-level
than the evidence supporting it. A one-off event is a fact. A short sequence
is an event. Only repetition across time or contexts earns a pattern.

Pre-emit pronoun check (required before finalizing the JSON):
  Scan each output item — name and description — for every pronoun
  (he / she / they / his / her / their / him / them / himself /
  herself / themselves). Each MUST resolve unambiguously to {subject}.
  If a pronoun could be read as referring to any other named person
  in the input facts, rewrite the sentence to name {subject}
  explicitly OR reframe so the pronoun disappears. If a pronoun
  genuinely has no plausible resolution to {subject}, the pattern is
  about the wrong party — drop it.\
"""


_EVENT_VS_PATTERN = """\
Event vs pattern — earn recurrence:
- A pattern requires ONE of:
    (a) recurrence across TIME — the same behavior/concept seen on multiple
        occasions separated in time
    (b) recurrence across CONTEXTS — the same behavior/concept seen in
        distinct situations, domains, or with distinct counterparties
    (c) repeated signal from DISTINCT FACT CLUSTERS — multiple separate
        groups of facts converging on the same underlying concept
- The following are NOT patterns and must NOT be promoted to a pattern
  even if the framing sounds compelling:
    · a single fact
    · a short sequence within one relationship, project, or counterparty
      context (two sequential events in one trajectory are a sequence,
      not recurrence)
    · one-off logistics or coordination exchanges
    · a single speaker describing a past life state once
- When deciding whether to emit a pattern, ask: "If I removed this specific
  episode, would the pattern still be visible in the remaining facts?"
  If no, it's an event, not a pattern.
- Fabricated recurrence is worse than empty output, BUT defaulting to
  empty when real recurrence IS visible is also a failure — not a
  neutral choice. If the domain's facts converge on a real behavior or
  concept via time, context, or distinct fact clusters, emit the
  best-grounded pattern you can defend. Emit zero ONLY when the domain
  holds only single events with no recurring signal — not as a safety
  default when unsure.\
"""


_TASK = """\
You are given a list of grounded facts from a single domain: {domain}

Each fact has a numeric ID in square brackets like [1], [2], etc. You
must reference these IDs in your output so we can trace which facts
support each pattern.

SYNTHESIZE patterns that are visible across multiple facts.

Goal:
- Name durable concepts (constraints, fears, goals, principles, behaviors,
  or untyped themes) that the facts converge on
- Preserve only pattern-relevant information
- Each pattern must be supported by at least 2 distinct facts; singletons
  stay at the Facts stage and do NOT become patterns

`kind` field — one of principle, fear, behavior, goal, constraint, OR null.
Use null when the pattern does not cleanly fit one of the five. Do NOT
invent a kind to satisfy the schema.

- principle  : an enduring rule, value, or self-claim the subject holds
- fear       : a recurring dread, avoidance loop, or vulnerability the
               subject experiences
- behavior   : a recurring action pattern — what the subject tends to do
- goal       : a durable aim the subject is pursuing
- constraint : a limit the subject operates within (time, attention,
               money, health, relational bandwidth)
- null       : the pattern is a durable recurring theme but does not fit
               any of the above cleanly (e.g. "Frequent NYC travel")

Output size:
- Hard cap: {hard_cap} patterns. Stop at the cap; do NOT aim for it.
  The cap is a ceiling, not a target. Emit every pattern that meets
  the recurrence rule below, in any order, until either the patterns
  run out or you hit the cap.
- Recurrence rule: a pattern requires ≥2 distinct supporting facts
  (see Event vs pattern above). Singletons stay at the Facts stage.
- Err toward inclusion when recurrence is visible: if ≥2 facts converge
  on the same behavior, constraint, or theme, emit the pattern — even
  if the name feels obvious or ordinary. Plain-language patterns that
  accurately name real recurrence are the goal, not terse omission.
- Emit zero patterns for this topic ONLY when every fact in the topic
  is a single unrelated event with no shared behavior or concept. Do
  NOT emit zero as a hedge when the facts clearly cluster.

Respond with ONLY a valid JSON array. Each element:
{{
  "name": "<short pattern name, 2-6 words>",
  "description": "<1-2 line description of the pattern>",
  "kind": "principle|fear|behavior|goal|constraint" or null,
  "count": <integer — rough count of facts supporting this pattern>,
  "sources": [
    {{"id": <integer ID from INPUT FACTS>, "confidence": <float 0.0-1.0>}},
    ...
  ]
}}

`sources` lists every input fact this pattern draws from:
- id: the [N] ID shown in INPUT FACTS (only use IDs you actually see)
- confidence: 1.0 = central pillar; 0.5 = corroborating detail; don't
  invent numbers — reflect real attribution
- at least 2 sources required per pattern

List highest-confidence sources first.

INPUT FACTS ({n_facts} total):
{facts_text}\
"""


def _build_prompt(
    facts: list[ExtractedItem],
    domain: str,
    hard_cap: int,
    prior_patterns: list | None = None,
    deleted_facts: list | None = None,
) -> str:
    # Delta synthesis (item 4): when this domain existed before and a fact
    # moved, ✎-mark the changed facts and feed the prior patterns back as a
    # keep-or-edit reference. `deleted_facts` are tombstones for facts removed
    # since the last run — shown so the model can DROP a pattern that stood
    # only on them. None (the full path / a fresh domain) → no marks, no
    # blocks, byte-identical output.
    def _fact_line(i: int, f) -> str:
        date = f.occurred_at or "?"
        ents = ", ".join(r.entity.name for r in f.entities) if f.entities else ""
        ent_suffix = f" [{ents}]" if ents else ""
        return f"[{i}] ({f.item_type}, {date}){ent_suffix} {f.summary}"

    # Delta path: a domain that existed before groups its facts by state
    # since the last run (UNCHANGED / NEW / UPDATED) + a DELETED tombstone
    # list, each with its own instruction — ids kept (grouping is display
    # only, so citation is unchanged). Fresh/full domain → flat list,
    # byte-identical to before.
    delta = prior_patterns is not None or bool(deleted_facts)
    if not delta:
        facts_text = "\n".join(_fact_line(i, f) for i, f in enumerate(facts, 1))
    else:
        rendered = [(lineage_to_state(getattr(f, "lineage", "new")),
                     _fact_line(i, f)) for i, f in enumerate(facts, 1)]
        dlines = []
        for df in deleted_facts or []:
            date = df.get("occurred_at") or "?"
            ents = ", ".join(e for e in (df.get("entities") or []) if e)
            es = f" [{ents}]" if ents else ""
            dlines.append(f"- ({df.get('item_type') or 'fact'}, {date}){es} "
                          f"{df.get('summary') or ''}")
        facts_text = sectioned_records(
            rendered,
            {"unchanged": "UNCHANGED facts (a prior pattern resting only on "
                          "these keeps its exact name and description):",
             "new": "NEW facts (may reveal a genuinely new pattern):",
             "updated": "UPDATED facts (revise any prior pattern they touch):"},
            deleted_lines=dlines or None,
            deleted_note="DELETED since last run (removed from source; not "
                         "citable — drop any prior pattern that stood only on "
                         "these):")

    prompt = _TASK.format(
        domain=domain,
        hard_cap=hard_cap,
        n_facts=len(facts),
        facts_text=facts_text,
    )
    if prior_patterns:
        block = ["", "", (
            "PRIOR PATTERNS for this domain (from the last run). Bias hard "
            "toward STABILITY: reproduce a prior pattern's name AND "
            "description EXACTLY, character for character. Only EDIT one when "
            "a NEW/UPDATED fact makes a SUBSTANTIAL difference, OR the pattern "
            "now claims something no longer true — NEVER for wording, "
            "tightening, or style. DROP a prior pattern whose only support was "
            "DELETED. Add a new pattern ONLY when a NEW fact reveals one — "
            "never mint one from UNCHANGED facts, never restate a prior "
            "pattern under a different name:"
        )]
        for p in prior_patterns:
            name = getattr(p, "name", "") or ""
            desc = getattr(p, "description", "") or ""
            block.append(f'- "{name}": {desc}')
        prompt = prompt + "\n".join(block)
    return prompt


def _build_reval_prompt(facts, domain, hard_cap, prior_patterns, deleted_facts):
    """Per-stage revalidation prompt (spec): the input facts sectioned by
    state + the PRIOR patterns (id + the input-fact ids each rests on) + the
    shared keep/edit/drop/new instruction. The model revalidates rather than
    re-synthesizing, so kept patterns are never re-typed."""
    rendered = [(lineage_to_state(getattr(f, "lineage", "new")),
                 f"[{i}] ({f.item_type}, {f.occurred_at or '?'}) {f.summary}")
                for i, f in enumerate(facts, 1)]
    dlines = [f"- ({df.get('item_type') or 'fact'}, "
              f"{df.get('occurred_at') or '?'}) {df.get('summary') or ''}"
              for df in (deleted_facts or [])]
    facts_text = sectioned_records(
        rendered,
        {"unchanged": "UNCHANGED facts:", "new": "NEW facts:",
         "updated": "UPDATED facts:"},
        deleted_lines=dlines or None,
        deleted_note="DELETED facts (removed from source):")

    fid_to_pid = {getattr(f, "fact_id", None): i
                  for i, f in enumerate(facts, 1) if getattr(f, "fact_id", None)}
    plines = ["", "", "PRIOR PATTERNS (revalidate — each has an id and the "
              "input-fact ids it rests on; a cited fact now gone shows 'gone'):"]
    for p in prior_patterns:
        refs = ", ".join(f"[{fid_to_pid[d]}]" if d in fid_to_pid else "gone"
                         for d in p.fact_deps) or "—"
        k = f" / {p.kind}" if p.kind else ""
        plines.append(f'[{p.id}] ({domain}{k}) "{p.name}": {p.description} '
                      f'(facts: {refs})')

    body = _TASK.format(domain=domain, hard_cap=hard_cap, n_facts=len(facts),
                        facts_text=facts_text)
    return (body + "\n".join(plines) + "\n\n"
            + revalidation.instruction("pattern", "fact")
            + '\nAn edited/new pattern is '
              '{"id"(edit only):..,"name":..,"description":..,"kind":..,'
              '"sources":[{"id":<fact N>,"confidence":..}]}. '
            + f"Keep the domain within {hard_cap} patterns.")


def _is_empty_answer(raw: str, status) -> bool:
    """The call completed and the model's answer is exactly an empty JSON
    list: it found no patterns. Not a nonempty answer whose patterns
    validation discarded, and not a payload left by a call that was capped,
    skipped or otherwise did not succeed (``status`` is the kernel's
    verdict on that same response; a successful ``[]`` is SUCCESS_EMPTY)."""
    if status is not LlmStatus.SUCCESS_EMPTY:
        return False
    try:
        return json.loads(_strip_fences(raw)) == []
    except (json.JSONDecodeError, ValueError):
        return False


def _parse_patterns(
    raw: str,
    domain: str,
    dedup_to_orig: list[list[int]],
) -> tuple[list[Pattern], bool]:
    """Parse LLM output into Patterns, translating prompt-local 1-indexed
    source_ids back to original facts_by_topic[domain] indices.

    Returns (patterns, parse_error). `parse_error` is True if the
    response couldn't be JSON-parsed at all. Patterns whose entire
    citation list resolved to nothing (every cited ID hallucinated)
    are skipped silently — there is no observable pattern there to
    surface. Singletons and multi-source patterns alike survive;
    downstream stages weight by `len(source_facts)`."""
    try:
        data = json.loads(_strip_fences(raw))
    except (json.JSONDecodeError, ValueError):
        return [], True

    if not isinstance(data, list):
        return [], True

    n_deduped = len(dedup_to_orig)
    out: list[Pattern] = []
    for entry in data:
        if not isinstance(entry, dict):
            continue
        name = str(entry.get("name", "")).strip()
        if not name:
            continue
        description = str(entry.get("description", "")).strip()
        try:
            count = int(entry.get("count", 1))
        except (TypeError, ValueError):
            count = 1

        raw_kind = entry.get("kind")
        if raw_kind is None:
            kind: str | None = None
        else:
            k = str(raw_kind).strip().lower()
            kind = k if k in PATTERN_KINDS else None

        # Resolve sources — list of {id, confidence}. Translate prompt-local
        # 1-indexed IDs through dedup map back to original fact indices.
        raw_sources = entry.get("sources") or []
        if not isinstance(raw_sources, list):
            raw_sources = []
        resolved: dict[int, float] = {}
        hallucinated = 0
        for s in raw_sources:
            if isinstance(s, dict):
                sid = s.get("id")
                conf = s.get("confidence", 1.0)
            else:
                sid = s
                conf = 1.0
            try:
                idx = int(sid) - 1
                conf = float(conf)
            except (TypeError, ValueError):
                hallucinated += 1
                continue
            if not (0 <= idx < n_deduped):
                hallucinated += 1
                continue
            conf = max(0.0, min(1.0, conf))
            for orig in dedup_to_orig[idx]:
                if orig not in resolved or resolved[orig] < conf:
                    resolved[orig] = conf

        source_facts = sorted(
            resolved.items(),
            key=lambda kv: (-kv[1], kv[0]),
        )

        # Drop patterns whose entire citation list resolved to nothing
        # (every cited ID was out-of-range / non-numeric — fully
        # hallucinated refs). Singletons survive; insights and actions
        # see `len(source_facts)` per pattern and weight accordingly.
        if not source_facts:
            continue

        out.append(Pattern(
            name=name,
            description=description,
            domain=domain,
            kind=kind,
            count=count,
            source_facts=source_facts,
            hallucinated_ref_count=hallucinated,
        ))

    return out, False


def _resolve_sources(raw_sources, dedup_to_orig) -> list[tuple[int, float]]:
    """Prompt-local [N] source ids → (orig fact index, confidence), via the
    dedup map — the same translation _parse_patterns does, factored out for
    the revalidation `new`/`edit` paths."""
    resolved: dict[int, float] = {}
    for s in raw_sources or []:
        sid = s.get("id") if isinstance(s, dict) else s
        conf = s.get("confidence", 1.0) if isinstance(s, dict) else 1.0
        try:
            idx = int(sid) - 1
            conf = float(conf)
        except (TypeError, ValueError):
            continue
        if 0 <= idx < len(dedup_to_orig):
            for orig in dedup_to_orig[idx]:
                resolved[orig] = max(resolved.get(orig, 0.0), conf)
    return sorted(resolved.items(), key=lambda kv: (-kv[1], kv[0]))


def _parse_patterns_reval(raw, domain, prior_patterns, fact_states,
                          dedup_to_orig, facts, cap):
    """Revalidation parse (spec): keep/edit/drop/new envelope → the domain's
    final Pattern list. Kept patterns are copied byte-for-byte; edits are
    field deltas; new patterns resolve their cited [N] facts → fact_deps.
    Returns (patterns, retry) — retry True when a moved-dep pattern was left
    unmentioned (caller retries once, then keeps)."""
    import dataclasses
    env = revalidation.parse_envelope(raw)
    prior_by_id = {p.id: p for p in prior_patterns if p.id}
    states = {p.id: revalidation.dep_states(p.fact_deps, fact_states)
              for p in prior_patterns if p.id}
    deleted = {fid for fid, s in fact_states.items() if s == revalidation.DELETED}

    def apply_edit(p, fields):
        ch: dict = {}
        if fields.get("name"):
            ch["name"] = str(fields["name"]).strip()
        if fields.get("description") is not None:
            ch["description"] = str(fields["description"]).strip()
        if "kind" in fields:
            k = str(fields.get("kind") or "").strip().lower()
            ch["kind"] = k if k in PATTERN_KINDS else None
        if fields.get("sources"):
            sf = _resolve_sources(fields["sources"], dedup_to_orig)
            if sf:
                ch["source_facts"] = sf
                ch["fact_deps"] = [facts[i].fact_id for i, _ in sf
                                   if 0 <= i < len(facts)
                                   and getattr(facts[i], "fact_id", None)]
        return dataclasses.replace(p, **ch)

    def build_new(fields):
        name = str(fields.get("name", "")).strip()
        if not name:
            return None
        sf = _resolve_sources(fields.get("sources"), dedup_to_orig)
        if not sf:
            return None
        k = str(fields.get("kind") or "").strip().lower()
        fdeps = [facts[i].fact_id for i, _ in sf if 0 <= i < len(facts)
                 and getattr(facts[i], "fact_id", None)]
        return Pattern(
            name=name, description=str(fields.get("description", "")).strip(),
            domain=domain, kind=k if k in PATTERN_KINDS else None,
            count=len(sf), source_facts=sf, fact_deps=fdeps,
            id=mint_id("pattern"))

    res = revalidation.assemble(
        prior_by_id, states, env,
        apply_edit=apply_edit, build_new=build_new,
        reconcile_deps=lambda p, dd: setattr(
            p, "fact_deps", [d for d in p.fact_deps if d not in dd]),
        rank_of=lambda p: (p.rank, -len(p.fact_deps), p.name),
        deleted_dep_ids=deleted, cap=cap,
        input_states=fact_states, deps_of=lambda p: p.fact_deps)
    return res.records, res.needs_verdict


# ── Overflow handling ────────────────────────────────────────────────────────

def _reval_system(subject: str) -> str:
    """The patterns system prompt (shared by the synthesis and revalidation
    call shapes)."""
    return (_SYSTEM + "\n\n" + _SUBJECT_DISCIPLINE.format(subject=subject)
            + "\n\n" + _EVENT_VS_PATTERN)


def _build_messages(
    facts: list[ExtractedItem],
    topic: str,
    hard_cap: int,
    subject: str,
    entities_context: str | None,
    prior_patterns: list | None = None,
    deleted_facts: list | None = None,
) -> list[dict]:
    """Materialize the full chat-message payload (system + user) used both
    for the LLM call and for size estimation. Single source of truth so
    sampling math agrees with the actual call."""
    prompt = _build_prompt(facts, topic, hard_cap, prior_patterns, deleted_facts)
    if entities_context:
        prompt = entities_context + "\n\n" + prompt
    system_content = _reval_system(subject)
    return [
        {"role": "system", "content": system_content},
        {"role": "user", "content": prompt},
    ]


def _evenly_spaced_indices(n: int, k: int) -> list[int]:
    """Pick k indices from range(n) evenly spaced, with the last index
    (most recent fact in chronologically-ordered input) always included.
    Returns sorted ascending. Centered stride preserves diversity across
    long timelines instead of clustering at the start."""
    if k >= n:
        return list(range(n))
    if k <= 0:
        return []
    if k == 1:
        return [n - 1]
    idx = sorted({int((i + 0.5) * n / k) for i in range(k)})
    if idx and idx[-1] != n - 1:
        idx[-1] = n - 1
    return idx


def _sample_to_fit(
    deduped: list[ExtractedItem],
    topic: str,
    hard_cap: int,
    subject: str,
    entities_context: str | None,
    cap: int,
) -> list[int]:
    """Return indices into `deduped` whose prompt fits under `cap`. When
    the full set fits, returns range(len(deduped)) (no sampling). When it
    doesn't, binary-searches the largest K such that K facts (evenly
    spaced + most-recent included) fit. Returns sorted ascending so the
    sampled facts are presented to the LLM in input/chronological
    order."""
    def _est(idx: list[int]) -> int:
        sample = [deduped[i] for i in idx]
        msgs = _build_messages(sample, topic, hard_cap, subject, entities_context)
        return _llm_estimate_prompt_tokens(msgs)

    full = list(range(len(deduped)))
    if _est(full) <= cap:
        return full

    # At least 2 facts required by parser. Binary-search [2, n].
    lo, hi = 2, len(deduped)
    best = 2
    while lo <= hi:
        mid = (lo + hi) // 2
        idx = _evenly_spaced_indices(len(deduped), mid)
        if _est(idx) <= cap:
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1
    return _evenly_spaced_indices(len(deduped), best)


# ── Public API ────────────────────────────────────────────────────────────────



def _confidence_prioritized_halving(
    sampled: list[ExtractedItem],
    sampled_to_orig: list[list[int]],
) -> tuple[list[ExtractedItem], list[list[int]]]:
    """Issue #105 v3 patterns work-reducer: drop the lowest-confidence
    half of `sampled`, keeping the dedup_to_orig mapping in sync.

    Patterns has unbounded INPUT (thousands of facts per topic) but
    bounded output. On a work-reducing trigger we don't fan out (the
    output is bounded — 2 calls don't help; the bottleneck is the
    model holding too many facts in context). Instead we discard the
    cheapest-to-lose half and retry. Confidence prioritization means
    the high-signal facts survive the cut: a 0.9-confidence health
    insight beats a 0.4-confidence aside.

    Returns (new_sampled, new_sampled_to_orig). Both halve in step
    so the dedup_to_orig mapping the parser uses to translate
    prompt-local IDs back to original facts stays consistent."""
    if len(sampled) < 4:
        # Nothing useful to halve; the parser already requires ≥2
        # source-facts per pattern.
        return sampled, sampled_to_orig
    # Sort indices by descending confidence; keep top half.
    keep_count = max(2, len(sampled) // 2)
    indices = sorted(
        range(len(sampled)),
        key=lambda i: -float(getattr(sampled[i], "confidence", 1.0) or 1.0),
    )[:keep_count]
    indices.sort()  # restore chronological order so the prompt reads naturally
    new_sampled = [sampled[i] for i in indices]
    new_to_orig = [sampled_to_orig[i] for i in indices]
    return new_sampled, new_to_orig


def _validate_patterns_or_raise(raw: str) -> str:
    """Parser callable for the patterns wrapper. Raises
    `_EmptyResponse` on whitespace-only output, `_ParseError` on
    non-empty but unparseable JSON, and `_SuccessEmpty` on a parseable
    JSON array that contains zero patterns. Returns raw unchanged
    otherwise."""
    from engine.parse_signals import _EmptyResponse, _ParseError, _SuccessEmpty
    if not (raw or "").strip():
        raise _EmptyResponse(stage="patterns")
    try:
        data = json.loads(_strip_fences(raw))
    except (json.JSONDecodeError, ValueError):
        raise _ParseError(stage="patterns")
    if isinstance(data, list) and not data:
        raise _SuccessEmpty(stage="patterns")
    return raw








def select_top_pattern_keys(
    patterns_by_topic: dict[str, list[Pattern]],
    keep_count: int,
) -> set[tuple[str, str]]:
    """Return the (topic, name) keys for the top-`keep_count` patterns
    by count, ranked globally (-count, topic, name). Used by the WR
    sample cascade in stages that consume patterns as context (actions)
    or as input (insights) to decide which patterns retain description
    detail at each escalation depth."""
    flat: list[tuple[int, str, str]] = []
    for topic, pats in patterns_by_topic.items():
        for p in pats or []:
            flat.append((-int(getattr(p, "count", 1) or 1), topic, p.name))
    flat.sort()
    return {(topic, name) for _, topic, name in flat[:keep_count]}


# ═══ Runner segment (the stage's slice of a full pipeline run) ═══
def _sort_patterns_within_topic(pats: list) -> list:
    """Most-grounded patterns first: fact count descending, name tiebreak.
    Drives both the on-disk per-topic JSON and the in-memory dict
    consumed by insights / actions / vault render.

    Keyed off `len(source_facts)` rather than the LLM-emitted `count`
    field: source_facts is the authoritative downstream weight after
    citation resolution, the two can drift when refs are hallucinated
    or deduped, and the bug this sort fixes is about backed-by-facts
    grounding, not the LLM's self-estimate."""
    return sorted(pats, key=lambda p: (-len(p.source_facts), p.name))

def _normalize_patterns_by_topic(patterns_by_topic: dict) -> dict:
    """Topic keys alphabetized; patterns within each topic sorted via
    `_sort_patterns_within_topic` so prompt construction in insights /
    actions sees a stable, most-grounded-first order across fresh and
    resume."""
    return {
        topic: _sort_patterns_within_topic(patterns_by_topic[topic])
        for topic in sorted(patterns_by_topic.keys())
    }

def _load_patterns(out_dir: Path):
    """Load patterns_by_topic from per-topic JSON files under
    stages/05-patterns/patterns/<TOPIC>.json. The stage marker
    (phase_1_marker.json) lives at the stage root and is skipped
    here by virtue of looking only inside the patterns/ subdir."""
    from engine.schema import Pattern

    patterns_dir = out_dir / "stages" / "05-patterns" / "patterns"
    result: dict[str, list[Pattern]] = {}
    if not patterns_dir.is_dir():
        return result
    for p in sorted(patterns_dir.glob("*.json")):
        topic = p.stem
        with open(p) as f:
            data = json.load(f)
        result[topic] = [
            Pattern(
                name=x["name"],
                description=x.get("description", ""),
                domain=topic,
                kind=x.get("kind"),
                count=int(x.get("count", 1)),
                source_facts=[tuple(s) for s in x.get("source_facts", [])],
                hallucinated_ref_count=x.get("hallucinated_ref_count", 0),
                id=x.get("id", ""),
                fact_deps=list(x.get("fact_deps", [])),
                rank=int(x.get("rank", 0)),
            )
            for x in data
        ]
    return result


def patterns_stage_hooks(ctx) -> dict:
    """Root persistence for the patterns boundary of the one Job.run:
    progress/narration once the phase splits cached-vs-pending, per-topic
    streaming, and the marker. Phase logic — intra-stage checkpoint,
    union, #339 normalization — is IN PatternsPhase."""
    _pending_facts: dict = {}

    def _on_planned(existing: dict, pending: dict) -> None:
        ctx.log_stage("patterns")
        _pending_facts.clear()
        _pending_facts.update(pending)
        if existing:
            ctx.log_write(
                f"  resuming patterns: {len(existing)} topic(s) "
                f"cached, {len(pending)} pending"
            )
        pattern_calls = sum(1 for f in pending.values() if len(f) >= 3)
        ctx.reemit_total(pattern_calls)
        ctx.emit()
        ctx.log_write(f"  synthesizing {len(pending)} topic(s): {sorted(pending.keys())}")
        for topic, facts in pending.items():
            ctx.log_write(f"    {topic}: {len(facts)} facts → patterns...")
        # Persist CARRIED (cached) topics up front. They're seeded in-memory
        # from the prior canonical but never re-synthesized, so the
        # synthesized-only `on_topic_done` never writes their per-topic file —
        # and the wholesale stage-swap publish (publish_file_state → replace the
        # whole 05-patterns dir) would then DROP an unchanged topic's patterns
        # from the vault. Writing them here lands them in the run's stage dir so
        # the publish carries them forward.
        for topic, pats in existing.items():
            _persist_topic_patterns(topic, pats)

    def _persist_topic_patterns(topic: str, pats: list) -> None:
        """Per-topic write fired as each topic's call resolves — the
        run-detail tree's incremental fill-in. Empty payloads skipped
        (a topic without a file re-runs as pending on resume — cheap)."""
        n_facts = len(_pending_facts.get(topic, []))
        ctx.log_write(f"    {topic}: {n_facts} facts → {len(pats)} patterns")
        if not pats:
            return
        ordered = _sort_patterns_within_topic(pats)
        ctx.dump(f"stages/05-patterns/patterns/{topic}.json", [
            {"name": p.name, "description": p.description,
             "kind": p.kind, "count": p.count,
             "source_facts": [[i, c] for i, c in p.source_facts],
             "hallucinated_ref_count": p.hallucinated_ref_count,
             "id": p.id, "fact_deps": list(p.fact_deps), "rank": p.rank}
            for p in ordered
        ])

    def _dump_marker(out_state: dict) -> None:
        pbt = out_state["patterns_by_topic"]
        marker = {
            "topics": {t: len(p) for t, p in pbt.items()},
            "total_patterns": sum(len(p) for p in pbt.values()),
        }
        # Topics answered with no patterns: never a topic file (nothing to
        # show), but recorded so the next run carries the answer.
        if out_state.get("empty_pattern_topics"):
            marker["empty_topics"] = out_state["empty_pattern_topics"]
        ctx.dump("stages/05-patterns/phase_1_marker.json", marker)

    from kernel.enums import PhaseName as _PhaseName
    return {
        "on_patterns_planned": _on_planned,
        "on_topic_done": _persist_topic_patterns,
        "on_stage_done": {_PhaseName.PATTERNS: _dump_marker},
    }

def load_patterns_resume(ctx) -> dict:
    """Deep-resume seeds: the persisted per-topic patterns, canonicalized
    through the SAME normalizer the phase applies on the fresh path."""
    ctx.log_write("Loading patterns_by_topic from disk...")
    patterns_by_topic = _normalize_patterns_by_topic(_load_patterns(ctx.run_dir))
    ctx.log_write(f"Loaded {sum(len(v) for v in patterns_by_topic.values())} patterns across {len(patterns_by_topic)} topics")
    return {"patterns_by_topic": patterns_by_topic}
