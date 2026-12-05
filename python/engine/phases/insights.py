"""Insights phase on the kernel (issue #912).

INSIGHTS is a single-call DEGRADING stage: one LLM call synthesizes both
cross-domain and critical insights from the patterns. On a sizing failure
the kernel's degrading ``RetryPolicy`` SAMPLES — ``_next_detail_keys``
sheds descriptions from the bottom 50% of patterns (every pattern stays
visible by id + name; only detail is trimmed), never dropping a pattern.
The cap math (``insight_caps``), prompt build (``_build_prompt`` +
``_SYSTEM``/``_SUBJECT_DISCIPLINE``/``_EVENT_VS_INSIGHT``/sentiment), the
parser (``_validate_insights_or_raise`` / ``_parse_output``), and the
sampler (``_next_detail_keys``) are all reused VERBATIM from ``insights``.

Single-call degrading shape: the kernel's sample retry REPLACES the call
(it doesn't fan out), so ``execution_env.run(call).result()`` returns
exactly one terminal leaf, and the phase parses it against the index-map of
the last-built call (``_next_detail_keys`` keeps the map stable — it only
trims descriptions). At the synthesis floor (``_next_detail_keys`` → None)
``sample_llm_call`` returns ``None`` to stop — the kernel resolves with the
last response (mirrors ``halve_llm_call``'s ``[]``).
"""
from __future__ import annotations

from pathlib import Path

from typing import override

from kernel.abstractions import Job, LlmCall, Phase, PhaseResult
from kernel.enums import LlmStatus, PhaseName
from kernel.execution_env import BoundExecutionEnv

from engine.schema import InsightOutput
from engine import revalidation
from engine.revalidation import mint_id
from engine.synthesis_delta import sectioned_records
from engine.phases.stage_run import fire_stage_done
from engine.budgets import dynamic_max_tokens
from engine.tokens import count_tokens


class InsightsPhase(Phase):
    def __init__(self, job: Job):
        super().__init__(job)
        self._data: dict = {}
        self._last_index_map: list = []

    @override
    def name(self) -> PhaseName:
        return PhaseName.INSIGHTS

    @override
    def init_from_memory(self, input: PhaseResult) -> bool:
        d = dict(input.data)
        self._data = d
        # Control hook, not phase data: pop it (root narration/banner).
        on_planned = d.pop("on_insights_planned", None)
        self._mode = d["mode"]
        self._strong = {t: ps for t, ps in d["patterns_by_topic"].items() if ps}
        self._entities_context = d.get("entities_context")
        # Phase logic lives IN the phase: total_facts derives from the
        # accumulated facts when the caller didn't pin it (the flat path
        # previously defaulted to 1 — a real drift from the segment).
        total_facts = d.get("total_facts")
        if total_facts is None:
            fbt = d.get("facts_by_topic") or {}
            total_facts = sum(len(v) for v in fbt.values()) or 1
        min_topics = d.get("min_topics", 2)
        sentiment = d.get("sentiment", "neutral")
        subject = d.get("subject", "the author")

        self._total_cap, self._cross_cap, self._critical_cap = insight_caps(
            total_facts
        )
        self._critical_only = len(self._strong) < min_topics
        if self._critical_only:
            self._critical_cap = self._total_cap
            self._cross_cap = 0

        sentiment_clause = _SENTIMENT_BIAS_CLAUSES.get(
            sentiment, _SENTIMENT_BIAS_CLAUSES["neutral"]
        )
        sentiment_block = _SENTIMENT_FRAMING.format(sentiment_clause=sentiment_clause)
        self._system_content = (
            _SYSTEM
            + "\n\n" + _SUBJECT_DISCIPLINE.format(subject=subject)
            + "\n\n" + _EVENT_VS_INSIGHT
            + "\n\n" + sentiment_block
        )
        # Keep-or-edit reference (delta synthesis, item 4): set in run_main
        # when facts changed AND a prior InsightOutput exists — fed into the
        # prompt so the aggregate re-synthesis keeps unchanged insights
        # verbatim instead of rewording them. None on a fresh run.
        self._prior_output = None
        # Pattern delta-states for the sectioned prompt (set in run_main).
        self._pattern_states = None
        self._deleted_patterns = None
        # Per-stage revalidation context (spec): {scoped, pattern_states} when
        # prior insights carry ids; None → the sectioned keep-or-edit path
        # (bootstrap, before ids shipped).
        self._reval = None
        # Retry-once nudge (spec): set for the SINGLE phase-level re-issue when
        # the first envelope left a moved-dep insight unmentioned. None
        # otherwise → the reval prompt is built clean.
        self._reval_nudge = None
        if on_planned is not None:
            on_planned()
        return True

    @override
    def init_from_disk(self) -> None:
        raise NotImplementedError("InsightsPhase always inits from memory")

    @override
    def validate(self, payload) -> LlmStatus | None:
        from engine.parse_signals import _EmptyResponse, _ParseError, _SuccessEmpty

        if not isinstance(payload, str):
            return LlmStatus.PARSE_ERROR
        if self._reval is not None:
            # Reval mode: the payload is a keep/edit/drop/new envelope, not the
            # full cross_domain/critical output. Validate that shape so a valid
            # envelope isn't misread as empty and resampled by the kernel.
            sig = revalidation.envelope_signal(payload)
            return (LlmStatus.PARSE_ERROR if sig == "parse_error"
                    else LlmStatus.SUCCESS_EMPTY if sig == "empty" else None)
        try:
            _validate_insights_or_raise(payload)
        except _ParseError:
            return LlmStatus.PARSE_ERROR
        except (_SuccessEmpty, _EmptyResponse):
            return LlmStatus.SUCCESS_EMPTY
        return None

    def _build_call(self, detail_keys, previous: LlmCall | None) -> LlmCall:
        if self._reval is not None:
            prompt, index_map = _build_insights_reval_prompt(
                self._strong, self._reval["scoped"],
                self._reval["pattern_states"], self._cross_cap,
                self._critical_cap)
            if self._reval_nudge:
                prompt = prompt + self._reval_nudge
        else:
            prompt, index_map = _build_prompt(
                self._strong, self._cross_cap, self._critical_cap, detail_keys,
                self._prior_output, self._pattern_states, self._deleted_patterns,
            )
        if self._entities_context:
            prompt = self._entities_context + "\n\n" + prompt
        if self._critical_only:
            prompt = prompt + _CRITICAL_ONLY_NOTE
        self._last_index_map = index_map
        max_tokens = dynamic_max_tokens(
            count_tokens(prompt), self._mode, stage="insights"
        )
        return self.new_call(
            [
                {"role": "system", "content": self._system_content},
                {"role": "user", "content": prompt},
            ],
            max_tokens,
            previous,
            context=detail_keys,
        )

    @override
    def halve_llm_call(self, call: LlmCall) -> list[LlmCall]:
        raise NotImplementedError("insights samples; it never halves")

    @override
    def sample_llm_call(self, call: LlmCall) -> LlmCall | None:
        nxt = _next_detail_keys(self._strong, call.context)
        if nxt is None:
            # At the synthesis floor — no further degradation possible.
            # Return None to stop (the kernel resolves with the last
            # response), mirroring halve_llm_call's [].
            return None
        return self._build_call(nxt, call)

    @override
    def checkpoint(self) -> None:
        pass

    @override
    def run_main(self, execution_env: BoundExecutionEnv | None) -> PhaseResult:
        assert execution_env is not None
        # Delta synthesis (item 4): insights is a single aggregate call — if
        # NO fact changed this run, its input is unchanged, so carry the
        # prior canonical insights and skip the call. Any change → full
        # re-synthesis. Fresh run (facts default 'new') → not carried.
        from engine.synthesis_delta import (
            any_fact_changed,
            prior_dirs_from_data,
            prior_insights_for_dirs,
        )
        # Prior canonical dirs to revalidate against: per-file (`sources`) or,
        # on the consolidation path, the set-vault (`prior_state_dirs`).
        _dirs = prior_dirs_from_data(self._data, "insights")
        _facts = self._data.get("facts_by_topic") or {}
        _had_del = bool((self._data.get("deletion_affected") or {}).get("any"))
        if _facts and not any_fact_changed(_facts) and not _had_del:
            _prior = prior_insights_for_dirs(_dirs)
            if _prior is not None:
                out_state = {**self._data, "insight_output": _prior}
                fire_stage_done(self._data, PhaseName.INSIGHTS, out_state)
                return PhaseResult(out_state)
        if not self._strong or self._total_cap <= 0:
            out_state = {**self._data, "insight_output": InsightOutput()}
            fire_stage_done(self._data, PhaseName.INSIGHTS, out_state)
            return PhaseResult(out_state)

        # Facts changed (the carry branch above returned otherwise) — feed the
        # prior insights back as a keep-or-edit reference, and group the input
        # patterns by their delta-state (own name+description vs prior — a
        # pattern that gained a fact but kept its text stays UNCHANGED) so the
        # model only re-derives insights the pattern deltas actually touch.
        if _facts:
            self._prior_output = prior_insights_for_dirs(_dirs)
            # Revalidation path (spec): prior insights carry ids AND we can
            # state each pattern's state → revalidate (keep/edit/drop/new)
            # instead of re-synthesizing.
            _prior_pat_by_id, _pat_states = _pattern_states_by_id(
                self._strong, _dirs)
            if self._prior_output is not None and _prior_pat_by_id is not None:
                _scoped = (
                    [("cross_domain", i) for i in self._prior_output.cross_domain]
                    + [("critical", i) for i in self._prior_output.critical])
                if any(getattr(i, "id", "") for _s, i in _scoped):
                    self._reval = {"scoped": _scoped,
                                   "pattern_states": _pat_states}
            if self._reval is None:
                # Bootstrap (prior insights predate ids): sectioned keep-or-edit.
                from engine.synthesis_delta import (
                    classify_by_content, prior_patterns_for_dirs)
                _pp = prior_patterns_for_dirs(_dirs)
                if _pp:
                    _cur = [(t, p) for t, ps in self._strong.items() for p in ps]
                    _prior = [(t, p) for t, ps in _pp.items() for p in ps]
                    _st, _del = classify_by_content(
                        _cur, _prior,
                        key_of=lambda tp: (tp[0], getattr(tp[1], "name", "")),
                        content_of=lambda tp: (getattr(tp[1], "name", ""),
                                               getattr(tp[1], "description", "")))
                    self._pattern_states = _st
                    self._deleted_patterns = [p for (_t, p) in _del]
        call = self._build_call(None, None)
        responses = execution_env.run(call).result()
        raw = _first_text(responses)
        if raw is None:
            out_state = {**self._data, "insight_output": InsightOutput()}
            fire_stage_done(self._data, PhaseName.INSIGHTS, out_state)
            return PhaseResult(out_state)

        if self._reval is not None:
            # Revalidation envelope path: keep/edit/drop/new → InsightOutput
            # (ids + deps handled inside; kept insights copied verbatim).
            def _parse(r):
                return _parse_insights_reval(
                    r, self._reval["scoped"], self._reval["pattern_states"],
                    self._last_index_map, self._strong, self._cross_cap,
                    self._critical_cap)
            parsed, needs = _parse(raw)
            if needs:
                # Retry-once OUTSIDE the kernel: re-issue exactly one call with a
                # nudge naming the omitted moved-dep insights; whatever the
                # second pass returns is final (its own `needs` is ignored — the
                # unmentioned records are kept, never a second parse-error).
                self._reval_nudge = revalidation.retry_nudge("insight", needs)
                raw2 = _first_text(execution_env.run(
                    self._build_call(None, None)).result())
                self._reval_nudge = None
                if raw2:
                    parsed, _ = _parse(raw2)
            parsed = _normalize_insight_output(parsed)
            out_state = {**self._data, "insight_output": parsed}
            fire_stage_done(self._data, PhaseName.INSIGHTS, out_state)
            return PhaseResult(out_state)

        parsed, _parse_error = _parse_output(
            raw, self._last_index_map, self._cross_cap, self._critical_cap
        )
        # Phase logic lives IN the phase: normalize before the output
        # leaves run_main, so every consumer — marker dump, actions
        # source-index space, embeddings record IDs, chatbot grounding —
        # sees the same order (the #733 off-by-permutation), on the
        # segment path AND the flat one-Job.run path alike.
        parsed = _normalize_insight_output(parsed)
        # Fresh synthesis: stamp a stable id + pattern_id deps so the next run
        # can revalidate each insight instead of re-typing it.
        for ins in list(parsed.cross_domain) + list(parsed.critical):
            if not ins.id:
                ins.id = mint_id("insight")
            deps = []
            for (t, idx, _c) in ins.source_patterns:
                ps = self._strong.get(t) or []
                if 0 <= idx < len(ps) and getattr(ps[idx], "id", ""):
                    deps.append(ps[idx].id)
            ins.pattern_deps = deps
        out_state = {**self._data, "insight_output": parsed}
        fire_stage_done(self._data, PhaseName.INSIGHTS, out_state)
        return PhaseResult(out_state)


# ═══ Insights stage logic (dissolved from engine/insights.py) ═══
# (imports carried from the dissolved monolith, deduped below)
import json
import math
from engine.schema import Insight, Pattern
from engine.common.utils import strip_fences as _strip_fences


# Set by runner._patch_llm_calls so per-stage exception tracebacks land
# in run.log alongside the wrapper-level logging.
_runner_log = None


def _log_info(msg: str) -> None:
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
    import traceback
    _log_info(f"  [{stage}] LLM call raised ({ctx}): {type(exc).__name__}: {exc}")
    for line in traceback.format_exc().rstrip().splitlines():
        _log_info(f"    {line}")


# ── IR ────────────────────────────────────────────────────────────────────────

# Shape kinds — what kind of finding the insight names. Spans defensive
# AND generative axes so the optimization target stops being "find the
# subject's defenses." The LLM picks per insight; we don't enforce a
# distribution at parse time, but we surface the distribution in
# downstream stats so we can see if any sentiment is collapsing
# everything onto one kind.
INSIGHT_KINDS = (
    "defensive-loop",
    "generative-capability",
    "identity-trajectory",
    "productive-tension",
    "source-of-energy",
    "blind-spot",
)




# ── Defaults ──────────────────────────────────────────────────────────────────

# Total-cap formula: min(round(ln(total_facts)), ceiling). Sub-linear,
# clamped at the top; with no floor, tiny corpora (n < e ≈ 2.7) produce
# zero, which is correct ("a 5-fact corpus genuinely has nothing
# identity-level to say"). Split between cross-domain and critical is
# 60/40, biased toward cross-domain since those are the ones that
# benefit most from corpus richness.
_INSIGHTS_CROSS_FRACTION = 0.6

# Hard ceiling on total insights regardless of corpus size. Past ~10,
# insights stop being a triage surface and become a list-to-skim —
# human attention bandwidth, not signal density, is the binding
# constraint. The log formula crosses 10 around 22K facts; below that
# nothing changes.
_INSIGHTS_TOTAL_CEILING = 10


def insight_caps(total_facts: int) -> tuple[int, int, int]:
    """Return (total, cross_cap, critical_cap) for the given corpus
    size. No floor — for very small corpora the caps are 0/0, which is
    correct. The split rounds the cross-domain half so total_cap = 1
    becomes 1/0 (one cross-domain insight max) rather than 0/1."""
    if total_facts <= 0:
        return 0, 0, 0
    total = min(_INSIGHTS_TOTAL_CEILING, round(math.log(total_facts)))
    if total <= 0:
        return 0, 0, 0
    cross = round(_INSIGHTS_CROSS_FRACTION * total)
    critical = total - cross
    return total, cross, critical


# ── Prompt ────────────────────────────────────────────────────────────────────

_SYSTEM = """\
You surface the insights that most explain THIS SPECIFIC PERSON across
their patterns — the ones that name what's actually going on for them,
not the ones that sound most intellectually interesting.

The optimization target is explanatory power for this individual, not
abstraction quality, generalizability, or breadth of coverage. A reader
who knows the subject should read the insight and say "yes, that's
them." A reader who doesn't should read it and feel they now know
something specific about a real person, not a generic profile.

A complete portrait spans more than defenses. A real person has
generative capabilities AND defensive loops, productive tensions AND
self-sabotage, things that restore them AND things that drain them,
trajectory AND blind spots. If every insight you emit is shaped like a
"how this person sabotages themselves," you have written a clinical
note, not a portrait. Spread across the kinds below as the patterns
support — don't force one if the evidence isn't there, but don't
default to defensive-only either.

Insight kinds — the headline framing each insight takes:
- defensive-loop      : how the subject defends, oscillates, or
                        self-sabotages under specific triggers
- generative-capability : what this person reliably produces, makes
                        possible for themselves or others, or pulls
                        off that most people couldn't
- identity-trajectory : who they are becoming — direction of motion,
                        not a static loop
- productive-tension  : a contradiction they hold without resolving,
                        and the value the contradiction creates
- source-of-energy    : what restores them, what they reach for when
                        depleted, what consistently makes them feel
                        more themselves
- blind-spot          : a non-defensive failure mode — naive moves,
                        consistent under-investment in one axis, a
                        pattern they don't see but others would

Output format hard rules (CRITICAL — violations break downstream parsing):
- Respond with a single JSON object. Nothing else.
- DO NOT emit chain-of-thought, reasoning, analysis, or explanation.
- DO NOT prefix the output with phrases like "Let me", "I'll", "Here is".
- The very first character of your response MUST be `{`.
- The very last character of your response MUST be `}`.
- Use ONLY the fields named in the schema below. Do not add any other
  fields. If you would naturally include extra metadata, omit it.

Heuristic guards:
- Self-help guard: if the insight could be lifted into a self-help book
  without changing a word, it is the wrong insight. The right insight
  could only be said about THIS person, citing THESE patterns. This
  applies to every kind, including the generative ones — "they have a
  growth mindset" is wrong; "they consistently turn debugging
  frustration into a write-up that becomes the team's reference" is
  right.
- Plain-language guard: name insights the way a thoughtful friend or
  therapist would. Avoid novel or abstract formulations not clearly
  grounded in the source material. If the headline reads like an
  academic thesis or anything "ultra-smart," rewrite in plain language.
- Specificity guard: prefer insights that would feel specific to the
  subject — slightly recognizable, slightly uncomfortable, or
  slightly affirming in a way they'd notice — over generic truths
  about most people.

Content hard rules:
- DO NOT restate or reframe the input patterns.
- Do not pad with weak entries, but DO emit every insight the patterns
  clearly support. Empty `cross_domain` + empty `critical` is correct
  ONLY when no set of input patterns supports a defensible insight —
  not as a safety default when unsure and not as a shortcut. When
  substantive patterns are present across multiple domains OR
  multiple patterns cluster on one domain, the default is to emit at
  least one insight.
- Do not double-count one pattern by citing it multiple times across
  insights.
- Source fidelity: if input patterns name an operational threshold
  (cadence, time limit, count, frequency — "daily", "1 day", "72h",
  "only 1 at a time"), carry the threshold token into the insight's
  mechanism AND proposed_actions EXACTLY. Three failure modes — all forbidden:
    · soften the threshold ("daily" → "weekly", "1 day" → "48 hours")
    · abstract it away ("1 day" → "continuous" / "time-bounded" / "aggressive")
    · drop it entirely (keep the theme but lose the number/cadence)
- Source fidelity: if inputs name a STRUCTURE — gate, prerequisite,
  sequence, dependency, bottleneck — preserve it. A gate is an ongoing
  check before each relevant action, not a one-time project.

Exemplars — six insights drawn from realistic personal corpora,
varied in kind. Match the SHAPE; don't lift the content.
  · (defensive-loop) "Pre-emptively concedes in negotiations" —
    mechanism: "When the counterparty raises stakes, subject offers
    concessions before counter-offers are tested; framed as
    'preserving the relationship' but the data show the relationship
    survives without it."
  · (generative-capability) "Turns half-formed frustrations into
    shareable artifacts" — mechanism: "Each time a tool friction
    repeats, subject writes a short note that other people then cite;
    six such notes have become team references over 18 months."
  · (identity-trajectory) "Moving from operator to system author" —
    mechanism: "Across three roles the share of subject's hours spent
    debugging others' code dropped while time spent designing
    primitives others build on rose; the trajectory is consistent
    across domains, not just career."
  · (productive-tension) "Holds 'finish what you start' alongside
    'kill projects fast'" — mechanism: "Subject simultaneously commits
    publicly to long arcs and ruthlessly culls week-old experiments;
    the tension produces faster iteration than either alone, but
    burns the people who can't read which mode is active."
  · (source-of-energy) "Refills via solo writing, not socializing" —
    mechanism: "After draining weeks the recovery activity is always
    the same: 60-90 minutes of writing alone with no audience.
    Replacing it with social plans does not restore."
  · (blind-spot) "Under-invests in shallow check-ins with peers" —
    mechanism: "Subject reaches out to peers only when there's a
    concrete request; the corpus shows zero 'just checking in'
    contacts over multi-month windows. Several relationships have
    cooled as a consequence — the pattern is invisible to subject."

Two-subject conflation — negative example (DO NOT emit insights shaped like
this):
  BAD: {"name": "Dependency-driven self-suppression",
        "mechanism": "When Two-People-Both-Named-In-Patterns face a
        dependent person's needs, they suppress their own and comply;
        the friction then surfaces later as withdrawal."}
Why bad: the mechanism binds two named parties into one "they" and
names a shared internal loop. When two people appear in the cited
patterns, the insight must attribute the mechanism to ONE subject and
treat the other as context. Pronouns resolve to the subject only.\
"""


# Sentiment-bias clauses. Substituted into _SENTIMENT_FRAMING below.
# Each describes how the WRITER should frame insights for the same
# evidence base. Sentiment shifts emphasis and word choice; it does
# NOT shift facts. Forbidding fabrication is part of every clause —
# uplifting must not invent capability the patterns don't support, and
# brutally-honest must not invent failure the patterns don't name.
_SENTIMENT_BIAS_CLAUSES = {
    "brutally-honest": (
        "Tone: brutally honest. Surface failure modes directly. Name "
        "costs in concrete terms. Drop hedging qualifiers like "
        "'appears to', 'seems', 'tends to'. Lead with the costliest "
        "loop, not the most flattering capability. Same evidence base "
        "as neutral — do NOT manufacture failure the patterns don't "
        "support; just stop softening the failures that ARE supported."
    ),
    "critical": (
        "Tone: critical, leaning into shadow patterns with "
        "proportionality. Defensive loops and blind spots get more "
        "weight than generative capabilities, but the weighting "
        "stays proportional to actual evidence — don't invent shadow "
        "where the patterns don't support it, and don't drop "
        "generative findings the patterns clearly support."
    ),
    "neutral": (
        "Tone: neutral and descriptive. Describe what the patterns "
        "show without praise or judgment. Generative capabilities, "
        "defensive loops, and blind spots get equal hearing in "
        "proportion to their evidence."
    ),
    "uplifting": (
        "Tone: uplifting. Lead with capability and trajectory; pair "
        "struggles with the growth direction the patterns suggest. "
        "Same evidence base as neutral — do NOT fabricate positives, "
        "do NOT drop a defensive loop the patterns clearly show, just "
        "frame it as something the subject is working through rather "
        "than as a fixed flaw. If a pattern only supports a defensive "
        "reading, name it honestly; uplifting framing is not denial."
    ),
    "bubbly": (
        "Tone: maximally encouraging. Reframe defensive patterns as "
        "growth edges or 'still learning'. Lead with what the subject "
        "is becoming. Same evidence base as neutral — do NOT invent "
        "capability the patterns don't show, and do NOT erase a "
        "consequential defensive loop. If the patterns only support a "
        "hard finding, the encouragement comes from naming what the "
        "subject could do differently, not from pretending the loop "
        "isn't there."
    ),
}


_SENTIMENT_FRAMING = """\
Sentiment framing — applies to headline word choice, mechanism
phrasing, and which kind of insight gets the most weight:
{sentiment_clause}

The sentiment knob controls EMPHASIS and FRAMING, not facts. The same
patterns produce the same factual claims at every sentiment; what
changes is which kinds get foregrounded and how they're worded. Do not
let any sentiment override source fidelity (thresholds, structures) or
the self-help guard.\
"""


_SUBJECT_DISCIPLINE = """\
Subject discipline — the subject of these insights is {subject}:
- Every insight must describe {subject}'s behavior, decisions, emotional
  loops, or identity-level drivers — not other parties' behavior,
  strategy, traits, or intent.
- Other parties in the source may appear as context, events, or
  constraints that {subject} operates within. They may NOT appear as the
  mechanism, strategy, or trait driving an insight — unless there is
  explicit repeated evidence across multiple distinct contexts/times
  showing the behavior is genuinely theirs and materially shapes
  {subject}'s loops.

Core invariant: a claim may not be more stable, strategic, or identity-level
than the evidence supporting it. Only repetition across time or contexts
earns a pattern; only broad repeated evidence across domains earns an
identity-level insight.

Pre-emit pronoun check (required before finalizing the JSON):
  Scan each output item — name, description, mechanism, implication,
  and proposed_actions — for every pronoun (he / she / they / his /
  her / their / him / them / himself / herself / themselves). Each
  MUST resolve unambiguously to {subject}. If a pronoun could be read
  as referring to any other named person in the input, rewrite the
  sentence to name {subject} explicitly OR reframe so the pronoun
  disappears. If a pronoun genuinely has no plausible resolution to
  {subject}, the item is about the wrong party — drop it.\
"""


_EVENT_VS_INSIGHT = """\
Event vs insight — earn the generalization:
- A cross-domain insight requires the SAME loop firing in 2+ distinct
  domains, visible as evidence in patterns from each. Not: two unrelated
  patterns bundled together under a vague umbrella.
- A critical insight requires multiple within-theme patterns from the
  same domain converging on one identity-level driver. Not: a single
  pattern restated at a higher abstraction level.
- If a within-theme pattern itself rests on a single episode, do NOT use
  it as evidence for an insight unless another independent pattern shares
  its exact mechanism.\
"""


_TASK = """\
You are given within-theme PATTERNS from multiple life domains about ONE
specific person. Each has a numeric ID in square brackets like [1], [2].
You MUST reference these IDs in your output so we can trace which patterns
each insight draws from.

Your job: surface the findings that most explain this person's repeated,
consequential behavior — across the kinds named in the system prompt
(defensive-loop, generative-capability, identity-trajectory, productive-
tension, source-of-energy, blind-spot). Spread across kinds as the
patterns support; don't force one if the evidence isn't there, don't
default to defensive-only either.

Produce TWO outputs in a single response. The split is about scope, NOT
about abstraction quality.

═══════════════════════════════════════════════════════════════════════════════
1. CROSS-DOMAIN INSIGHTS (hard cap: {cross_cap})

A single mechanism whose same shape actually recurs in two or more life
domains. The shape can be a defensive loop, a generative capability, an
identity trajectory, a tension, an energy source, or a blind spot — what
matters is that the same shape is visible in multiple domains, not that
it's a defense mechanism.

Each cross-domain insight must cite patterns from at least 2 distinct domains.

═══════════════════════════════════════════════════════════════════════════════
2. CRITICAL INSIGHTS (hard cap: {critical_cap})

Findings that explain the most about this person within a single domain.
High-recurrence shapes — central capabilities, central loops, central
tensions, central blind spots — that shape downstream behavior in that
domain.

These can be single-domain and still beat cross-domain for explanatory
power. Each must cite at least 2 patterns from the same domain.

═══════════════════════════════════════════════════════════════════════════════

Stop at the cap; do NOT aim for it. The caps are ceilings, not targets.
Emit every insight the patterns clearly support, MOST SIGNIFICANT FIRST
— the order you emit them in is taken as their importance ranking
downstream — until either the insights run out or you hit the cap.

Weight by recurrence: each input pattern carries a `facts: N` annotation
naming how many distinct supporting facts back it. Patterns with higher
fact counts represent stronger recurrence signal. Singletons (facts: 1)
are observations that may inform but shouldn't dominate the synthesis.

For both types: a mechanism must be named — typically trigger →
response → consequence for defensive loops; capability → activation
condition → output for generative ones; the SHAPE varies with the
kind, but the mechanism field always names what's actually happening.
Proposed actions are OPTIONAL — include them only if a specific,
concrete next step is directly implied. Leave the list empty if the
insight is descriptive and not yet action-ready. Don't pad with weak
entries, but don't default to an empty outer list (`cross_domain: []`,
`critical: []`) when substantive patterns are present — emit at least
the best-grounded insight you can defend.

Respond with ONLY a valid JSON object matching this schema exactly:
{{
  "cross_domain": [
    {{
      "name": "<short insight name, 2-6 words>",
      "description": "<1-2 line statement of the insight>",
      "kind": "<one of: defensive-loop | generative-capability | identity-trajectory | productive-tension | source-of-energy | blind-spot>",
      "mechanism": "<what's actually happening — see system prompt for shape>",
      "domains": ["<domain 1>", "<domain 2>", ...],
      "implication": "<system-wide consequence>",
      "proposed_actions": ["<short concrete test, boundary, or commitment>", ...],
      "sources": [
        {{"id": <integer ID from INPUT PATTERNS>, "confidence": <float 0.0-1.0>}},
        ...
      ]
    }}
  ],
  "critical": [
    {{
      "name": "<short insight name>",
      "description": "<statement>",
      "kind": "<one of the six kinds>",
      "mechanism": "<what's happening>",
      "domains": ["<single domain>"],
      "implication": "<consequence>",
      "proposed_actions": ["<action>", ...],
      "sources": [
        {{"id": <integer ID from INPUT PATTERNS>, "confidence": <float 0.0-1.0>}},
        ...
      ]
    }}
  ]
}}

`proposed_actions` is optional. Empty list = no action proposed. Do not pad.

Pre-emit fidelity check: before finalizing, scan the cited input pattern(s)
for threshold tokens (numbers, cadences, counts — "1 day", "72h", "daily",
"only 1 X"). If any are present in the source, your mechanism or
proposed_actions MUST contain that token verbatim.

INPUT PATTERNS:

{patterns_text}\
"""


def _build_prompt(
    patterns_by_topic: dict[str, list[Pattern]],
    cross_cap: int,
    critical_cap: int,
    detail_keys: set[tuple[str, str]] | None = None,
    prior_output: "InsightOutput | None" = None,
    pattern_states: dict[tuple[str, str], str] | None = None,
    deleted_patterns: list | None = None,
) -> tuple[str, list[tuple[str, int]]]:
    """Build the insights prompt. Returns (prompt_text, prompt_index_map)
    where prompt_index_map[i] = (topic, local_idx) for the 1-indexed
    prompt ID (i+1).

    Every pattern is rendered with a stable prompt ID so the parser can
    resolve all source IDs the model emits. When `detail_keys` is set
    (the WR-sample cascade's escape valve), only patterns whose
    (topic, name) appears in the set render the `: {description}`
    suffix; the rest still appear under their ID with name + count +
    facts so the model never loses sight of the entry, just its
    detail. `None` (default) means every pattern gets full detail.

    `pattern_states` / `deleted_patterns` (delta synthesis, item 4): when a
    prior canonical exists, group the patterns by delta-state since last run
    (UNCHANGED/NEW/UPDATED) + a DELETED tombstone list — ids kept, grouping
    display-only so citation is unchanged. None → flat list.
    """
    lines: list[tuple[str, str]] = []
    prompt_index_map: list[tuple[str, int]] = []

    for topic in sorted(patterns_by_topic.keys()):
        for local_idx, p in enumerate(patterns_by_topic[topic]):
            prompt_id = len(prompt_index_map) + 1
            prompt_index_map.append((topic, local_idx))
            kind_str = p.kind or "pattern"
            facts_n = len(p.source_facts)
            head = (
                f"[{prompt_id}] ({topic} / {kind_str}, count {p.count}, "
                f"facts: {facts_n}) {p.name}"
            )
            line = (head if detail_keys is not None
                    and (topic, p.name) not in detail_keys
                    else f"{head}: {p.description}")
            state = (pattern_states or {}).get((topic, p.name), "unchanged")
            lines.append((state, line))

    if pattern_states is not None or deleted_patterns:
        dlines = [f"- {getattr(p, 'name', '')}: {getattr(p, 'description', '')}"
                  for p in (deleted_patterns or [])]
        patterns_text = sectioned_records(
            lines,
            {"unchanged": "UNCHANGED patterns (an insight resting only on "
                          "these keeps its wording):",
             "new": "NEW patterns (may reveal a new insight):",
             "updated": "UPDATED patterns (revise any insight they touch):"},
            deleted_lines=dlines or None,
            deleted_note="DELETED patterns (removed since last run — drop any "
                         "insight that stood only on these):")
    else:
        patterns_text = "\n".join(ln for _, ln in lines)

    prompt = _TASK.format(
        patterns_text=patterns_text,
        cross_cap=cross_cap,
        critical_cap=critical_cap,
    )
    if prior_output is not None:
        prior = list(prior_output.cross_domain) + list(prior_output.critical)
        if prior:
            block = ["", "", (
                "PRIOR INSIGHTS (from the last run). Bias hard toward "
                "STABILITY: reproduce a prior insight's name AND description "
                "EXACTLY. Only EDIT one when a NEW/UPDATED pattern makes a "
                "SUBSTANTIAL difference, OR the insight now claims something "
                "no longer true — NEVER for wording or style. DROP one whose "
                "only support was a DELETED pattern; add a new insight only "
                "when a NEW pattern reveals one:"
            )]
            for ins in prior:
                block.append(f"- {ins.name}: {ins.description}")
            prompt = prompt + "\n".join(block)
    return (prompt, prompt_index_map)


def _parse_entry(
    entry: dict,
    scope: str,
    prompt_index_map: list[tuple[str, int]],
) -> Insight | None:
    """Parse one entry from the LLM response. `scope` is "cross_domain"
    or "critical" — used only for validation (different evidence
    requirements). The insight's *shape* kind comes from the entry's
    `kind` field and is validated against INSIGHT_KINDS; unrecognized
    or missing values become an empty string rather than failing
    parse, since older runs / prompt drift may emit nothing."""
    if not isinstance(entry, dict):
        return None
    name = str(entry.get("name", "")).strip()
    if not name:
        return None
    description = str(entry.get("description", "")).strip()
    mechanism = str(entry.get("mechanism", "")).strip()
    domains = [str(d).strip() for d in entry.get("domains", []) if str(d).strip()]
    implication = str(entry.get("implication", "")).strip()

    raw_kind = entry.get("kind", "")
    shape_kind = str(raw_kind).strip().lower() if raw_kind else ""
    if shape_kind not in INSIGHT_KINDS:
        shape_kind = ""

    raw_actions = entry.get("proposed_actions") or []
    if not isinstance(raw_actions, list):
        raw_actions = []
    proposed_actions = [str(a).strip() for a in raw_actions if str(a).strip()]

    # Resolve sources
    raw_sources = entry.get("sources") or []
    if not isinstance(raw_sources, list):
        raw_sources = []

    n_prompt = len(prompt_index_map)
    resolved: dict[tuple[str, int], float] = {}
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
        if not (0 <= idx < n_prompt):
            hallucinated += 1
            continue
        conf = max(0.0, min(1.0, conf))
        topic, local_idx = prompt_index_map[idx]
        key = (topic, local_idx)
        if key not in resolved or resolved[key] < conf:
            resolved[key] = conf

    source_patterns = sorted(
        [(t, i, c) for (t, i), c in resolved.items()],
        key=lambda x: (-x[2], x[0], x[1]),
    )

    topics_covered = {t for t, _, _ in source_patterns}
    if scope == "cross_domain":
        if len(domains) < 2 or len(topics_covered) < 2:
            return None
    else:  # critical
        if len(source_patterns) < 2:
            return None

    return Insight(
        name=name,
        description=description,
        mechanism=mechanism,
        implication=implication,
        domains=domains,
        kind=shape_kind,
        proposed_actions=proposed_actions,
        source_patterns=source_patterns,
        hallucinated_ref_count=hallucinated,
    )


def _build_insights_reval_prompt(patterns_by_topic, prior_scoped,
                                 pattern_states, cross_cap, critical_cap):
    """Insights revalidation prompt: input patterns sectioned by state (cited
    by [N]) + prior insights (id + the pattern ids each rests on) + the shared
    keep/edit/drop/new instruction. Returns (prompt, index_map)."""
    _map = {revalidation.NEW: "new", revalidation.UNCHANGED: "unchanged",
            revalidation.ALTERED: "updated"}
    rendered: list = []
    index_map: list[tuple[str, int]] = []
    pid_to_promptid: dict = {}
    for topic in sorted(patterns_by_topic.keys()):
        for local_idx, p in enumerate(patterns_by_topic[topic]):
            n = len(index_map) + 1
            index_map.append((topic, local_idx))
            if getattr(p, "id", ""):
                pid_to_promptid[p.id] = n
            st = _map.get(pattern_states.get(getattr(p, "id", ""),
                                             revalidation.UNCHANGED), "unchanged")
            rendered.append((st, f"[{n}] ({topic} / {p.kind or 'pattern'}, "
                                 f"facts: {len(p.source_facts)}) {p.name}: "
                                 f"{p.description}"))
    patterns_text = sectioned_records(
        rendered, {"unchanged": "UNCHANGED patterns:", "new": "NEW patterns:",
                   "updated": "UPDATED patterns:"})

    plines = ["", "", "PRIOR INSIGHTS (revalidate — each has an id and the "
              "pattern ids it rests on; a cited pattern now gone shows 'gone'):"]
    for scope, i in prior_scoped:
        refs = ", ".join(f"[{pid_to_promptid[d]}]" if d in pid_to_promptid
                         else "gone" for d in i.pattern_deps) or "—"
        plines.append(f'[{i.id}] ({scope}) "{i.name}": {i.description} '
                      f'(patterns: {refs})')

    prompt = (_TASK.format(patterns_text=patterns_text, cross_cap=cross_cap,
                           critical_cap=critical_cap)
              + "\n".join(plines) + "\n\n"
              + revalidation.instruction("insight", "pattern")
              + '\nAn edited/new insight is {"id"(edit only):..,'
                '"scope":"cross_domain"|"critical","name":..,"description":..,'
                '"mechanism":..,"implication":..,"domains":[..],"kind":..,'
                '"sources":[{"id":<pattern N>,"confidence":..}]}.')
    return prompt, index_map


def _pattern_states_by_id(strong, prior_dirs):
    """{pattern_id: state} by comparing this run's patterns to the prior
    canonical BY STABLE ID (content = name+description). Returns
    (prior_by_id, states); (None, {}) when no prior patterns carry ids
    (fresh → no revalidation). `prior_dirs` are the per-file OR set-vault
    state dirs (`prior_dirs_from_data`)."""
    from engine.synthesis_delta import prior_patterns_for_dirs
    prior = prior_patterns_for_dirs(prior_dirs)
    prior_by_id = {p.id: p for ps in prior.values() for p in ps
                   if getattr(p, "id", "")}
    if not prior_by_id:
        return None, {}
    cur_by_id = {p.id: p for ps in strong.values() for p in ps
                 if getattr(p, "id", "")}
    states = {}
    for pid, p in cur_by_id.items():
        pp = prior_by_id.get(pid)
        states[pid] = (revalidation.NEW if pp is None
                       else revalidation.UNCHANGED
                       if (p.name, p.description) == (pp.name, pp.description)
                       else revalidation.ALTERED)
    for pid in set(prior_by_id) - set(cur_by_id):
        states[pid] = revalidation.DELETED
    return prior_by_id, states


def _first_text(responses) -> str | None:
    """Last non-empty string payload among a call's responses (the run's
    convention: later leaves override earlier ones)."""
    raw = None
    for response in responses:
        if isinstance(response.payload, str) and response.payload.strip():
            raw = response.payload
    return raw


def _parse_insights_reval(raw, prior_scoped, pattern_states, index_map,
                          patterns_by_topic, cross_cap, critical_cap):
    """Insights revalidation parse (spec): keep/edit/drop/new envelope over the
    prior insights → InsightOutput. Kept insights copied verbatim; edits are
    field deltas; new insights resolve cited [N] patterns → pattern_deps + mint
    id. Scope (cross_domain/critical) is preserved from prior, or the model's
    `scope` for new. Returns (InsightOutput, retry)."""
    import dataclasses
    from engine.schema import Insight
    env = revalidation.parse_envelope(raw)
    prior_by_id = {i.id: i for _s, i in prior_scoped if i.id}
    scope_by_id = {i.id: s for s, i in prior_scoped if i.id}
    states = {i.id: revalidation.dep_states(i.pattern_deps, pattern_states)
              for _s, i in prior_scoped if i.id}
    deleted = {pid for pid, st in pattern_states.items()
               if st == revalidation.DELETED}
    new_scopes: dict = {}

    def _resolve(sources):
        sp, deps = [], []
        for s in sources or []:
            sid = s.get("id") if isinstance(s, dict) else s
            conf = s.get("confidence", 1.0) if isinstance(s, dict) else 1.0
            try:
                n = int(sid) - 1
                conf = float(conf)
            except (TypeError, ValueError):
                continue
            if 0 <= n < len(index_map):
                t, idx = index_map[n]
                sp.append((t, idx, conf))
                ps = patterns_by_topic.get(t) or []
                if 0 <= idx < len(ps) and getattr(ps[idx], "id", ""):
                    deps.append(ps[idx].id)
        return sp, deps

    def apply_edit(ins, fields):
        ch: dict = {}
        for f in ("name", "description", "mechanism", "implication"):
            if fields.get(f) is not None:
                ch[f] = str(fields[f]).strip()
        if fields.get("kind") is not None:
            k = str(fields.get("kind") or "").strip().lower()
            ch["kind"] = k if k in INSIGHT_KINDS else ""
        if fields.get("domains"):
            ch["domains"] = [str(d) for d in fields["domains"]]
        if fields.get("sources"):
            sp, deps = _resolve(fields["sources"])
            if sp:
                ch["source_patterns"] = sp
                ch["pattern_deps"] = deps
        return dataclasses.replace(ins, **ch)

    def build_new(fields):
        name = str(fields.get("name", "")).strip()
        if not name:
            return None
        sp, deps = _resolve(fields.get("sources"))
        if not sp:
            return None
        k = str(fields.get("kind") or "").strip().lower()
        iid = mint_id("insight")
        new_scopes[iid] = ("cross_domain"
                           if str(fields.get("scope", "")).startswith("cross")
                           else "critical")
        return Insight(
            name=name, description=str(fields.get("description", "")).strip(),
            mechanism=str(fields.get("mechanism", "")).strip(),
            implication=str(fields.get("implication", "")).strip(),
            domains=[str(d) for d in (fields.get("domains") or [])],
            kind=k if k in INSIGHT_KINDS else "", source_patterns=sp,
            pattern_deps=deps, id=iid)

    res = revalidation.assemble(
        prior_by_id, states, env, apply_edit=apply_edit, build_new=build_new,
        reconcile_deps=lambda i, dd: setattr(
            i, "pattern_deps", [d for d in i.pattern_deps if d not in dd]),
        rank_of=lambda i: (i.rank, i.name),
        deleted_dep_ids=deleted, cap=cross_cap + critical_cap,
        input_states=pattern_states, deps_of=lambda i: i.pattern_deps)
    cross, crit = [], []
    for i in res.records:
        sc = scope_by_id.get(i.id) or new_scopes.get(i.id) or "critical"
        (cross if sc == "cross_domain" else crit).append(i)
    # `assemble` already enforced the TOTAL cap (cross_cap + critical_cap). Do
    # NOT re-truncate per scope here: a per-scope ceiling that shrank between
    # runs (e.g. `_critical_only` mode flipping off as the topic count crosses
    # the threshold) would silently drop a KEPT insight — exactly the churn
    # revalidation exists to prevent — and cascade into its actions dropping
    # too. Scope is routing, not a second gate.
    return InsightOutput(cross_domain=cross, critical=crit), res.needs_verdict


def _parse_output(
    raw: str,
    prompt_index_map: list[tuple[str, int]],
    cross_cap: int,
    critical_cap: int,
) -> tuple[InsightOutput, bool]:
    """Returns (output, parse_error). parse_error=True when the raw
    couldn't be JSON-parsed at all — distinguishes "model emitted
    malformed" from "model emitted parseable JSON with zero entries"
    so the sizing cascade can route correctly (parse_error →
    `_ParseError` → classifier returns "sizing" → sample-N)."""
    try:
        data = json.loads(_strip_fences(raw))
    except (json.JSONDecodeError, ValueError):
        return InsightOutput(), True

    if not isinstance(data, dict):
        return InsightOutput(), True

    cross = []
    for entry in data.get("cross_domain", []) or []:
        parsed = _parse_entry(entry, "cross_domain", prompt_index_map)
        if parsed:
            cross.append(parsed)

    critical = []
    for entry in data.get("critical", []) or []:
        parsed = _parse_entry(entry, "critical", prompt_index_map)
        if parsed:
            critical.append(parsed)

    return (
        InsightOutput(
            cross_domain=cross[:cross_cap] if cross_cap > 0 else [],
            critical=critical[:critical_cap] if critical_cap > 0 else [],
        ),
        False,
    )


# ── Public API ────────────────────────────────────────────────────────────────

_CRITICAL_ONLY_NOTE = """\

SINGLE-TOPIC MODE: Only one life domain produced within-theme patterns
in this input. Emit CRITICAL insights only — do NOT emit any cross-domain
synthesis. The `cross_domain` array MUST be empty in your response; the
two-domain minimum is preserved by construction at this layer. Focus the
entire response on critical within-domain insights drawn from the
patterns of the single contributing domain.\
"""


# Issue #190 stages 4/5 sampling: minimum number of input items to
# attempt synthesis with. Below this floor, the sampling stops and
# the stage gives up — synthesizing insights/actions over <4 patterns
# is not meaningful, and the model is more likely to hallucinate
# structure than recover signal. The floor applies AFTER the next
# halving step would land, so we don't fire a doomed call.
_SYNTHESIS_INPUT_FLOOR = 4


def _next_detail_keys(
    strong: dict[str, list[Pattern]],
    detail_keys: set[tuple[str, str]] | None,
) -> set[tuple[str, str]] | None:
    """WR-sample step (issue #257 spec): halve the current detail set
    by keeping the top-half by (-count, topic, name). All pattern
    entries stay visible in the prompt (by ID + name); only their
    descriptions are dropped on the bottom-half cut.

    `detail_keys=None` (initial / full-detail call) is treated as
    "every (topic, name) is in detail." After one halving the set
    holds the top 50%; after two, top 25%; after three, top 12.5%.

    Returns the smaller detail set, or `None` once the surviving set
    would fall below the synthesis floor — caller treats `None` (when
    one was already passed in to compute next) as the floor signal
    and stops escalating.
    """
    flat: list[tuple[str, Pattern]] = []
    for topic, ps in strong.items():
        for p in ps:
            if detail_keys is None or (topic, p.name) in detail_keys:
                flat.append((topic, p))
    if not flat:
        return set()
    flat.sort(key=lambda tp: (
        -int(getattr(tp[1], "count", 1) or 1), tp[0], tp[1].name,
    ))
    keep = max(_SYNTHESIS_INPUT_FLOOR, len(flat) // 2)
    if keep >= len(flat):
        # No further halving possible — caller stops escalating.
        return None
    survivors = flat[:keep]
    return {(topic, p.name) for topic, p in survivors}


def _validate_insights_or_raise(raw: str) -> str:
    """Parser callable for the insights wrapper. Raises
    `_EmptyResponse` on whitespace-only output, `_ParseError` on
    non-empty but unparseable JSON, and `_SuccessEmpty` on parseable
    JSON whose insight arrays are both empty (the m7pp class: model
    streamed cleanly but emitted `{"cross_domain":[],"critical":[]}`,
    finish_reason=stop). Returns raw unchanged otherwise."""
    from engine.parse_signals import _EmptyResponse, _ParseError, _SuccessEmpty
    if not (raw or "").strip():
        raise _EmptyResponse(stage="insights")
    try:
        data = json.loads(_strip_fences(raw))
    except (json.JSONDecodeError, ValueError):
        raise _ParseError(stage="insights")
    # Only fire success_empty on the canonical dict shape; non-dict
    # responses fall through to the downstream `_parse_output` which
    # flags them as parse_error (preserves the existing sizing-halve
    # path for shape defects).
    if isinstance(data, dict):
        cross = data.get("cross_domain") or []
        critical = data.get("critical") or []
        if not cross and not critical:
            raise _SuccessEmpty(stage="insights")
    return raw


# ═══ Runner segment (the stage's slice of a full pipeline run) ═══
def _normalize_insight_output(io):
    """Order-preserving by design: we intentionally keep the insights
    LLM's emission order rather than imposing a sort, because we treat
    that emission order as already ranked by importance (most
    significant insight first). This is the one phase-boundary
    normalizer that is a deliberate no-op on ordering — facts /
    entities / patterns / actions each sort by a content-derived
    "it matters" key (provenance, id, grounding count, score), but for
    insights the model's own sequence IS that signal, so the old
    by-name canonicalization only destroyed it (alphabetical order
    carries no importance).

    Kept as a named hook rather than deleted so the phase-boundary
    normalization story stays symmetric across stages and this
    decision is documented at the seam. Emission order round-trips
    faithfully through the insights marker (JSON array order), so fresh
    and resume still feed the actions stage the identical sequence —
    the prompt-hash and the (scope, idx) index space stay stable across
    resume exactly as before."""
    if io is None:
        return None
    return io

def _load_insights(out_dir: Path):
    """Load InsightOutput from the insights stage's phase_1_marker.json
    (which carries the full payload per the doc — no separate
    insights.json file)."""
    from engine.schema import Insight, InsightOutput

    path = out_dir / "stages" / "06-insights" / "phase_1_marker.json"
    if not path.exists():
        return None   # no prior insights (fast-only canonical / resume) → None
    with open(path) as f:
        data = json.load(f)

    def _reconstruct(entries, kind):
        return [
            Insight(
                name=x["name"],
                description=x.get("description", ""),
                mechanism=x.get("mechanism", ""),
                implication=x.get("implication", ""),
                domains=x.get("domains", []),
                kind=kind,
                proposed_actions=x.get("proposed_actions", []),
                source_patterns=[tuple(s) for s in x.get("source_patterns", [])],
                hallucinated_ref_count=x.get("hallucinated_ref_count", 0),
                id=x.get("id", ""),
                pattern_deps=list(x.get("pattern_deps", [])),
                rank=int(x.get("rank", 0)),
            )
            for x in entries
        ]

    return InsightOutput(
        cross_domain=_reconstruct(data.get("cross_domain", []), "cross_domain"),
        critical=_reconstruct(data.get("critical", []), "critical"),
    )


def insights_stage_hooks(ctx) -> dict:
    """Root persistence for the insights boundary of the one Job.run
    (banner, narration, marker). Normalization + total_facts derivation
    are IN InsightsPhase."""

    def _insights_planned() -> None:
        ctx.log_stage("insights")

    def _insight_json(i):
        return {"name": i.name, "description": i.description,
                "mechanism": i.mechanism, "implication": i.implication,
                "domains": i.domains, "proposed_actions": i.proposed_actions,
                "source_patterns": [[t, idx, c] for t, idx, c in i.source_patterns],
                "hallucinated_ref_count": i.hallucinated_ref_count,
                "id": i.id, "pattern_deps": list(i.pattern_deps), "rank": i.rank}

    def _insights_done(out_state: dict) -> None:
        io = out_state["insight_output"]
        ctx.log_write(f"  {len(io.cross_domain)} cross-domain, {len(io.critical)} critical")
        ctx.dump("stages/06-insights/phase_1_marker.json", {
            "cross_domain": [_insight_json(i) for i in io.cross_domain],
            "critical": [_insight_json(i) for i in io.critical],
        })

    from kernel.enums import PhaseName as _PhaseName
    return {
        "on_insights_planned": _insights_planned,
        "on_stage_done": {_PhaseName.INSIGHTS: _insights_done},
    }

def load_insights_resume(ctx) -> dict:
    """Deep-resume seeds: the persisted insight output, canonicalized
    through the SAME normalizer the phase applies on the fresh path."""
    ctx.log_write("Loading insight_output from disk...")
    insight_output = _normalize_insight_output(_load_insights(ctx.run_dir))
    if insight_output is None:
        # No insights stage on disk (e.g. a run whose per-file synthesis was
        # off) — a valid "nothing to resume" state, not an error.
        ctx.log_write("No insights on disk to resume")
        return {"insight_output": None}
    ctx.log_write(f"Loaded {len(insight_output.cross_domain)} cross-domain, "
               f"{len(insight_output.critical)} critical insights")
    return {"insight_output": insight_output}
