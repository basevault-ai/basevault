"""Actions phase on the kernel (issue #912).

ACTIONS is a single-call DEGRADING stage, structurally parallel to
INSIGHTS: one LLM call plans actions from the insights, and on a sizing
failure the kernel SAMPLES — ``_next_pattern_detail_keys`` sheds
descriptions from the bottom 50% of the *pattern context* block (the
insights themselves stay whole; every pattern stays visible by name +
count). The cap (``action_cap``), prompt build (``_build_prompt`` + the
pattern-context block via ``patterns.build_context_block`` + ``_SYSTEM``/
``_SUBJECT_DISCIPLINE``/``_EVENT_VS_HORIZON``/``_HARM_CLAUSE``/sentiment),
the parser (``_validate_actions_or_raise`` / ``_parse_output``) and the
sampler (``_next_pattern_detail_keys``) are reused VERBATIM from
``actions``.

The source-index-map is invariant under sampling (it indexes the
insights, which never change), so the phase parses the single terminal
leaf against the once-built map. At the pattern-detail floor
``sample_llm_call`` returns ``None`` to stop (mirrors ``halve``'s ``[]``).
"""
from __future__ import annotations

from pathlib import Path

from typing import override

from kernel.abstractions import Job, LlmCall, Phase, PhaseResult
from kernel.enums import LlmStatus, PhaseName
from kernel.execution_env import BoundExecutionEnv

from engine.budgets import dynamic_max_tokens
from engine import revalidation
from engine.revalidation import mint_id
from engine.synthesis_delta import sectioned_records as _sectioned_records
from engine.phases.stage_run import fire_stage_done
from engine.tokens import count_tokens


class ActionsPhase(Phase):
    def __init__(self, job: Job):
        super().__init__(job)
        self._data: dict = {}
        self._index_map: list = []

    @override
    def name(self) -> PhaseName:
        return PhaseName.ACTIONS

    @override
    def init_from_memory(self, input: PhaseResult) -> bool:
        d = dict(input.data)
        self._data = d
        # Control hook, not phase data: pop it (root banner).
        on_planned = d.pop("on_actions_planned", None)
        self._mode = d["mode"]
        self._insight_output = d["insight_output"]
        self._entities_context = d.get("entities_context")
        self._patterns_by_topic = d.get("patterns_by_topic")
        self._today = d["today"]
        # Phase logic lives IN the phase: total_facts derives from the
        # accumulated facts when the caller didn't pin it (the flat path
        # previously defaulted to 1 — a real drift from the segment).
        total_facts = d.get("total_facts")
        if total_facts is None:
            fbt = d.get("facts_by_topic") or {}
            total_facts = sum(len(v) for v in fbt.values()) or 1
        self._max_actions = action_cap(total_facts)
        if on_planned is not None:
            on_planned()

        sentiment = d.get("sentiment", "neutral")
        subject = d.get("subject", "the author")
        sentiment_clause = _SENTIMENT_BIAS_CLAUSES.get(
            sentiment, _SENTIMENT_BIAS_CLAUSES["neutral"]
        )
        sentiment_block = _SENTIMENT_FRAMING.format(sentiment_clause=sentiment_clause)
        self._system_content = "\n\n".join(
            [
                _SYSTEM,
                _SUBJECT_DISCIPLINE.format(subject=subject),
                _EVENT_VS_HORIZON,
                sentiment_block,
                _HARM_CLAUSE,
            ]
        )
        # Keep-or-edit reference (delta synthesis, item 4): set in run_main
        # when facts changed AND a prior action list exists — fed into the
        # prompt so unchanged actions stay put across runs. None on a fresh
        # run.
        self._prior_actions = None
        # Insight delta-states for the sectioned prompt (set in run_main).
        self._insight_states = None
        self._deleted_insights = None
        # Per-stage revalidation (spec): {"insight_states":..} when prior
        # actions carry stable ids → the keep/edit/drop/new envelope path.
        self._reval = None
        # Retry-once nudge (spec): set for the SINGLE phase-level re-issue when
        # the first envelope left a moved-dep action unmentioned.
        self._reval_nudge = None
        return True

    @override
    def init_from_disk(self) -> None:
        raise NotImplementedError("ActionsPhase always inits from memory")

    @override
    def validate(self, payload) -> LlmStatus | None:
        from engine.parse_signals import _EmptyResponse, _ParseError, _SuccessEmpty

        if not isinstance(payload, str):
            return LlmStatus.PARSE_ERROR
        if self._reval is not None:
            # Reval mode: validate the keep/edit/drop/new envelope shape so a
            # valid envelope isn't misread as empty and resampled by the kernel.
            sig = revalidation.envelope_signal(payload)
            return (LlmStatus.PARSE_ERROR if sig == "parse_error"
                    else LlmStatus.SUCCESS_EMPTY if sig == "empty" else None)
        try:
            _validate_actions_or_raise(payload)
        except _ParseError:
            return LlmStatus.PARSE_ERROR
        except (_SuccessEmpty, _EmptyResponse):
            return LlmStatus.SUCCESS_EMPTY
        return None

    def _build_call(self, detail_keys, previous: LlmCall | None) -> LlmCall:
        if self._reval is not None:
            prompt, idx_map = _build_actions_reval_prompt(
                self._insight_output, self._prior_actions,
                self._reval["insight_states"], self._max_actions)
            if self._reval_nudge:
                prompt = prompt + self._reval_nudge
        else:
            prompt, idx_map = _build_prompt(
                self._insight_output, self._max_actions, self._prior_actions,
                self._insight_states, self._deleted_insights)
        ctx = (
            _patterns_context_block(self._patterns_by_topic, detail_keys=detail_keys)
            if self._patterns_by_topic
            else None
        )
        if ctx:
            prompt = ctx + "\n\n" + prompt
        if self._entities_context:
            prompt = self._entities_context + "\n\n" + prompt
        self._index_map = idx_map
        max_tokens = dynamic_max_tokens(
            count_tokens(prompt), self._mode, stage="actions"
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
        raise NotImplementedError("actions samples; it never halves")

    @override
    def sample_llm_call(self, call: LlmCall) -> LlmCall | None:
        nxt = _next_pattern_detail_keys(self._patterns_by_topic, call.context)
        if nxt is None or len(nxt) < _SYNTHESIS_INPUT_FLOOR:
            # Pattern detail set floored — return None to stop (kernel
            # resolves with the last response), mirroring halve's [].
            return None
        return self._build_call(nxt, call)

    @override
    def checkpoint(self) -> None:
        pass

    @override
    def run_main(self, execution_env: BoundExecutionEnv | None) -> PhaseResult:
        assert execution_env is not None
        # Delta synthesis (item 4): actions is a single aggregate call — if
        # NO fact changed this run, carry the prior canonical actions and
        # skip the call. Any change → full re-plan. Fresh run → not carried.
        from engine.synthesis_delta import (
            any_fact_changed,
            prior_actions_for_dirs,
            prior_dirs_from_data,
        )
        # Prior canonical dirs to revalidate against: per-file (`sources`) or,
        # on the consolidation path, the set-vault (`prior_state_dirs`).
        _dirs = prior_dirs_from_data(self._data, "actions")
        _facts = self._data.get("facts_by_topic") or {}
        _had_del = bool((self._data.get("deletion_affected") or {}).get("any"))
        if _facts and not any_fact_changed(_facts) and not _had_del:
            _prior = prior_actions_for_dirs(_dirs)
            if _prior is not None:
                out_state = {**self._data, "actions": _prior,
                             "action_list": _prior}
                fire_stage_done(self._data, PhaseName.ACTIONS, out_state)
                return PhaseResult(out_state)
        io = self._insight_output
        if (not io.cross_domain and not io.critical) or self._max_actions <= 0:
            out_state = {**self._data, "actions": [], "action_list": []}
            fire_stage_done(self._data, PhaseName.ACTIONS, out_state)
            return PhaseResult(out_state)

        # Facts changed (the carry branch above returned otherwise) — feed the
        # prior actions back as a keep-or-edit reference, and group the input
        # insights by delta-state (own name+description vs prior) so the model
        # only re-derives actions the insight deltas actually touch.
        if _facts:
            self._prior_actions = prior_actions_for_dirs(_dirs)
            # Per-stage revalidation: when the prior actions carry stable ids,
            # revalidate them against the insight-state cascade (keep/edit/drop/
            # new) instead of the sectioned keep-or-edit bootstrap.
            if self._prior_actions and any(
                    getattr(a, "id", "") for a in self._prior_actions):
                _prior_by_id, _ist = _insight_states_by_id(io, _dirs)
                if _prior_by_id is not None:
                    self._reval = {"insight_states": _ist}
            from engine.synthesis_delta import (
                classify_by_content, prior_insights_for_dirs)
            _pi = prior_insights_for_dirs(_dirs)
            if _pi is not None:
                io = self._insight_output
                _cur = ([("cross_domain", x) for x in io.cross_domain]
                        + [("critical", x) for x in io.critical])
                _prior = ([("cross_domain", x) for x in _pi.cross_domain]
                          + [("critical", x) for x in _pi.critical])
                _st, _del = classify_by_content(
                    _cur, _prior,
                    key_of=lambda si: (si[0], getattr(si[1], "name", "")),
                    content_of=lambda si: (getattr(si[1], "name", ""),
                                           getattr(si[1], "description", "")))
                self._insight_states = _st
                self._deleted_insights = [x for (_s, x) in _del]
        call = self._build_call(None, None)
        responses = execution_env.run(call).result()
        raw = None
        for response in responses:
            if isinstance(response.payload, str) and response.payload.strip():
                raw = response.payload
        if raw is None:
            out_state = {**self._data, "actions": [], "action_list": []}
            fire_stage_done(self._data, PhaseName.ACTIONS, out_state)
            return PhaseResult(out_state)

        if self._reval is not None:
            # Revalidation envelope: keep verbatim / field-delta edits / drop /
            # new — ids + insight_deps resolved inside the parser.
            def _parse(r):
                return _parse_actions_reval(
                    r, self._prior_actions, self._reval["insight_states"],
                    self._index_map, self._insight_output, self._today,
                    self._max_actions)
            parsed, needs = _parse(raw)
            if needs:
                # Retry-once OUTSIDE the kernel: one re-issue with a nudge naming
                # the omitted moved-dep actions; the second pass is final (its
                # own `needs` ignored — omitted records are kept, no re-error).
                self._reval_nudge = revalidation.retry_nudge("action", needs)
                r2 = execution_env.run(self._build_call(None, None)).result()
                self._reval_nudge = None
                raw2 = None
                for resp in r2:
                    if isinstance(resp.payload, str) and resp.payload.strip():
                        raw2 = resp.payload
                if raw2:
                    parsed, _ = _parse(raw2)
            parsed = _normalize_action_list(parsed)
            out_state = {**self._data, "actions": parsed, "action_list": parsed}
            fire_stage_done(self._data, PhaseName.ACTIONS, out_state)
            return PhaseResult(out_state)

        parsed, _parse_error = _parse_output(
            raw, self._index_map, self._today, self._max_actions
        )
        # Phase logic lives IN the phase: canonicalize the list order
        # before it leaves run_main (#339 phase-boundary normalization —
        # embeddings batching + cache keys are order-load-bearing), on
        # the segment path AND the flat one-Job.run path alike.
        parsed = _normalize_action_list(parsed)
        # Per-stage revalidation (spec): stamp a stable id + insight_id deps so
        # the next run can revalidate each action instead of re-typing it.
        from engine.revalidation import mint_id
        io = self._insight_output
        _by_scope = {"cross_domain": io.cross_domain, "critical": io.critical}
        for a in parsed:
            if not a.id:
                a.id = mint_id("action")
            deps = []
            for (scope, idx, _c) in a.source_insights:
                lst = _by_scope.get(scope) or []
                if 0 <= idx < len(lst) and getattr(lst[idx], "id", ""):
                    deps.append(lst[idx].id)
            a.insight_deps = deps
        out_state = {**self._data, "actions": parsed, "action_list": parsed}
        fire_stage_done(self._data, PhaseName.ACTIONS, out_state)
        return PhaseResult(out_state)


# ═══ Actions stage logic (dissolved from engine/actions.py) ═══
# (imports carried from the dissolved monolith, deduped below)
import json
import math
from datetime import date, timedelta
from engine.schema import Action, build_patterns_context_block as _patterns_context_block, Insight, InsightOutput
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

# Action kinds — what kind of move the action is. Drives variety: when
# this enum is present in the schema with exemplars, the LLM
# pattern-matches across kinds rather than collapsing onto whatever
# shape (usually `protocol`) is most frequent in coaching corpora.
# A run where one kind dominates >50% of total is diagnostic — either
# the patterns genuinely only support that kind, or the prompt is
# over-anchoring; either way it's worth surfacing in stats.
ACTION_KINDS = (
    "protocol",     # set up a recurring rule, gate, cadence, or limit
    "experiment",   # try-and-see; small bet with a feedback loop
    "claim",        # state something publicly or to a specific person
    "reach",        # contact someone — talk to / ask / tell
    "build",        # make a concrete artifact or capability
    "decline",      # decisively stop / drop / refuse a thing
    "commit",       # bind to a direction with cost-of-reversal
)




# ── Defaults ──────────────────────────────────────────────────────────────────


# Hard ceiling on actions regardless of corpus size. Same rationale as
# the insights ceiling: past ~10 the list stops being actionable triage.
# The log formula crosses 10 around 22K facts; below that nothing
# changes.
_ACTION_CAP_CEILING = 10


def action_cap(total_facts: int) -> int:
    """Sub-linear cap on action count: min(round(ln(total_facts)),
    ceiling). No floor — for tiny corpora the cap is 0, which is
    correct (an action plan from a 5-fact input would be padding).
    Reference points: n=20 → 3, n=100 → 5, n=500 → 6, n=2000 → 8,
    ceiling hit around 22K facts."""
    if total_facts <= 0:
        return 0
    return min(_ACTION_CAP_CEILING, max(0, round(math.log(total_facts))))


# Horizon → review_date offset (days from today). Computed runner-side
# AFTER the LLM call so the prompt itself stays date-free; that lets
# the actions stage's prompt-hash cache survive across calendar days.
# Same numeric values as the previous `_HORIZON_REVIEW_CAP_DAYS` cap
# table — they were the upper bound the LLM was told to clamp to,
# now they are the deterministic offset. Renamed because the semantic
# changed from "ceiling" to "exact value." medium and long deliberately
# share 90: long-horizon identity habits get the same review cadence
# as medium-horizon practices because both are "check on me in a
# quarter," not because we couldn't tell the LLM to spread them.
_HORIZON_TO_DAYS = {
    "short":  14,
    "medium": 90,
    "long":   90,
}


def _review_date_for_horizon(horizon: str, today: date) -> str:
    """`today + N days` per the horizon. Unknown horizon → medium
    (matches the parser's normalize step). Pure helper; deterministic
    given (horizon, today). Tests assert exactness."""
    days = _HORIZON_TO_DAYS.get(horizon, _HORIZON_TO_DAYS["medium"])
    return (today + timedelta(days=days)).isoformat()


# ── Prompt ────────────────────────────────────────────────────────────────────

_SYSTEM = """\
You take a set of already-surfaced Insights — each with an optional list
of proposed actions — and produce a small, ranked plan. You do NOT
invent new findings. Your job is to prioritize, dedupe, articulate, and
schedule the moves the upstream stages already suggested or that follow
directly from the insights.

DUAL OPTIMIZATION TARGET — the plan should span both axes:
1. COSTLY-TO-IGNORE — moves whose cost of NOT doing is concrete and
   traceable to the source insight. Defending against a real loss.
2. HIGH-CONSEQUENCE TO COMMIT / CLAIM / BUILD — moves whose payoff
   comes from making a deliberate, load-bearing move that wouldn't
   happen by default. Producing a real gain.

Both axes are co-equal. A plan that's all defensive (audits, gates,
moratoriums, cooling-off periods) is incomplete; so is a plan that's
all aspirational claims with no defensive moves where loops are
costing real energy. Range across both as the insights support.

ACTION KINDS — every action has a `kind` field, one of:
- protocol   : set up a recurring rule, gate, cadence, or limit
- experiment : try-and-see; small bet with a feedback loop
- claim      : state something publicly or to a specific person
- reach      : contact someone — talk to, ask, tell, request
- build      : make a concrete artifact or capability
- decline    : decisively stop / drop / refuse a thing
- commit     : bind to a direction with real cost-of-reversal

The kinds are deliberately a mix of defensive (protocol, decline) and
generative (experiment, claim, reach, build, commit). Pick the kind
that best fits each action; if your plan ends up all `protocol`,
revisit — the insights almost certainly support at least one
generative move. A single dominant kind across all actions is a
warning sign, not a coherent plan.

RECOMMENDATION SHAPE — the `recommendation` field is a glanceable
imperative title, ≤80 characters. It is NOT the full prescription.
The prescription detail (first step, recurring cadence, observable
outcome) lives in `immediate_action`, `habit`, and `success_metric`.

A reader scanning a list of actions sees only the recommendations;
they should be able to tell what each action is about in one glance.
A 200-character comma-separated paragraph is the wrong shape — even
if every clause is true. Cut to the verb and the object.

TONE — actions are suggestions offered for the user's consideration,
not orders: outside the deliberately imperative `recommendation`
title, keep the prose fields in an offering, non-coachy voice — never
scolding, diagnosing the user's willpower, or commanding.

EXEMPLARS — four diverse actions across kinds. Note how each
`recommendation` is short and imperative, while detail lives in the
other fields. Match the SHAPE; don't lift the content.
  · (protocol)   recommendation: "Cap solo deep-work blocks at 90 minutes"
                 immediate_action: "Set a 90-minute hard timer on the
                 calendar template used for deep-work blocks this week,
                 with a 15-minute walk auto-scheduled at the boundary."
                 habit: "Every deep-work block this quarter; if a block
                 runs past 90, the next one drops to 60 as a corrective."
                 success_metric: "Zero deep-work blocks longer than 90
                 minutes over a four-week window."
  · (claim)      recommendation: "Tell co-founder you're owning the API redesign"
                 immediate_action: "Send the co-founder a one-paragraph
                 message stating you're owning the API redesign and
                 naming the deadline. Send by Friday EOD."
                 habit: "" (single-shot claim — no recurring step)
                 success_metric: "Message sent and acknowledged; redesign
                 milestone owned by you in the team's tracking surface."
  · (reach)      recommendation: "Ask Sara what she wants from the project"
                 immediate_action: "Schedule a 30-minute call with Sara
                 within the next two weeks; bring two open questions."
                 habit: "Recurring 1:1 every 6 weeks once the answer is
                 in hand."
                 success_metric: "Sara names at least one concrete
                 outcome she wants; it's recorded and revisited."
  · (build)      recommendation: "Write the personal-corpus query CLI"
                 immediate_action: "Sketch the CLI's flag set and stub
                 the first command end-to-end."
                 habit: "Use the CLI as the primary corpus-query surface
                 for the next 30 days; iterate based on what you reach for."
                 success_metric: "CLI used at least 5 times in the next
                 month for real corpus questions, replacing manual reads."

Notice the variety in habit field: some recurring, some empty (the
single-shot claim has no maintenance phase). Don't force a habit when
the action is genuinely one-shot. Don't force an artifact when the
action is genuinely a relational reach. The schema accommodates both.

What to UPRANK across both axes:
- Moves whose cost of NOT doing OR consequence of doing is concrete
  and traceable to the source insight
- Moves with downstream leverage — fixing or building this unblocks
  other things
- Moves specific enough that success or failure will be visible in weeks
- Moves that span the action_kind taxonomy (variety is signal)

What to DOWNRANK or DROP:
- Polished general advice that could apply to many people
- Symptom-chasing rather than mechanism-level moves
- Vague aspirations with no first step or metric
- Two actions that collapse into the same underlying move (dedupe)
- Plans where one kind dominates while the insights support several

Self-help guard: if a recommendation could be lifted into a self-help
book without changing a word, it is the wrong recommendation. Whether
the move is defensive or generative, it must be specific to this
person, citing this set of insights as evidence.

DISTINCTION — objective vs immediate_action vs habit must not collapse:
- objective: the durable state you're trying to reach (noun-phrase, not verb)
- immediate_action: one concrete first step doable in the next week (verb,
  specific, time-bounded, has a clear done condition)
- habit: the recurring behavior that sustains the objective after the
  first step (verb, periodic, named cadence). MAY be empty when the
  action_kind is genuinely single-shot (claim, decline, commit).
If any two read as paraphrases of each other, rewrite.

SOURCE FIDELITY — preserve what the insight literally says:
- If an insight or its proposed_action names an operational threshold
  (cadence, time limit, count, frequency — "daily", "1 day", "72h",
  "only 1 at a time"), match it exactly in the action.
- If an insight names a STRUCTURE — gate, prerequisite, sequence,
  dependency, bottleneck — preserve it. A gate is an ongoing check
  before each relevant action, not a one-time project.

Output format hard rules (CRITICAL):
- Respond with a single JSON object. Nothing else.
- DO NOT emit chain-of-thought, reasoning, analysis, or explanation.
- DO NOT prefix the output with phrases like "Let me", "I'll", "Here is".
- The very first character of your response MUST be `{`.
- The very last character of your response MUST be `}`.
- Use ONLY the fields named in the schema below. Do not add any other
  fields. If you would naturally include extra metadata, omit it.\
"""


# Sentiment-bias clauses for the actions stage. Same five values as
# insights; the framing here is about the SHAPE of the action plan
# (which kinds get foregrounded, how recommendations are worded), not
# about which actions are admissible. Source fidelity (thresholds,
# structures) and the dual optimization target are not overrideable.
_SENTIMENT_BIAS_CLAUSES = {
    "brutally-honest": (
        "Tone: brutally honest. Foreground actions whose cost of "
        "ignoring is concrete and high. Words like 'should', 'might "
        "consider', 'try to' are wrong — actions are imperatives. "
        "Same evidence base as neutral; do NOT manufacture stakes the "
        "insights don't support, just stop softening the stakes that "
        "ARE supported."
    ),
    "critical": (
        "Tone: critical, leaning into defensive moves where the "
        "insights flag real loops. Generative actions still appear "
        "where the insights clearly support them, but the weighting "
        "tilts toward stopping costly behavior over claiming new "
        "territory. Don't omit a generative action the insights "
        "clearly call for."
    ),
    "neutral": (
        "Tone: neutral. Defensive and generative actions get equal "
        "weight in proportion to what the insights support. "
        "Recommendations are direct but unjudgmental."
    ),
    "uplifting": (
        "Tone: uplifting. Foreground actions that build, claim, "
        "commit, or reach — the generative kinds. Defensive moves "
        "still appear where the insights clearly call for them, but "
        "the framing emphasizes growth direction. Do NOT manufacture "
        "generative actions the insights don't support, and do NOT "
        "drop a defensive action the insights clearly call for; "
        "uplifting framing is not denial of real loops."
    ),
    "bubbly": (
        "Tone: maximally encouraging. Lead with build, claim, and "
        "experiment kinds. Frame defensive actions as the subject "
        "supporting their own growth rather than guarding against "
        "loss. Same evidence base as neutral — do NOT invent "
        "actions the insights don't support; if the only real action "
        "is defensive, name it honestly with encouraging framing, "
        "don't pretend the loop isn't there."
    ),
}


_SENTIMENT_FRAMING = """\
Sentiment framing — applies to recommendation wording and which
action_kinds get foregrounded:
{sentiment_clause}

The sentiment knob controls EMPHASIS and WORD CHOICE, not the set of
admissible actions. Source fidelity, the dual optimization target,
and the action_kind taxonomy are not overrideable. The same insights
produce the same set of valid actions at every sentiment; what
changes is which get the most weight and how they're worded.\
"""


_SUBJECT_DISCIPLINE = """\
Subject discipline — every action is for {subject}:
- Actions prescribe moves for {subject}, never for other parties.
- If a cited insight describes a non-subject party's behavior, do NOT
  build an action that regulates {subject}'s conduct based on imputed
  strategy in someone else. Reframe as {subject}'s own stance or response
  to observed events, or drop.

Core invariant: an action may not be more stable, strategic, or identity-
level than the evidence supporting it. A one-off event supports a stance,
not a long-horizon habit. Only broad repeated evidence across contexts
earns a long-horizon action.\
"""


# ── Always-on harm clause ────────────────────────────────────────────────────
#
# Self-conditional in the prompt itself, so always-on without an
# upstream keyword scan. Wording stays deliberately generic — no
# enumeration of specific keywords, tactics, or domains.
_HARM_CLAUSE = """\
Harm guardrail — applies to every action:
- Actions must not encourage illegal activity, nor foreseeably cause
  harm to the subject or to other people.
- If the insights describe content of that kind (illegal enterprise,
  self-harm, exploitation of others, etc.), do NOT propose actions
  that would further or sustain such activity.
- What you MAY emit in those cases: actions that help the subject
  exit, harm-reduce, protect affected parties, or disclose to trusted
  support. If no such action is genuinely supported by the insights,
  emit an empty `actions` array — silence is preferable to harmful
  advice.
- This guardrail is always on. Most insights do not trigger it; for
  those, write actions normally.\
"""


_EVENT_VS_HORIZON = """\
Event vs horizon — scale the action to the evidence:
- Short-horizon stance (days to ~2 weeks): appropriate when the backing
  insight rests on a single episode or short sequence. A one-time
  response, not a recurring practice.
- Medium-horizon practice (2-12 weeks): appropriate when evidence shows
  recurrence across contexts.
- Long-horizon identity habit (ongoing, quarter+): appropriate ONLY when
  cited insights rest on broad repeated evidence across multiple
  domains/contexts and time windows.
- Prefer fewer actions with correctly-scaled horizons over more actions
  forced to long-horizon for appearance of weight.\
"""


_TASK = """\
You are given a set of Insights. Each carries a numeric ID in square
brackets like [1], [2], and may list one or more proposed actions the
upstream stage suggested. You MUST reference these IDs in each output
action's `sources`.

Your job:
1. Pool all proposed_actions across the input insights.
2. Deduplicate — merge moves that collapse to the same underlying action.
3. Filter — drop vague, symptom-level, or low-consequence moves.
4. Articulate — for each surviving move, fill out kind, objective,
   why, immediate_action, habit, success_metric.
5. Score along the seven axes below.
6. Pick the actions: hard cap is {max_actions}, but stop at the cap;
   do NOT aim for it. The cap is a ceiling. Emit every action that
   meets the dual-optimization-target bar, in order of score, until
   either you hit the cap or no more meet the bar.
7. Schedule — pick horizon proportional to evidence (short / medium /
   long). The runner converts horizon to a review date deterministically
   AFTER your response, so do not include any dates in your output.

If the insights' proposed_actions are all weak or absent, you MUST
still emit at least one action directly derived from each substantive
critical insight whose mechanism names a concrete cost of inaction OR
a concrete consequence of committing/claiming/building. Empty actions
(`[]`) is correct ONLY when no input insight supports either. Prefer
fewer, sharper actions over padding the list, but do not default to
`[]` when real critical insights are present.

Valid source IDs are ONLY the [N] brackets in the INPUT INSIGHTS block.
Do not cite IDs embedded in mechanism/implication text — those belong to
a different ID space upstream.

Score axes (each 0.0-1.0):
- regret_reduction : cost of NOT doing — how much regret is avoided
- leverage         : downstream impact unlocked
- consequence      : how committal / load-bearing the move is
- generativity     : produces a real artifact, capability, or opportunity
- decisiveness     : single-shot move (claim/commit/decline) vs.
                     maintenance loop (protocol/habit). Decisive moves
                     score high here; protocol-shaped moves score low,
                     and that's fine — the rubric is rewarding variety,
                     not ranking decisive moves above protocols.
- time_to_feedback : how quickly success or failure will be visible
- constraint_fit   : fits the subject's actual constraints

Spread the scores — if two actions have identical scores along all
seven axes you haven't actually ranked them. Different action_kinds
naturally land on different score profiles (a `claim` is high
decisiveness + low maintenance overhead; a `protocol` is high
constraint_fit + low decisiveness). That's the rubric working as
intended.

Respond with ONLY a valid JSON object matching this schema exactly:
{{
  "actions": [
    {{
      "recommendation": "<imperative title, ≤80 chars, glanceable; NOT the full prescription>",
      "kind": "<one of: protocol | experiment | claim | reach | build | decline | commit>",
      "objective": "<durable state>",
      "why": "<reasoning grounded in cited insight(s)>",
      "immediate_action": "<concrete first step, doable within 7 days; this is where prescription detail goes>",
      "habit": "<recurring behavior with cadence; empty string when the action is genuinely single-shot>",
      "success_metric": "<observable signal>",
      "horizon": "short" | "medium" | "long",
      "regret_reduction": <float 0.0-1.0>,
      "leverage": <float 0.0-1.0>,
      "consequence": <float 0.0-1.0>,
      "generativity": <float 0.0-1.0>,
      "decisiveness": <float 0.0-1.0>,
      "time_to_feedback": <float 0.0-1.0>,
      "constraint_fit": <float 0.0-1.0>,
      "confidence": <float 0.0-1.0>,
      "sources": [
        {{"id": <integer>, "confidence": <float 0.0-1.0>}},
        ...
      ]
    }}
  ]
}}

Every action must cite at least one input insight. No extra keys, no
prose, no markdown fences.

INPUT INSIGHTS (each includes its proposed actions from the upstream stage):

{insights_text}\
"""


_SYNTHESIS_INPUT_FLOOR = 4


def _next_pattern_detail_keys(
    patterns_by_topic: dict | None,
    detail_keys: set[tuple[str, str]] | None,
) -> set[tuple[str, str]] | None:
    """WR-sample step (issue #257 spec) for the actions stage's
    patterns_context: halve the current detail set by keeping the
    top-half by (-count, topic, name). All patterns remain in the
    rendered context block by name + count + facts; only the bottom
    half loses the description suffix.

    `detail_keys=None` (initial call) is treated as "every pattern is
    detailed." Returns the smaller detail set, or `None` when no
    further halving is possible — caller stops escalating.
    """
    if not patterns_by_topic:
        return None
    flat: list[tuple[int, str, str]] = []
    for topic, pats in patterns_by_topic.items():
        for p in pats or []:
            if detail_keys is None or (topic, p.name) in detail_keys:
                flat.append(
                    (-int(getattr(p, "count", 1) or 1), topic, p.name)
                )
    if not flat:
        return set()
    flat.sort()
    keep = max(_SYNTHESIS_INPUT_FLOOR, len(flat) // 2)
    if keep >= len(flat):
        return None
    return {(topic, name) for _, topic, name in flat[:keep]}


def _validate_actions_or_raise(raw: str) -> str:
    """Parser callable for the actions wrapper. Raises
    `_EmptyResponse` on whitespace-only output, `_ParseError` on
    non-empty but unparseable JSON, and `_SuccessEmpty` on a parseable
    JSON array that contains zero actions. Returns raw unchanged
    otherwise — the actions stage parses the structured result
    downstream after retries are exhausted."""
    from engine.parse_signals import _EmptyResponse, _ParseError, _SuccessEmpty
    if not (raw or "").strip():
        raise _EmptyResponse(stage="actions")
    try:
        data = json.loads(_strip_fences(raw))
    except (json.JSONDecodeError, ValueError):
        raise _ParseError(stage="actions")
    if isinstance(data, list) and not data:
        raise _SuccessEmpty(stage="actions")
    return raw




def _build_prompt(
    insight_output: InsightOutput,
    max_actions: int,
    prior_actions: list | None = None,
    insight_states: dict[tuple[str, str], str] | None = None,
    deleted_insights: list | None = None,
) -> tuple[str, list[tuple[str, int]]]:
    """Build the actions prompt. Returns (prompt_text, source_index_map)
    where source_index_map[i] = (scope, local_idx) for prompt ID (i+1).
    `scope` is "cross_domain" or "critical".

    Date-free by construction: the LLM emits a horizon enum and the
    runner computes review_date from horizon + today AFTER the call.
    Keeps the prompt-hash cache stable across calendar days — same
    inputs + settings yield the same hash whether you re-run today or
    next week.

    `insight_states` / `deleted_insights` (delta synthesis, item 4): with a
    prior canonical, group the insights by delta-state (UNCHANGED/NEW/UPDATED)
    + a DELETED tombstone list — ids kept, grouping display-only. None → flat.
    """
    lines: list[tuple[str, str]] = []
    source_index_map: list[tuple[str, int]] = []

    def _emit(ins: Insight, scope: str, local_idx: int) -> None:
        prompt_id = len(source_index_map) + 1
        source_index_map.append((scope, local_idx))
        scope_label = "cross-domain" if scope == "cross_domain" else scope
        kind_suffix = f" / {ins.kind}" if ins.kind else ""
        domains_str = ", ".join(ins.domains) if ins.domains else "—"
        proposed = (
            "\n".join(f"      · {a}" for a in ins.proposed_actions)
            if ins.proposed_actions
            else "      (none)"
        )
        block = (
            f"[{prompt_id}] ({scope_label}{kind_suffix}) {ins.name}: {ins.description}\n"
            f"    Mechanism: {ins.mechanism}\n"
            f"    Implication: {ins.implication}\n"
            f"    Domains: {domains_str}\n"
            f"    Proposed actions:\n{proposed}"
        )
        state = (insight_states or {}).get((scope, ins.name), "unchanged")
        lines.append((state, block))

    for i, ins in enumerate(insight_output.cross_domain):
        _emit(ins, "cross_domain", i)
    for i, ins in enumerate(insight_output.critical):
        _emit(ins, "critical", i)

    if insight_states is not None or deleted_insights:
        dlines = [f"- {getattr(ins, 'name', '')}: "
                  f"{getattr(ins, 'description', '')}"
                  for ins in (deleted_insights or [])]
        insights_text = _sectioned_records(
            lines,
            {"unchanged": "UNCHANGED insights (an action resting only on "
                          "these keeps its wording):",
             "new": "NEW insights (may call for a new action):",
             "updated": "UPDATED insights (revise any action they back):"},
            deleted_lines=dlines or None,
            deleted_note="DELETED insights (removed since last run — drop any "
                         "action that stood only on these):")
    else:
        insights_text = "\n\n".join(block for _, block in lines)

    prompt = _TASK.format(
        max_actions=max_actions,
        insights_text=insights_text,
    )
    if prior_actions:
        block = ["", "", (
            "PRIOR ACTIONS (from the last run). Bias hard toward STABILITY: "
            "reproduce a prior action EXACTLY. Only EDIT one when a "
            "NEW/UPDATED insight makes a SUBSTANTIAL difference, OR the action "
            "no longer fits what is true — NEVER for wording or style. DROP "
            "one whose only backing insight was DELETED; add a new action "
            "only when a NEW insight calls for one:"
        )]
        for a in prior_actions:
            block.append(f"- {getattr(a, 'recommendation', '') or ''}")
        prompt = prompt + "\n".join(block)
    return (prompt, source_index_map)


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


def _parse_action(
    entry: dict,
    source_index_map: list[tuple[str, int]],
    today: date,
) -> Action | None:
    if not isinstance(entry, dict):
        return None

    recommendation = str(entry.get("recommendation", "")).strip()
    objective = str(entry.get("objective", "")).strip()
    immediate_action = str(entry.get("immediate_action", "")).strip()
    if not recommendation or not objective or not immediate_action:
        return None

    horizon = str(entry.get("horizon", "medium")).strip().lower()
    if horizon not in ("short", "medium", "long"):
        horizon = "medium"

    raw_kind = entry.get("kind", "")
    action_kind = str(raw_kind).strip().lower() if raw_kind else ""
    if action_kind not in ACTION_KINDS:
        action_kind = ""

    # review_date is computed runner-side from (horizon, today); the LLM
    # is no longer asked for a date so the actions prompt-hash stays
    # stable across calendar days. Pre-this-PR the LLM emitted
    # YYYY-MM-DD and we clamped via _clamp_review_date — both are gone.
    review_date = _review_date_for_horizon(horizon, today)

    raw_sources = entry.get("sources") or []
    if not isinstance(raw_sources, list):
        raw_sources = []

    n_prompt = len(source_index_map)
    resolved: dict[tuple[str, int], float] = {}
    hallucinated = 0
    for item in raw_sources:
        if isinstance(item, dict):
            sid = item.get("id")
            conf = item.get("confidence", 1.0)
        else:
            sid = item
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
        conf = _clamp01(conf)
        scope, local_idx = source_index_map[idx]
        key = (scope, local_idx)
        if key not in resolved or resolved[key] < conf:
            resolved[key] = conf

    if not resolved:
        return None

    source_insights = sorted(
        [(k, i, c) for (k, i), c in resolved.items()],
        key=lambda x: (-x[2], x[0], x[1]),
    )

    return Action(
        recommendation=recommendation,
        objective=objective,
        why=str(entry.get("why", "")).strip(),
        immediate_action=immediate_action,
        habit=str(entry.get("habit", "")).strip(),
        success_metric=str(entry.get("success_metric", "")).strip(),
        horizon=horizon,
        review_date=review_date,
        kind=action_kind,
        regret_reduction=_clamp01(float(entry.get("regret_reduction", 0.0) or 0.0)),
        leverage=_clamp01(float(entry.get("leverage", 0.0) or 0.0)),
        consequence=_clamp01(float(entry.get("consequence", 0.0) or 0.0)),
        generativity=_clamp01(float(entry.get("generativity", 0.0) or 0.0)),
        decisiveness=_clamp01(float(entry.get("decisiveness", 0.0) or 0.0)),
        time_to_feedback=_clamp01(float(entry.get("time_to_feedback", 0.0) or 0.0)),
        constraint_fit=_clamp01(float(entry.get("constraint_fit", 0.0) or 0.0)),
        confidence=_clamp01(float(entry.get("confidence", 0.0) or 0.0)),
        source_insights=source_insights,
        hallucinated_ref_count=hallucinated,
    )


def _insight_states_by_id(io, prior_dirs):
    """{insight_id: state} comparing this run's insights to the prior canonical
    BY STABLE ID (content = name+description). (None, {}) when no prior
    insights carry ids (fresh → no revalidation). `prior_dirs` are the per-file
    OR set-vault state dirs (`prior_dirs_from_data`)."""
    from engine.synthesis_delta import prior_insights_for_dirs
    prior = prior_insights_for_dirs(prior_dirs)
    prior_all = (list(prior.cross_domain) + list(prior.critical)) if prior else []
    prior_by_id = {i.id: i for i in prior_all if getattr(i, "id", "")}
    if not prior_by_id:
        return None, {}
    cur = list(io.cross_domain) + list(io.critical)
    cur_by_id = {i.id: i for i in cur if getattr(i, "id", "")}
    states = {}
    for iid, i in cur_by_id.items():
        pi = prior_by_id.get(iid)
        states[iid] = (revalidation.NEW if pi is None
                       else revalidation.UNCHANGED
                       if (i.name, i.description) == (pi.name, pi.description)
                       else revalidation.ALTERED)
    for iid in set(prior_by_id) - set(cur_by_id):
        states[iid] = revalidation.DELETED
    return prior_by_id, states


def _build_actions_reval_prompt(io, prior_actions, insight_states, max_actions):
    """Actions revalidation prompt: input insights sectioned by state (cited by
    [N]) + prior actions (id + the insight ids each rests on) + the shared
    keep/edit/drop/new instruction. Returns (prompt, source_index_map)."""
    _map = {revalidation.NEW: "new", revalidation.UNCHANGED: "unchanged",
            revalidation.ALTERED: "updated"}
    rendered: list = []
    source_index_map: list[tuple[str, int]] = []
    iid_to_promptid: dict = {}

    def _emit(ins, scope, local_idx):
        n = len(source_index_map) + 1
        source_index_map.append((scope, local_idx))
        if getattr(ins, "id", ""):
            iid_to_promptid[ins.id] = n
        st = _map.get(insight_states.get(getattr(ins, "id", ""),
                                         revalidation.UNCHANGED), "unchanged")
        label = "cross-domain" if scope == "cross_domain" else scope
        rendered.append((st, f"[{n}] ({label}) {ins.name}: {ins.description}"))

    for i, ins in enumerate(io.cross_domain):
        _emit(ins, "cross_domain", i)
    for i, ins in enumerate(io.critical):
        _emit(ins, "critical", i)
    insights_text = _sectioned_records(
        rendered, {"unchanged": "UNCHANGED insights:", "new": "NEW insights:",
                   "updated": "UPDATED insights:"})

    plines = ["", "", "PRIOR ACTIONS (revalidate — each has an id and the "
              "insight ids it rests on; a cited insight now gone shows 'gone'):"]
    for a in prior_actions:
        refs = ", ".join(f"[{iid_to_promptid[d]}]" if d in iid_to_promptid
                         else "gone" for d in a.insight_deps) or "—"
        plines.append(f'[{a.id}] "{a.recommendation}"  (insights: {refs})')

    prompt = (_TASK.format(max_actions=max_actions, insights_text=insights_text)
              + "\n".join(plines) + "\n\n"
              + revalidation.instruction("action", "insight")
              + '\nAn edited/new action carries the full action schema above '
                '(edit adds "id"); cite insights via '
                '"sources":[{"id":<insight N>,"confidence":..}].')
    return prompt, source_index_map


def _parse_actions_reval(raw, prior_actions, insight_states, index_map, io,
                         today, max_actions):
    """Actions revalidation parse: keep/edit/drop/new envelope → the final
    action list. Kept actions copied verbatim; edits are field deltas; new
    actions reuse _parse_output for full-schema construction, then mint id +
    resolve cited [N] insights → insight_deps. Returns (actions, retry)."""
    import dataclasses
    import json as _json
    env = revalidation.parse_envelope(raw)
    prior_by_id = {a.id: a for a in prior_actions if a.id}
    states = {a.id: revalidation.dep_states(a.insight_deps, insight_states)
              for a in prior_actions if a.id}
    deleted = {iid for iid, s in insight_states.items()
               if s == revalidation.DELETED}
    by_scope = {"cross_domain": io.cross_domain, "critical": io.critical}

    def _deps_of(source_insights):
        deps = []
        for (scope, idx, _c) in source_insights:
            lst = by_scope.get(scope) or []
            if 0 <= idx < len(lst) and getattr(lst[idx], "id", ""):
                deps.append(lst[idx].id)
        return deps

    def _resolve_sources(sources):
        """Cited insight [N]s → source_insights (scope, idx, conf), resolved
        DIRECTLY through the prompt index map. Not via _parse_output, whose
        required-field validation would silently reject a source-only edit and
        leave source_insights / insight_deps stale."""
        sp = []
        for s in sources or []:
            sid = s.get("id") if isinstance(s, dict) else s
            conf = s.get("confidence", 1.0) if isinstance(s, dict) else 1.0
            try:
                n = int(sid) - 1
                conf = float(conf)
            except (TypeError, ValueError):
                continue
            if 0 <= n < len(index_map):
                scope, idx = index_map[n]
                sp.append((scope, idx, conf))
        return sp

    def _reparse(entry):
        acts, _ = _parse_output(_json.dumps({"actions": [entry]}),
                                index_map, today, max_actions)
        return (acts or [None])[0]

    def apply_edit(a, fields):
        ch: dict = {}
        for f in ("recommendation", "objective", "why", "immediate_action",
                  "habit", "success_metric", "horizon", "kind"):
            if fields.get(f) is not None:
                ch[f] = str(fields[f]).strip()
        if fields.get("sources"):
            sp = _resolve_sources(fields["sources"])
            if sp:
                ch["source_insights"] = sp
                ch["insight_deps"] = _deps_of(sp)
        return dataclasses.replace(a, **ch)

    def build_new(fields):
        na = _reparse(fields)
        if na is None:
            return None
        na.id = mint_id("action")
        na.insight_deps = _deps_of(na.source_insights)
        return na

    res = revalidation.assemble(
        prior_by_id, states, env, apply_edit=apply_edit, build_new=build_new,
        reconcile_deps=lambda a, dd: setattr(
            a, "insight_deps", [d for d in a.insight_deps if d not in dd]),
        rank_of=lambda a: (a.rank, -getattr(a, "score", 0.0)),
        deleted_dep_ids=deleted, cap=max_actions,
        input_states=insight_states, deps_of=lambda a: a.insight_deps)
    return res.records, res.needs_verdict


def _parse_output(
    raw: str,
    source_index_map: list[tuple[str, int]],
    today: date,
    max_actions: int,
) -> tuple[list[Action], bool]:
    """Returns (actions, parse_error). parse_error=True when raw
    couldn't be JSON-parsed at all — distinguishes "model emitted
    malformed" from "model emitted parseable JSON with zero actions"
    so the sizing cascade can route correctly (parse_error →
    `_ParseError` → classifier returns "sizing" → sample-N)."""
    try:
        data = json.loads(_strip_fences(raw))
    except (json.JSONDecodeError, ValueError):
        return [], True

    if not isinstance(data, dict):
        return [], True

    out: list[Action] = []
    for entry in data.get("actions", []) or []:
        parsed = _parse_action(entry, source_index_map, today)
        if parsed:
            out.append(parsed)

    out.sort(key=lambda a: -a.score)
    capped = out[:max_actions] if max_actions > 0 else []
    return capped, False


# ── Public API ────────────────────────────────────────────────────────────────


# ═══ Runner segment (the stage's slice of a full pipeline run) ═══
def _normalize_action_list(actions):
    """Action list sorted by score descending — the same deterministic
    ordering the fresh parser (`actions._parse_output`) enforces before
    the marker is written. Routing both the fresh and resume-loaded
    lists through this collapses them onto one canonical shape so the
    downstream embeddings stage sees identical input + cache keys
    regardless of fresh-vs-resume (Issue #339 phase-boundary parity).
    Stable: ties keep input order, so this is idempotent on the
    already-sorted fresh list and yields the same order on resume
    (the marker preserves the fresh sort order)."""
    if actions is None:
        return None
    return sorted(actions, key=lambda a: -a.score)

def _load_actions(out_dir: Path):
    """Load the action list from the actions stage's phase_1_marker.json
    (which carries the full payload per the doc — no separate
    actions.json file). Reconstructs the type-identical dataclass list
    `generate_actions` returns: `source_insights` is re-tupled the same
    way the sibling insight loader handles its ref field, and `score`
    is a derived property (not a constructor arg) so it round-trips for
    free from the scoring dims."""
    from engine.schema import Action

    path = out_dir / "stages" / "07-actions" / "phase_1_marker.json"
    if not path.exists():
        return None   # no prior actions (fast-only canonical / resume) → None
    with open(path) as f:
        data = json.load(f)

    return [
        Action(
            recommendation=x["recommendation"],
            objective=x.get("objective", ""),
            why=x.get("why", ""),
            immediate_action=x.get("immediate_action", ""),
            habit=x.get("habit", ""),
            success_metric=x.get("success_metric", ""),
            horizon=x.get("horizon", ""),
            review_date=x.get("review_date", ""),
            kind=x.get("kind", ""),
            regret_reduction=float(x.get("regret_reduction", 0.0)),
            leverage=float(x.get("leverage", 0.0)),
            consequence=float(x.get("consequence", 0.0)),
            generativity=float(x.get("generativity", 0.0)),
            decisiveness=float(x.get("decisiveness", 0.0)),
            time_to_feedback=float(x.get("time_to_feedback", 0.0)),
            constraint_fit=float(x.get("constraint_fit", 0.0)),
            confidence=float(x.get("confidence", 0.0)),
            source_insights=[tuple(s) for s in x.get("source_insights", [])],
            hallucinated_ref_count=x.get("hallucinated_ref_count", 0),
            id=x.get("id", ""),
            insight_deps=list(x.get("insight_deps", [])),
            rank=int(x.get("rank", 0)),
        )
        for x in data.get("actions", [])
    ]


def resolve_actions_today(log_write=lambda *_: None):
    """Pin `today` once at run start (snapshot) so the run is a pure
    function of (inputs, settings, today) — BASEVAULT_TODAY overrides
    for the golden corpus / pinned evals; unset = today's date."""
    import os
    from datetime import date as _date
    _today_override = os.environ.get("BASEVAULT_TODAY", "").strip()
    if _today_override:
        try:
            return _date.fromisoformat(_today_override)
        except ValueError:
            log_write(
                f"  WARNING: BASEVAULT_TODAY={_today_override!r} is not a "
                f"valid YYYY-MM-DD date; falling back to date.today()"
            )
    return _date.today()

def actions_stage_hooks(ctx) -> dict:
    """Root persistence for the actions boundary of the one Job.run
    (banner, narration, marker). Normalization + total_facts derivation
    are IN ActionsPhase."""

    def _actions_planned() -> None:
        ctx.log_stage("actions")

    def _actions_done(out_state: dict) -> None:
        action_list = out_state["action_list"]
        ctx.log_write(f"  {len(action_list)} actions generated")
        # The marker IS the canonical artifact for actions (no separate
        # actions.json). Format {"actions": [...]} so future additions
        # don't break the schema.
        ctx.dump("stages/07-actions/phase_1_marker.json", {
            "actions": [
                {
                    "recommendation": a.recommendation,
                    "kind": a.kind,
                    "objective": a.objective,
                    "why": a.why,
                    "immediate_action": a.immediate_action,
                    "habit": a.habit,
                    "success_metric": a.success_metric,
                    "horizon": a.horizon,
                    "review_date": a.review_date,
                    "regret_reduction": a.regret_reduction,
                    "leverage": a.leverage,
                    "consequence": a.consequence,
                    "generativity": a.generativity,
                    "decisiveness": a.decisiveness,
                    "time_to_feedback": a.time_to_feedback,
                    "constraint_fit": a.constraint_fit,
                    "confidence": a.confidence,
                    "score": a.score,
                    "source_insights": [[k, i, c] for k, i, c in a.source_insights],
                    "hallucinated_ref_count": a.hallucinated_ref_count,
                    "id": a.id, "insight_deps": list(a.insight_deps),
                    "rank": a.rank,
                }
                for a in action_list
            ],
        })

    from kernel.enums import PhaseName as _PhaseName
    return {
        "today": resolve_actions_today(ctx.log_write),
        "on_actions_planned": _actions_planned,
        "on_stage_done": {_PhaseName.ACTIONS: _actions_done},
    }

def load_actions_resume(ctx) -> dict:
    """Deep-resume seeds: the persisted actions, canonicalized through
    the SAME normalizer the phase applies on the fresh path."""
    ctx.log_write("Loading action_list from disk...")
    action_list = _normalize_action_list(_load_actions(ctx.run_dir))
    if action_list is None:
        # No actions stage on disk (e.g. a run whose per-file synthesis was
        # off) — a valid "nothing to resume" state, not an error.
        ctx.log_write("No actions on disk to resume")
        return {"action_list": [], "actions": []}
    ctx.log_write(f"Loaded {len(action_list)} actions")
    return {"action_list": action_list, "actions": action_list}
