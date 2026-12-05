"""Per-stage call sizing — the budget config registry + the one formula.

Value TABLES first (calibrated per-stage scaffolding, output:input
ratios, quality caps — config, not logic), then the shared budget
FORMULA (``StageBudget`` / ``compute_budget`` and its thin wrappers)
that phases, the splitter, the runner, and the telemetry hook all size
calls through. Tables are keyed by the pipeline's stage vocabulary —
the stage strings ``PhaseName`` maps onto via
``model_specs._PHASE_STAGE_KEY``, plus the interactive surfaces
(``rerank`` / ``chatbot``) that have no ``PhaseName``.

Specs resolve through the model-spec registry
(``engine.models``) — the same source dispatch uses, so
budget sizing and the wire can't drift apart.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

from engine.models import Mode


# ═══ Value tables (per-stage config — calibrated, no logic) ══════════════════


# Stages that exist in the pipeline but don't directly issue LLM
# calls. compute_budget returns a sentinel StageBudget with
# has_llm_calls=False for these so callers can skip per-call
# observability without None-checking numeric fields.
#
# `ingest` is a parent stage: it walks the input tree, materializes
# Documents, and may transitively invoke `vision` per image. The
# vision sub-stage IS an LLM stage and gets a normal budget; the
# ingest level itself does not.
_NO_LLM_STAGES: frozenset[str] = frozenset({"ingest"})


# ── Per-mode context windows & input/output budgeting ─────────────────────────
#
# Each LLM call gets a context window CTX. We split it into:
#   chunk_in + (OUT_IN_RATIO * chunk_in) + PROMPT_PADDING ≤ CTX
# i.e. reserve OUT_IN_RATIO times the input for the model's output, with a
# fixed padding for system/user scaffolding overhead. Solving:
#   chunk_in_cap = (CTX - PROMPT_PADDING) // (1 + OUT_IN_RATIO)
#   max_output   = OUT_IN_RATIO * chunk_in_cap
#
# 3:1 (output:input) is a safety factor. Observed healthy extract calls ran
# at ~0.45 mean / 0.75 max output-to-input. 3:1 gives ~4× headroom over that,
# room for denser corpora (chat logs, meeting notes) without cap risk.
#
# Per-stage scaffolding cost (system prompt + task header + small
# per-call wrappers). Used in two places:
#   1. chunk_cap_for_stage subtracts scaffolding from ctx before
#      dividing, so each stage's input budget reflects variable-
#      content room only.
#   2. dynamic_max_tokens adds scaffolding to payload on the input
#      side — the model processes the WHOLE prompt (scaffolding +
#      payload), so output budget should scale with total input.
# Measured fixed scaffolding (system + task header) ranges 49-985
# tokens per stage; values below are ~1.5× that for slop + per-call
# wrappers (date hints, entities_context blocks, etc).
# Calibrated against chars/3 measurement (NOT tiktoken). Comments
# show the empirically measured system+template token count for an
# empty payload; constants are rounded up for safety margin.
#
# Re-measure with:
#   from tokens import count_tokens
#   from <stage_module> import _SYSTEM, _TASK
#   count_tokens(_SYSTEM + _TASK_with_empty_fields)
#
# The pre-call check in complete() prefers `payload_tokens` from
# kwargs when available (exact actual scaffolding via subtraction),
# falling back to these constants. Splitter (chunk_cap_for_stage)
# always uses these constants — bumping them shrinks chunk size,
# avoiding cargo-cult overflow warnings.
_SCAFFOLDING_TOKENS_BY_STAGE: dict[str, int] = {
    "extract":         2500,   # ~2416 tok system + taxonomy + date hint
    "entities":        1500,   # ~1168 tok system; dynamic per-batch context adds
    # Single LLM call over compact (id, name, type, aliases, desc) rows.
    # System prompt is small, task header small, no per-batch overhead.
    "entities_dedupe":  600,
    "patterns":        1700,   # ~1561 tok system + per-topic header
    "insights":        2500,   # ~2386 tok system + entities context block
    "actions":         1700,   # ~1585 tok system + insights context block
    # Vision: ~150 tok prompt (transcribe-or-describe). Image bytes
    # ride a separate channel and don't count against text scaffolding.
    "vision":           200,
}


_DEFAULT_SCAFFOLDING_TOKENS = 2048


def _scaffolding_tokens_for_stage(stage: str | None) -> int:
    return _SCAFFOLDING_TOKENS_BY_STAGE.get(stage or "", _DEFAULT_SCAFFOLDING_TOKENS)


# Per-stage output:input ratio. Calibrated from observed
# completion_tokens/prompt_tokens across recent runs (n=58 extract,
# 10 entities, 43 patterns, 10 insights, 7 actions). Each stage's
# value is ~3-4× the observed max so dense corpora and edge-case
# inflation don't hit the cap. Stages map cleanly into two groups:
#   - Expand (extract, entities): input → many enumerated outputs
#   - Distill (patterns, insights, actions): input → compact summary
# The default (3) covers extract-shaped expanders; entities needs
# more because it produces a longer entity+relation list per group;
# distillation stages need much less because they shrink their input.
# ── Per-stage data flow (drives the ratios below) ────────────────────────────
#
# What each stage's LLM-call INPUT actually is, traced from the
# real prompt-building functions. If a prompt-building function
# changes shape (e.g. patterns starts batching across topics, or
# entities stops dedupe'ing), the ratios MUST be re-calibrated.
#
#   extract: 1 call per chunk (parent docs split by splitter).
#     INPUT  = chunk content + small header (date hint, taxonomy)
#     OUTPUT = JSON list of fact items per chunk
#
#   entities: 1 call per BATCH of deduplicated entity groups.
#     INPUT  = pre-deduplicated groups (each: gid, canonical_name,
#              type, aliases, topics, mention_count, ≤3 sample facts).
#              NOT the raw facts. Group count drives input size, not
#              fact count — entities-batching reads chunk_cap to slice.
#     OUTPUT = one entity record per group: id + role + 1-line desc,
#              plus relation edges
#
#   patterns: 1 call per TOPIC (taxonomy entry). Topics fan out in parallel.
#     INPUT  = facts of THAT one topic only (after dedup), formatted
#              one fact per line, + entities_context block prepended
#              (~500-1500 tokens of top entities). NOT all patterns,
#              NOT all facts — just one topic's facts.
#     OUTPUT = pattern summaries for that topic
#
#   insights: 1 call.
#     INPUT  = ALL strong patterns from all topics, formatted one
#              line each, + entities_context block prepended
#     OUTPUT = cross_domain + critical insight summaries
#
#   actions:  1 call.
#     INPUT  = the InsightOutput (cross_domain + critical insights,
#              each with name/desc/mechanism/implication/domains/
#              proposed_actions), + entities_context block prepended.
#              NOT raw insights' source data.
#     OUTPUT = prioritized action list
#
# Distillation cascade: extract output >> entities input >> patterns
# input >> insights input >> actions input. Each downstream stage
# sees a strict SUMMARY of upstream output, not the full upstream
# data — that's why the chain-through estimator over-counts if you
# use upstream's TOTAL output as downstream's input.



# Token-counting helpers (count_tokens / tokens_from_chars /
# estimate_prompt_tokens / CHARS_PER_TOKEN) live in tokens.py — single
# home. llm.py imports them at the use sites; no re-exports here.

_MAX_RATIO_BY_STAGE: dict[str, float | None] = {
    # MAX ratio: used for max_tokens RESERVATIONS. Conservative
    # ceiling that should never be exceeded by a healthy call.
    # Calibrated against gemma4-31b BIG-PAYLOAD calls (≥5k input
    # tokens) — small-payload samples inflate ratios because the
    # per-item fixed cost (~50-150 tokens of JSON framing) isn't
    # amortized. Observed (last 3d): extract big-payload mean 0.29,
    # max 0.65; others have no big-payload data so stay conservative.
    #
    # metadata is special: output is SCHEMA-BOUNDED (date + topics +
    # N people + M events). Typical 50-500 tokens out on 4k truncated
    # input → ratio ~0.01-0.13. Even very dense docs rarely exceed
    # 0.5. With 2k headroom, 0.1 max gives ~2.4k token reservation,
    # enough for ~10-20 people+events. Extreme docs (50+ entities)
    # will cap — acceptable trade for not over-reserving on every
    # doc in a corpus.
    # extract: sizes INPUT only (chunk + 6× chunk fits the sizing window;
    # dense extraction measured at ~6-9× its input). Its max_tokens is the
    # rest of the output window — see `_REST_OF_OUTPUT_WINDOW_STAGES`.
    "extract":  6,
    "entities": 1,
    # Single-LLM-call SPOF stages — no batching, no fan-out, one
    # shot per pipeline run. A linear ratio × payload cap is
    # actively harmful here: small payloads collapse the cap to a
    # few thousand tokens where routine outputs cap-hit, even
    # though the spec describes outputs as "simple" (dedupe) or
    # "bounded"/"strictly bounded" (patterns / insights / actions).
    # Setting `None` opts out of the linear formula: per-call mtr
    # becomes the full remaining context (ctx − payload −
    # scaffolding) —
    # the entire remaining context. Input cap stays whatever
    # `_PROMPT_HARD_CAP_BY_STAGE` says (or unconstrained beyond
    # ctx).
    "entities_dedupe": None,
    "patterns": None,
    "insights": None,
    "actions":  None,
    # Vision: image transcripts approximate the visible text in the
    # image; ratio is the safety margin around that estimate, not a
    # quality cap. 1.0 leaves headroom for dense screenshots without
    # the per-call mtr collapsing on small images.
    "vision":   1.0,
    # Interactive retrieval-time stages (not pipeline stages). One
    # `complete()` per user query, no batching / fan-out — same shape
    # as the single-call SPOF stages above, so `None` (full remaining
    # context, output bounded by the model's window). Registered so the
    # interactive callers (retrieval rerank, chatbot answer composition)
    # don't trip `_ratio_for_stage`'s unknown-stage KeyError when they
    # run `complete()` outside the runner's per-stage bracketing.
    "rerank":   None,
    "chatbot":  None,
}


# Measured: avg entities-per-fact ≈ 1.07 across 49,444 facts in the
# last 5 days (mostly 1, distribution: 17% have 0, 65% have 1, 15%
# have 2). Rounded to 1 for the planner formula. If this drifts
# (corpus changes, prompt changes), re-measure with:
#   python3 -c "..."  # see comment in scripts/measure_ratios.py
_AVG_ENTITIES_PER_FACT = 1


_TYPICAL_RATIO_BY_STAGE: dict[str, float | None] = {
    # TYPICAL ratio: used for ESTIMATES (progress bar, expected output
    # size, batch counts). Coarse on purpose — back-of-envelope.
    #
    # Each ratio is paired with its EXPECTED INPUT (what feeds it from
    # the previous stage). The estimator chains: stage_N input is
    # derived from stage_{N-1} output via the formula in the comment.
    #
    # `None` entries: single-LLM-call SPOF stages (entities_dedupe /
    # insights / actions). Always 1 call, no batching, no fan-out —
    # a typical-ratio doesn't buy the call-count estimator anything.
    # Entries are present (vs absent) for every known stage so a
    # genuinely-unknown stage name is distinguishable from a SPOF stage.
    "extract":         0.5,                            # input ≈ file_size (per chunk); output: facts JSON
    "entities":        0.5 / _AVG_ENTITIES_PER_FACT,   # input ≈ facts_size × _AVG_ENTITIES_PER_FACT; output: id+role+desc per group
    "entities_dedupe": None,
    "patterns":        0.1,                            # input per call ≈ (facts_size + entities_size) / n_topics; output: pattern summaries
    "insights":        None,
    "actions":         None,
    "vision":          0.3,                            # input = image (off-band); output: transcript or description text
    # Interactive retrieval-time stages — single `complete()` per user
    # query, no call-count estimator (the progress bar doesn't track
    # interactive chatbot flows). `None` mirrors the SPOF-stage treatment;
    # entries present so a genuine typo is distinguishable from a SPOF stage.
    "rerank":          None,
    "chatbot":         None,
}


def _ratio_for_stage(stage: str | None) -> float | None:
    """Return the MAX output:input ratio for a stage (used for
    reservations).

    Returns `None` for stages whose `_MAX_RATIO_BY_STAGE` entry is
    explicitly `None` — single-LLM-call stages where the linear
    formula doesn't apply and the per-call mtr is the full remaining
    context window (capped only at the model's window).

    Raises `KeyError` on unknown stage — every pipeline stage must
    have a calibrated entry; a silent fallback would mask a routing
    bug or a new stage that forgot to register its ratio."""
    if stage not in _MAX_RATIO_BY_STAGE:
        raise KeyError(
            f"unknown stage {stage!r}: no entry in _MAX_RATIO_BY_STAGE. "
            f"Register the stage with a calibrated max output:input ratio "
            f"(or None for single-LLM-call stages)."
        )
    return _MAX_RATIO_BY_STAGE[stage]


# Quality-driven hard ceiling per stage, independent of the budget
# formula. The formula gives a *budget-safe* cap from the model's
# context window; this would be a *quality-safe* cap from observed
# model behavior. Effective per-call input cap is min(budget, quality).
#
# All values are None today — we have no measurements showing a
# specific size at which any stage's quality degrades. The
# infrastructure is in place so that when we DO measure a quality
# cliff for a stage (e.g. "entities relation extraction starts
# hallucinating above N input tokens"), wiring it in is one number.
# Until then, leave at None and trust the budget cap. Don't add
# guess-numbers here — that's exactly the overclaiming we caught
# ourselves doing on the first pass.
_PROMPT_HARD_CAP_BY_STAGE: dict[str, int | None] = {
    "extract":  None,
    "entities": None,
    "entities_dedupe": None,
    "patterns": None,
    "insights": None,
    "actions":  None,
    "vision":   None,
}


_HEADROOM_TOKENS = 2048  # per-output-item fixed cost slack


# Minimum total context (payload + max_tokens) we reserve on every
# call. Ensures small payloads still have room for dense outputs
# even when the linear ratio would give a tiny max_tokens. On big
# payloads where payload + ratio×payload already exceeds this, no
# effect — the formula stands.
_MIN_CONTEXT_TOKENS = 32_000


# Stages whose max_tokens is the rest of the model's output window, not
# ratio × payload. Extraction output scales with the facts found (~200-330
# tokens each), not with input size, so no input ratio bounds a complete
# answer, and a cut-off answer is discarded and halved. Unused room is free.
_REST_OF_OUTPUT_WINDOW_STAGES: frozenset[str] = frozenset({"extract"})


def _output_window(spec) -> int:
    """`spec.output_window()`. A multi-model `CombinedSpec` gets the
    smallest of its models' (a call may land on any of them); any other
    spec without one, its context window."""
    fn = getattr(spec, "output_window", None)
    if fn is not None:
        return fn()
    constituents = getattr(spec, "specs", None)
    if constituents is not None:
        return min(_output_window(s) for s in constituents())
    return spec.context_window()


def output_room(spec, prompt_tokens: int) -> int:
    """max_tokens for a rest-of-window call: the spec's output window minus
    the estimated tokens of the exact prompt sent. Never below 1 — the TEE
    provider reads 0 as "no cap"; a prompt that leaves no room fails as a
    sizing error and is halved."""
    return max(1, _output_window(spec) - prompt_tokens)




# ═══ The formula (shared machinery — logic lives here, values above) ═════════


def _resolve_stage_override(mode, stage: str | None):
    """Return (effective_spec, override_model_id_or_None) for this call.
    The spec is a kernel ``ModelSpec``, resolved through the model-spec
    registry (``engine.models``) — the same source dispatch
    resolves against, so budget sizing and the wire can't drift.

    Routing rules (in order):
      1. If `mode` is TEE and the per-stage routing map (config.json
         `stage_models`, ship defaults otherwise) maps this stage to a
         model different from the mode-pinned anchor, swap to that
         stage's spec and return its real model id. A multi-model
         sentinel resolves to its FIRST constituent — the callers here
         are off-wire spec/budget queries and warning/observability
         emitters that need one representative concrete spec; dispatch
         handles sentinels itself.
      2. Otherwise return the mode-pinned anchor spec unchanged.

    The "different from the mode-pinned model" check matters: when a
    stage's mapped model equals the budget anchor, we return None for
    `override_model` so the caller's stat record reads identically to
    a non-routed run on that model.
    """
    from engine import models as _specs
    base = _specs.spec_for_mode(mode)
    if stage is None or mode != Mode.TEE:
        return base, None
    target_model = _specs.stage_configured_model_id(stage)
    if not target_model or target_model == base.model():
        return base, None
    return _specs.spec_for_model(target_model), target_model


# ── Reasoning gate ───────────────────────────────────────────────────────────
#
# Default: reasoning OFF EVERYWHERE. Every operational run with reasoning on
# has been slow / expensive / broken (Kimi at 768s wall-clock, gpt-oss
# blowing 28k tokens of reasoning into empty JSON, etc).
#
# Two-gate model:
#   1. The (model, stage) whitelist in the model-spec registry
#      (`model_specs._REASONING_MODELS` × `model_specs._REASONING_STAGES`)
#      — combos NOT whitelisted NEVER turn reasoning on regardless of
#      user config.
#   2. Per-stage user toggle in config.json's `stage_models.<stage>.reasoning`.
#      Defaults to False per stage; user opts in via Settings.
#
# Final answer: reasoning_on = whitelisted(model, stage) AND user_toggle.


def _reasoning_enabled_for(spec, stage: str | None) -> bool:
    """True iff reasoning should be ON for this (spec, stage) call.
    `spec` is a kernel ModelSpec (the stage-resolved spec).

    Pipeline stages are two-AND-gated:
      1. (model_id, stage) is whitelisted in the model-spec registry
         — the hard allow-list of verified-safe combos.
      2. The user's per-stage `reasoning` toggle in config.json's
         `stage_models` is True for this stage.

    The interactive ``chatbot`` surface is NOT a pipeline stage: its
    reasoning is config-driven straight from the top-level ``chatbot``
    field (``resolve_chatbot_from_config``), with no whitelist gate and
    no per-call force in either direction — the user's Settings toggle
    flows verbatim to the model, and the ship-default for that field is
    reasoning-ON (a directed, interactive-surface-only divergence from
    the pipeline's reasoning-OFF-everywhere default). The pipeline
    whitelist deliberately does not list "chatbot"; routing it through
    that gate is what made the toggle a no-op.
    """
    if stage is None:
        return False
    if stage == "chatbot":
        # Lazy import: llm → chatbot → retrieval → llm is a load-time
        # cycle; at call time all three modules are resolved. Reusing
        # the resolver keeps the ship-default single-sourced in
        # chatbot.DEFAULT_CHATBOT_REASONING.
        from engine.chatbot import resolve_chatbot_from_config
        from engine.config import _read_app_config
        return bool(
            resolve_chatbot_from_config(_read_app_config()).get("reasoning")
        )
    # #628 escape hatch for the regression suite: when the gpt-medium
    # profile is active, the harness sets BASEVAULT_FORCE_REASONING=1 to
    # pin reasoning ON without the user-config toggle gate. Bypasses the
    # whitelist too — extract_items()/etc. don't expose the per-call
    # _force_reasoning_on kwarg, so an env-var gate is the minimal path.
    # Off in production (unset); only the regression stage runners set it.
    if os.environ.get("BASEVAULT_FORCE_REASONING") == "1":
        return True
    from engine.models import (
        _REASONING_MODELS,
        _REASONING_STAGES,
        stage_reasoning_toggle,
    )
    if spec.model() not in _REASONING_MODELS or stage not in _REASONING_STAGES:
        return False
    return stage_reasoning_toggle(stage)


def _is_reasoning_on_for_stage(stage: str | None, mode: Mode) -> bool:
    """True iff reasoning will be enabled for this (mode, stage) call.

    Resolves the same (spec, stage) pair `complete()` resolves at
    dispatch time — so dynamic_max_tokens reserves the bigger budget
    only when the runtime path will actually emit reasoning tokens.

    Note on the dead-toggle case (#107): `_reasoning_enabled_for`
    AND-gates whitelist membership with the user toggle, so a stage
    absent from `_REASONING_STAGES` returns False here too — the
    runtime won't emit reasoning, and we won't over-reserve.
    `entities_dedupe` is now in the whitelist, so the bump applies
    when its toggle is on."""
    spec, _ = _resolve_stage_override(mode, stage)
    return _reasoning_enabled_for(spec, stage)


@dataclass(frozen=True)
class StageBudget:
    """Per-call budget for a (mode, stage) pair.

    `max_input` is the input ceiling the chunker should target. It
    solves two simultaneous constraints from the model spec:
      input + ratio×input + scaffolding ≤ context_window  (ctx_cap)
      ratio × input ≤ provider_cap                        (output_cap)
    `max_input = min(ctx_cap, output_cap, quality_cap)`.

    `max_output` is the per-call max_tokens reservation. When
    `payload_tokens` is None it's the static stage ceiling
    (`ratio × max_input`, clamped at provider cap). When a payload
    size is supplied it's sized to that specific payload — formula
    `(ratio + reasoning_bump) × payload + headroom`, floored at
    _MIN_CONTEXT_TOKENS total context, capped at
    `min(ctx - payload - scaffolding, provider_cap)`. Stages in
    `_REST_OF_OUTPUT_WINDOW_STAGES` instead get
    `output_window - payload - scaffolding`.

    `has_llm_calls=False` flags parent stages (ingest) that don't
    issue LLM calls at this level — `max_input`/`max_output`/
    `scaffolding` are 0 for these and observability emitters should
    skip them.
    """
    max_input: int
    max_output: int
    scaffolding: int
    has_llm_calls: bool


def compute_budget(mode: Mode, stage: str | None = None,
                   payload_tokens: int | None = None,
                   spec_override=None) -> StageBudget:
    """Return the StageBudget for a (mode, stage) call.

    Provider-agnostic at the formula level: differentiation between
    Tinfoil and Local lives entirely in the kernel ModelSpec data
    (`context_window`). No branching on the provider here.

    `payload_tokens=None` returns the static stage ceiling — what the
    chunker uses to size inputs and what the begin.budget event reports
    pre-call. `payload_tokens=N` returns the per-call reservation
    sized to that exact payload (used by the dispatch wrapper at
    `complete()` to set `max_tokens=`).

    `spec_override` overrides the stage-routed ModelSpec when set —
    issue #626: the degrading-retry cascade's Step-3 model-fallback
    swaps the dispatch to an alternate model (e.g. kimi-k2-6 →
    gemma4-31b on cap-hit), and the per-call
    `max_tokens` must be sized against that alternate's window, not
    the stage anchor's. Same formula, different spec, no separate
    retry-specific code path.

    Round-trip property (verified by tests): for any (mode, stage),
    feeding `compute_budget(...).max_input` back as
    `payload_tokens=max_input` produces a `max_output` ≤ provider_cap
    and ≤ remaining context — i.e. the dual formulas don't drift.
    """
    if stage in _NO_LLM_STAGES:
        return StageBudget(
            max_input=0, max_output=0, scaffolding=0, has_llm_calls=False,
        )

    if spec_override is not None:
        spec = spec_override
    else:
        try:
            spec, _ = _resolve_stage_override(mode, stage)
        except KeyError:
            # Stage-models map points to a model id with no registered
            # ModelSpec — happens when the user picks a custom vision
            # model id from Settings that isn't pre-registered. Vision
            # dispatch (`describe_image`) tolerates this via a synthesized
            # spec; budget reporting falls back to the mode anchor so the
            # snapshot still produces sensible numbers.
            from engine.models import spec_for_mode
            spec = spec_for_mode(mode)
    ctx = spec.context_window()
    # There is no separate provider output-cap concept: a model's
    # window is its output ceiling. If a provider ever documents a
    # tighter engine-arg cap, it belongs on the kernel ModelSpec, and
    # this is the one place the budget math would read it.
    provider_cap = ctx
    scaffolding = _scaffolding_tokens_for_stage(stage)
    base_ratio = _ratio_for_stage(stage)
    quality_cap = _PROMPT_HARD_CAP_BY_STAGE.get(stage or "")

    # base_ratio=None → single-LLM-call stage (patterns / insights /
    # actions today). Linear formula doesn't apply: max_input stays
    # whatever the explicit hard cap says (or the full ctx minus
    # scaffolding when none is set), and the per-call output is
    # capped only by the model's window and the remaining
    # context after the actual payload lands. See
    # `_MAX_RATIO_BY_STAGE` comment for rationale.
    if base_ratio is None:
        if quality_cap is not None:
            max_input = quality_cap
        else:
            max_input = max(0, ctx - scaffolding)
        if payload_tokens is None:
            max_output = provider_cap
        else:
            real_cap = max(
                0, ctx - payload_tokens - scaffolding)
            max_output = min(real_cap, provider_cap)
        return StageBudget(
            max_input=max_input,
            max_output=max_output,
            scaffolding=scaffolding,
            has_llm_calls=True,
        )

    # max_input: solve both constraints.
    # ctx_cap from input + ratio×input + scaffolding ≤ context_window.
    # output_cap from ratio × input ≤ provider_cap (the model's
    # window, so reservations never exceed what the model can emit).
    ctx_cap = int((ctx - scaffolding) / (1 + base_ratio))
    output_cap = int(provider_cap / base_ratio) if base_ratio > 0 else ctx_cap
    max_input = min(ctx_cap, output_cap)
    if quality_cap is not None:
        max_input = min(max_input, quality_cap)

    if stage in _REST_OF_OUTPUT_WINDOW_STAGES:
        used = max_input if payload_tokens is None else payload_tokens
        max_output = max(0, _output_window(spec) - used - scaffolding)
    elif payload_tokens is None:
        # Static stage ceiling for the chunker / begin.budget event.
        max_output = min(int(base_ratio * max_input), provider_cap)
    else:
        # Per-call reservation sized to the actual payload.
        # Reasoning bump (+1) reserves room for <thinking> tokens
        # alongside content output — they share max_tokens. Universal
        # +1 (not per-stage) until empirical data justifies tuning.
        reasoning_bump = 1.0 if _is_reasoning_on_for_stage(stage, mode) else 0.0
        ratio = base_ratio + reasoning_bump
        # Ratio applies to PAYLOAD only — scaffolding is fixed framing
        # (system prompt, task header), not amplified per-output-token.
        # Headroom is per-output-item fixed cost slack.
        raw = int(ratio * payload_tokens) + _HEADROOM_TOKENS
        # Pad up to _MIN_CONTEXT_TOKENS total (payload + max_tokens) so
        # small payloads still get room for dense outputs.
        min_for_context = max(0, _MIN_CONTEXT_TOKENS - payload_tokens)
        # Real headroom: total ctx minus what payload + scaffolding
        # already consume. The model's window is the OTHER ceiling —
        # a silent server-side clamp is wasted slot budget.
        real_cap = max(0, ctx - payload_tokens - scaffolding)
        max_output = min(max(raw, min_for_context), real_cap, provider_cap)

    return StageBudget(
        max_input=max_input,
        max_output=max_output,
        scaffolding=scaffolding,
        has_llm_calls=True,
    )


def chunk_cap_for_stage(mode: Mode, stage: str | None = None) -> int:
    """Max input tokens per call for `stage` on `mode`. Thin wrapper
    over `compute_budget(..., payload_tokens=None).max_input`."""
    return compute_budget(mode, stage).max_input


def dynamic_max_tokens(payload_tokens: int, mode: Mode,
                       stage: str | None = None,
                       spec_override=None) -> int:
    """Return a per-call max_tokens budget sized to the ACTUAL payload.

    Thin wrapper over `compute_budget(..., payload_tokens=payload_tokens)
    .max_output`. Kept as a named entry point for the kernel phases'
    call-sizing sites, plus for tests that pin the per-call formula
    directly.

    Caller passes payload_tokens — the chunk/group/facts content that
    will be inserted into the prompt template, converted to tokens
    via tokens_from_chars(len(payload)). The caller knows this exactly;
    we don't estimate by subtracting scaffolding from a total-message-
    blob guess.

    `spec_override` recomputes the budget against an alternate kernel
    ModelSpec (issue #626 — the model-fallback retry must size
    `max_tokens` against the alternate's window, not the stage
    anchor's). Forwarded to `compute_budget` unchanged.

    Formula (sourced from compute_budget): (ratio[stage] +
    reasoning_bump) × payload_tokens + headroom, floored at
    _MIN_CONTEXT_TOKENS total context, capped at the real headroom
    (`ctx - payload - scaffolding`).
    Scaffolding is NOT added on the output side — it's fixed input
    framing, not output we need to budget."""
    from engine import llm_log
    effective_stage = stage or llm_log.get_current_stage()
    return compute_budget(mode, effective_stage,
                          payload_tokens=payload_tokens,
                          spec_override=spec_override).max_output


def _mode_ctx(mode: Mode) -> int:
    """Effective context window for the mode's pinned (provider, model).
    Sourced from the model-spec registry's mode anchor spec."""
    from engine.models import spec_for_mode
    return spec_for_mode(mode).context_window()


def max_workers(mode: Mode) -> int:
    """Concurrency cap for LLM parallelism per mode.

    LOCAL=1: one GPU, concurrent requests just contend for the same
    VRAM and serialize anyway.

    Cloud=16: matches the Tinfoil router's per-model
    `MaxRequestsWaiting` (clusters in 8-16 across models). Pushing
    more than that just stuffs the wait queue — model throughput is
    enclave-count × tokens/sec, not threadpool size. Also bounds blast
    radius on enclave-side disconnects: when one kills the in-flight
    batch, at most 16 calls flip to zero-token-success instead of 50+.

    Keep this in lockstep with progress.PARALLELISM_PER_STAGE — the
    ETA estimator's wall-clock divider must mirror the actual cap."""
    if mode == Mode.LOCAL:
        return 1
    return 16


# Absolute cap on the per-extract-call input size — applied both to
# bundled batches (`combine_documents`) and to per-doc splits
# (`split_documents`). Independent of the stage chunk_cap passed in as
# `budget_tokens`; distinct from `_BATCH_SIZE_TOKEN_CAP` which gates
# per-entry eligibility for being bundled at all.
#
# When `budget_tokens` (= chunk_cap_for_stage(extract)) is huge — e.g.
# 60-200k on Tinfoil/large-context models — the unbounded packing /
# unbounded splitting produced 30-50k+ token calls that misbehaved:
#   - Slow drain: a 66k-token call took 31 minutes before timing out,
#     starving the orchestrator's parallel slots
#   - Cap-hit risk: bigger input → bigger expected output → higher
#     chance of running into the per-call output cap mid-stream
#   - Density compression: dense-extraction yield drops when many
#     entries share one call (one 14k entry solo can yield 30 facts;
#     bundled with neighbors the model compresses per-entry density)
#   - Annotation locality (#174 prereq): annotating one fact
#     invalidates its parent call's cache; smaller per-call inputs
#     bound the recompute footprint per annotation.
#
# 16k trades a small loss of per-call density on legitimately-many-
# small-entries corpora against bounded per-annotation re-ingest cost
# and lower cap-hit pressure on dense corpora. 64k+ is where slow-
# drain and output-cap failures showed up; the chosen anchor sits well
# below that. Re-tune as we collect more cap-hit / timeout data. When
# `budget_tokens` is smaller than this (e.g. LOCAL Ollama with a 16k
# chunk_cap), the budget itself is the tighter brake via
# `min(budget_tokens, _BATCH_TOTAL_TOKEN_CAP)`.
#
# Single-group exception: fragmenting a naturally-one-call surface
# buys no annotation locality (any annotation there invalidates the
# only call regardless) and the parallelism win disappears with only
# one call, so a surface that is already one call is not fragmented.
# This is an exception to *fragmentation*, never to the ceiling: the
# cap remains a true upper bound on per-call input. On the per-doc
# path it is enforced unconditionally — a doc within the cap is one
# call by construction (the splitter returns it untouched), a doc
# above it is split down to the cap. On the combine path a bundled
# run whose natural total ≤ `budget_tokens` is still emitted as one
# group; that group can exceed this cap when the stage chunk_cap is
# far larger, which is the same structural property fixed on the
# per-doc path and is left for a separate change to the combine path.
BATCH_TOTAL_TOKEN_CAP = 16_000


# Spec § Stage 0 Splitter: production split budget. Kept well under the
# extract call cap so splits stay near the 4-8k optimum and timeprop
# batches stay far from the diligence cliff (director: 10k).
SPLIT_BUDGET_TOKENS = 10_000
