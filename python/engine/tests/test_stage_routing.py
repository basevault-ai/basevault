"""
Unit tests for per-stage model routing.

config.json's `stage_models` field maps each stage to a model id; the
model-spec registry (`engine.models`) resolves it, and
llm.py's budget knobs resolve their per-stage spec through it via
`_resolve_stage_override`. This file covers:
  - _resolve_stage_override returns the mode-anchor spec when a stage
    maps to the anchor model (override=None) and swaps to the mapped
    spec when a stage routes elsewhere
  - ship-default routing applies when config is empty (same defaults
    dispatch uses — budget and wire can't drift)
  - spec_for_model lookup behavior (registered vs unknown ids)
  - fail-loud: an unregistered model id in `stage_models` raises at
    the resolver, uniformly across stages

No live LLM calls. Run with:
    pytest python/engine/tests/test_stage_routing.py -v
"""
from __future__ import annotations


import pytest


from engine.budgets import _resolve_stage_override
from engine.models import Mode
from engine import models as model_specs
from engine import config


def _patch_config(monkeypatch, cfg: dict) -> None:
    """Route both config readers (llm's, and the registry's which
    delegates to it) at the single choke point."""
    monkeypatch.setattr(config, "_read_app_config", lambda: cfg)
    monkeypatch.delenv("BASEVAULT_STAGE_MODELS_OVERRIDE", raising=False)


# The routing the old mixed-mode preset used to express, built straight
# from a `stage_models` config: structured stages on gpt-oss-120b (the
# budget anchor), synthesis stages on glm-5-3.
_MIXED_CFG = {
    "stage_models": {
        "extract":         {"model": "gpt-oss-120b", "reasoning": False},
        "entities":        {"model": "gpt-oss-120b", "reasoning": False},
        "entities_dedupe": {"model": "glm-5-3",    "reasoning": False},
        "patterns":        {"model": "glm-5-3",    "reasoning": False},
        "insights":        {"model": "glm-5-3",    "reasoning": False},
        "actions":         {"model": "glm-5-3",    "reasoning": False},
    },
}


# ── _resolve_stage_override (empty config → ship defaults) ────────────────────

class TestResolveStageOverrideShipDefaults:
    """With no config at all, the SHIP-DEFAULT per-stage map routes —
    the same map dispatch resolves, so budget sizing follows the wire."""

    def test_anchor_stages_no_override(self, monkeypatch):
        _patch_config(monkeypatch, {})
        # extract/entities default to the extract anchor → no swap.
        for stage in ("extract", "entities"):
            spec, override = _resolve_stage_override(Mode.TEE, stage)
            assert override is None, f"stage={stage}"
            assert spec.model() == "deepseek-v4-1-flash", f"stage={stage}"

    def test_synthesis_stages_route_to_defaults(self, monkeypatch):
        _patch_config(monkeypatch, {})
        for stage, expected in (
            ("entities_dedupe", "gemma4-31b"),
            ("patterns", "glm-5-3"),
            ("insights", "glm-5-3"),
            ("actions", "glm-5-3"),
        ):
            spec, override = _resolve_stage_override(Mode.TEE, stage)
            assert override == expected, f"stage={stage}"
            assert spec.model() == expected, f"stage={stage}"

    def test_none_stage_returns_mode_anchor(self, monkeypatch):
        _patch_config(monkeypatch, _MIXED_CFG)
        spec, override = _resolve_stage_override(Mode.TEE, None)
        assert override is None
        assert spec.model() == "gpt-oss-120b"


# ── _resolve_stage_override (per-stage config active) ──────────────────────────

class TestResolveStageOverrideMapActive:
    """When `stage_models` routes a stage to a non-anchor model, the
    resolver swaps to that stage's spec. The anchor is pinned to
    gpt-oss-120b via the extract entry so the "mode-pinned vs. mapped"
    comparison is deterministic across config.json states."""

    def test_extract_keeps_anchor_no_override(self, monkeypatch):
        # extract maps to gpt-oss-120b (the budget anchor) → no swap,
        # override_model=None so tokens.json reads identically to a
        # plain gpt-oss run.
        _patch_config(monkeypatch, _MIXED_CFG)
        spec, override = _resolve_stage_override(Mode.TEE, "extract")
        assert override is None
        assert spec.model() == "gpt-oss-120b"

    def test_entities_keeps_anchor_no_override(self, monkeypatch):
        _patch_config(monkeypatch, _MIXED_CFG)
        spec, override = _resolve_stage_override(Mode.TEE, "entities")
        assert override is None
        assert spec.model() == "gpt-oss-120b"

    def test_patterns_routes_to_glm(self, monkeypatch):
        _patch_config(monkeypatch, _MIXED_CFG)
        spec, override = _resolve_stage_override(Mode.TEE, "patterns")
        assert override == "glm-5-3"
        assert spec.model() == "glm-5-3"
        assert spec is model_specs.spec_for_model("glm-5-3")

    def test_insights_routes_to_glm(self, monkeypatch):
        _patch_config(monkeypatch, _MIXED_CFG)
        spec, override = _resolve_stage_override(Mode.TEE, "insights")
        assert override == "glm-5-3"
        assert spec.model() == "glm-5-3"

    def test_actions_routes_to_glm(self, monkeypatch):
        _patch_config(monkeypatch, _MIXED_CFG)
        spec, override = _resolve_stage_override(Mode.TEE, "actions")
        assert override == "glm-5-3"
        assert spec.model() == "glm-5-3"

    def test_sentinel_resolves_to_first_constituent(self, monkeypatch):
        # Off-wire spec/budget queries collapse a multi-model sentinel
        # to its first constituent; dispatch handles sentinels itself.
        # No sentinel ships today, so register one for the test.
        monkeypatch.setitem(model_specs._MULTI_MODEL_SENTINELS,
                            "glm+deepseek", ("glm-5-3", "deepseek-v4-1-flash"))
        _patch_config(monkeypatch, {
            "stage_models": {"patterns": {"model": "glm+deepseek"}},
        })
        spec, override = _resolve_stage_override(Mode.TEE, "patterns")
        assert override == "glm-5-3"
        assert spec.model() == "glm-5-3"

    def test_unknown_stage_no_swap(self, monkeypatch):
        # Stage outside the routing map (interactive stages, typos) →
        # no swap; the mode anchor rules.
        _patch_config(monkeypatch, _MIXED_CFG)
        for stage in ("unknown_stage", "rerank", "chatbot"):
            spec, override = _resolve_stage_override(Mode.TEE, stage)
            assert override is None, f"stage={stage}"
            assert spec.model() == "gpt-oss-120b", f"stage={stage}"

    def test_non_tee_mode_unaffected(self, monkeypatch):
        # Per-stage routing only applies to Mode.TEE — every other mode
        # ignores `stage_models`. LOCAL is the only non-TEE mode today;
        # patterns maps to glm-5-3 in the active map, so a non-TEE
        # resolve must still return the local spec with no override.
        _patch_config(monkeypatch, _MIXED_CFG)
        spec, override = _resolve_stage_override(Mode.LOCAL, "patterns")
        assert override is None
        assert spec is model_specs.spec_for_mode(Mode.LOCAL)


# ── spec_for_model ─────────────────────────────────────────────────────────────

class TestSpecForModel:
    def test_returns_registered_spec(self):
        spec = model_specs.spec_for_model("glm-5-3")
        assert spec.model() == "glm-5-3"
        # Sizing window at its predecessor's 384K; output window 500K
        # (served 1M).
        assert spec.context_window() == 384_000
        assert spec.output_window() == 500_000
        # Memoized: same id → same spec object (shared scheduler/pacing).
        assert spec is model_specs.spec_for_model("glm-5-3")

    def test_retired_id_raises_retired_error(self):
        # A provider-retired id is out of the registry and raises a
        # specific error (still a KeyError — fail-loud is unchanged).
        for retired in ("kimi-k2-6", "glm-5-2"):
            with pytest.raises(model_specs.RetiredModelError, match="retired"):
                model_specs.spec_for_model(retired)
            assert issubclass(model_specs.RetiredModelError, KeyError)

    def test_unknown_raises(self):
        with pytest.raises(KeyError):
            model_specs.spec_for_model("no-such-model-id")


# ── Fail-loud: an unregistered model id crashes uniformly ──────────────────────

class TestUnregisteredModelFailsLoud:
    """An unregistered/unknown model id in `stage_models` must CRASH at
    the resolver — not silently degrade to another model. The
    graceful-fallback experiment was rejected in favor of fail-loud: a
    config naming a model the build lacks should fail visibly, not run
    on a different model the user didn't choose.

    This pins that decision (guards against re-introducing the rejected
    fallback) AND that the crash is uniform across stages — the resolve
    path is stage-agnostic, so no stage (patterns included) gets a
    softer resolve path.
    """

    _BOGUS = "no-such-model-xyz"
    _STAGES = ("entities", "entities_dedupe", "patterns", "insights", "actions")

    def test_resolve_raises_uniformly_across_stages(self, monkeypatch):
        # The anchor (extract) stays a real registered model so the
        # per-stage entries differ from it and the resolver reaches the
        # spec lookup rather than the equals-anchor shortcut. (A bogus
        # ANCHOR id doesn't raise here — it fails loud at dispatch
        # instead, where the provider rejects the unknown model.)
        cfg = {"stage_models": {
            "extract": {"model": "gpt-oss-120b", "reasoning": False},
            **{s: {"model": self._BOGUS, "reasoning": False}
               for s in self._STAGES},
        }}
        _patch_config(monkeypatch, cfg)
        for stage in self._STAGES:
            with pytest.raises(KeyError):
                _resolve_stage_override(Mode.TEE, stage)


class TestReasoningFollowsTheNamedModel:
    """A stage entry that names a model decides its own reasoning. The ship
    default's flag belongs to the ship default's model and must not leak
    onto a model the config named."""

    @pytest.fixture(autouse=True)
    def _default_with_reasoning_on(self, monkeypatch):
        # Make the leak observable: a ship default whose extract/entities
        # run reasoning ON.
        monkeypatch.setitem(model_specs._DEFAULT_STAGE_MODELS, "extract",
                            {"model": "gpt-oss-120b", "reasoning": True})
        monkeypatch.setitem(model_specs._DEFAULT_STAGE_MODELS, "entities",
                            {"model": "gpt-oss-120b", "reasoning": True})

    def test_bare_model_name_means_reasoning_off(self, monkeypatch):
        _patch_config(monkeypatch, {"stage_models": {
            "extract": "gpt-oss-120b", "entities": "gemma4-31b"}})
        assert model_specs.stage_reasoning_toggle("extract") is False
        assert model_specs.stage_reasoning_toggle("entities") is False
        assert model_specs._stage_reasoning("extract", Mode.TEE) is False

    def test_bare_name_and_dict_without_flag_agree(self, monkeypatch):
        _patch_config(monkeypatch, {"stage_models": {
            "extract": "gpt-oss-120b",
            "entities": {"model": "gpt-oss-120b"}}})
        assert (model_specs.stage_reasoning_toggle("extract")
                == model_specs.stage_reasoning_toggle("entities")
                is False)

    def test_explicit_flag_wins(self, monkeypatch):
        _patch_config(monkeypatch, {"stage_models": {
            "extract": {"model": "gpt-oss-120b", "reasoning": True},
            "entities": {"model": "gpt-oss-120b", "reasoning": False}}})
        assert model_specs.stage_reasoning_toggle("extract") is True
        assert model_specs.stage_reasoning_toggle("entities") is False

    def test_stage_without_entry_uses_the_ship_default(self, monkeypatch):
        _patch_config(monkeypatch, {"stage_models": {"patterns": "glm-5-3"}})
        assert model_specs.stage_reasoning_toggle("extract") is True
        _patch_config(monkeypatch, {})
        assert model_specs.stage_reasoning_toggle("entities") is True

    def test_unusable_entry_uses_the_ship_default_for_both(self, monkeypatch):
        # A blank entry names no model, so the stage runs the ship default's
        # model — and therefore the ship default's reasoning.
        _patch_config(monkeypatch, {"stage_models": {"extract": "  "}})
        assert model_specs._stage_model_raw("extract") == "gpt-oss-120b"
        assert model_specs.stage_reasoning_toggle("extract") is True

    def test_entry_without_a_string_model_uses_the_ship_default_for_both(
            self, monkeypatch):
        # The entry names no usable model, so its flag must not ride along
        # onto the ship default's model, in either direction.
        _patch_config(monkeypatch, {"stage_models": {
            "extract": {"model": 42, "reasoning": False},
            "patterns": {"model": None, "reasoning": True}}})
        assert model_specs._stage_model_raw("extract") == "gpt-oss-120b"
        assert model_specs.stage_reasoning_toggle("extract") is True
        assert (model_specs._stage_model_raw("patterns")
                == model_specs._DEFAULT_STAGE_MODELS["patterns"]["model"])
        assert model_specs.stage_reasoning_toggle("patterns") is False

    def test_env_override_with_bare_names(self, monkeypatch):
        _patch_config(monkeypatch, {})
        monkeypatch.setenv(
            "BASEVAULT_STAGE_MODELS_OVERRIDE",
            '{"extract": "gpt-oss-120b", "entities": "gpt-oss-120b"}')
        assert model_specs._stage_model_raw("extract") == "gpt-oss-120b"
        assert model_specs._stage_reasoning("extract", Mode.TEE) is False
        assert model_specs._stage_reasoning("entities", Mode.TEE) is False


def test_timeprop_reasoning_toggle_reaches_the_bound_phase(monkeypatch):
    """Settings shows a reasoning toggle on the timeprop row. Turned on, the
    timeprop phase must be bound with reasoning on and send deepseek's
    thinking switch; the ship default binds it off."""
    from kernel.abstractions import InferenceProvider
    from kernel.cancellation_manager import CancellationManager
    from kernel.enums import PhaseName

    from engine.env import build_env

    class _Offline(InferenceProvider):
        def name(self):
            return "offline"

        def run(self, call, execution_env):
            raise AssertionError("no call is made")

        def inject_errors(self, phase, errors):
            pass

        def attestations(self, models):
            return []

    class _Timeprop:
        def name(self):
            return PhaseName.TIMEPROP

    def bound_timeprop():
        monkeypatch.setattr(model_specs, "_SPEC_CACHE", {})
        monkeypatch.setattr(model_specs, "_tee_provider", _Offline)
        return build_env(Mode.TEE, caching=False).bind(_Timeprop(), CancellationManager())

    _patch_config(monkeypatch, {"stage_models": {
        "timeprop": {"model": "deepseek-v4-1-flash", "reasoning": True}}})
    on = bound_timeprop()
    assert on.thinking is True
    assert on.model_spec.thinking_kwarg(on.thinking) == {
        "extra_body": {"chat_template_kwargs": {"thinking": True}}}

    _patch_config(monkeypatch, {})
    assert bound_timeprop().thinking is False



def test_insights_ships_reasoning_on_only_on_private_cloud(monkeypatch):
    """The insights default binds glm-5-3 with reasoning on, sent as
    reasoning_effort "high" (the setting its benchmark row ran). The default
    was measured on Private Cloud: Local binds it off unless a saved entry
    turns it on."""
    from kernel.cancellation_manager import CancellationManager
    from kernel.enums import PhaseName

    from engine.env import build_env

    class _Insights:
        def name(self):
            return PhaseName.INSIGHTS

    def bound(mode):
        monkeypatch.setattr(model_specs, "_SPEC_CACHE", {})
        return build_env(mode, caching=False).bind(_Insights(), CancellationManager())

    _patch_config(monkeypatch, {})
    tee = bound(Mode.TEE)
    assert tee.model_spec.model() == "glm-5-3"
    assert tee.thinking is True
    assert tee.model_spec.thinking_kwarg(tee.thinking) == {"reasoning_effort": "high"}
    assert bound(Mode.LOCAL).thinking is False

    _patch_config(monkeypatch, {"stage_models": {
        "insights": {"model": "glm-5-3", "reasoning": True}}})
    assert bound(Mode.LOCAL).thinking is True
