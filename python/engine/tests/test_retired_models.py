"""Decision locks for provider-retired model ids and per-family reasoning
wire shapes.

- Retired ids stay out of the registry and fail loud; ids outside the
  retired table still raise a plain KeyError.
- Historical run records that name a retired id still render — reading
  history must never resolve a ModelSpec.
- The Rust startup rewrite mirrors the Python retired table exactly.
- Each model family gets the reasoning-off wire shape measured to work on
  it; glm never receives ``enable_thinking`` (on glm-5-3 it leaks the
  reasoning into ``content``).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from kernel.abstractions import InferenceProvider

from engine import models as model_specs
from engine.models import (
    _DEFAULT_STAGE_MODELS,
    _REASONING_MODELS,
    _RETIRED_TEE_MODELS,
    _TEE_MODELS,
    TEE_VISION_MODEL,
    RetiredModelError,
    _reasoning_kwargs,
    retired_successor,
    spec_for_model,
)

_SETTINGS_RS = Path(__file__).resolve().parents[3] / "src-tauri" / "src" / "settings.rs"


# ── Fail-loud ────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("retired", ["kimi-k2-6", "glm-5-2", "kimi+glm"])
def test_retired_id_is_not_registered_and_raises(retired):
    assert retired not in _TEE_MODELS
    assert retired not in _REASONING_MODELS
    with pytest.raises(RetiredModelError):
        spec_for_model(retired)


def test_unknown_id_still_raises_plain_keyerror():
    with pytest.raises(KeyError) as exc:
        spec_for_model("no-such-model-id")
    assert not isinstance(exc.value, RetiredModelError)


def test_every_ship_default_is_registered():
    for stage, entry in _DEFAULT_STAGE_MODELS.items():
        assert entry["model"] in _TEE_MODELS, stage


# ── Rewrite table ────────────────────────────────────────────────────────────

def test_rewrite_map_is_per_stage():
    for old in ("kimi-k2-6", "glm-5-2", "kimi+glm"):
        for stage in ("extract", "entities", "entities_dedupe",
                      "patterns", "insights", "actions", "chat"):
            assert retired_successor(old, stage) == "glm-5-3", (old, stage)
        assert retired_successor(old, "timeprop") == "deepseek-v4-1-flash"
    # Vision can't follow the text map: glm-5-3 rejects images. Every
    # retired id, not just kimi-k2-6, must name the image model for vision.
    for old in ("kimi-k2-6", "glm-5-2", "kimi+glm"):
        assert retired_successor(old, "vision") == TEE_VISION_MODEL, old
    assert TEE_VISION_MODEL == "deepseek-v4-1-flash"
    assert retired_successor("gpt-oss-120b", "extract") is None


def test_every_rewrite_target_is_registered():
    for old, targets in _RETIRED_TEE_MODELS.items():
        for stage, target in targets.items():
            assert target in _TEE_MODELS, (old, stage, target)


def _rust_retired_table() -> tuple[str, dict[str, dict[str, str]]]:
    src = _SETTINGS_RS.read_text()
    vision = re.search(r'const TEE_VISION_MODEL: &str = "([^"]+)";', src).group(1)
    body = re.search(
        r"const RETIRED_TEE_MODELS: [^=]+= &\[(.*?)\n\];", src, re.S).group(1)
    table: dict[str, dict[str, str]] = {}
    for old, pairs in re.findall(r'\(\s*"([^"]+)",\s*&\[(.*?)\],?\s*\)', body, re.S):
        table[old] = {
            stage: (vision if target == "TEE_VISION_MODEL" else target.strip('"'))
            for stage, target in re.findall(
                r'\("([^"]+)",\s*("[^"]+"|TEE_VISION_MODEL)\)', pairs)
        }
    return vision, table


def test_rust_rewrite_table_mirrors_python():
    vision, table = _rust_retired_table()
    assert vision == TEE_VISION_MODEL
    assert table == _RETIRED_TEE_MODELS


# ── History reads never resolve specs ────────────────────────────────────────

def test_history_with_retired_ids_renders_without_spec_lookup(tmp_path, monkeypatch):
    def _no_lookup(*_a, **_k):
        raise AssertionError("history read resolved a ModelSpec")

    monkeypatch.setattr(model_specs, "spec_for_model", _no_lookup)
    monkeypatch.setattr(model_specs, "_tee_spec_for_model", _no_lookup)
    from engine.run_stats import materialize_run_stats

    jsonl = tmp_path / "llm-calls.jsonl"
    events = []
    for i, (stage, model) in enumerate(
            [("vision", "kimi-k2-6"), ("timeprop", "glm-5-2"),
             ("patterns", "kimi-k2-6"), ("chat", "glm-5-2")], start=1):
        cid = f"{i:04d}"
        events += [
            {"event": "begin", "call_id": cid, "stage": stage, "model": model,
             "started_at_iso": f"2026-05-08T00:00:0{i}.000Z"},
            {"event": "end", "call_id": cid, "duration_ms": 100, "success": True,
             "error": None, "prompt_tokens": 100, "completion_tokens": 10,
             "finish_reason": "stop"},
        ]
    jsonl.write_text("".join(json.dumps(e) + "\n" for e in events))
    payload = materialize_run_stats(jsonl)
    assert payload["totals"]["calls"] == 4
    assert {c["model"] for c in payload["calls"]} == {"kimi-k2-6", "glm-5-2"}


# ── Reasoning wire shape per family ──────────────────────────────────────────

def test_glm_never_sends_enable_thinking():
    # Measured on glm-5-3: enable_thinking=false zeroes reasoning_tokens but
    # dumps the reasoning into `content`. Its floor is reasoning_effort=low.
    assert _reasoning_kwargs("glm-5-3", False) == {"reasoning_effort": "low"}
    assert _reasoning_kwargs("glm-5-3", True) == {"reasoning_effort": "high"}
    for enabled in (False, True):
        assert "enable_thinking" not in json.dumps(_reasoning_kwargs("glm-5-3", enabled))


def test_deepseek_toggles_thinking_via_chat_template():
    for enabled in (False, True):
        assert _reasoning_kwargs("deepseek-v4-1-flash", enabled) == {
            "extra_body": {"chat_template_kwargs": {"thinking": enabled}}}


def test_gemma_and_gpt_oss_shapes_unchanged():
    assert _reasoning_kwargs("gemma4-31b", False) == {
        "extra_body": {"chat_template_kwargs": {"enable_thinking": False}}}
    assert _reasoning_kwargs("gpt-oss-120b", False) == {"reasoning_effort": "low"}


def test_kimi_off_is_a_clean_thinking_switch_on_is_effort_high():
    # Measured on kimi-k3-1-pro: thinking=false gives 0 reasoning tokens with
    # the answer intact in `content`, so off is a true off.
    assert _reasoning_kwargs("kimi-k3-1-pro", False) == {
        "extra_body": {"chat_template_kwargs": {"thinking": False}}}
    assert _reasoning_kwargs("kimi-k3-1-pro", True) == {"reasoning_effort": "high"}


class _OfflineProvider(InferenceProvider):
    def name(self):
        return "offline"

    def run(self, call, execution_env):
        raise AssertionError("no call is made")

    def inject_errors(self, phase, errors):
        pass

    def attestations(self, models):
        return []


def test_kimi_is_registered_with_its_limits_and_a_reasoning_toggle(monkeypatch):
    # The spec is built on a stub provider: the real one starts the Tinfoil
    # client in the background.
    monkeypatch.setattr(model_specs, "_SPEC_CACHE", {})
    monkeypatch.setattr(model_specs, "_tee_provider", _OfflineProvider)
    spec = spec_for_model("kimi-k3-1-pro")
    assert spec.model() == "kimi-k3-1-pro"
    assert (spec.context_window(), spec.output_window()) == (256_000, 500_000)
    assert "kimi-k3-1-pro" in _REASONING_MODELS
