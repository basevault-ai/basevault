"""Pins the trust-surface follow-ups landed under #860.

Three independent strict-contract changes:

  (1) Production runner raises ``ValueError`` on an unknown ``--mode``
      string instead of silently falling through to ``Mode.LOCAL``.
      Catches typo + config drift bugs at the CLI boundary.

  (2) Extension model registration: a ``stage_models`` entry naming a
      registered extension model resolves through
      ``_resolve_stage_override``, and re-registration is idempotent.

  (3) Shadow guard: an extension spec may never register a production
      TEE model id — the registry is model_id-keyed, so allowing it
      would silently swap a production model's spec.

(Bundle-exclusion assert from item 1 of #860 lives in the release
pipeline, not pytest — see ``scripts/manual-release.sh`` § 2b and the
release.yml "Trust-surface bundle assert" step.)
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
from engine import config


_PIPELINE = Path(__file__).resolve().parent.parent



# ── (1) runner crashes on unknown --mode ────────────────────────────────────


def test_runner_raises_valueerror_on_unknown_mode(tmp_path):
    """Production runner: ``--mode tea`` (typo for tee) exits non-zero
    with a listed-valid-modes diagnostic in stderr. Silent fallback to
    ``Mode.LOCAL`` would mask the typo and silently re-route data."""
    proc = subprocess.run(
        [sys.executable, "-m", "engine.runner",
         "--paths", str(tmp_path / "fake.md"),
         "--mode", "tea",
         "--subject", "Sample"],
        cwd=str(_PIPELINE.parent),
        capture_output=True, text=True,
    )
    assert proc.returncode != 0, (
        f"runner.py should exit non-zero on --mode tea; got rc={proc.returncode}.\n"
        f"stdout: {proc.stdout[-500:]}\nstderr: {proc.stderr[-500:]}"
    )
    combined = proc.stdout + proc.stderr
    assert "unknown --mode" in combined and "'tea'" in combined, (
        "runner.py should print 'unknown --mode 'tea'' diagnostic; "
        f"got stderr: {proc.stderr[-500:]}"
    )
    assert "'tee'" in combined and "'local'" in combined, (
        "diagnostic should list the valid mode set including 'tee' and 'local'; "
        f"got stderr: {proc.stderr[-500:]}"
    )


# ── (2) + (3) extension-registry strict-contract ────────────────────────────
#
# The extension registry is keyed by model_id alone, so a duplicate
# registration is structurally impossible (last write wins,
# idempotent). The strict-contract is the SHADOW GUARD: an extension
# spec may never register a production TEE model id, so out-of-tree
# registrations can't silently re-route a production model's spec.


@pytest.fixture
def isolated_extension_registry():
    """Snapshot + restore the extension model registry so tests that
    mutate it don't leak across the suite."""
    from engine import models as model_specs
    original = dict(model_specs._EXTENSION_MODEL_SPECS)
    yield
    model_specs._EXTENSION_MODEL_SPECS.clear()
    model_specs._EXTENSION_MODEL_SPECS.update(original)


def _make_kernel_spec(model_id: str):
    from engine.ollama_provider import OllamaProvider
    from engine.models import PipelineModelSpec
    return PipelineModelSpec(OllamaProvider(), model_id, 128_000,
                             max_parallelism=1)


def test_stage_override_resolves_extension_model(
    monkeypatch, isolated_extension_registry,
):
    """A ``stage_models`` entry naming a registered extension model
    resolves through ``_resolve_stage_override`` — how extension-mode
    per-stage routing reaches non-production specs."""
    from engine.models import Mode
    from engine import models as model_specs

    spec_a = _make_kernel_spec("extension/model-id")
    model_specs.register_model_spec(spec_a)
    monkeypatch.setattr(config, "_read_app_config",
        lambda: {"stage_models": {
            "extract": {"model": "gpt-oss-120b", "reasoning": False},
            "patterns": {"model": "extension/model-id", "reasoning": False},
        }},
    )
    monkeypatch.delenv("BASEVAULT_STAGE_MODELS_OVERRIDE", raising=False)

    from engine.budgets import _resolve_stage_override
    resolved, override = _resolve_stage_override(Mode.TEE, "patterns")
    assert resolved is spec_a
    assert override == "extension/model-id"

    # Idempotent re-registration replaces, never duplicates.
    spec_b = _make_kernel_spec("extension/model-id")
    model_specs.register_model_spec(spec_b)
    resolved2, _ = _resolve_stage_override(Mode.TEE, "patterns")
    assert resolved2 is spec_b


def test_extension_registration_cannot_shadow_production_model(
    isolated_extension_registry,
):
    """Registering an extension spec under a production TEE model id
    raises — the registry is model_id-keyed, so allowing it would let
    eval code silently swap a production model's spec."""
    from engine import models as model_specs

    with pytest.raises(ValueError, match="production TEE model"):
        model_specs.register_model_spec(_make_kernel_spec("glm-5-3"))
    # And the production spec still resolves untouched.
    assert model_specs.spec_for_model("glm-5-3").context_window() == 384_000


# ── Documentation of the bundle-exclusion assert ────────────────────────────


def test_bundle_exclusion_assert_lives_in_release_pipeline():
    """The third arm of #860 — preventing testing/ from shipping
    in the .app bundle — is enforced at release time, not in pytest.
    This test reads the release pipeline files and verifies the
    assert step is present. It's a fast static check that doesn't
    require a full build but catches accidental removal."""
    repo = _PIPELINE.parent.parent
    sh = (repo / "scripts" / "manual-release.sh").read_text(encoding="utf-8")
    yml = (repo / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    needle_sh = "$RELEASE_APP/Contents/Resources/python/testing"
    needle_yml = "$APP_PATH/Contents/Resources/python/testing"
    assert needle_sh in sh, (
        "scripts/manual-release.sh must contain the trust-surface bundle "
        "assert (no Contents/Resources/python/testing tree)."
    )
    assert needle_yml in yml, (
        ".github/workflows/release.yml must contain the trust-surface "
        "bundle assert step."
    )
