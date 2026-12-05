"""Stage-0 preflight emit ordering.

The user-perceived "row doesn't appear for 20s" UX was: clicking Run,
config.json not yet on disk when the preflight emit fired, so Rust's
`list_runs` (which filters by `agent: "app"` from config.json)
silently skipped the new run dir. The next emit that surfaced the row
was the first wrapper-routed LLM call inside extract — many seconds
later when extract's first call finally fired (and on a fully-cached
extract that's many cached calls in, after preprocessing + prewarm).

The fix moves `_pick_run_model_id` + the provider/model stamping +
`_write_run_config_once()` to BEFORE the preflight emit. Now
config.json is on disk by the time preflight prints, so the emit
acts as both "we're alive" AND the row-appearance trigger. The
LOCAL carve-out (which used to skip the preflight emit entirely)
is gone — without it, LOCAL mode rows would only surface when extract
starts emitting, defeating the same invariant.

Two invariants are tested by spawning the real runner and watching
its stdout:

1. Mode.TEE emits a stage-bearing JSON line on stdout within 500ms
   of subprocess spawn — the "frozen button" budget.
2. Mode.LOCAL ALSO emits a preflight stage event as its first event
   — same row-appearance trigger as non-LOCAL modes.

Both tests fail-fast the runner (no API key set / no Ollama) so they
finish quickly without hitting the network.

Run: ``cd engine && pytest tests/test_launch_ordering.py -v``
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest


_PIPELINE_DIR = Path(__file__).parent.parent
_PYTHON_ROOT = _PIPELINE_DIR.parent
_FIXTURE_INPUT = _PIPELINE_DIR / "tests" / "fixtures" / "obsidian_renderer" / \
    "large" / "inputs" / "preprocessed" / "diary.md"


@pytest.fixture
def trace_input_exists():
    if not _FIXTURE_INPUT.exists():
        pytest.skip(f"fixture missing: {_FIXTURE_INPUT}")


def _runner_env(tmp_path: Path) -> dict:
    """The runner's environment: isolated store roots, and an empty HOME,
    so nothing the runner finds through HOME is the developer's — not
    their config.json, and above all not a downloaded local model, which
    a local-mode run would otherwise load from this fast-tier test."""
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    env = os.environ.copy()
    env["HOME"] = str(home)
    env["BASEVAULT_JOBS_ROOT"] = str(tmp_path / "jobs")
    env["BASEVAULT_VAULT_ROOT"] = str(tmp_path / "vault")
    env["BASEVAULT_RUN_NAME"] = "2026-01-01T00-00-00Z-trce"
    env["BASEVAULT_AGENT"] = "experiment"
    env["BASEVAULT_LLM_CACHE_BYPASS"] = "1"
    for k in (
        "TINFOIL_API_KEY",
        "BASEVAULT_SESSION", "BASEVAULT_EVAL_ID",
    ):
        env.pop(k, None)
    return env


def _spawn_runner(*, mode: str, tmp_path: Path) -> subprocess.Popen:
    """Spawn runner.py against the in-tree fixture under `_runner_env`.
    API keys are wiped so non-LOCAL modes short-circuit at the preflight
    key check after the early emit. Caller is responsible for terminating
    + waiting on the returned Popen."""
    env = _runner_env(tmp_path)
    return subprocess.Popen(
        [sys.executable, "-m", "engine.runner",
         "--paths", str(_FIXTURE_INPUT),
         "--mode", mode,
         "--subject", "test"],
        cwd=str(_PYTHON_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )


def test_the_runner_finds_no_model_and_no_config_of_the_developer(tmp_path):
    # What the spawned runner resolves through HOME, asked of the same
    # interpreter and environment the launch tests use.
    probe = (
        "from engine.models import mlx_model_dir\n"
        "import pathlib\n"
        "print(mlx_model_dir('any-model'))\n"
        "print(pathlib.Path.home() / '.basevault' / 'config.json')\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", probe], cwd=str(_PYTHON_ROOT),
        env=_runner_env(tmp_path), capture_output=True, text=True, timeout=60,
    )
    assert out.returncode == 0, out.stderr
    models, cfg = (Path(line) for line in out.stdout.split())
    home = tmp_path / "home"
    assert models.is_relative_to(home) and not models.parent.exists()
    assert cfg.is_relative_to(home) and not cfg.exists()


def _read_first_stage_event(proc: subprocess.Popen, deadline_s: float):
    """Read stdout line-by-line until a JSON object with a `stage`
    field arrives, returning (event_dict, elapsed_seconds), or
    (None, elapsed) on timeout."""
    t0 = time.monotonic()
    while time.monotonic() - t0 < deadline_s:
        line = proc.stdout.readline()
        if not line:
            # subprocess closed stdout without emitting any events
            return None, time.monotonic() - t0
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and "stage" in obj:
            return obj, time.monotonic() - t0
    return None, time.monotonic() - t0


class TestFirstEmitFiresEarly:
    """The reorder lands the first stage-bearing stdout event within
    the 'frozen button' budget so the run row + elapsed ticker render
    promptly. Non-LOCAL modes participate."""

    def test_test_mode_first_event_within_500ms(
        self, tmp_path, trace_input_exists
    ):
        # The 500ms budget measures real subprocess wall-clock latency
        # (interpreter start + import + first emit), which is at the
        # mercy of host CPU scheduling — under a loaded machine a single
        # spawn can lag for reasons that have nothing to do with the
        # regression this test guards against (the first _emit() firing
        # only after the heavy import block, pre-fix ~385ms+). Best-of-3
        # keeps the tight, meaningful budget while not failing on one
        # unlucky scheduling hiccup; a structural regression is slow on
        # every attempt and still fails.
        attempts_ms = []
        last_event = None
        for _ in range(3):
            proc = _spawn_runner(mode="test", tmp_path=tmp_path)
            try:
                t_spawn = time.monotonic()
                event, _elapsed = _read_first_stage_event(proc, deadline_s=10.0)
                elapsed_since_spawn_ms = (time.monotonic() - t_spawn) * 1000
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            assert event is not None, (
                "no stage-bearing stdout event seen within 10s — runner "
                "hung or failed before the preflight emit"
            )
            last_event = event
            attempts_ms.append(elapsed_since_spawn_ms)
            if elapsed_since_spawn_ms < 500:
                break
        assert min(attempts_ms) < 500, (
            f"first stage event took {attempts_ms}ms across "
            f"{len(attempts_ms)} attempts, budget is 500ms (the 'frozen "
            "button' perception threshold) on the best attempt. Pre-fix "
            "this lagged because the first _emit() fired only after the "
            "heavy import block."
        )
        assert last_event["stage"] == "preflight", (
            f"expected first stage='preflight', got "
            f"stage={last_event.get('stage')!r}. The runner emits preflight "
            "immediately after config.json hits disk so the row appears."
        )


class TestModeLocalAlsoEmitsPreflight:
    """Mode.LOCAL needs the same row-appearance trigger as non-LOCAL
    modes. Without a preflight emit, the first stage event would be
    the first wrapper-routed LLM call inside extract — which on a
    fully-cached run can be many seconds in (after ingest preprocessing
    + splitter), and `list_runs` only learns about the new run dir
    once a stdout line triggers a refresh. Preflight here is the same
    "we exist, please refresh" signal the TEE path uses."""

    def test_local_mode_first_event_is_preflight(
        self, tmp_path, trace_input_exists
    ):
        proc = _spawn_runner(mode="local", tmp_path=tmp_path)
        try:
            event, _elapsed = _read_first_stage_event(proc, deadline_s=10.0)
            if event is None:
                pytest.skip(
                    "local-mode runner produced no stdout event before "
                    "deadline — Ollama dep missing or daemon hung"
                )
            assert event["stage"] == "preflight", (
                "Mode.LOCAL must emit stage='preflight' as its first "
                "event — same row-appearance trigger as non-LOCAL modes. "
                "Without it the row would only surface when extract starts "
                "emitting, which on a cached run can be many seconds in. "
                "Got: " + json.dumps(event)
            )
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
