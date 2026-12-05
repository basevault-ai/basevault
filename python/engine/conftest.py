"""Hermetic autouse fixtures for EVERY test under python/engine/.

Promoted from engine/tests/conftest.py so colocated test dirs
(engine/phases/tests/) inherit the same isolation: pinned cache root +
bypass, per-test cache-stat reset, the hermetic app-config patch, and
the runner/telemetry global-state resets. Test-data factories and
fake-completion helpers stay in each test dir's own conftest.
"""
from __future__ import annotations

import os
import sys
import tempfile

import pytest

# Every ~/.basevault store is already self-homed into tmp by python/conftest.py,
# which pytest loads before this file (the repo-root pyproject is the only
# config above engine/).
from engine import config, llm_log


if sys.version_info[:2] != (3, 14):
    got = ".".join(str(part) for part in sys.version_info[:3])
    raise RuntimeError(
        "BaseVault engine tests must run under Python 3.14; "
        f"got Python {got} at {sys.executable}. "
        "Use the canonical repo venv: the .venv symlink at the repo root "
        "or hub, backed by CPython 3.14.x."
    )


# Disable the LLM prompt-hash cache by default in the test suite. Many
# tests call llm.complete() repeatedly with structurally identical
# inputs (stubbed providers, fixed prompts) and assert on what was
# sent to the provider client. With the cache active, the second call
# in a session would short-circuit to the cached response, never
# touching the stub — captured kwargs stay empty and assertions
# explode. Tests that specifically exercise the cache (test_llm_cache,
# test_golden_prompt_hashes) override this in their own fixtures.
# Also pin the cache root to a per-session tmp dir as belt-and-braces:
# any cache writes that slip through still land in tmp, never in the
# user's real ~/.basevault/cache/.
@pytest.fixture(autouse=True, scope="session")
def _isolated_llm_cache_root():
    with tempfile.TemporaryDirectory(prefix="bv-test-cache-") as tmp:
        os.environ["BASEVAULT_LLM_CACHE_DIR"] = tmp
        os.environ["BASEVAULT_LLM_CACHE_BYPASS"] = "1"
        yield tmp


# Hermetic vault trackers + vault state dir (live set dbs + published
# per-file/per-set artifacts). A stage-level test without these pins
# would write set dbs and published stages into the developer's real
# ~/.basevault/vault/. Tests that exercise the trackers/dbs
# specifically override per-test with their own tmp_path fixtures.
@pytest.fixture(autouse=True, scope="session")
def _isolated_vault_state():
    with tempfile.TemporaryDirectory(prefix="bv-test-vault-") as tmp:
        os.environ["BASEVAULT_VAULT_DIR"] = os.path.join(tmp, "vault")
        os.environ.setdefault(
            "BASEVAULT_FILES_MANIFEST", os.path.join(tmp, "files-manifest.json")
        )
        os.environ.setdefault(
            "BASEVAULT_JOBS_MANIFEST", os.path.join(tmp, "jobs-manifest.json")
        )
        os.environ.setdefault(
            "BASEVAULT_APP_CONFIG", os.path.join(tmp, "app-config.json")
        )
        yield tmp

# Reset cache hit/miss counters between tests so per-test assertions
# on llm_cache.get_cache_stats() don't see prior tests' totals.
@pytest.fixture(autouse=True)
def _reset_llm_cache_stats():
    try:
        from engine import llm_cache
        llm_cache.reset_cache_stats()
    except ImportError:
        pass
    yield

# Hermetic app config. The pipeline reads ~/.basevault/config.json directly
# via config._read_app_config(); the suite must NOT depend on the developer's
# real, mutable config. A hand-edited stage_models entry (an unregistered
# model id) silently poisoned the whole suite through the per-stage routing
# resolver, and the failure count drifted with whatever model the dev last
# picked in Settings. Pin config reads to a fresh-install default ({}) for
# the session so suite results are machine-independent. Tests that exercise
# specific config monkeypatch _read_app_config themselves — their
# function-scoped patch wins and restores to this hermetic default on teardown.
@pytest.fixture(autouse=True, scope="session")
def _hermetic_app_config():

    def _empty_config():
        return {}

    orig_read = config._read_app_config
    config._read_app_config = _empty_config
    # engine.host binds the name at module import, not per-call, so the
    # llm-side patch doesn't reach it — patch its bound name too.
    try:
        from engine import host as chatbot_sidecar
    except Exception:
        chatbot_sidecar = None
    else:
        chatbot_sidecar._read_app_config = _empty_config

    # `_STAGE_MODEL_MAP` is the per-stage routing map, computed ONCE at llm
    # import from the real config and read per-call thereafter. THIS is what
    # carried the dev's hand-edited `kimi+glm` stage entries into the
    # resolver, KeyError-cascading across the suite. Mutate it IN PLACE (not
    # rebind) to the shipped default: `vision.py` binds the dict object by
    # reference at its own import, so a rebind would desync them; rebuilt from
    # the empty config it resolves to registered models only.
    # (MODE_SPEC — the mode anchor — is left as-is: it reads `tee_model`,
    # which is a registered UI value, never the hand-edited `kimi+glm`.)
    yield
    config._read_app_config = orig_read
    if chatbot_sidecar is not None:
        chatbot_sidecar._read_app_config = orig_read

# Reset cross-test global-state leaks. The module-global llm_log state's
# stage tag and the runner's legacy `_log_file` mirror (plus the runner's
# current-run pointers) are process state; a test that ran a pipeline
# (which opens then closes the run log) or set a stage tag could leave
# them dangling for the next test — a closed log handle made `_log_write`
# raise "I/O operation on closed file", a leaked stage tag broke the
# chatbot stage_scope tests' "starts at None" precondition, and a stale
# current-run pointer would reroute legacy `_log_write` shims at the
# finished run's state. Reset all around every test so order can't
# change the outcome.
@pytest.fixture(autouse=True)
def _reset_runner_globals():
    try:
        from engine import runner
    except Exception:
        runner = None

    def _reset():
        llm_log.set_stage(None)
        if runner is not None:
            runner._log_file = None
            runner._MAIN_RUN_STATE = None
            runner._RUN_TLS.state = None

    _reset()
    yield
    _reset()
