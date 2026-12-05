"""Hermetic store roots for every CLI test: nothing may read or write
the developer's real ~/.basevault. Function-scoped (unlike the engine
suite's session-scoped pins) so per-test tmp dirs stay independent."""
from __future__ import annotations

import os

import pytest


# sessions.activate() mutates os.environ raw (by design — it IS the
# production mechanism). Snapshot + full restore around every CLI test
# so an activation can never leak into other tests — including suites
# in OTHER packages that run later in the same process.
@pytest.fixture(autouse=True)
def _env_snapshot():
    saved = os.environ.copy()
    yield
    os.environ.clear()
    os.environ.update(saved)


@pytest.fixture(autouse=True)
def _isolated_stores(tmp_path, monkeypatch):
    monkeypatch.setenv("BASEVAULT_AGENT", "app")
    monkeypatch.setenv("BASEVAULT_VAULT_DIR", str(tmp_path / "vault"))
    monkeypatch.setenv("BASEVAULT_JOBS_ROOT", str(tmp_path / "jobs"))
    monkeypatch.setenv("BASEVAULT_APP_CONFIG", str(tmp_path / "config.json"))
    monkeypatch.setenv("BASEVAULT_JOBS_MANIFEST",
                       str(tmp_path / "jobs-manifest.json"))
    monkeypatch.setenv("BASEVAULT_FILES_MANIFEST",
                       str(tmp_path / "files-manifest.json"))
    # agent=app resolves any unset root to the real folder, so these two
    # are pinned too.
    monkeypatch.setenv("BASEVAULT_SHAREABLE_ROOT", str(tmp_path / "shareable"))
    monkeypatch.setenv("BASEVAULT_SESSIONS_ROOT", str(tmp_path / "sessions"))
    # sessions.activate() exports raw (by design — production path);
    # clear the vars the lines above don't re-pin so one test's
    # activation can't leak into the next.
    for var in ("BASEVAULT_VAULT_ROOT", "BASEVAULT_CHATS_ROOT",
                "BASEVAULT_LLM_CACHE_DIR",
                "BASEVAULT_SESSION_DIR", "BASEVAULT_CLI_HISTORY"):
        monkeypatch.delenv(var, raising=False)
    yield tmp_path


# The ready check spawns a real runner subprocess; unit tests never
# want that. Consolidation-specific tests override with their own list.
@pytest.fixture(autouse=True)
def _no_ready_sets(monkeypatch):
    from cli import verbs
    monkeypatch.setattr(verbs, "_ready_sets", lambda: [])
