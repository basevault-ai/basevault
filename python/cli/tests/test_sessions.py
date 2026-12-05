"""Session mint/resolve/env contract: dir skeleton, collision-free
short ids, config seeding minus content keys, and the override set
(jobs records root deliberately absent)."""
from __future__ import annotations

import json

import pytest

from cli import sessions


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    return tmp_path


def test_create_builds_root_mirror(tmp_path):
    (tmp_path / ".basevault").mkdir()
    (tmp_path / ".basevault" / "config.json").write_text(json.dumps({
        "mode": "tee", "subject": "Ada",
        "sets": {"vault": ["/x.md"]}, "inputs": ["/x.md"],
        "run_aliases": {"a": "b"}}), encoding="utf-8")
    full_id, d = sessions.create()
    assert d == sessions.sessions_root() / full_id
    assert (d / "vault").is_dir()
    assert (d / "jobs").is_dir()
    cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
    assert cfg["mode"] == "tee" and cfg["subject"] == "Ada"
    # prod-content keys never carry into a fresh (empty) session
    assert "sets" not in cfg and "inputs" not in cfg \
        and "run_aliases" not in cfg


def test_create_without_prod_config(tmp_path):
    full_id, d = sessions.create()
    assert json.loads((d / "config.json").read_text(encoding="utf-8")) == {}


def test_resolve_by_short_and_full_id():
    full_id, d = sessions.create()
    assert sessions.resolve(full_id) == d
    assert sessions.resolve(full_id[-4:]) == d
    assert sessions.resolve("zzzz") is None
    assert sessions.resolve("") is None


def test_mint_skips_taken_short_ids(monkeypatch):
    sessions.sessions_root().mkdir(parents=True)
    ids = iter([("aaaa", "2026-01-01T00-00-00Z-aaaa"),
                ("bbbb", "2026-01-01T00-00-01Z-bbbb")])
    monkeypatch.setattr("engine.common.utils.new_id", lambda: next(ids))
    (sessions.sessions_root() / "2026-01-01T00-00-00Z-aaaa").mkdir()
    full_id, _ = sessions.create()
    assert full_id.endswith("bbbb")


def test_env_overrides_scope_every_store(tmp_path):
    d = tmp_path / "s"
    env = sessions.env_overrides(d)
    for var in ("BASEVAULT_VAULT_DIR", "BASEVAULT_VAULT_ROOT",
                "BASEVAULT_JOBS_ROOT", "BASEVAULT_APP_CONFIG",
                "BASEVAULT_JOBS_MANIFEST", "BASEVAULT_FILES_MANIFEST",
                "BASEVAULT_CHATS_ROOT", "BASEVAULT_LLM_CACHE_DIR",
                "BASEVAULT_SHAREABLE_ROOT", "BASEVAULT_SESSION_DIR",
                "BASEVAULT_CLI_HISTORY"):
        assert env[var].startswith(str(d)), var


def test_activate_exports(tmp_path, monkeypatch):
    for var in sessions.env_overrides(tmp_path / "s"):
        monkeypatch.delenv(var, raising=False)
    sessions.activate(tmp_path / "s")
    import os
    assert os.environ["BASEVAULT_VAULT_DIR"] == str(tmp_path / "s" / "vault")


def test_list_sessions():
    assert sessions.list_sessions() == []
    full_id, d = sessions.create()
    assert sessions.list_sessions() == [(full_id, d)]


def test_create_named_uses_the_given_id():
    full_id, d = sessions.create(name="my-test-run")
    assert full_id == "my-test-run"
    assert d == sessions.sessions_root() / "my-test-run"
    assert (d / "vault").is_dir()
    assert sessions.resolve("my-test-run") == d


def test_create_named_rejects_path_shaped_names(tmp_path):
    # create() is the named-session API; a traversal-shaped name must raise
    # and never write outside the sessions root.
    sessions.sessions_root().mkdir(parents=True)
    for evil in ("../outside", "a/b", "..", "/etc", "has space", "a.b"):
        with pytest.raises(ValueError):
            sessions.create(name=evil)
    assert list(sessions.sessions_root().iterdir()) == []
    assert not (tmp_path / "outside").exists()


def test_sessions_root_env_override(tmp_path, monkeypatch):
    root = tmp_path / "eval-run" / "session"
    monkeypatch.setenv("BASEVAULT_CLI_SESSIONS_ROOT", str(root))
    assert sessions.sessions_root() == root
    _full, d = sessions.create(name="barbellion")
    assert d == root / "barbellion"
    assert (d / "vault").is_dir()
    assert sessions.resolve("barbellion") == d


def test_valid_id():
    assert sessions.valid_id("mytest") and sessions.valid_id("a-b-1")
    for bad in ("", "a/b", "..", "a b", "a.b", "~"):
        assert not sessions.valid_id(bad), bad


def test_resolve_rejects_path_shaped_ids():
    # A traversal-shaped "id" must never escape the sessions root and
    # bind another dir (e.g. `--session ..` = the real ~/.basevault).
    sessions.sessions_root().mkdir(parents=True)
    for evil in ("..", "../anything", ".", "a/b", "/etc", "~", "*",
                 "..\\win", "2026-01-01T00-00-00Z-aaaa/.."):
        assert sessions.resolve(evil) is None, evil
