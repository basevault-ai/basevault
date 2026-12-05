"""Frontend dispatch: argv → verb calls, agent stamp, unknown verbs."""
from __future__ import annotations

import os

import pytest

from cli import main as cli_main
from cli import verbs


def test_status_dispatch_and_agent_stamp(monkeypatch):
    monkeypatch.delenv("BASEVAULT_AGENT", raising=False)
    called = []
    monkeypatch.setattr(verbs, "status", lambda: called.append(True) or 0)
    assert cli_main.main(["status"]) == 0
    assert called == [True]
    assert os.environ["BASEVAULT_AGENT"] == "app"


def test_agent_override_respected(monkeypatch):
    monkeypatch.setenv("BASEVAULT_AGENT", "experiment")
    monkeypatch.setattr(verbs, "status", lambda: 0)
    cli_main.main(["status"])
    assert os.environ["BASEVAULT_AGENT"] == "experiment"


def test_load_dispatch_forwards_flags(monkeypatch):
    seen = {}

    def fake_load(paths, mode=None, subject=None):
        seen.update(paths=paths, mode=mode, subject=subject)
        return 0

    monkeypatch.setattr(verbs, "load", fake_load)
    assert cli_main.main(
        ["--mode", "local", "--subject", "Ada", "load", "a.md", "b.md"]) == 0
    assert seen == {"paths": ["a.md", "b.md"], "mode": "local",
                    "subject": "Ada"}


def test_reload_dispatch_forwards_flags(monkeypatch):
    seen = {}

    def fake_reload(file_ref, source, mode=None, subject=None):
        seen.update(file_ref=file_ref, source=source, mode=mode,
                    subject=subject)
        return 0

    monkeypatch.setattr(verbs, "reload_from", fake_reload)
    assert cli_main.main(
        ["--mode", "tee", "reload", "work/f1.txt", "--from", "v2.txt"]) == 0
    assert seen == {"file_ref": "work/f1.txt", "source": "v2.txt",
                    "mode": "tee", "subject": None}


def test_reload_requires_from(capsys):
    with pytest.raises(SystemExit):
        cli_main.main(["reload", "work/f1.txt"])
    assert "--from" in capsys.readouterr().err


def test_wait_dispatch_forwards_flags(monkeypatch):
    seen = {}
    monkeypatch.setattr(
        verbs, "wait",
        lambda mode=None, subject=None: seen.update(mode=mode) or 0)
    assert cli_main.main(["--mode", "local", "wait"]) == 0
    assert seen == {"mode": "local"}


def test_unknown_verb_rejected(capsys):
    with pytest.raises(SystemExit):
        cli_main.main(["frobnicate"])
    assert "invalid choice" in capsys.readouterr().err


def test_new_mints_and_binds_session(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("HOME", str(tmp_path))
    seen = {}
    monkeypatch.setattr(
        verbs, "status",
        lambda: seen.update(vault=os.environ["BASEVAULT_VAULT_DIR"]) or 0)
    assert cli_main.main(["--new", "status"]) == 0
    out = capsys.readouterr().out
    full_id = out.splitlines()[0].split("] ")[1].strip()
    assert (tmp_path / ".basevault" / "cli-sessions" / full_id
            / "vault").is_dir()
    # the one-shot ran INSIDE the freshly-minted session
    assert seen["vault"].endswith(f"cli-sessions/{full_id}/vault")


def test_new_and_session_mutually_exclusive(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("HOME", str(tmp_path))
    import pytest as _pytest
    with _pytest.raises(SystemExit):
        cli_main.main(["--new", "--session", "abcd", "status"])
    assert "not allowed with" in capsys.readouterr().err


def test_session_flag_activates_roots(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    from cli import sessions
    full_id, d = sessions.create()
    seen = {}
    monkeypatch.setattr(
        verbs, "status",
        lambda: seen.update(vault=os.environ["BASEVAULT_VAULT_DIR"]) or 0)
    assert cli_main.main(["--session", full_id[-4:], "status"]) == 0
    assert seen["vault"] == str(d / "vault")


def test_unknown_session_name_is_created(tmp_path, monkeypatch, capsys):
    # A non-existing (but valid) name mints a session under that name so it
    # can be addressed by a meaningful/test name.
    monkeypatch.setenv("HOME", str(tmp_path))
    seen = {}
    monkeypatch.setattr(
        verbs, "status",
        lambda: seen.update(vault=os.environ["BASEVAULT_VAULT_DIR"]) or 0)
    assert cli_main.main(["--session", "mytest", "status"]) == 0
    assert (tmp_path / ".basevault" / "cli-sessions" / "mytest"
            / "vault").is_dir()
    assert seen["vault"].endswith("cli-sessions/mytest/vault")
    # binding again re-attaches to the same named session (no second mint)
    assert cli_main.main(["--session", "mytest", "status"]) == 0


def test_invalid_session_name_errors(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("HOME", str(tmp_path))
    assert cli_main.main(["--session", "bad/name", "status"]) == 2
    assert "not a valid session name" in capsys.readouterr().err
