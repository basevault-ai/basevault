"""REPL loop contracts: exit pauses this REPL's own in-flight loads
(scoped by pid — app-owned jobs untouched), and slash commands parse
quoted paths whole."""
from __future__ import annotations

import pytest

from cli import repl, verbs


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    return tmp_path


class _FakeProc:
    def __init__(self, pid, alive=True):
        self.pid = pid
        self._alive = alive

    def poll(self):
        return None if self._alive else 0


def _run_lines(monkeypatch, lines):
    """Drive run_repl with a scripted input stream ending in EOF."""
    it = iter(lines)

    def fake_input(prompt=""):
        try:
            return next(it)
        except StopIteration:
            raise EOFError

    monkeypatch.setattr("builtins.input", fake_input)


class TestExitWithInflightLoad:
    def _drive(self, monkeypatch, proc):
        """/load then EOF, with the EOF gated on the load thread having
        registered its child — deterministic despite the background
        thread."""
        import threading
        registered = threading.Event()

        def fake_load(paths, mode=None, subject=None, procs=None):
            procs.append(proc)
            registered.set()
            return 0

        paused = []
        monkeypatch.setattr(verbs, "load", fake_load)
        monkeypatch.setattr(
            verbs, "pause_pids", lambda pids: paused.append(pids) or 0)
        sent = iter(["/load a.md"])

        def fake_input(prompt=""):
            try:
                return next(sent)
            except StopIteration:
                assert registered.wait(timeout=5)
                raise EOFError

        monkeypatch.setattr("builtins.input", fake_input)
        assert repl.run_repl() == 0
        return paused

    def test_exit_pauses_own_children_only(self, monkeypatch):
        paused = self._drive(monkeypatch, _FakeProc(pid=4242))
        assert paused == [{4242}]  # scoped to the REPL's own child

    def test_exit_with_finished_load_pauses_nothing(self, monkeypatch):
        paused = self._drive(monkeypatch, _FakeProc(pid=4243, alive=False))
        assert paused == []


class TestQuotedPaths:
    def test_load_quoted_path_stays_whole(self, monkeypatch):
        seen = []
        monkeypatch.setattr(
            verbs, "load",
            lambda paths, mode=None, subject=None, procs=None:
                seen.append(paths) or 0)
        _run_lines(monkeypatch, ['/load "My Notes 2026.md"', "/exit"])
        repl.run_repl()
        assert seen == [["My Notes 2026.md"]]

    def test_delete_quoted_path(self, monkeypatch):
        seen = []
        monkeypatch.setattr(
            verbs, "delete", lambda ref: seen.append(ref) or 0)
        _run_lines(monkeypatch, ['/delete "My Notes 2026.md"', "/exit"])
        repl.run_repl()
        assert seen == ["My Notes 2026.md"]

    def test_unbalanced_quote_reports_not_crashes(self, monkeypatch,
                                                  capsys):
        _run_lines(monkeypatch, ['/load "broken.md', "/exit"])
        assert repl.run_repl() == 0
        assert "parse error" in capsys.readouterr().out


class TestPromptReader:
    def test_non_tty_falls_back_to_plain_input(self, monkeypatch):
        # pytest's stdin is not a tty — the pinned-prompt reader must
        # decline so piped/agent use gets the plain-input path.
        assert repl._make_prompt_reader([]) is None


class TestSessionCommand:
    def test_prints_bound_session(self, monkeypatch, capsys, tmp_path):
        d = tmp_path / "2026-01-01T00-00-00Z-abcd"
        _run_lines(monkeypatch, ["/session", "/exit"])
        assert repl.run_repl(session_dir=d) == 0
        out = capsys.readouterr().out
        assert "session abcd" in out
        assert str(d) in out

    def test_prints_prod_when_unbound(self, monkeypatch, capsys):
        _run_lines(monkeypatch, ["/session", "/exit"])
        assert repl.run_repl() == 0
        assert "prod — the primary vault" in capsys.readouterr().out
