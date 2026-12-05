"""cli-history.json round-trip: append, cap, corrupt-file tolerance."""
from __future__ import annotations


import pytest

from cli import repl


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    return tmp_path


def test_round_trip(tmp_path):
    items = repl._load_history()
    assert items == []
    repl._append_history(items, "/status")
    repl._append_history(items, "hello vault")
    loaded = repl._load_history()
    assert [it["input"] for it in loaded] == ["/status", "hello vault"]
    assert all("ts" in it for it in loaded)
    assert (tmp_path / ".basevault" / "cli-history.json").exists()


def test_cap_keeps_most_recent(monkeypatch):
    monkeypatch.setattr(repl, "_HISTORY_LIMIT", 3)
    items: list[dict] = []
    for i in range(5):
        repl._append_history(items, f"line-{i}")
    assert [it["input"] for it in repl._load_history()] == \
        ["line-2", "line-3", "line-4"]


def test_corrupt_file_tolerated(tmp_path):
    path = tmp_path / ".basevault" / "cli-history.json"
    path.parent.mkdir(parents=True)
    path.write_text("{not json", encoding="utf-8")
    assert repl._load_history() == []
    repl._append_history([], "recovers")
    assert [it["input"] for it in repl._load_history()] == ["recovers"]


def test_history_path_honors_session_override(tmp_path, monkeypatch):
    monkeypatch.setenv("BASEVAULT_CLI_HISTORY",
                       str(tmp_path / "s" / "cli-history.json"))
    repl._append_history([], "in-session")
    assert [it["input"] for it in repl._load_history()] == ["in-session"]
    assert (tmp_path / "s" / "cli-history.json").exists()
