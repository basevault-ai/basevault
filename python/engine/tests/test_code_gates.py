"""Tests for scripts/code_gates.py — the code-correctness gates.

Gates under test:
  (a) listen()-in-useEffect cancelled guard
  (b) no real names / PII in tracked source
  (c) file-reading Tauri commands stay off the main thread

A violating fixture trips it, known-good fixtures stay clean, and the real
tree is clean. The guard module is loaded via sys.path.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_REPO_ROOT / "scripts"))
import code_gates as guards  # noqa: E402  (sys.path injected just above)


# --- Gate (a): listen()-in-useEffect cancelled guard ------------------------

_BAD_LISTEN = '''\
function C() {
  useEffect(() => {
    let unlisten;
    listen("ask-event", (e) => append(e.payload)).then((u) => {
      unlisten = u;
    });
    return () => unlisten?.();
  }, []);
}
'''

_GOOD_CANCELLED = '''\
function C() {
  useEffect(() => {
    let unlisten;
    let cancelled = false;
    listen("ask-event", (e) => append(e.payload)).then((u) => {
      if (cancelled) { u(); return; }
      unlisten = u;
    });
    return () => { cancelled = true; if (unlisten) unlisten(); };
  }, []);
}
'''

_GOOD_LISTEN_MARKER = '''\
function C() {
  useEffect(() => {
    // ci-allow:listen-guard — idempotent boolean setState, benign
    let unlisten;
    listen("open-settings", () => setOpen(true)).then((u) => {
      unlisten = u;
    });
    return () => unlisten?.();
  }, []);
}
'''

# listen() in a useCallback / event handler is not subject to the
# StrictMode mount->cleanup->remount double-invoke — out of the family.
_LISTEN_OUTSIDE_EFFECT = '''\
function C() {
  const download = useCallback(async () => {
    const unlisten = await listen("progress", (e) => setMsg(e.payload));
    await invoke("download");
    unlisten?.();
  }, []);
}
'''


def _run_gate_a(tmp_path, monkeypatch, contents: str, name: str = "Comp.jsx"):
    src = tmp_path / "src"
    src.mkdir()
    (src / name).write_text(contents, encoding="utf-8")
    monkeypatch.setattr(guards, "SRC_DIR", src)
    monkeypatch.setattr(guards, "REPO_ROOT", tmp_path)
    return guards._gate_a_violations()


def test_gate_a_trips_on_uncancelled_listen_in_effect(tmp_path, monkeypatch):
    assert _run_gate_a(tmp_path, monkeypatch, _BAD_LISTEN)


def test_gate_a_clean_with_cancelled_guard(tmp_path, monkeypatch):
    assert _run_gate_a(tmp_path, monkeypatch, _GOOD_CANCELLED) == []


def test_gate_a_clean_with_inline_marker(tmp_path, monkeypatch):
    assert _run_gate_a(tmp_path, monkeypatch, _GOOD_LISTEN_MARKER) == []


def test_gate_a_ignores_listen_outside_useeffect(tmp_path, monkeypatch):
    assert _run_gate_a(tmp_path, monkeypatch, _LISTEN_OUTSIDE_EFFECT) == []


def test_gate_a_skips_test_files(tmp_path, monkeypatch):
    assert _run_gate_a(
        tmp_path, monkeypatch, _BAD_LISTEN, name="Comp.test.jsx"
    ) == []


def test_real_tree_is_clean():
    assert guards._gate_a_violations() == []


# --- Gate (b): no real names / PII in tracked source ------------------------


def _init_repo_with_file(tmp_path, rel: str, body: str) -> Path:
    """A one-commit git repo so `git ls-files` sees the tracked file."""
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.email", "t@e"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.name", "t"], cwd=tmp_path, check=True)
    f = tmp_path / rel
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(body, encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-qm", "x"], cwd=tmp_path, check=True)
    return f


def test_gate_b_flags_name_and_redacts_it(tmp_path, monkeypatch):
    _init_repo_with_file(tmp_path, "notes.md", "hello examplename here\nclean line\n")
    monkeypatch.setattr(guards, "REPO_ROOT", tmp_path)
    hits = guards._name_leak_hits(["examplename"])
    assert hits == ["notes.md:1: forbidden personal name (name-leak gate)"]
    # The report never contains the name itself — safe for public CI logs.
    assert "examplename" not in "".join(hits)


def test_gate_b_clean_tree(tmp_path, monkeypatch):
    _init_repo_with_file(tmp_path, "notes.md", "nothing to see\n")
    monkeypatch.setattr(guards, "REPO_ROOT", tmp_path)
    assert guards._name_leak_hits(["examplename"]) == []


def test_gate_b_no_names_is_noop_outside_ci(monkeypatch):
    monkeypatch.setattr(guards, "_forbidden_names", lambda: [])
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    monkeypatch.delenv("CI", raising=False)
    assert guards._gate_b_violations() == []


def test_gate_b_fails_closed_in_ci_without_list(monkeypatch):
    monkeypatch.setattr(guards, "_forbidden_names", lambda: [])
    monkeypatch.setenv("CI", "true")
    v = guards._gate_b_violations()
    assert len(v) == 1 and "LEAK_GUARD_NAMES" in v[0]


def test_real_tree_has_no_name_leaks():
    # With the maintainer's real list present the tree must be clean; without
    # it the scan is a no-op ([]). Both cases assert []. Hits are redacted, so
    # a failure here points at file:line without echoing the name.
    assert guards._name_leak_hits(guards._forbidden_names()) == []


def test_word_matcher_is_bounded_and_case_insensitive():
    # The one load-bearing property of the matcher: bounded, case-insensitive,
    # no super-string hit, regex-safe. "examplename" is synthetic.
    p = guards._word_bounded("examplename")
    assert p.search("hi examplename!") and p.search("EXAMPLENAME")
    assert not p.search("examplenamex") and not p.search("xexamplename")
    assert guards._word_bounded("a.b").search("a.b")
    assert not guards._word_bounded("a.b").search("axb")


# --- Gate (c): file-reading commands stay off the main thread ---------------

_PLAIN_READER = """\
pub(crate) fn list_runs() -> Vec<serde_json::Value> {
    walk_logs()
}
"""

_SYNC_READER = """\
#[tauri::command]
pub(crate) fn list_runs() -> Vec<serde_json::Value> {
    walk_logs()
}
"""

_GOOD_READ_CMDS = """\
#[tauri::command]
pub(crate) async fn list_runs() -> Result<Vec<Value>, String> {
    off_main(list_runs_on).await
}
"""

_INLINE_READ_MENTIONING_OFF_MAIN = """\
#[tauri::command]
pub(crate) async fn list_runs() -> Result<Vec<Value>, String> {
    // TODO: off_main(list_runs_on).await
    Ok(list_runs_on())
}
"""

_EXTRA_WORK_BESIDE_OFF_MAIN = """\
#[tauri::command]
pub(crate) async fn list_runs() -> Result<Vec<Value>, String> {
    let warm = list_runs_on();
    off_main(move || warm).await
}
"""

_SYNC_READ_CMDS = """\
#[tauri::command]
pub(crate) fn list_runs() -> Vec<Value> {
    off_main(list_runs_on).await
}
"""

_LIB_VIA_READ_CMDS = """\
fn run() {
    builder.invoke_handler(dispatch_guard!(tauri::generate_handler![
        get_config,
        read_cmds::list_runs,
    ]))
}
"""

_LIB_DIRECT = """\
fn run() {
    builder.invoke_handler(dispatch_guard!(tauri::generate_handler![
        get_config,
        list_runs, // registered straight from its module: main thread
    ]))
}
"""


def _run_gate_c(tmp_path, monkeypatch, reader=_PLAIN_READER, read_cmds=_GOOD_READ_CMDS,
                lib=_LIB_VIA_READ_CMDS) -> list[str]:
    src = tmp_path / "src-tauri" / "src"
    src.mkdir(parents=True)
    (src / "runs.rs").write_text(reader, encoding="utf-8")
    (src / "read_cmds.rs").write_text(read_cmds, encoding="utf-8")
    (src / "lib.rs").write_text(lib, encoding="utf-8")
    monkeypatch.setattr(guards, "RUST_SRC_DIR", src)
    monkeypatch.setattr(guards, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(guards, "OFF_MAIN_READS", frozenset({"list_runs"}))
    return guards._gate_c_violations()


def test_gate_c_clean_with_async_off_main_entry_point(tmp_path, monkeypatch):
    assert _run_gate_c(tmp_path, monkeypatch) == []


def test_gate_c_trips_on_sync_command_in_reader_module(tmp_path, monkeypatch):
    v = _run_gate_c(tmp_path, monkeypatch, reader=_SYNC_READER)
    assert len(v) == 1 and v[0].startswith("src-tauri/src/runs.rs:1:")


def test_gate_c_trips_on_moved_command_registered_directly(tmp_path, monkeypatch):
    v = _run_gate_c(tmp_path, monkeypatch, lib=_LIB_DIRECT)
    assert len(v) == 1 and "read_cmds::list_runs" in v[0]


def test_gate_c_trips_on_inline_read_that_only_mentions_off_main(tmp_path, monkeypatch):
    assert _run_gate_c(tmp_path, monkeypatch, read_cmds=_INLINE_READ_MENTIONING_OFF_MAIN)


def test_gate_c_trips_on_work_beside_off_main(tmp_path, monkeypatch):
    assert _run_gate_c(tmp_path, monkeypatch, read_cmds=_EXTRA_WORK_BESIDE_OFF_MAIN)


def test_gate_c_trips_on_sync_entry_point(tmp_path, monkeypatch):
    assert _run_gate_c(tmp_path, monkeypatch, read_cmds=_SYNC_READ_CMDS)


def test_real_tree_serves_reads_off_the_main_thread():
    assert guards._gate_c_violations() == []
