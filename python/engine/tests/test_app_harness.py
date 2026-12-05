"""Tests for scripts/app_harness.py — the guard rails that matter because the
harness drives the app against the user's REAL data folder:

  * the write guard is proven at start, and the run refuses otherwise
    (fail closed); plus a reproduction of why a page-side guard can't work
    on the pinned Tauri;
  * the single harness slot is reserved atomically;
  * stop only ever signals processes whose recorded identity still matches;
  * run folders can't be redirected out of the local-only data dir.

The dispatch-level guard itself is tested in Rust (src-tauri/src/ui_driver.rs).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import socket
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_REPO_ROOT / "scripts"))
import app_harness as ah  # noqa: E402  (sys.path injected just above)


@pytest.fixture
def state_dir(tmp_path, monkeypatch):
    # Short path: unix socket paths are length-capped.
    d = Path(f"/tmp/bvh-test-{os.getpid()}-{time.monotonic_ns() % 100000}")
    monkeypatch.setattr(ah, "STATE_DIR", d)
    monkeypatch.setattr(ah, "SESSION_FILE", d / "session.json")
    monkeypatch.setattr(ah, "SLOT_LOCK", d / "slot.lock")
    monkeypatch.setattr(ah, "live_app_processes", lambda exclude=(): [])
    monkeypatch.setattr(ah, "port_listeners", lambda port: [])
    yield d
    shutil.rmtree(d, ignore_errors=True)


def _sleeper():
    return subprocess.Popen(["sleep", "60"], start_new_session=True)


def _state(**kw):
    s = {"worktree": "wt", "run_dir": "/nonexistent", "allow": [], "socket": "/nonexistent.sock",
         "token": "t" * 32, "launcher_pid": None, "procs": {}}
    s.update(kw)
    return s


# --- the write guard is proven, or the run refuses ---------------------------

def _prove_with(monkeypatch, eval_reply, allow=()):
    h = ah.Harness(_state(allow=sorted(allow)))

    def fake_request(req, timeout=40):
        if req["op"] == "arm":
            return {"armed": True, "allow": sorted(allow)}
        if req["op"] == "probe":
            return eval_reply
        return []

    monkeypatch.setattr(h, "request", fake_request)
    h._arm_and_prove_guard()


@pytest.mark.parametrize("reply", [
    {"reached": True},                                        # probe went through: no guard at all
    {"error": "command ui_driver_guard_probe not found"},     # guard not on the dispatch path
    {"error": "TypeError: window.__TAURI_INTERNALS__ is undefined"},
    None,
])
def test_start_refuses_when_the_guard_cannot_be_proven(monkeypatch, reply):
    with pytest.raises(ah.HarnessError, match="refusing to run"):
        _prove_with(monkeypatch, reply)


def test_start_proceeds_only_on_the_guards_own_denial(monkeypatch):
    _prove_with(monkeypatch, {"error": f"{ah.DENIED}: {ah.GUARD_PROBE} (probe writes not allowed)"})


def test_guard_armed_with_the_wrong_classes_refuses(monkeypatch):
    h = ah.Harness(_state(allow=["chat"]))
    monkeypatch.setattr(h, "request", lambda req, timeout=40: {"armed": True, "allow": ["chat", "files"]})
    with pytest.raises(ah.HarnessError, match="asked for"):
        h._arm_and_prove_guard()


def test_page_side_invoke_wrapping_silently_fails_on_pinned_tauri():
    """The original defect, reproduced: Tauri defines
    `__TAURI_INTERNALS__.invoke` non-writable, so assigning a wrapper is a
    silent no-op and every write would have gone straight through. This is
    why the guard now lives in the app's command dispatch."""
    lock = (_REPO_ROOT / "src-tauri" / "Cargo.lock").read_text()
    version = re.search(r'name = "tauri"\nversion = "([^"]+)"', lock).group(1)
    reg = Path.home() / ".cargo" / "registry" / "src"
    cores = list(reg.glob(f"*/tauri-{version}/scripts/core.js")) if reg.exists() else []
    if not cores or not shutil.which("node"):
        pytest.skip("pinned tauri core.js or node not available")
    core = cores[0].read_text().replace("__TEMPLATE_os_name__", '"macos"').replace(
        "__TEMPLATE_protocol_scheme__", '"https"')
    js = textwrap.dedent("""
        const vm = require("vm");
        const window = { __TAURI_INTERNALS__: {}, crypto: require("crypto").webcrypto };
        window.window = window;
        const ctx = vm.createContext({ window, Object, Map, Uint32Array, Promise, setTimeout });
        vm.runInContext(process.argv[1], ctx);
        const before = window.__TAURI_INTERNALS__.invoke;
        // The previous harness guard, in essence (sloppy mode, like a page script):
        vm.runInContext("window.__TAURI_INTERNALS__.invoke = function () { throw 'blocked'; };", ctx);
        console.log(JSON.stringify({ replaced: window.__TAURI_INTERNALS__.invoke !== before,
                                     present: typeof before === "function" }));
    """)
    out = subprocess.run(["node", "-e", js, core], capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr
    assert json.loads(out.stdout) == {"replaced": False, "present": True}


def test_constants_match_the_driver():
    rs = (_REPO_ROOT / "src-tauri" / "src" / "ui_driver.rs").read_text()
    for name, value in (("MARKER", ah.MARKER), ("DENIED", ah.DENIED), ("GUARD_PROBE", ah.GUARD_PROBE),
                        ("PERSON_ONLY", ah.PERSON_ONLY)):
        assert f'const {name}: &str = "{value}";' in rs, name


# --- one slot, reserved atomically ------------------------------------------

def test_concurrent_starts_reserve_exactly_one_slot(state_dir):
    child = textwrap.dedent(f"""
        import sys, time
        sys.path.insert(0, {str(_REPO_ROOT / 'scripts')!r})
        import app_harness as ah
        from pathlib import Path
        d = Path({str(state_dir)!r})
        ah.STATE_DIR, ah.SESSION_FILE, ah.SLOT_LOCK = d, d / "session.json", d / "slot.lock"
        ah.live_app_processes = lambda exclude=(): []
        ah.port_listeners = lambda port: []
        try:
            ah.reserve_slot({{"worktree": sys.argv[1], "procs": {{}}, "token": sys.argv[1]}})
            print("WON", flush=True)
            time.sleep(3)  # hold the slot: the reserving process is alive
        except ah.HarnessError:
            print("LOST", flush=True)
    """)
    procs = [subprocess.Popen([sys.executable, "-c", child, f"w{i}"], stdout=subprocess.PIPE, text=True)
             for i in range(4)]
    results = sorted(p.communicate(timeout=30)[0].strip() for p in procs)
    assert results == ["LOST", "LOST", "LOST", "WON"]


def test_stale_session_with_a_recycled_pid_is_cleared_and_never_signalled(state_dir, tmp_path):
    bystander = _sleeper()  # a live process that merely reuses a recorded pid
    try:
        stale = _state(run_dir=str(tmp_path), launcher_pid=bystander.pid, reserver_pid=bystander.pid,
                       reserver_ident="Mon Jan  1 00:00:00 2001",
                       procs={str(bystander.pid): "Mon Jan  1 00:00:00 2001"})
        state_dir.mkdir(mode=0o700)
        ah.SESSION_FILE.write_text(json.dumps(stale))
        ah.Harness(stale).stop(log=lambda *_: None)
        assert bystander.poll() is None, "stop signalled a process it did not launch"
        ah.reserve_slot(_state(token="new"))  # the stale session no longer blocks
        assert json.loads(ah.SESSION_FILE.read_text())["token"] == "new"
    finally:
        bystander.kill()
        bystander.wait()


def test_live_session_blocks_a_second_start(state_dir):
    ah.reserve_slot(_state(token="first"))  # this test process is the live reserver
    with pytest.raises(ah.HarnessError, match="already running"):
        ah.reserve_slot(_state(token="second"))


def test_stop_terminates_only_identity_matched_processes(state_dir, tmp_path, monkeypatch):
    ours, bystander = _sleeper(), _sleeper()
    try:
        st = _state(run_dir=str(tmp_path), launcher_pid=ours.pid,
                    procs={str(ours.pid): ah.identity(ours.pid),
                           str(bystander.pid): "Mon Jan  1 00:00:00 2001"})
        h = ah.Harness(st)
        monkeypatch.setattr(ah, "QUIT_WAIT", 0.5)
        monkeypatch.setattr(h, "request", lambda *a, **k: (_ for _ in ()).throw(OSError("no driver")))
        t0 = time.time()
        # No driver answers, so only --force may quit; it must still signal
        # only the identity-matched process.
        h.stop(log=lambda *_: None, force=True)
        assert ours.wait(timeout=5) is not None
        assert bystander.poll() is None
        assert time.time() - t0 < 60
    finally:
        for p in (ours, bystander):
            if p.poll() is None:
                p.kill()
                p.wait()


def test_identity_treats_a_reaped_child_as_gone():
    p = subprocess.Popen(["true"])
    deadline = time.time() + 5
    while ah.identity(p.pid) is not None and time.time() < deadline:
        time.sleep(0.05)
    assert ah.identity(p.pid) is None  # exited child is reaped, not reported alive as a zombie


# --- run folders stay inside the local-only data dir -------------------------

def test_run_dir_refuses_a_symlinked_component(tmp_path):
    base, elsewhere = tmp_path / "data", tmp_path / "elsewhere"
    base.mkdir()
    elsewhere.mkdir()
    (base / "harness-runs").symlink_to(elsewhere)
    with pytest.raises(ah.HarnessError, match="not a plain directory"):
        ah.make_run_dir(base)
    assert list(elsewhere.iterdir()) == []


def test_open_new_never_follows_or_overwrites(tmp_path):
    target = tmp_path / "victim"
    target.write_text("keep")
    link = tmp_path / "report.json"
    link.symlink_to(target)
    with pytest.raises(OSError):
        ah.open_new(link)
    with pytest.raises(FileExistsError):
        ah.open_new(target)
    assert target.read_text() == "keep"


# --- start/stop transitions are serialized --------------------------------

def test_stop_refuses_while_another_start_is_still_preparing(state_dir):
    child = textwrap.dedent(f"""
        import sys, time
        sys.path.insert(0, {str(_REPO_ROOT / 'scripts')!r})
        import app_harness as ah
        from pathlib import Path
        d = Path({str(state_dir)!r})
        ah.STATE_DIR, ah.SESSION_FILE, ah.SLOT_LOCK = d, d / "session.json", d / "slot.lock"
        ah.live_app_processes = lambda exclude=(): []
        ah.port_listeners = lambda port: []
        ah.reserve_slot({{"worktree": "w", "procs": {{}}, "token": "preparing", "run_dir": None}})
        print("RESERVED", flush=True)
        time.sleep(4)  # "running prerequisites": reserved, nothing launched
    """)
    p = subprocess.Popen([sys.executable, "-c", child], stdout=subprocess.PIPE, text=True)
    try:
        assert p.stdout.readline().strip() == "RESERVED"
        with pytest.raises(ah.HarnessError, match="start is still in progress"):
            ah.Harness.attach().stop(log=lambda *_: None)
        assert json.loads(ah.SESSION_FILE.read_text())["token"] == "preparing"  # slot NOT released
    finally:
        p.wait(timeout=30)


def test_start_never_launches_after_its_slot_was_released(state_dir, monkeypatch):
    def must_not_spawn(*a, **k):
        raise AssertionError("spawned after losing the slot")
    monkeypatch.setattr(ah.subprocess, "Popen", must_not_spawn)
    h = ah.Harness(_state(token="mine"))
    state_dir.mkdir(mode=0o700)
    # released (no session file):
    with pytest.raises(ah.HarnessError, match="nothing was launched"):
        h._claim_and_launch({}, None)
    # another session took the slot:
    ah.SESSION_FILE.write_text(json.dumps(_state(token="someone-else", phase="starting")))
    with pytest.raises(ah.HarnessError, match="nothing was launched"):
        h._claim_and_launch({}, None)
    # a stop was requested for ours:
    ah.SESSION_FILE.write_text(json.dumps(_state(token="mine", phase="stopping")))
    with pytest.raises(ah.HarnessError, match="nothing was launched"):
        h._claim_and_launch({}, None)


def test_owner_aborts_when_ownership_is_lost(state_dir):
    state_dir.mkdir(mode=0o700)
    ah.SESSION_FILE.write_text(json.dumps(_state(token="someone-else")))
    with pytest.raises(ah.HarnessError, match="lost ownership"):
        ah.Harness(_state(token="mine"))._update({"procs": {}})
    assert json.loads(ah.SESSION_FILE.read_text())["token"] == "someone-else"
    ah.SESSION_FILE.write_text(json.dumps(_state(token="mine", phase="stopping")))
    with pytest.raises(ah.HarnessError, match="stop was requested"):
        ah.Harness(_state(token="mine", phase="running"))._update({"procs": {}})


# --- --home fixtures must be isolated -------------------------------------

def _fixture(tmp_path, cfg=None):
    home = tmp_path / "fixture"
    (home / ".basevault").mkdir(parents=True)
    if cfg is not None:
        (home / ".basevault" / "config.json").write_text(json.dumps(cfg))
    outside = tmp_path / "outside-store"
    outside.mkdir()
    (outside / "SENTINEL").write_text("must stay untouched")
    return home, outside


def test_fixture_whose_config_points_at_an_outside_vault_is_refused_before_launch(tmp_path, monkeypatch):
    home, outside = _fixture(tmp_path)
    (home / ".basevault" / "config.json").write_text(json.dumps({"obsidian_vault_path": str(outside)}))
    monkeypatch.setattr(ah.subprocess, "Popen", lambda *a, **k: (_ for _ in ()).throw(AssertionError("spawned")))
    monkeypatch.setattr(ah, "reserve_slot", lambda st: (_ for _ in ()).throw(AssertionError("reserved")))
    with pytest.raises(ah.HarnessError, match="points outside the fixture"):
        ah.Harness.start(home=str(home), log=lambda *_: None)
    assert sorted(p.name for p in outside.iterdir()) == ["SENTINEL"]


def test_fixture_with_a_symlinked_store_is_refused(tmp_path):
    home, outside = _fixture(tmp_path)
    shutil.rmtree(home / ".basevault")
    (home / ".basevault").symlink_to(outside)
    with pytest.raises(ah.HarnessError, match="symlink"):
        ah.validate_fixture_home(home, Path.home())


@pytest.mark.parametrize("cfg", [{"export_dir": "/"}, {"obsidian_vault_path": "relative/vault"}])
def test_fixture_write_targets_must_be_absolute_and_inside(tmp_path, cfg):
    home, _ = _fixture(tmp_path, cfg)
    with pytest.raises(ah.HarnessError, match="not isolated"):
        ah.validate_fixture_home(home, Path.home())


def test_clean_fixture_passes_and_the_real_home_is_never_a_fixture(tmp_path):
    home, _ = _fixture(tmp_path, {"obsidian_vault_path": str(tmp_path / "fixture" / "Documents" / "BaseVault")})
    ah.validate_fixture_home(home, Path.home())
    with pytest.raises(ah.HarnessError, match="real home"):
        ah.validate_fixture_home(Path.home(), Path.home())


def test_launch_env_drops_inherited_store_overrides(monkeypatch):
    monkeypatch.setenv("BASEVAULT_VAULT_ROOT", "/somewhere/else")
    monkeypatch.setenv("BASEVAULT_APP_CONFIG", "/x.json")
    env = ah.launch_env({"BASEVAULT_UI_DRIVER_TOKEN": "t"})
    assert "BASEVAULT_VAULT_ROOT" not in env and "BASEVAULT_APP_CONFIG" not in env
    assert env["BASEVAULT_UI_DRIVER_TOKEN"] == "t" and env.get("PATH")


def test_the_harness_supplies_no_code_to_the_page():
    src = (_REPO_ROOT / "scripts" / "app_harness.py").read_text()
    assert '"op": "eval"' not in src and "'op': 'eval'" not in src
    rs = (_REPO_ROOT / "src-tauri" / "src" / "ui_driver.rs").read_text()
    assert '"eval" =>' not in rs


# --- an explicit --home is always validated -------------------------------

@pytest.mark.parametrize("alias", [False, True])
def test_explicit_home_that_is_the_real_home_is_refused_by_start(tmp_path, monkeypatch, alias):
    home = Path.home()
    if alias:
        link = tmp_path / "looks-like-a-fixture"
        link.symlink_to(home)
        home = link
    monkeypatch.setattr(ah, "reserve_slot", lambda *a, **k: (_ for _ in ()).throw(AssertionError("reserved")))
    monkeypatch.setattr(ah.subprocess, "Popen", lambda *a, **k: (_ for _ in ()).throw(AssertionError("spawned")))
    with pytest.raises(ah.HarnessError, match="real home"):
        ah.Harness.start(home=str(home), log=lambda *_: None)


# --- scenario assertions are bound to the fresh turn ---------------------

sys.path.insert(0, str(_REPO_ROOT / "scripts" / "harness_scenarios"))
import common as scenario  # noqa: E402  (sys.path injected just above)


class _FakePage:
    """Answers the harness's fixed reads from a list of turns."""

    def __init__(self, turns):
        self.turns = turns

    def _turn(self, selector):
        m = re.search(r'data-turn-id="([^"]+)"', selector)
        return next((t for t in self.turns if m and t["id"] == m.group(1)), None)

    def attrs(self, selector, name):
        return [t["id"] for t in self.turns]

    def texts(self, selector):
        t = self._turn(selector)
        if t is None:
            return []
        if 'chatbot-helper-q"' in selector:
            return [t["q"]]
        return [t["a"]] if t.get("a") else []

    def count(self, selector):
        if "chatbot-helper-stop" in selector:
            return 0
        t = self._turn(selector)
        return int(bool(t and t.get("dispatched")))

    def text(self, selector):
        t = self._turn(selector)
        return t.get("error") if t else None

    def wait_for(self, check, what, timeout=30):
        v = check()
        if not v:
            raise ah.WaitTimeout(f"timed out waiting for {what}")
        return v


_Q = "What did Dana Whitfield ask Northwind Logistics for?"
_OLD_OK = {"id": "t1", "q": _Q, "a": "A revised quote.", "dispatched": True}


def test_a_previous_runs_identical_turn_does_not_pass():
    page = _FakePage([_OLD_OK])  # the send produced no new turn
    with pytest.raises(ah.WaitTimeout, match="new conversation turn"):
        scenario.assert_question_sent(page, _Q, True, before=["t1"])


def test_an_older_error_does_not_fail_a_good_new_answer():
    old_err = {"id": "t1", "q": "earlier", "a": "", "error": "model unavailable", "dispatched": True}
    new_ok = {"id": "t2", "q": _Q, "a": "A revised quote.", "dispatched": True}
    page = _FakePage([old_err, new_ok])
    assert scenario.assert_question_sent(page, _Q, True, before=["t1"]) == "t2"


def test_an_error_in_the_new_turn_fails():
    page = _FakePage([_OLD_OK, {"id": "t2", "q": _Q, "a": "partial", "error": "model unavailable", "dispatched": True}])
    with pytest.raises(ah.HarnessError, match="new turn shows an error"):
        scenario.assert_question_sent(page, _Q, True, before=["t1"])


def test_the_new_turn_must_hold_this_question():
    page = _FakePage([_OLD_OK, {"id": "t2", "q": "something else", "a": "x", "dispatched": True}])
    with pytest.raises(ah.HarnessError, match="new turn asks"):
        scenario.assert_question_sent(page, _Q, False, before=["t1"])


# --- stop: fenced, quits only when the app confirms it is idle ----------

def _ledger(home, rows):
    d = home / ".basevault"
    d.mkdir(parents=True, exist_ok=True)
    (d / "jobs-manifest.json").write_text(rows if isinstance(rows, str) else json.dumps(rows))


def _row(jid, **kw):
    return {"job_id": jid, "kind": "consolidation", "started_at": "2026-01-01T00:00:00Z", **kw}


def test_ledger_missing_is_known_empty_and_bad_reads_are_unknown(tmp_path):
    assert ah.ledger_open_jobs(tmp_path) == []  # never written: nothing recorded
    for bad in ["null", "{}", "not json", '"x"']:
        _ledger(tmp_path, bad)
        assert ah.ledger_open_jobs(tmp_path) is None, bad
    _ledger(tmp_path, [])
    f = tmp_path / ".basevault" / "jobs-manifest.json"
    f.chmod(0)
    try:
        assert ah.ledger_open_jobs(tmp_path) is None  # I/O error: unknown, not idle
    finally:
        f.chmod(0o600)


def test_ledger_open_rows_follow_the_engine():
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        home = Path(d)
        _ledger(home, [
            _row("pending", state="pending"), _row("running", state="running"),
            _row("legacy-open", outcome=None, finished_at=None),           # no state, not finished
            _row("legacy-done", outcome=None, finished_at="2026-01-01"),
            _row("odd", outcome="weird"),                                  # unknown outcome = completed
            _row("done", state="completed"), _row("paused", state="paused"),
            {"job_id": "malformed"}, "not a row",
        ])
        assert [e["job_id"] for e in ah.ledger_open_jobs(home)] == ["pending", "running", "legacy-open"]


def _stopping_harness(state_dir, tmp_path, chat=lambda n: 0, quit_reply=None, app_pid="ours", phase="running",
                      quit_exits=True, dialogs=(), denied=(), armed=None, lose=()):
    """A live (owned) session whose driver answers ping, the chat-panel read
    (`chat(n)` = stop buttons on the n-th read) and quit."""
    dialogs, denied, armed = list(dialogs), list(denied), [armed]  # armed: a live answer in the driver
    ours = _sleeper()  # stands in for the app (and its launch)
    st = _state(token="tok", run_dir=str(tmp_path), home=str(tmp_path), launcher_pid=ours.pid,
                app_pid=ours.pid if app_pid == "ours" else app_pid,
                procs={str(ours.pid): ah.identity(ours.pid)}, phase=phase)
    state_dir.mkdir(mode=0o700, exist_ok=True)
    ah.SESSION_FILE.write_text(json.dumps(st))
    h = ah.Harness(st)
    ops, reads = [], []

    def request(req, timeout=None, start_s=None):
        ops.append(req["op"])
        if req["op"] == "ping":
            return {"pid": 1}
        if req["op"] == "read":
            reads.append(1)
            return chat(len(reads))
        kind = "clear" if req["op"] == "dialogs" and req.get("clear") else req["op"]
        if kind in lose and req["op"] != "quit":  # its reply is lost on the way
            raise ah.OutcomeUnknown(f"{kind}: outcome unknown: the reply was lost")
        if req["op"] == "dialogs":
            if req.get("clear") and req["clear"] == armed[0]:  # what the driver does on a scoped clear
                dialogs.append({"kind": "unused", "answer": "accept", "answer_id": armed[0], "seq": 90,
                                "error": "the scripted answer wasn't used: the harness stopped waiting for its dialog"})
                armed[0] = None
            shown, dialogs[:] = list(dialogs), []
            return {"pending": armed[0], "shown": shown}
        if req["op"] == "denied":
            out, denied[:] = list(denied), []
            return out
        if req["op"] == "quit":
            if quit_exits:
                ours.kill()
            if quit_reply is not None:
                raise quit_reply
            return {}
        raise AssertionError(req)
    h.request = request
    return h, ours, ops


def test_stop_waits_for_running_jobs_then_quits_normally(state_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(ah.time, "sleep", lambda s: None)
    ledger = iter([[_row("j1", state="running")], [_row("j1", state="running")], []])
    monkeypatch.setattr(ah, "ledger_open_jobs", lambda home: next(ledger))
    h, ours, ops = _stopping_harness(state_dir, tmp_path)
    try:
        h.stop(log=lambda *_: None)
        assert ops.count("quit") == 1 and ops[-1] == "quit"  # one normal quit, after the job finished
    finally:
        ours.kill()
        ours.wait()


def test_stop_stops_waiting_once_the_app_exits_by_itself(state_dir, tmp_path, monkeypatch):
    """The app is quit by hand mid-wait: its job never finishes and its page
    can't be read any more. stop must not keep waiting for it."""
    monkeypatch.setattr(ah.time, "sleep", lambda s: None)
    monkeypatch.setattr(ah, "ledger_open_jobs", lambda home: [_row("j1", state="running")])
    reads = []

    def chat(n):
        reads.append(n)
        if n == 2:
            ours.kill()
            ours.wait()
        raise ah.HarnessError("page can't be read")
    h, ours, ops = _stopping_harness(state_dir, tmp_path, chat=chat)
    t0 = time.time()
    h.stop(log=lambda *_: None)
    assert time.time() - t0 < 30 and len(reads) <= 3
    assert not ah.SESSION_FILE.exists() or json.loads(ah.SESSION_FILE.read_text()).get("token") != "tok"


def test_stop_waits_for_a_streaming_chat_answer(state_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(ah.time, "sleep", lambda s: None)
    monkeypatch.setattr(ah, "ledger_open_jobs", lambda home: [])
    h, ours, ops = _stopping_harness(state_dir, tmp_path, chat=lambda n: 1 if n < 3 else 0)
    try:
        h.stop(log=lambda *_: None)
        assert ops.count("read") == 3 and ops[-1] == "quit"
    finally:
        ours.kill()
        ours.wait()


def test_stop_that_cant_see_idle_leaves_the_app_running_and_stays_retryable(state_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(ah, "JOB_WAIT", 0)
    _ledger(tmp_path, "null")  # unknown is never taken as idle
    h, ours, ops = _stopping_harness(state_dir, tmp_path)
    try:
        with pytest.raises(ah.HarnessError, match="left running.*--force"):
            h.stop(log=lambda *_: None)
        assert "quit" not in ops and ours.poll() is None
        assert json.loads(ah.SESSION_FILE.read_text())["phase"] == "running"
        _ledger(tmp_path, [])
        h.stop(log=lambda *_: None)  # retry once it can see idle
        assert ops[-1] == "quit"
    finally:
        ours.kill()
        ours.wait()


def test_force_records_what_it_interrupts(state_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(ah, "QUIT_WAIT", 0.5)
    _ledger(tmp_path, [_row("j1", state="running")])
    h, ours, ops = _stopping_harness(state_dir, tmp_path)
    try:
        h.stop(log=lambda *_: None, force=True)
        assert ops[-1] == "quit" and h.state["interrupted_jobs"] == ["consolidation j1"]
    finally:
        ours.kill()
        ours.wait()


def test_a_lost_quit_acknowledgement_still_stops(state_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(ah, "ledger_open_jobs", lambda home: [])
    h, ours, ops = _stopping_harness(state_dir, tmp_path, quit_reply=ah.OutcomeUnknown("quit: reply lost"))
    try:
        h.stop(log=lambda *_: None)  # the app exits before replying; the exit check decides
        assert ours.poll() is not None
    finally:
        ours.kill()
        ours.wait()


def test_a_launch_whose_driver_never_answered_is_cleaned_up(state_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(ah, "QUIT_WAIT", 0.5)
    h, ours, ops = _stopping_harness(state_dir, tmp_path, app_pid=None, phase="launching")
    h.request = lambda req, timeout=None, start_s=None: (_ for _ in ()).throw(OSError("no socket"))
    try:
        h.stop(log=lambda *_: None)
        assert ours.wait(timeout=10) is not None  # our launch is ended, identity-checked
    finally:
        ours.kill()
        ours.wait()


def test_a_missed_ping_never_gets_an_established_app_signalled(state_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(ah, "JOB_WAIT", 0)
    monkeypatch.setattr(ah, "ledger_open_jobs", lambda home: [])
    sent = []
    monkeypatch.setattr(ah, "_signal", lambda pid, sig: sent.append((pid, sig)))
    h, ours, ops = _stopping_harness(state_dir, tmp_path)
    h.request = lambda req, timeout=None, start_s=None: (_ for _ in ()).throw(OSError("socket hiccup"))
    try:
        with pytest.raises(ah.HarnessError, match="left running"):
            h.stop(log=lambda *_: None)
        assert sent == [] and ours.poll() is None
        assert json.loads(ah.SESSION_FILE.read_text())["phase"] == "running"
    finally:
        ours.kill()
        ours.wait()


def test_a_lost_quit_reply_with_the_app_still_alive_signals_nothing(state_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(ah, "QUIT_WAIT", 0.3)
    monkeypatch.setattr(ah, "ledger_open_jobs", lambda home: [])
    sent = []
    monkeypatch.setattr(ah, "_signal", lambda pid, sig: sent.append((pid, sig)))
    h, ours, ops = _stopping_harness(state_dir, tmp_path, quit_exits=False,
                                     quit_reply=ah.OutcomeUnknown("quit: reply lost"))
    try:
        with pytest.raises(ah.HarnessError, match="wasn't confirmed to have exited.*left running"):
            h.stop(log=lambda *_: None)
        assert sent == [] and ours.poll() is None
    finally:
        ours.kill()
        ours.wait()


def _no_signals(monkeypatch):
    sent = []
    monkeypatch.setattr(ah, "_signal", lambda pid, sig: sent.append((pid, sig)))
    return sent


def test_an_app_with_no_recorded_identity_is_left_alone(state_dir, tmp_path, monkeypatch):
    sent = _no_signals(monkeypatch)
    h, ours, ops = _stopping_harness(state_dir, tmp_path)
    h.state["procs"] = {}  # app pid known, identity never recorded
    ah.SESSION_FILE.write_text(json.dumps(h.state))
    try:
        with pytest.raises(ah.HarnessError, match="can't be verified"):
            h.stop(log=lambda *_: None)
        assert sent == [] and ours.poll() is None and ah.SESSION_FILE.exists()
    finally:
        ours.kill()
        ours.wait()


def test_a_failed_identity_read_before_stop_is_not_an_exit(state_dir, tmp_path, monkeypatch):
    sent = _no_signals(monkeypatch)
    h, ours, ops = _stopping_harness(state_dir, tmp_path)
    monkeypatch.setattr(ah, "_ps_start_time", lambda pid: None)  # ps hiccup
    try:
        with pytest.raises(ah.HarnessError, match="can't be verified"):
            h.stop(log=lambda *_: None)
        assert sent == [] and "quit" not in ops and ah.SESSION_FILE.exists()
        assert json.loads(ah.SESSION_FILE.read_text())["phase"] == "running"
    finally:
        ours.kill()
        ours.wait()


def test_a_failed_identity_read_during_exit_verification_is_not_an_exit(state_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(ah, "QUIT_WAIT", 0.3)
    monkeypatch.setattr(ah, "ledger_open_jobs", lambda home: [])
    sent = _no_signals(monkeypatch)
    real_ps = ah._ps_start_time
    after_quit = []
    h, ours, ops = _stopping_harness(state_dir, tmp_path, quit_exits=False)
    inner = h.request

    def request(req, timeout=None, start_s=None):
        if req["op"] == "quit":
            after_quit.append(1)
        return inner(req, timeout, start_s)
    h.request = request
    monkeypatch.setattr(ah, "_ps_start_time", lambda pid: None if after_quit else real_ps(pid))
    try:
        with pytest.raises(ah.HarnessError, match="wasn't confirmed to have exited"):
            h.stop(log=lambda *_: None)
        assert sent == [] and ah.SESSION_FILE.exists()
    finally:
        ours.kill()
        ours.wait()


def test_reservation_keeps_a_slot_whose_owner_cant_be_verified(state_dir, monkeypatch):
    other = _sleeper()
    try:
        state_dir.mkdir(mode=0o700)
        old = _state(token="old", phase="running", procs={str(other.pid): ah.identity(other.pid)})
        ah.SESSION_FILE.write_text(json.dumps(old))
        monkeypatch.setattr(ah, "_ps_start_time", lambda pid: None)  # transient unreadable identity
        with pytest.raises(ah.HarnessError, match="can't verify"):
            ah.reserve_slot(_state(token="new"))
        assert json.loads(ah.SESSION_FILE.read_text())["token"] == "old"
    finally:
        other.kill()
        other.wait()


def test_stop_never_cleans_up_a_start_it_cant_verify_is_over(state_dir, tmp_path, monkeypatch):
    sent = _no_signals(monkeypatch)
    starter = _sleeper()  # the process running the start
    try:
        state_dir.mkdir(mode=0o700)
        st = _state(token="tok", phase="launching", run_dir=str(tmp_path), reserver_pid=starter.pid,
                    reserver_ident=ah.identity(starter.pid),
                    procs={str(starter.pid): ah.identity(starter.pid)})
        ah.SESSION_FILE.write_text(json.dumps(st))
        monkeypatch.setattr(ah, "_ps_start_time", lambda pid: None)
        with pytest.raises(ah.HarnessError, match="still in progress.*unverifiable"):
            ah.Harness.attach().stop(log=lambda *_: None)
        assert sent == [] and ah.SESSION_FILE.exists()
    finally:
        starter.kill()
        starter.wait()


def test_teardown_is_not_complete_while_a_tracked_process_is_unverifiable(state_dir, tmp_path, monkeypatch):
    sent = _no_signals(monkeypatch)
    child = _sleeper()
    try:
        state_dir.mkdir(mode=0o700)
        st = _state(token="tok", phase="launching", run_dir=str(tmp_path),
                    procs={str(child.pid): ah.identity(child.pid)})
        ah.SESSION_FILE.write_text(json.dumps(st))
        monkeypatch.setattr(ah, "_ps_start_time", lambda pid: None)
        monkeypatch.setattr(ah, "QUIT_WAIT", 0.2)
        with pytest.raises(ah.HarnessError, match="couldn't verify"):
            ah.Harness.attach().stop(log=lambda *_: None)
        assert sent == [] and ah.SESSION_FILE.exists()
        assert json.loads(ah.SESSION_FILE.read_text())["phase"] == "launching"  # retryable as cleanup
    finally:
        child.kill()
        child.wait()


def test_teardown_decides_from_one_final_snapshot(state_dir, monkeypatch):
    # The loop saw nothing verifiably alive (it was unreadable), but by the
    # final check the same process reads as alive again: not a success.
    h = ah.Harness(_state(procs={"424242": "Mon Jan  1 00:00:00 2001"}))
    monkeypatch.setattr(h, "_owned_alive", lambda: [])
    monkeypatch.setattr(ah, "liveness", lambda pid, ident: "same")
    with pytest.raises(ah.HarnessError, match="could not stop"):
        h._end_processes(first_wait=0)


def test_force_never_turns_an_unverified_live_app_into_a_finished_teardown(state_dir, tmp_path, monkeypatch):
    sent = _no_signals(monkeypatch)
    monkeypatch.setattr(ah, "QUIT_WAIT", 0.2)
    app = _sleeper()
    try:
        state_dir.mkdir(mode=0o700)
        st = _state(token="tok", phase="running", run_dir=str(tmp_path), app_pid=app.pid, procs={})
        ah.SESSION_FILE.write_text(json.dumps(st))
        h = ah.Harness.attach()
        h.request = lambda *a, **k: (_ for _ in ()).throw(OSError("no driver"))
        with pytest.raises(ah.HarnessError, match="couldn't verify"):
            h.stop(log=lambda *_: None, force=True)
        assert sent == [] and app.poll() is None and ah.SESSION_FILE.exists()  # not signalled, slot kept
        app.kill()
        app.wait()  # once that PID is verifiably gone, the same forced stop completes
        ah.Harness.attach().stop(log=lambda *_: None, force=True)
        assert not ah.SESSION_FILE.exists()
    finally:
        if app.poll() is None:
            app.kill()
            app.wait()


def test_reservation_counts_a_recorded_app_without_an_identity(state_dir):
    app = _sleeper()
    try:
        state_dir.mkdir(mode=0o700)
        ah.SESSION_FILE.write_text(json.dumps(_state(token="old", phase="running", app_pid=app.pid, procs={})))
        with pytest.raises(ah.HarnessError, match="can't verify"):
            ah.reserve_slot(_state(token="new"))
        assert json.loads(ah.SESSION_FILE.read_text())["token"] == "old"
    finally:
        app.kill()
        app.wait()


def test_a_verifiably_absent_pid_without_an_identity_counts_as_gone(state_dir):
    done = subprocess.Popen(["true"])
    done.wait()  # this pid is now verifiably absent
    state_dir.mkdir(mode=0o700)
    ah.SESSION_FILE.write_text(json.dumps(_state(token="old", phase="launching", app_pid=done.pid,
                                                 reserver_pid=done.pid, reserver_ident=None, procs={})))
    ah.reserve_slot(_state(token="new"))  # the interrupted start's slot is recoverable
    assert json.loads(ah.SESSION_FILE.read_text())["token"] == "new"


def test_a_start_that_cant_read_its_own_identity_reserves_nothing(state_dir, monkeypatch):
    real_identity = ah.identity
    monkeypatch.setattr(ah, "identity", lambda pid: None if pid == os.getpid() else real_identity(pid))
    with pytest.raises(ah.HarnessError, match="own identity"):
        ah.reserve_slot(_state(token="new"))
    assert not ah.SESSION_FILE.exists()


def test_failed_start_after_the_handshake_is_cleaned_up_without_an_idle_wait(state_dir, tmp_path, monkeypatch):
    home = tmp_path / "fixture"
    (home / ".basevault").mkdir(parents=True)
    data = tmp_path / "data"
    data.mkdir()
    monkeypatch.setattr(ah, "data_dir", lambda: data)
    real_popen = subprocess.Popen
    launched = []

    def popen(args, *a, **k):
        if list(args[:2]) != ["npm", "run"] and list(args) != ["/fake/harness/basevault"]:
            return real_popen(args, *a, **k)
        p = real_popen(["sleep", "60"], start_new_session=True, stdout=k.get("stdout"), stderr=k.get("stderr"))
        launched.append(p)
        return p
    monkeypatch.setattr(ah.subprocess, "Popen", popen)
    monkeypatch.setattr(ah, "ensure_harness_binary",
                        lambda h, log=print: h._update({"binary": "/fake/harness/basevault"}))
    monkeypatch.setattr(ah.Harness, "_await_driver", lambda self, proc, timeout: self._update({"app_pid": proc.pid}))
    monkeypatch.setattr(ah.Harness, "_await_page", lambda self, timeout=120: None)
    monkeypatch.setattr(ah.Harness, "_arm_and_prove_guard",
                        lambda self: (_ for _ in ()).throw(ah.HarnessError("guard not proven")))
    monkeypatch.setattr(ah, "QUIT_WAIT", 0.5)
    t0 = time.time()
    try:
        with pytest.raises(ah.HarnessError, match="guard not proven"):
            ah.Harness.start(home=str(home), settle=0, log=lambda *_: None)
        assert launched[0].wait(timeout=10) is not None
        assert time.time() - t0 < 30  # no idle-wait budget spent on a launch that never ran steps
    finally:
        for p in launched:
            if p.poll() is None:
                p.kill()
                p.wait()


def test_a_stale_handle_never_drops_another_handles_ownership_records(state_dir, monkeypatch):
    launcher, child = _sleeper(), _sleeper()
    try:
        state_dir.mkdir(mode=0o700)
        st = _state(token="tok", phase="running", launcher_pid=launcher.pid,
                    procs={str(launcher.pid): ah.identity(launcher.pid)})
        ah.SESSION_FILE.write_text(json.dumps(st))
        a, b = ah.Harness.attach(), ah.Harness.attach()
        monkeypatch.setattr(ah, "descendants", lambda root: [child.pid])
        a._remember_children()  # a discovers the child
        monkeypatch.setattr(ah, "descendants", lambda root: [])
        b._remember_children()  # b, attached earlier, no longer sees it
        assert str(child.pid) in json.loads(ah.SESSION_FILE.read_text())["procs"]
    finally:
        for p in (launcher, child):
            p.kill()
            p.wait()


def test_an_isolated_fixture_implies_destructive_and_nothing_else(state_dir, tmp_path, monkeypatch):
    home = tmp_path / "fixture"
    (home / ".basevault").mkdir(parents=True)
    data = tmp_path / "data"
    data.mkdir()
    monkeypatch.setattr(ah, "data_dir", lambda: data)
    real_popen = subprocess.Popen
    launched, allowed = [], []

    def popen(args, *a, **k):
        if list(args) != ["/fake/harness/basevault"]:
            return real_popen(args, *a, **k)
        allowed.append(k["env"]["BASEVAULT_UI_DRIVER_ALLOW"])
        p = real_popen(["sleep", "60"], start_new_session=True, stdout=k.get("stdout"), stderr=k.get("stderr"))
        launched.append(p)
        return p
    monkeypatch.setattr(ah.subprocess, "Popen", popen)
    monkeypatch.setattr(ah, "ensure_harness_binary",
                        lambda h, log=print: h._update({"binary": "/fake/harness/basevault"}))
    monkeypatch.setattr(ah.Harness, "_await_driver",
                        lambda self, proc, timeout: (_ for _ in ()).throw(ah.HarnessError("stop here")))
    monkeypatch.setattr(ah, "QUIT_WAIT", 0.5)
    try:
        with pytest.raises(ah.HarnessError, match="stop here"):
            ah.Harness.start(allow=["chat"], home=str(home), log=lambda *_: None)
        assert allowed == ["chat,destructive"]
    finally:
        for p in launched:
            if p.poll() is None:
                p.kill()
                p.wait()


def test_failed_start_cleans_up_and_keeps_the_launch_error(state_dir, tmp_path, monkeypatch):
    home = tmp_path / "fixture"
    (home / ".basevault").mkdir(parents=True)
    data = tmp_path / "data"
    data.mkdir()
    monkeypatch.setattr(ah, "data_dir", lambda: data)
    real_popen = subprocess.Popen
    launched = []

    def popen(args, *a, **k):  # stand-in for `npm run tauri dev` only
        if list(args[:2]) != ["npm", "run"] and list(args) != ["/fake/harness/basevault"]:
            return real_popen(args, *a, **k)
        p = real_popen(["sleep", "60"], start_new_session=True, stdout=k.get("stdout"), stderr=k.get("stderr"))
        launched.append(p)
        return p
    monkeypatch.setattr(ah.subprocess, "Popen", popen)
    monkeypatch.setattr(ah, "ensure_harness_binary",
                        lambda h, log=print: h._update({"binary": "/fake/harness/basevault"}))
    monkeypatch.setattr(ah.Harness, "_await_driver",
                        lambda self, proc, timeout: (_ for _ in ()).throw(ah.HarnessError("driver never came up")))
    monkeypatch.setattr(ah, "QUIT_WAIT", 0.5)
    try:
        with pytest.raises(ah.HarnessError, match="driver never came up"):
            ah.Harness.start(home=str(home), log=lambda *_: None)
        assert launched and launched[0].wait(timeout=10) is not None
        assert not ah.session_paths({"isolated": True, "home": str(home.resolve())})[0].exists()
    finally:
        for p in launched:
            if p.poll() is None:
                p.kill()
                p.wait()


def test_diagnostics_from_two_attached_commands_both_survive(state_dir):
    state_dir.mkdir(mode=0o700)
    st = _state(token="tok", phase="running")
    ah.SESSION_FILE.write_text(json.dumps(st))
    a, b = ah.Harness.attach(), ah.Harness.attach()  # both attached before either input
    a.last_queued_ms, b.last_queued_ms = 100, 200
    a._note_input("click", "ok")
    b._note_input("type", "ok")
    saved = json.loads(ah.SESSION_FILE.read_text())
    assert [e["op"] for e in saved["input_log"]] == ["click", "type"]
    assert saved["phase"] == "running"


def test_a_reply_lost_after_sending_is_an_unknown_outcome_and_never_retried(state_dir):
    import threading
    sock_path = f"/tmp/bvh-lost-{os.getpid()}.sock"
    srv = socket.socket(socket.AF_UNIX)
    srv.bind(sock_path)
    srv.listen(4)
    got = []

    def serve():
        while True:
            try:
                conn, _ = srv.accept()
            except OSError:
                return
            got.append(conn.recv(65536))
            conn.close()  # the request arrived; the reply never comes back
    threading.Thread(target=serve, daemon=True).start()
    h = ah.Harness(_state(socket=sock_path))
    try:
        with pytest.raises(ah.OutcomeUnknown):
            h._input({"op": "type", "text": "x"})
        assert len(got) == 1 and h.state["input_log"][-1]["outcome"] == "unknown"
    finally:
        srv.close()
        os.unlink(sock_path)


# --- input: expired input never ran and is re-aimed; unknown is final ------

def _driver(script):
    """request() stand-in: `script` yields an exception to raise or a value."""
    it = iter(script)

    def request(req, timeout=None, start_s=None):
        step = next(it)
        if isinstance(step, Exception):
            raise step
        return step
    return request


def test_expired_input_is_re_aimed_and_retried(state_dir):
    h = ah.Harness(_state())
    h.last_queued_ms = None
    h.request = _driver([ah.InputExpired("click: expired"), ah.InputExpired("click: expired"), {}])
    aims = []
    h._input({"op": "click"}, aim=lambda: aims.append(1) or {"x": 1, "y": 2, "vh": 3})
    assert len(aims) == 3
    assert [e["outcome"] for e in h.state["input_log"]] == ["expired", "expired", "ok"]


def test_input_with_an_unknown_outcome_is_never_retried(state_dir):
    h = ah.Harness(_state())
    h.last_queued_ms = None
    h.request = _driver([ah.OutcomeUnknown("type: outcome unknown"), {}])
    aims = []
    with pytest.raises(ah.OutcomeUnknown):
        h._input({"op": "type", "text": "x"}, aim=lambda: aims.append(1) or {})
    assert len(aims) == 1 and h.state["input_log"][-1]["outcome"] == "unknown"


def test_an_expired_target_lookup_is_retried_too(state_dir):
    h = ah.Harness(_state())
    h.last_queued_ms = None
    h.request = _driver([{}])
    tries = []

    def aim():
        tries.append(1)
        if len(tries) == 1:
            raise ah.InputExpired("read: expired")  # the lookup itself hit a busy app
        return {"x": 1, "y": 2, "vh": 3}
    h._input({"op": "click"}, aim=aim)
    assert len(tries) == 2


def test_a_late_read_does_not_stretch_a_wait(state_dir):
    h = ah.Harness(_state())

    def slow_read(req, timeout=None, start_s=None):
        time.sleep(0.04)
        return 1
    h.request = slow_read
    with pytest.raises(ah.WaitTimeout):
        h.wait(selector="#x", timeout=0.02)


def test_a_waits_final_deny_check_stays_within_the_wait(state_dir):
    h = ah.Harness(_state())
    budgets = []

    def request(req, timeout=None, start_s=None):
        if req["op"] == "denied":
            budgets.append(timeout)
            time.sleep(0.1)  # the deny check is slow
            return []
        if req["op"] == "dialogs":
            budgets.append(timeout)
            return {"pending": None, "shown": []}
        return 1
    h.request = request
    with pytest.raises(ah.WaitTimeout):
        h.wait(selector="#x", timeout=0.05)
    assert budgets and max(budgets) <= 0.05


def test_reads_inside_a_wait_never_outlast_the_wait(state_dir):
    h = ah.Harness(_state())
    limits = []
    h.request = lambda req, timeout=None, start_s=None: limits.append(timeout) or 0
    with pytest.raises(ah.WaitTimeout):
        h.wait(selector="#never", timeout=1)
    assert limits and max(limits) <= 1.0


def test_input_diagnostics_persist_across_attached_commands(state_dir):
    state_dir.mkdir(mode=0o700)
    st = _state(token="tok")
    ah.SESSION_FILE.write_text(json.dumps(st))
    first = ah.Harness(st)
    first.last_queued_ms = 4200
    first._note_input("click", "ok")
    second = ah.Harness.attach()  # a later CLI command
    assert [{k: v for k, v in e.items() if k != "at"} for e in second.state["input_log"]] == [
        {"op": "click", "outcome": "ok", "queued_s": 4.2}]


# --- dialogs: scripted answers, never a native panel ------------------------

class _DialogDriver:
    """request() stand-in modelling ui_driver.rs's dialog handling: an
    answer rides on an input op and is armed only once that input ran; it
    expires after `expire_polls` looks. `opens` = the dialog the next input
    opens, `delay_polls` looks later."""

    def __init__(self, opens=None, delay_polls=0, expire_polls=50):
        self.pending, self.shown, self.ops, self.denied = None, [], [], []
        self.opens, self.delay, self.expire_polls = opens, delay_polls, expire_polls
        self.inputs = 0

    def request(self, req, timeout=None, start_s=None):
        op = req["op"]
        self.ops.append(req)
        if op in ("click", "type", "key", "drop"):
            self.inputs += 1
            if req.get("dialog"):
                self.pending = dict(req["dialog"], left=self.expire_polls)
            return {}
        if op == "read":
            return {"x": 1, "y": 2, "vh": 3, "desc": "<button>"}
        if op == "dialogs":
            if self.inputs > 0 and self.opens:
                if self.delay > 0:
                    self.delay -= 1
                else:
                    self._open(self.opens)
                    self.opens = None
            if self.pending:
                self.pending["left"] -= 1
                if self.pending["left"] <= 0 or req.get("clear") == self.pending["id"]:
                    self.shown.append(self._unused(self.pending))
                    self.pending = None
            v = {"pending": self.pending and self.pending["id"], "shown": self.shown}
            self.shown = []
            return v
        if op == "denied":
            d, self.denied = self.denied, []
            return d
        raise AssertionError(req)

    @staticmethod
    def _unused(a):
        return {"kind": "unused", "expect": a["expect"], "answer_id": a["id"],
                "answer": "accept" if a["accept"] else "decline",
                "error": "the scripted answer wasn't used: no dialog opened within 10s of its input"}

    def _open(self, d):
        a, self.pending = self.pending, None
        rec = dict(d, answer_id=a and a["id"])
        if a is None:
            rec.update(answer="decline", error="no answer was scripted for it")
        elif a["expect"] and a["expect"] not in d["title"] + d["message"]:
            # Not this answer's dialog: declined, and the answer is spent with it.
            rec.update(answer="decline", error=f"the scripted answer expected a dialog containing {a['expect']!r}")
        else:
            rec["answer"] = "accept" if a["accept"] else "decline"
        self.shown.append(rec)


RESET = {"kind": "confirm", "title": "Reset models to defaults?", "message": "Reset every model?"}


def _dialog_harness(state_dir, monkeypatch, drv):
    monkeypatch.setattr(ah.time, "sleep", lambda s: None)
    state_dir.mkdir(mode=0o700, exist_ok=True)
    st = _state(token="tok")
    ah.SESSION_FILE.write_text(json.dumps(st))
    h = ah.Harness(st)
    h.last_queued_ms = None
    h.request = drv.request
    h._aim = lambda *a: (lambda: {"x": 1, "y": 2, "vh": 3, "origin": "reset-models-to-defaults"}, {"desc": "<button>"})
    return h


def test_a_scripted_answer_rides_on_the_next_click_and_is_recorded(state_dir, monkeypatch, capsys):
    drv = _DialogDriver(opens=RESET, delay_polls=3)  # the handler awaits before it opens the dialog
    h = _dialog_harness(state_dir, monkeypatch, drv)
    ah.Harness.attach().dialog(True, "Reset models")  # a separate CLI command scripts it
    assert not any("dialog" in r for r in drv.ops), "nothing is armed before an input runs"
    h.click(selector="#reset")
    sent = [r["dialog"] for r in drv.ops if r["op"] == "click"]
    assert len(sent) == 1 and {k: v for k, v in sent[0].items() if k != "id"} == {
        "accept": True, "expect": "Reset models", "origin": "reset-models-to-defaults",
        "wait_ms": int(ah.DIALOG_WAIT_S * 1000)}
    assert "dialog: confirm 'Reset models to defaults?' 'Reset every model?' → accept" in capsys.readouterr().out
    later = ah.Harness.attach()  # recorded for the end-of-run report, across commands
    assert later.state["dialogs"] == [dict(RESET, answer="accept", answer_id=sent[0]["id"])]
    assert later.state.get("dialog_next") is None


def test_a_right_click_asks_the_driver_for_the_right_button(state_dir, monkeypatch):
    drv = _DialogDriver(opens=None)
    h = _dialog_harness(state_dir, monkeypatch, drv)
    h.click(selector="#row", right=True)
    h.click(selector="#row")
    clicks = [r for r in drv.ops if r["op"] == "click"]
    assert [c.get("button", "left") for c in clicks] == ["right", "left"]


def test_an_unscripted_dialog_fails_the_step(state_dir, monkeypatch):
    h = _dialog_harness(state_dir, monkeypatch, _DialogDriver(opens=RESET))
    with pytest.raises(ah.DialogUnanswered, match="no answer was scripted"):
        h.click(selector="#reset")


def test_an_answer_for_another_dialog_fails_the_step(state_dir, monkeypatch):
    h = _dialog_harness(state_dir, monkeypatch, _DialogDriver(opens=RESET))
    h.dialog(True, "Remove all data")
    with pytest.raises(ah.DialogUnanswered, match="Remove all data"):
        h.click(selector="#reset")


def test_an_answer_that_expires_unused_fails_the_step(state_dir, monkeypatch):
    drv = _DialogDriver(opens=None, expire_polls=3)
    h = _dialog_harness(state_dir, monkeypatch, drv)
    h.dialog(False)
    with pytest.raises(ah.DialogUnanswered, match="wasn't used"):
        h.click(selector="#nothing")
    assert drv.pending is None


def test_a_failed_lookup_spends_the_answer_and_a_later_dialog_is_not_accepted(state_dir, monkeypatch):
    drv = _DialogDriver(opens=RESET)
    h = _dialog_harness(state_dir, monkeypatch, drv)
    h.dialog(True, "Reset")

    def missing(*a):
        raise ah.HarnessError('no visible element matches "#gone"')
    h._aim = missing
    with pytest.raises(ah.HarnessError, match="no visible element"):
        h.click(selector="#gone")
    assert drv.inputs == 0 and ah.Harness.attach().state.get("dialog_next") is None
    h._aim = lambda *a: (lambda: {"x": 1, "y": 2, "vh": 3, "origin": "reset-models-to-defaults"}, {"desc": "<button>"})
    with pytest.raises(ah.DialogUnanswered, match="no answer was scripted"):
        h.click(selector="#reset")  # the matching dialog opens later: it is declined, never accepted


def test_type_into_gives_the_answer_to_the_typing_not_the_focusing_click(state_dir, monkeypatch):
    drv = _DialogDriver(opens=RESET)
    h = _dialog_harness(state_dir, monkeypatch, drv)
    h.dialog(False, "Reset models")  # (an accept rides only on a click)
    drv.inputs = -1  # the dialog opens only after the typing, not the focusing click
    h.type("x", into="#field")
    carried = [(r["op"], r.get("dialog") is not None) for r in drv.ops if r["op"] in ("click", "type")]
    assert carried == [("click", False), ("type", True)]


def test_a_blocked_write_is_reported_before_the_error_alert_it_caused(state_dir, monkeypatch):
    alert = {"kind": "message", "title": "", "message": "Export had errors: ui-driver guard denied"}
    drv = _DialogDriver(opens=alert)
    drv.denied = [{"cmd": "export_vault", "class": "files"}]
    h = _dialog_harness(state_dir, monkeypatch, drv)
    with pytest.raises(ah.WriteBlocked, match="export_vault"):
        h.click(selector="#export")
    assert ah.Harness.attach().state["dialogs"][0]["kind"] == "message"  # still recorded


def test_a_wait_does_not_swallow_an_unscripted_dialog(state_dir, monkeypatch):
    drv = _DialogDriver()
    drv.shown = [dict(RESET, answer="decline", error="no answer was scripted for it")]
    h = _dialog_harness(state_dir, monkeypatch, drv)
    real = drv.request
    h.request = lambda req, timeout=None, start_s=None: 1 if req["op"] == "read" else real(req, timeout, start_s)
    with pytest.raises(ah.DialogUnanswered):
        h.wait(selector="#x", timeout=5)


def test_the_dialog_and_deny_checks_share_the_waits_deadline(state_dir):
    h = ah.Harness(_state())

    def request(req, timeout=None, start_s=None):
        if req["op"] in ("dialogs", "denied"):
            time.sleep(0.75 * timeout)  # each check uses most of what it is given
            return {"pending": False, "shown": []} if req["op"] == "dialogs" else []
        return 1
    h.request = request
    t0 = time.time()
    h.wait(selector="#x", timeout=1)
    assert time.time() - t0 <= 1.05


def test_a_dialog_after_the_last_step_fails_the_run(state_dir, monkeypatch):
    drv = _DialogDriver()
    h = _dialog_harness(state_dir, monkeypatch, drv)
    drv.shown = [dict(RESET, answer="decline", error="no answer was scripted for it")]
    with pytest.raises(ah.DialogUnanswered, match="no answer was scripted"):
        h.finish_steps()


def test_a_trailing_answer_fails_the_run(state_dir, monkeypatch):
    h = _dialog_harness(state_dir, monkeypatch, _DialogDriver())
    h.dialog(True, "Reset")
    with pytest.raises(ah.DialogUnanswered, match="no click, key, typing or drop followed it"):
        h.finish_steps()
    assert ah.Harness.attach().state["dialogs"][-1]["kind"] == "unused"


def test_dialogs_found_while_stopping_are_failures_the_caller_sees(state_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(ah.time, "sleep", lambda s: None)
    monkeypatch.setattr(ah, "ledger_open_jobs", lambda home: [])
    late = dict(RESET, answer="decline", error="no answer was scripted for it")
    h, ours, ops = _stopping_harness(state_dir, tmp_path, dialogs=[late])
    try:
        h.dialog(True, "Reset")  # and a trailing answer no input used
        h.stop(log=lambda *_: None)
        assert len(h.late_failures) == 2, h.late_failures
        assert any("no answer was scripted" in f for f in h.late_failures)
        assert any("no click, key, typing or drop followed it" in f for f in h.late_failures)
    finally:
        ours.kill()
        ours.wait()


def test_exactly_one_attached_command_claims_a_scripted_answer(state_dir, monkeypatch):
    h = _dialog_harness(state_dir, monkeypatch, _DialogDriver())
    a, b = ah.Harness.attach(), ah.Harness.attach()  # both attached before either claims
    a.dialog(True, "Reset")
    with pytest.raises(ah.HarnessError, match="already waiting"):
        b.dialog(False)  # can't overwrite it either
    claims = [a._pop_dialog(), b._pop_dialog(), h._pop_dialog()]
    assert sum(c is not None for c in claims) == 1


def test_a_stopped_or_replaced_session_hands_out_no_answer(state_dir, monkeypatch):
    h = _dialog_harness(state_dir, monkeypatch, _DialogDriver())
    h.dialog(True, "Reset")
    stale = ah.Harness.attach()
    ah.SESSION_FILE.write_text(json.dumps(_state(token="someone-else", dialog_next={"id": "x", "accept": True})))
    with pytest.raises(ah.HarnessError, match="gone"):
        stale._pop_dialog()
    ah.SESSION_FILE.write_text(json.dumps(_state(token="tok", phase="stopping", dialog_next={"id": "x", "accept": True})))
    with pytest.raises(ah.HarnessError, match="being stopped"):
        stale._pop_dialog()


def test_a_drained_dialog_failure_survives_a_failed_deny_read(state_dir, monkeypatch):
    drv = _DialogDriver()
    drv.shown = [dict(RESET, answer="decline", error="no answer was scripted for it", answer_id=None)]
    h = _dialog_harness(state_dir, monkeypatch, drv)
    real = drv.request

    def request(req, timeout=None, start_s=None):
        if req["op"] == "read":
            return 1
        if req["op"] == "denied":
            raise OSError("reply lost")
        return real(req, timeout, start_s)
    h.request = request
    with pytest.raises(ah.DialogUnanswered, match="no answer was scripted.*later read also failed"):
        h.wait(selector="#x", timeout=5)


def test_an_answer_whose_outcome_never_arrives_fails_within_one_budget(state_dir, monkeypatch):
    monkeypatch.setattr(ah, "DIALOG_WAIT_S", 0.1)
    monkeypatch.setattr(ah, "DIALOG_SLACK_S", 0.1)
    drv = _DialogDriver(opens=None, expire_polls=10**9)  # the driver never reports it used or expired
    h = _dialog_harness(state_dir, monkeypatch, drv)
    h.dialog(True, "Reset")
    t0 = time.time()
    with pytest.raises(ah.DialogUnanswered, match="couldn't be established"):
        h.click(selector="#x")
    assert time.time() - t0 < 1.0
    assert not any(r.get("clear") for r in drv.ops), "no fresh timed clear after the budget"


def test_a_harness_click_that_opens_a_file_picker_fails_at_once_pointing_at_drop(state_dir, monkeypatch):
    drv = _DialogDriver()
    drv.denied = [{"cmd": "plugin:dialog|open", "class": ah.PERSON_ONLY}]
    h = _dialog_harness(state_dir, monkeypatch, drv)
    with pytest.raises(ah.WriteBlocked, match=r"native file or folder picker.*use `drop`") as e:
        h.click(text="Add File")
    assert "--allow" not in str(e.value), "no class unlocks it"


def test_a_dialog_the_person_opened_is_reported_as_shown_to_them(state_dir, monkeypatch, capsys):
    drv = _DialogDriver()
    drv.shown = [dict(RESET, answer="person")]
    h = _dialog_harness(state_dir, monkeypatch, drv)
    h.finish_steps()  # not a failure
    assert "confirm 'Reset models to defaults?' → shown to the person" in capsys.readouterr().out


def test_a_write_blocked_after_the_last_step_fails_the_run(state_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(ah.time, "sleep", lambda s: None)
    monkeypatch.setattr(ah, "ledger_open_jobs", lambda home: [])
    late = {"cmd": "update_config", "class": "settings"}  # e.g. the save that follows a drop
    h, ours, ops = _stopping_harness(state_dir, tmp_path, denied=[late])
    try:
        h.stop(log=lambda *_: None)
        with pytest.raises(ah.WriteBlocked, match="after the last step.*update_config"):
            h.raise_late_failures()
    finally:
        ours.kill()
        ours.wait()


def test_an_accept_must_name_its_dialogs_text(state_dir, monkeypatch):
    h = _dialog_harness(state_dir, monkeypatch, _DialogDriver())
    with pytest.raises(ah.HarnessError, match="needs --expect"):
        h.dialog(True)
    h.dialog(False)  # a decline runs nothing: no text needed


def test_a_lost_reply_never_erases_a_record_and_never_passes_a_wait(state_dir, monkeypatch):
    """The driver keeps records until acknowledged: a reply lost on the way
    (outcome unknown) is read again on the retry, which then fails."""
    rec = dict(RESET, answer="decline", error="no answer was scripted for it", seq=7)
    blocked = {"cmd": "update_config", "class": "settings", "seq": 8}
    for op, kind in (("dialogs", ah.DialogUnanswered), ("denied", ah.WriteBlocked)):
        state_dir.mkdir(mode=0o700, exist_ok=True)
        h = _dialog_harness(state_dir, monkeypatch, _DialogDriver())
        lost = []

        def request(req, timeout=None, start_s=None, op=op, lost=lost):
            if req["op"] == "read":
                return 1
            ack = req.get("ack", 0)
            keep_d = [rec] if rec["seq"] > ack else []
            keep_b = [blocked] if blocked["seq"] > ack else []
            if req["op"] == op and not lost:
                lost.append(1)
                raise ah.OutcomeUnknown(f"{op}: outcome unknown: the reply was lost")
            if req["op"] == "dialogs":
                return {"pending": None, "shown": keep_d if op == "dialogs" else []}
            return keep_b if op == "denied" else []
        h.request = request
        with pytest.raises(kind):
            h.wait(selector="#x", timeout=5)
        shutil.rmtree(state_dir, ignore_errors=True)


def test_a_failure_one_command_recorded_but_didnt_own_still_fails_the_run(state_dir, monkeypatch):
    other = dict(RESET, answer="decline", error="the scripted answer expected a dialog containing 'X'",
                 answer_id="someone-elses", seq=5)
    drv = _DialogDriver()
    drv.shown = [other]
    h = _dialog_harness(state_dir, monkeypatch, drv)
    h._check_blocked(settle=0, mine="mine")  # records it, but it isn't this step's: no raise
    other_cmd = ah.Harness.attach()  # another attached command, same app
    other_cmd.request = drv.request
    with pytest.raises(ah.DialogUnanswered, match="expected a dialog containing"):
        other_cmd.finish_steps()  # its end of run still sees it
    other_cmd.finish_steps()  # reported once: not again


def test_the_startup_proof_keeps_only_the_probes_own_denial(state_dir, monkeypatch):
    h = _dialog_harness(state_dir, monkeypatch, _DialogDriver())
    replies = {"arm": {"armed": True, "allow": []}, "probe": {"error": ah.DENIED + ": probe"},
               "denied": [{"cmd": ah.GUARD_PROBE, "class": "probe", "seq": 1},
                          {"cmd": "update_config", "class": "settings", "seq": 2}]}
    h.state["allow"] = []
    h.request = lambda req, timeout=None, start_s=None: replies.get(req["op"], {"pending": None, "shown": []})
    h._arm_and_prove_guard()
    replies["denied"] = []
    with pytest.raises(ah.WriteBlocked, match="update_config") as e:
        h._check_blocked(settle=0)
    assert ah.GUARD_PROBE not in str(e.value)


def test_an_app_that_cant_be_verified_is_waited_on_not_quit(state_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(ah.time, "sleep", lambda s: None)
    monkeypatch.setattr(ah, "JOB_WAIT", 0.3)
    monkeypatch.setattr(ah, "ledger_open_jobs", lambda home: [_row("j1", state="running")])
    waiting = []
    monkeypatch.setattr(ah, "liveness", lambda pid, ident: "unknown" if waiting else "same")

    def chat(n):  # called from inside the idle wait: from here on the app can't be verified
        waiting.append(n)
        return 0
    h, ours, ops = _stopping_harness(state_dir, tmp_path, chat=chat)
    try:
        with pytest.raises(ah.HarnessError, match="isn't idle"):
            h.stop(log=lambda *_: None)
        assert "quit" not in ops, "a busy app whose state is unknown is never quit without --force"
    finally:
        ours.kill()
        ours.wait()


def test_mixed_records_during_cleanup_still_fail_cleanly(state_dir, monkeypatch):
    drv = _DialogDriver(opens=None, expire_polls=10**9)
    h = _dialog_harness(state_dir, monkeypatch, drv)
    h.dialog(True, "Reset models")
    real = drv.request
    polls = []

    def request(req, timeout=None, start_s=None):
        if req["op"] == "dialogs" and req.get("clear") is None and drv.inputs:
            polls.append(1)
            if len(polls) == 1:  # a dialog of no answer fails first; then the clear returns a person's too
                drv.shown = [dict(RESET, title="Remove all data?", answer="decline",
                                  error="no answer was scripted for it", answer_id=None, seq=11)]
        if req["op"] == "dialogs" and req.get("clear"):
            drv.shown = [dict(RESET, answer="person", seq=12)]
        return real(req, timeout, start_s)
    h.request = request
    with pytest.raises(ah.DialogUnanswered, match="no answer was scripted"):
        h.click(selector="#reset")


def test_an_earlier_inputs_dialog_arriving_before_a_scripted_input_fails_that_step(state_dir, monkeypatch):
    drv = _DialogDriver()
    h = _dialog_harness(state_dir, monkeypatch, drv)
    h.click(selector="#wipe")  # step A: its dialog is slow
    drv.shown = [dict(RESET, title="Wipe LLM prompt cache?", answer="decline",
                      error="no answer was scripted for it", answer_id=None, seq=21)]
    h.dialog(True, "Reset models")
    with pytest.raises(ah.DialogUnanswered, match="Wipe LLM prompt cache"):
        h.click(selector="#reset")  # step B: fails before its input is sent
    assert [r["op"] for r in drv.ops].count("click") == 1


def test_an_accept_rides_only_on_a_click_on_a_tagged_control(state_dir, monkeypatch):
    drv = _DialogDriver(opens=RESET)
    h = _dialog_harness(state_dir, monkeypatch, drv)
    h.dialog(True, "Reset models")
    with pytest.raises(ah.HarnessError, match="rides only on a click on a control with a data-testid"):
        h.press("Enter")
    h.dialog(True, "Reset models")
    h._aim = lambda *a: (lambda: {"x": 1, "y": 2, "vh": 3, "origin": None}, {"desc": "<div>"})
    with pytest.raises(ah.HarnessError, match="data-testid"):
        h.click(selector="#untagged")
    assert not any(r.get("dialog") for r in drv.ops), "no accept was ever sent"


def test_a_steps_own_failed_answer_fails_it_even_if_another_command_reported_it(state_dir, monkeypatch):
    wrong = dict(RESET, title="Remove all data?", message="Remove ALL BaseVault data?")
    drv = _DialogDriver(opens=wrong)  # the step's accept meets a dialog it doesn't expect: declined
    h = _dialog_harness(state_dir, monkeypatch, drv)
    h.dialog(True, "Reset models")
    other = ah.Harness.attach()  # a second attached command, same app
    other.request = drv.request
    real, done = drv.request, []

    def request(req, timeout=None, start_s=None):
        if req["op"] == "dialogs" and drv.inputs and not done:
            done.append(1)
            with pytest.raises(ah.DialogUnanswered):
                other.finish_steps()  # it reads and reports the decline first
        return real(req, timeout, start_s)
    h.request = request
    with pytest.raises(ah.DialogUnanswered, match="expected a dialog containing 'Reset models'"):
        h.click(selector="#reset")


FAILED_DIALOG = dict(RESET, answer="decline", error="no answer was scripted for it", answer_id=None, seq=31)


def test_stop_reports_recorded_failures_even_if_the_app_already_exited(state_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(ah.time, "sleep", lambda s: None)
    h, ours, ops = _stopping_harness(state_dir, tmp_path)
    h._update({}, must_own=False, dialog_entries=[FAILED_DIALOG])
    ours.kill()
    ours.wait()  # quit by hand before stop
    h.stop(log=lambda *_: None)
    with pytest.raises(ah.DialogUnanswered, match="no answer was scripted"):
        h.raise_late_failures()


def test_a_stop_that_fails_leaves_recorded_failures_and_a_trailing_answer_for_its_retry(state_dir, tmp_path,
                                                                                        monkeypatch):
    monkeypatch.setattr(ah.time, "sleep", lambda s: None)
    monkeypatch.setattr(ah, "QUIT_WAIT", 0.2)
    monkeypatch.setattr(ah, "ledger_open_jobs", lambda home: [])
    h, ours, ops = _stopping_harness(state_dir, tmp_path, quit_exits=False)
    try:
        h._update({}, must_own=False, dialog_entries=[FAILED_DIALOG])
        h.dialog(True, "Reset models")
        with pytest.raises(ah.HarnessError, match="wasn't confirmed to have exited"):
            h.stop(log=lambda *_: None)
        assert h.late_failures == []
        ours.kill()
        ours.wait()
        retry = ah.Harness.attach()
        retry.request = h.request
        retry.stop(log=lambda *_: None)
        assert any("no answer was scripted" in f for f in retry.late_failures), retry.late_failures
        assert any("no click, key, typing or drop followed it" in f for f in retry.late_failures)
    finally:
        if ours.poll() is None:
            ours.kill()
            ours.wait()


def test_stop_spends_and_reports_an_answer_already_live_in_the_driver(state_dir, tmp_path, monkeypatch):
    """An input armed its answer, then its step was interrupted before the
    dialog came (unlike a queued `dialog` step no input claimed)."""
    monkeypatch.setattr(ah.time, "sleep", lambda s: None)
    monkeypatch.setattr(ah, "ledger_open_jobs", lambda home: [])
    h, ours, ops = _stopping_harness(state_dir, tmp_path, armed="already-armed")
    try:
        h.stop(log=lambda *_: None)
        assert ops.index("quit") > max(i for i, op in enumerate(ops) if op == "dialogs"), "spent before the quit"
        with pytest.raises(ah.DialogUnanswered, match="stopped waiting for its dialog") as e:
            h.raise_late_failures()
        assert "couldn't be confirmed" not in str(e.value), "the driver's record supersedes the provisional one"
    finally:
        ours.kill()
        ours.wait()


def test_a_live_answer_spent_by_a_stop_that_then_fails_is_reported_by_the_retry(state_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(ah.time, "sleep", lambda s: None)
    monkeypatch.setattr(ah, "QUIT_WAIT", 0.2)
    monkeypatch.setattr(ah, "ledger_open_jobs", lambda home: [])
    h, ours, ops = _stopping_harness(state_dir, tmp_path, quit_exits=False, armed="already-armed")
    try:
        with pytest.raises(ah.HarnessError, match="wasn't confirmed to have exited"):
            h.stop(log=lambda *_: None)
        ours.kill()
        ours.wait()
        retry = ah.Harness.attach()
        retry.request = h.request
        retry.stop(log=lambda *_: None)
        assert any("stopped waiting for its dialog" in f for f in retry.late_failures), retry.late_failures
    finally:
        if ours.poll() is None:
            ours.kill()
            ours.wait()


@pytest.mark.parametrize("lost, expect", [
    ("clear", "couldn't be confirmed"),       # the live answer's clear reply is lost
    ("dialogs", "dialog records couldn't be read"),  # the final dialog read is lost
    ("denied", "blocked-action records couldn't be read"),
])
def test_an_uncertainty_found_by_a_stop_that_then_fails_survives_to_the_retry(state_dir, tmp_path, monkeypatch,
                                                                            lost, expect):
    monkeypatch.setattr(ah.time, "sleep", lambda s: None)
    monkeypatch.setattr(ah, "QUIT_WAIT", 0.2)
    monkeypatch.setattr(ah, "ledger_open_jobs", lambda home: [])
    h, ours, ops = _stopping_harness(state_dir, tmp_path, quit_exits=False, armed="already-armed", lose=(lost,))
    try:
        with pytest.raises(ah.HarnessError, match="wasn't confirmed to have exited"):
            h.stop(log=lambda *_: None)
        ours.kill()
        ours.wait()  # the app goes; a fresh stop cleans up
        retry = ah.Harness.attach()
        retry.request = h.request
        retry.stop(log=lambda *_: None)
        with pytest.raises(ah.HarnessError, match=expect):
            retry.raise_late_failures()
    finally:
        if ours.poll() is None:
            ours.kill()
            ours.wait()


def test_dialog_step_parses_and_stores_the_answer_for_the_next_input(state_dir, monkeypatch):
    drv = _DialogDriver()
    h = _dialog_harness(state_dir, monkeypatch, drv)
    a = ah.build_parser().parse_args(["dialog", "decline", "--expect", "Wipe"])
    assert ah.do_step(h, a) == "the next dialog will be declined if it contains 'Wipe'"
    stored = ah.Harness.attach().state["dialog_next"]
    assert {k: v for k, v in stored.items() if k != "id"} == {"accept": False, "expect": "Wipe"} and stored["id"]
    with pytest.raises(ah.HarnessError, match="already waiting"):
        h.dialog(True, "Reset")


def _reset_scenario():
    sys.path.insert(0, str(_REPO_ROOT / "scripts" / "harness_scenarios"))
    import reset_models_dialog as rm  # noqa: E402
    return rm


class _SettingsPage:
    """Harness stand-in for the reset scenario: clicking Reset with a
    scripted accept writes `saved_rows` into the fixture's config."""

    def __init__(self, home, saved_rows):
        self.home, self.saved_rows, self.answer = home, saved_rows, None

    def click(self, selector=None, text=None, nth=None):
        if selector and "reset-models" in selector and self.answer:
            cfg = json.loads((self.home / ".basevault" / "config.json").read_text())
            cfg["stage_models"] = self.saved_rows
            (self.home / ".basevault" / "config.json").write_text(json.dumps(cfg))

    def wait(self, **kw):
        pass

    def dialog(self, accept, expect=None):
        self.answer = accept

    def wait_for(self, check, what, timeout=30):
        for _ in range(3):
            v = check()
            if v:
                return v
        raise ah.WaitTimeout(f"timed out waiting for {what}")


def test_reset_scenario_accept_needs_both_rows_saved_as_the_ship_defaults(tmp_path, monkeypatch):
    rm = _reset_scenario()
    monkeypatch.setattr(rm, "settled_stage_models", lambda h, home: rm.config(home)["stage_models"])
    defaults = rm.ship_defaults()
    assert set(defaults) == set(rm.ROWS) and rm.SEEDED not in defaults.values()
    for saved, ok in [({}, False), ({"extract": defaults["extract"]}, False), (dict(defaults), True)]:
        home = tmp_path / f"h{len(saved)}"
        home.mkdir()
        rm.seed(home)
        page = _SettingsPage(home, saved)
        if ok:
            rm.accept(home)(page, None)
        else:
            with pytest.raises(ah.WaitTimeout):
                rm.accept(home)(page, None)


# --- chip scenario waits for the conversation to settle -------------------

class _Conversation:
    """Steps through UI states, one per poll."""

    def __init__(self, states):
        self.states, self.i, self.clicks = states, 0, []

    @property
    def now(self):
        return self.states[min(self.i, len(self.states) - 1)]

    def query(self, sel):
        return {"disabled": self.now.get("new_disabled", False)}

    def count(self, sel):
        if sel == scenario.TURN:
            return self.now.get("turns", 0)
        if sel == scenario.CHIP:
            return self.now.get("chips", 0)
        return 0

    def click(self, sel, **kw):
        self.clicks.append(sel)

    def wait_for(self, check, what, timeout=30):
        for _ in range(50):
            v = check()
            if v:
                return v
            self.i += 1
        raise ah.WaitTimeout(what)


def test_chip_setup_waits_out_a_disabled_new_button_without_clicking():
    page = _Conversation([{"new_disabled": True, "turns": 1}, {"new_disabled": True, "chips": 3},
                          {"chips": 3}])
    scenario.ensure_empty_conversation_with_chips(page)
    assert page.clicks == []  # it settled into an empty conversation with chips


def test_chip_setup_waits_for_late_chips_on_an_empty_conversation():
    page = _Conversation([{}, {}, {}, {"chips": 3}])  # empty transcript, chips not loaded yet
    scenario.ensure_empty_conversation_with_chips(page)
    assert page.clicks == []


def test_chip_setup_only_treats_a_missing_new_button_as_an_older_build():
    page = _Conversation([{"chips": 3}])
    page.query = lambda sel: (_ for _ in ()).throw(ah.HarnessError("read: driver closed the connection"))
    with pytest.raises(ah.HarnessError, match="driver closed"):
        scenario.conversation_settled(page)
    page.query = lambda sel: (_ for _ in ()).throw(ah.HarnessError('no visible element matches "x"'))
    assert scenario.conversation_settled(page)


def test_chip_setup_starts_a_new_conversation_only_when_there_are_turns():
    page = _Conversation([{"turns": 2}, {"turns": 2}])

    def click(sel, **kw):
        page.clicks.append(sel)
        page.states = [{"new_disabled": True}, {}, {"chips": 3}]
        page.i = 0
    page.click = click
    scenario.ensure_empty_conversation_with_chips(page)
    assert page.clicks == [scenario.NEW]


# --- parallel isolated runs: one session per data folder ------------------

def _iso(home, token):
    return _state(token=token, isolated=True, home=str(Path(home).resolve()))


def test_each_data_folder_has_its_own_session_and_real_keeps_the_slot(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    assert ah.session_paths(_iso(a, "x")) == ah.session_paths(_iso(a, "y"))
    assert ah.session_paths(_iso(a, "x")) != ah.session_paths(_iso(b, "x"))
    assert ah.session_paths(_state()) == (ah.SESSION_FILE, ah.SLOT_LOCK)


def test_isolated_runs_reserve_alongside_other_apps_but_not_on_the_same_folder(state_dir, tmp_path, monkeypatch):
    # A dev app on 1420 and other BaseVault processes are running.
    monkeypatch.setattr(ah, "live_app_processes", lambda exclude=(): [(123, "target/debug/basevault")])
    monkeypatch.setattr(ah, "port_listeners", lambda port: [456])
    ah.reserve_slot(_iso(tmp_path / "a", "a1"))
    ah.reserve_slot(_iso(tmp_path / "b", "b1"))  # a different folder: fine
    with pytest.raises(ah.HarnessError, match="already running"):
        ah.reserve_slot(_iso(tmp_path / "a", "a2"))  # the same folder: exclusive
    with pytest.raises(ah.HarnessError, match="another BaseVault instance"):
        ah.reserve_slot(_state(token="real"))  # the real folder still waits for the other apps


def test_a_real_folder_run_is_not_blocked_by_isolated_runs(state_dir, tmp_path, monkeypatch):
    iso_app = _sleeper()
    try:
        st = _iso(tmp_path / "a", "iso")
        st.update(app_pid=iso_app.pid, procs={str(iso_app.pid): ah.identity(iso_app.pid)}, phase="running")
        sf, _ = ah.session_paths(st)
        sf.parent.mkdir(parents=True, mode=0o700)
        sf.write_text(json.dumps(st))
        monkeypatch.setattr(ah, "live_app_processes",
                            lambda exclude=(): [(p, "basevault") for p in [iso_app.pid] if p not in set(exclude)])
        ah.reserve_slot(_state(token="real"))  # the isolated run's app doesn't count against the real folder
        assert json.loads(ah.SESSION_FILE.read_text())["token"] == "real"
    finally:
        iso_app.kill()
        iso_app.wait()


def test_attach_finds_an_isolated_session_by_its_folder(state_dir, tmp_path):
    ah.reserve_slot(_iso(tmp_path / "a", "a1"))
    assert ah.Harness.attach(str(tmp_path / "a")).state["token"] == "a1"
    with pytest.raises(ah.HarnessError, match="no harness session"):
        ah.Harness.attach(str(tmp_path / "other"))


def test_the_handshake_accepts_the_app_as_the_launched_process(state_dir, tmp_path):
    app = _sleeper()
    try:
        st = _iso(tmp_path / "a", "a1")
        st["socket"] = str(tmp_path / "d.sock")
        st["binary"] = f"/cache/harness/{'a' * 16}/basevault"
        ah.reserve_slot(st)
        h = ah.Harness(st)
        h._update({"launcher_pid": app.pid}, new_procs={str(app.pid): ah.identity(app.pid)})
        sock = Path(h.state["socket"])
        sock.write_text("")  # the driver's socket exists
        h.request = lambda req, timeout=None, start_s=None: {"marker": ah.MARKER, "token": st["token"], "pid": app.pid,
                                                             "build": ah.build_tag("a" * 16)}
        h._await_driver(app, timeout=5)
        assert h.state["app_pid"] == app.pid
    finally:
        app.kill()
        app.wait()


# --- one shared build per source state ------------------------------------

def test_source_key_tracks_every_kind_of_change(tmp_path):
    repo = tmp_path / "r"
    repo.mkdir()
    git = lambda *a: subprocess.run(["git", "-C", str(repo), *a], capture_output=True, check=True)  # noqa: E731
    git("init", "-q")
    (repo / ".gitignore").write_text("ignored.txt\n")
    (repo / "a.rs").write_text("one")
    git("add", ".")
    git("-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "c")
    k0 = ah.source_key(repo)
    (repo / "a.rs").write_text("two")
    k1 = ah.source_key(repo)
    (repo / "new.rs").write_text("x")
    k2 = ah.source_key(repo)
    (repo / "ignored.txt").write_text("noise")
    k3 = ah.source_key(repo)
    assert len({k0, k1, k2}) == 3 and k3 == k2
    clone = tmp_path / "r2"  # same commit, different worktree: different binary
    subprocess.run(["git", "clone", "-q", str(repo), str(clone)], check=True)
    (clone / "a.rs").write_text("two")
    (clone / "new.rs").write_text("x")
    assert ah.source_key(clone) != k2


def test_pruning_keeps_the_current_and_in_use_builds(state_dir, tmp_path, monkeypatch):
    bins = tmp_path / "harness"
    names = {"old": "0" * 16, "inuse": "1" * 16, "current": "2" * 16, "others": "3" * 16,
             "others-stale": "4" * 16, "unmarked-stale": "5" * 16, "not-ours": "notakey"}
    for k, owner in (("old", ah.REPO), ("inuse", ah.REPO), ("current", ah.REPO), ("others", "/elsewhere/wt"),
                     ("others-stale", "/elsewhere/wt"), ("unmarked-stale", None), ("not-ours", ah.REPO)):
        (bins / names[k]).mkdir(parents=True)
        (bins / names[k] / "basevault").write_text("bin")
        if owner is not None:
            (bins / names[k] / "worktree").write_text(str(owner))
    day_old = time.time() - ah.PRUNE_AFTER_S - 60
    for k in ("others-stale", "unmarked-stale"):
        os.utime(bins / names[k], (day_old, day_old))
    st = _iso(tmp_path / "a", "a1")
    st.update(binary=str(bins / names["inuse"] / "basevault"))
    sf, _ = ah.session_paths(st)
    sf.parent.mkdir(parents=True, mode=0o700)
    sf.write_text(json.dumps(st))
    monkeypatch.setattr(ah, "_session_state", lambda s: "live")
    ah._prune_binaries(bins, keep=bins / names["current"] / "basevault")
    # this worktree's old copy goes; another worktree's fresh copy stays; a day-old one goes;
    # a folder without the owner marker or the harness's name shape is never touched
    kept = {k for k, n in names.items() if (bins / n).exists()}
    assert kept == {"current", "inuse", "others", "unmarked-stale", "not-ours"}


def test_overlapping_fixture_folders_cannot_run_at_once(state_dir, tmp_path):
    outer, inner, sibling = tmp_path / "outer", tmp_path / "outer" / "inner", tmp_path / "sibling"
    ah.reserve_slot(_iso(outer, "o"))  # this test process is its live reserver
    for other in (inner, tmp_path):  # nested either way: one's vault can be the other's
        with pytest.raises(ah.HarnessError, match="overlaps"):
            ah.reserve_slot(_iso(other, "x"))
    ah.reserve_slot(_iso(sibling, "s"))


def test_overlap_check_and_claim_are_atomic_across_concurrent_reservations(state_dir, tmp_path):
    # Two processes race to reserve nested folders; exactly one may win.
    child = """
import json, sys, time
sys.path.insert(0, sys.argv[1])
import app_harness as ah
home, token = sys.argv[2], sys.argv[3]
try:
    ah.reserve_slot({"token": token, "isolated": True, "home": home, "procs": {}})
    print("ok", flush=True)
    time.sleep(5)  # the reservation is live while its reserver is
except ah.HarnessError as e:
    print(e, flush=True)
"""
    env = {**os.environ, "APP_HARNESS_STATE_DIR": str(state_dir)}
    homes = [tmp_path / "o", tmp_path / "o" / "i"]
    ps = [subprocess.Popen([sys.executable, "-c", child, str(ah.REPO / "scripts"), str(h.resolve()), f"t{i}"],
                           stdout=subprocess.PIPE, text=True, env=env) for i, h in enumerate(homes)]
    try:
        results = [p.stdout.readline().strip() for p in ps]
    finally:
        for p in ps:
            p.kill()
            p.wait()
            p.stdout.close()
    assert results.count("ok") == 1 and any("overlaps" in r for r in results), results


def test_an_ended_overlapping_run_does_not_block(state_dir, tmp_path):
    st = _iso(tmp_path / "outer", "old")
    st.update(reserver_pid=999999, reserver_ident="gone-long-ago", phase="running")
    sf, _ = ah.session_paths(st)
    sf.parent.mkdir(parents=True, mode=0o700)
    sf.write_text(json.dumps(st))
    ah.reserve_slot(_iso(tmp_path / "outer" / "inner", "new"))


@pytest.mark.parametrize("home", ["", "   "])
def test_an_empty_home_never_means_the_real_folder(state_dir, home, capsys):
    ah.reserve_slot(_state(token="real"))  # a real-folder session exists
    for cmd in (["stop", "--home", home], ["status", "--home", home], ["click", "--text", "x", "--home", home]):
        assert ah.main(cmd) == 1
        assert "--home is empty" in capsys.readouterr().err
    with pytest.raises(ah.HarnessError, match="--home is empty"):
        ah.Harness.start(home=home, log=lambda *_: None)
    assert json.loads(ah.SESSION_FILE.read_text())["token"] == "real"  # untouched


def test_run_refuses_a_step_with_its_own_home(state_dir, capsys, monkeypatch):
    monkeypatch.setattr(ah.Harness, "start", lambda *a, **k: pytest.fail("must refuse before starting"))
    assert ah.main(["run", "click --text x --home /tmp/other"]) == 1
    assert "a step can't take --home" in capsys.readouterr().err


def test_a_reused_pid_in_an_isolated_record_is_not_exempt(state_dir, tmp_path, monkeypatch):
    stranger = _sleeper()  # a real-folder app that took over a PID an isolated run recorded
    try:
        st = _iso(tmp_path / "a", "iso")
        st.update(app_pid=stranger.pid, procs={str(stranger.pid): "Mon Jan  1 00:00:00 2001"}, phase="running")
        sf, _ = ah.session_paths(st)
        sf.parent.mkdir(parents=True, mode=0o700)
        sf.write_text(json.dumps(st))
        monkeypatch.setattr(ah, "live_app_processes",
                            lambda exclude=(): [(p, "basevault") for p in [stranger.pid] if p not in set(exclude)])
        with pytest.raises(ah.HarnessError, match="another BaseVault instance"):
            ah.reserve_slot(_state(token="real"))
        monkeypatch.setattr(ah, "liveness", lambda pid, ident: "unknown")  # unreadable: not exempt either
        with pytest.raises(ah.HarnessError, match="another BaseVault instance"):
            ah.reserve_slot(_state(token="real"))
    finally:
        stranger.kill()
        stranger.wait()


def test_runs_started_in_the_same_second_get_their_own_folders(tmp_path, monkeypatch):
    class Frozen(ah._dt.datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 1, 1, 12, 0, 0)
    monkeypatch.setattr(ah._dt, "datetime", Frozen)
    runs = [ah.make_run_dir(tmp_path) for _ in range(3)]
    assert len(set(runs)) == 3 and all((r / "shots").is_dir() for r in runs)


def _fake_build(tmp_path, monkeypatch, on_build=lambda: None):
    target = tmp_path / "target"
    (target / "debug").mkdir(parents=True)
    monkeypatch.setattr(ah, "target_dir", lambda: target)
    wt = tmp_path / "wt"  # a worktree whose `dist/` the build embeds
    (wt / "dist" / "assets").mkdir(parents=True)
    (wt / "dist" / "assets" / "index-AAAA.js").write_text("x")
    monkeypatch.setattr(ah, "REPO", wt)
    keys = iter(["k" * 16, "k" * 16])
    monkeypatch.setattr(ah, "source_key", lambda repo=ah.REPO: next(keys))
    calls = []
    real_run = subprocess.run

    def run(cmd, **kw):
        if cmd[:3] != ["npm", "run", "tauri"] and not str(cmd[0]).endswith("dev-prereqs.sh"):
            return real_run(cmd, **kw)  # e.g. ps, for process identities
        calls.append(cmd)
        if cmd[:3] == ["npm", "run", "tauri"]:
            tag = kw["env"]["BASEVAULT_HARNESS_BUILD"]  # what the build bakes in
            (target / "debug" / "basevault").write_text(f"built ... {tag} ...")
            on_build()
        return subprocess.CompletedProcess(cmd, 0, "", "")
    monkeypatch.setattr(ah.subprocess, "run", run)
    return target, calls, keys


def test_the_build_lease_is_recorded_before_the_lock_is_released(state_dir, tmp_path, monkeypatch):
    target, calls, _ = _fake_build(tmp_path, monkeypatch)
    st = _iso(tmp_path / "a", "a1")
    ah.reserve_slot(st)
    h = ah.Harness(st)
    seen = {}
    real_prune = ah._prune_binaries

    def prune(bins, keep):  # runs inside the build lock
        seen["leased"] = json.loads(ah.session_paths(st)[0].read_text()).get("binary")
        real_prune(bins, keep)
    monkeypatch.setattr(ah, "_prune_binaries", prune)
    b = ah.ensure_harness_binary(h, log=lambda *_: None)
    assert seen["leased"] == str(b) and b.read_text().startswith("built ")
    assert (b.parent / "worktree").read_text() == str(ah.REPO)
    assert sum(c[0].endswith("dev-prereqs.sh") for c in calls) == 1  # prerequisites once, under the lock


def test_a_build_is_discarded_when_the_source_changed_meanwhile(state_dir, tmp_path, monkeypatch):
    target, _, _ = _fake_build(tmp_path, monkeypatch)
    keys = iter(["a" * 16, "b" * 16])
    monkeypatch.setattr(ah, "source_key", lambda repo=ah.REPO: next(keys))
    st = _iso(tmp_path / "a", "a1")
    ah.reserve_slot(st)
    with pytest.raises(ah.HarnessError, match="changed while"):
        ah.ensure_harness_binary(ah.Harness(st), log=lambda *_: None)
    assert [p.name for p in (target / ah.HARNESS_BIN_DIR_NAME).iterdir() if not p.name.startswith(".")] == []


def test_an_isolated_run_refuses_a_page_not_from_its_embedded_frontend(state_dir, tmp_path, monkeypatch):
    home = tmp_path / "fixture"
    (home / ".basevault").mkdir(parents=True)
    data = tmp_path / "data"
    data.mkdir()
    monkeypatch.setattr(ah, "data_dir", lambda: data)
    real_popen = subprocess.Popen
    launched = []

    def popen(args, *a, **k):
        if list(args) != ["/fake/harness/basevault"]:
            return real_popen(args, *a, **k)
        p = real_popen(["sleep", "60"], start_new_session=True, stdout=k.get("stdout"), stderr=k.get("stderr"))
        launched.append(p)
        return p
    monkeypatch.setattr(ah.subprocess, "Popen", popen)
    monkeypatch.setattr(ah, "ensure_harness_binary",
                        lambda h, log=print: h._update({"binary": "/fake/harness/basevault"}))

    def driver_up(self, proc, timeout):
        self._update({"app_pid": proc.pid}, new_procs={str(proc.pid): ah.identity(proc.pid)})
    monkeypatch.setattr(ah.Harness, "_await_driver", driver_up)
    monkeypatch.setattr(ah.Harness, "_await_page", lambda self, timeout=120: None)
    monkeypatch.setattr(ah.Harness, "_arm_and_prove_guard", lambda self: None)
    monkeypatch.setattr(ah.Harness, "_read", lambda self, kind, **a: {"w": 1, "h": 1, "origin": "http://localhost:1420"})
    monkeypatch.setattr(ah.Harness, "_wait_until_idle", lambda self, *a, **k: True, raising=False)
    monkeypatch.setattr(ah, "QUIT_WAIT", 0.5)
    try:
        with pytest.raises(ah.HarnessError, match="not its embedded frontend"):
            ah.Harness.start(home=str(home), settle=0, log=lambda *_: None)
        assert launched and launched[0].wait(timeout=10) is not None
    finally:
        for p in launched:
            if p.poll() is None:
                p.kill()
                p.wait()


def test_a_pre_upgrade_fixture_reservation_blocks_an_overlapping_isolated_run(state_dir, tmp_path):
    # An older harness recorded its fixture run in the global session file.
    state_dir.mkdir(mode=0o700)
    old = _state(token="old", home=str((tmp_path / "fx").resolve()))
    old.update(reserver_pid=os.getpid(), reserver_ident=ah.identity(os.getpid()), phase="running")
    ah.SESSION_FILE.write_text(json.dumps(old))
    for home in (tmp_path / "fx", tmp_path / "fx" / "inner"):
        with pytest.raises(ah.HarnessError, match="older harness"):
            ah.reserve_slot(_iso(home, "new"))
    ah.reserve_slot(_iso(tmp_path / "other", "new"))  # no overlap: fine


def test_a_real_folder_session_does_not_block_fixtures_under_home(state_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(ah.Path, "home", classmethod(lambda cls: tmp_path))
    state_dir.mkdir(mode=0o700)
    real = _state(token="real", home=str(tmp_path))
    real.update(reserver_pid=os.getpid(), reserver_ident=ah.identity(os.getpid()), phase="running")
    ah.SESSION_FILE.write_text(json.dumps(real))
    ah.reserve_slot(_iso(tmp_path / "fixtures" / "a", "a"))


def test_steps_wait_until_start_has_finished_every_check(state_dir, tmp_path, capsys):
    st = _iso(tmp_path / "a", "a1")
    ah.reserve_slot(st)  # phase "starting": armed or not, the origin isn't verified yet
    for phase in ("starting", "launching"):
        h = ah.Harness(st)
        h._update({"phase": phase})
        assert ah.main(["click", "--text", "x", "--home", str(tmp_path / "a")]) == 1
        assert "not running" in capsys.readouterr().err
        with pytest.raises(ah.HarnessError, match="not running"):
            ah.Harness.attach_ready(str(tmp_path / "a"))
    assert ah.Harness.attach(str(tmp_path / "a")).state["token"] == "a1"  # status/stop still attach


def test_only_the_build_for_this_source_key_is_published(tmp_path):
    b = tmp_path / "bin"
    b.write_bytes(b"\x7fELF... " + ah.build_tag("a" * 16).encode() + b" ...")
    assert ah.built_by_this_build(b, "a" * 16) is None
    # same worktree path and frontend, different native code (another source state): its own tag
    assert "isn't the one built" in ah.built_by_this_build(b, "b" * 16)
    # a dev build, or any build the harness didn't make: no tag at all
    b.write_bytes(b"\x7fELF... /wt/src-tauri index-AAAA.js ...")
    assert "isn't the one built" in ah.built_by_this_build(b, "a" * 16)


def test_a_replaced_build_output_is_not_published_and_retries_rebuild(state_dir, tmp_path, monkeypatch):
    repo_bytes = {"n": 0}

    def swap():  # another worktree's embedded build lands in the shared target dir after ours returns
        repo_bytes["n"] += 1
        (target / "debug" / "basevault").write_bytes(b"built ... " + ah.build_tag("e" * 16).encode())
    target, calls, _ = _fake_build(tmp_path, monkeypatch, on_build=lambda: swap())
    monkeypatch.setattr(ah, "source_key", lambda repo=ah.REPO: "k" * 16)
    st = _iso(tmp_path / "a", "a1")
    ah.reserve_slot(st)
    h = ah.Harness(st)
    for _ in range(2):
        with pytest.raises(ah.HarnessError, match="isn't the one built"):
            ah.ensure_harness_binary(h, log=lambda *_: None)
    assert repo_bytes["n"] == 2  # nothing poisoned the key: the retry built again
    assert not (target / ah.HARNESS_BIN_DIR_NAME / ("k" * 16)).exists()


def _leased(tmp_path, monkeypatch, name, key="c" * 16):
    """A session reserved on its own fixture, leasing the cached copy `key`."""
    bins = tmp_path / "target" / ah.HARNESS_BIN_DIR_NAME
    b = bins / key / "basevault"
    if not b.exists():
        b.parent.mkdir(parents=True)
        b.write_text("copy")
    monkeypatch.setattr(ah, "target_dir", lambda: tmp_path / "target")
    st = _iso(tmp_path / name, name)
    ah.reserve_slot(st)  # this test process is the live reserver
    h = ah.Harness(st)
    h._update({"binary": str(b), "binary_ino": b.stat().st_ino})
    return h, b


def test_a_copy_that_fails_its_launch_check_is_evicted_so_retries_rebuild(state_dir, tmp_path, monkeypatch):
    h, b = _leased(tmp_path, monkeypatch, "a")
    ah.evict_binary(h)
    assert not b.parent.exists()


def test_eviction_never_pulls_a_copy_another_live_start_leases(state_dir, tmp_path, monkeypatch):
    h1, b = _leased(tmp_path, monkeypatch, "a")
    h2, _ = _leased(tmp_path, monkeypatch, "b")  # a second start, waiting to launch the same copy
    ah.evict_binary(h1)
    assert b.exists()
    ah.session_paths(h2.state)[0].unlink()  # the second start ended
    ah.evict_binary(h1)
    assert not b.parent.exists()


def test_eviction_never_takes_a_newer_copy_at_the_same_path(state_dir, tmp_path, monkeypatch):
    h, b = _leased(tmp_path, monkeypatch, "a")
    b.unlink()
    b.write_text("a newer generation published at the same path")  # new inode
    ah.evict_binary(h)
    assert b.exists()


def test_eviction_stays_inside_the_cache(state_dir, tmp_path, monkeypatch):
    h, _ = _leased(tmp_path, monkeypatch, "a")
    outside = tmp_path / "elsewhere" / ("d" * 16) / "basevault"
    outside.parent.mkdir(parents=True)
    outside.write_text("x")
    h._update({"binary": str(outside), "binary_ino": outside.stat().st_ino})
    ah.evict_binary(h)
    assert outside.exists()


def test_the_launched_app_must_report_this_sessions_build(state_dir, tmp_path, monkeypatch):
    app = _sleeper()
    try:
        h, b = _leased(tmp_path, monkeypatch, "a")
        h._update({"launcher_pid": app.pid, "socket": str(tmp_path / "d.sock")})
        Path(h.state["socket"]).write_text("")
        ping = {"marker": ah.MARKER, "token": h.state["token"], "pid": app.pid}
        h.request = lambda req, timeout=None, start_s=None: {**ping, "build": ah.build_tag("f" * 16)}
        with pytest.raises(ah.HarnessError, match="refusing it"):
            h._await_driver(app, timeout=5)
        assert not b.parent.exists()  # dropped, so the next start rebuilds
        h.request = lambda req, timeout=None, start_s=None: {**ping, "build": ah.build_tag(b.parent.name)}
        h._await_driver(app, timeout=5)
        assert h.state["app_pid"] == app.pid
    finally:
        app.kill()
        app.wait()


def test_a_failed_overlapping_stop_never_makes_an_unfinished_start_ready(state_dir, tmp_path, monkeypatch):
    # Startup cleanup is in progress (phase "stopping"), the start never
    # finished its checks; a second stop overlaps and fails.
    st = _iso(tmp_path / "a", "a1")
    st["established"] = False  # as start records it
    ah.reserve_slot(st)
    h = ah.Harness(st)
    h._update({"phase": "stopping"})
    monkeypatch.setattr(ah.Harness, "_end_processes",
                        lambda self, first_wait: (_ for _ in ()).throw(ah.HarnessError("couldn't confirm exit")))
    monkeypatch.setattr(ah.Harness, "_remember_children", lambda self, must_own=True: None)
    with pytest.raises(ah.HarnessError, match="couldn't confirm exit"):
        ah.Harness.attach(str(tmp_path / "a")).stop(log=lambda *_: None)
    cur = json.loads(ah.session_paths(st)[0].read_text())
    assert cur["established"] is False and cur["phase"] != "running"
    with pytest.raises(ah.HarnessError, match="not running"):
        ah.Harness.attach_ready(str(tmp_path / "a"))


def test_sessions_from_an_older_harness_keep_their_phase_meaning():
    assert ah._established({"phase": "running"}) and ah._established({"phase": "stopping"})
    assert not ah._established({"phase": "launching"})
    assert not ah._established({"phase": "running", "established": False})
