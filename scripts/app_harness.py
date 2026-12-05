#!/usr/bin/env python3
"""Drive the real BaseVault dev app from a worktree, the way a person does:
start it, do something, take a screenshot, turn it off.

    scripts/app-harness run 'click --text Settings' 'wait --text "Your name"' 'snap settings'

Runs the worktree's ordinary dev build (`npm run tauri dev`) against the REAL
data folder (~/.basevault). The app's dev-only UI driver (src-tauri/src/
ui_driver.rs, absent from release builds) listens on a per-session,
owner-only socket; input is native mouse/keyboard events handed to the app's
own window, so nothing needs an OS permission and the real cursor is never
moved.

Guard rails, because this is the user's real vault:
  * One app at a time. `start` reserves the single harness slot atomically
    and refuses if any BaseVault instance (installed app or any worktree's
    dev build), an engine host, or the dev ports are live. `stop` only
    signals processes this session launched, re-checking each one's identity
    (pid + start time) first.
  * Look-but-do-not-change by default. The app's command dispatch rejects
    every write a harness step causes whose class the session didn't allow
    (chat, files, settings, destructive, external; an isolated fixture
    implies destructive). Before any step runs the harness PROVES the guard
    is active with a probe command; if it can't, the run refuses.
  * The guard is about what the harness drives. A person using the app by
    hand (their click or key came last) gets a normal app: real file
    picker, real dialogs, nothing blocked. A harness step that opens a file
    picker fails at once (use `drop`).
  * Dialogs never open a native panel. The app's confirm / ask / message
    dialogs take the answer a `dialog accept|decline` step scripted for the
    next click, key, typing or drop, usable from when that input runs until
    DIALOG_WAIT_S later. A dialog with no answer is declined, and it, an
    unused answer, or one found only at the end fails the step or the run.
    Answering is not a write: what the app does after an accept still needs
    its own write class.
  * stop is a normal quit, like closing the window: best effort, it first
    waits (with progress and a time limit) until the app shows no running
    job and no streaming chat answer. Work that starts in the instant
    between that check and the quit can still be interrupted, exactly as
    when a person quits.
  * Every run ends with a report of each file created, modified, or deleted
    under ~/.basevault and the vault folder, split into "during launch" (the
    app's own startup) and "during the steps".
  * Screenshots contain real personal data. The app writes them only into
    this run's folder in the local-only data dir (a git repo with no
    remote), by name. Never attach them to GitHub; PR evidence is text only.

Usable as a module from scenario scripts:

    from app_harness import Harness
    with Harness.start(allow={"chat"}) as h:
        h.click(text="Settings")
        h.snap("settings")
"""

from __future__ import annotations

import argparse
import datetime as _dt
import fcntl
import hashlib
import json
import os
import re
import secrets
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

REPO = Path(__file__).resolve().parent.parent
MARKER = "basevault-dev-ui-driver"  # must match ui_driver.rs MARKER
DENIED = "ui-driver guard denied"  # must match ui_driver.rs DENIED
GUARD_PROBE = "ui_driver_guard_probe"  # must match ui_driver.rs GUARD_PROBE
PERSON_ONLY = "person-only"  # must match ui_driver.rs PERSON_ONLY
CLASSES = ("chat", "files", "settings", "destructive", "external")

# Unix socket paths are capped near 104 bytes on macOS, so the session dir
# lives under /tmp rather than $TMPDIR (whose path alone is ~50 bytes).
STATE_DIR = Path(os.environ.get("APP_HARNESS_STATE_DIR") or f"/tmp/bvh-{os.getuid()}")
SESSION_FILE = STATE_DIR / "session.json"  # the real-folder slot (one at a time)
SLOT_LOCK = STATE_DIR / "slot.lock"
# Isolated (--home) runs: one session + lock per data folder, under here.
SESSIONS_DIR_NAME = "sessions"
# Isolated runs launch a debug binary with the frontend embedded (no Vite,
# no port), copied here per source state and shared by the worktree's runs.
HARNESS_BIN_DIR_NAME = "harness"
EMBEDDED_ORIGIN = "tauri://localhost"  # where a built (not dev-served) frontend loads from on macOS

DEV_PORTS = (1420, 1421)  # vite dev server + HMR (vite.config.js, strictPort)
QUIT_WAIT = 20.0  # seconds a Cmd-Q-style quit gets before TERM, then KILL
# How long stop() lets running jobs (ingest, consolidation) finish before it
# quits the app anyway. Quitting mid-job leaves the vault with an orphaned
# job that the next launch has to settle and redo.
JOB_WAIT = 30 * 60.0
FREEZE_REPORT_S = 3.0  # an input op that waited longer is reported as a UI freeze
# Input must START on the app's main thread within this, or it expires (and
# is guaranteed not to run): a click aimed at coordinates computed earlier
# must not land seconds later on a page that has changed.
INPUT_START_S = 5.0
INPUT_BUDGET_S = 120.0  # keep re-aiming and retrying expired input this long
READ_TIMEOUT_S = 10.0   # one fixed read, unless a wait's own deadline is sooner
EXPIRED = "expired, not executed"  # must match ui_driver.rs EXPIRED
UNKNOWN = "outcome unknown"        # must match ui_driver.rs UNKNOWN
MIN_FREE_GB = 5
DIALOG_WAIT_S = 10.0  # how long a dialog answer stays usable after its input runs (the driver expires it)
DIALOG_SLACK_S = 2.0  # on top of that, for the expiry record to reach the harness
# Before a scripted input, wait this long after this session's last recorded
# harness input, so an earlier step's dialog shows up and fails the step
# first. A delay, not proof of quiet: a person's input or another attached
# client's in-flight input isn't counted.
DIALOG_QUIET_S = 1.5


class HarnessError(Exception):
    """A harness step failed; message is printed as-is."""


class WriteBlocked(HarnessError):
    pass


class WaitTimeout(HarnessError):
    pass


class InputExpired(HarnessError):
    """The op never started on the app's main thread; it will not run."""


class OutcomeUnknown(HarnessError):
    """The op started but didn't finish in time; it may or may not have acted."""


class DialogUnanswered(HarnessError):
    """A dialog opened with no matching scripted answer (it was declined), or
    a scripted answer went unused."""


# ── processes ───────────────────────────────────────────────────────────


def _ps() -> List[tuple]:
    out = subprocess.run(["ps", "-axo", "pid=,ppid=,command="], capture_output=True, text=True).stdout
    rows = []
    for line in out.splitlines():
        parts = line.strip().split(None, 2)
        if len(parts) == 3 and parts[0].isdigit():
            rows.append((int(parts[0]), int(parts[1]), parts[2]))
    return rows


APP_PROC_RE = re.compile(
    r"(BaseVault\.app/Contents/MacOS/basevault|(^|/)target/(debug|release)/basevault)(\s|$)"
    r"|-m engine\.host(\s|$)"
)


def live_app_processes(exclude: Iterable[int] = ()) -> List[tuple]:
    skip = set(exclude) | {os.getpid()}
    return [(p, c) for p, _pp, c in _ps() if p not in skip and APP_PROC_RE.search(c)]


def port_listeners(port: int) -> List[int]:
    out = subprocess.run(["lsof", "-nP", f"-iTCP:{port}", "-sTCP:LISTEN", "-t"],
                         capture_output=True, text=True).stdout
    return [int(p) for p in out.split() if p.isdigit()]


def descendants(root: int) -> List[int]:
    kids: Dict[int, List[int]] = {}
    for p, pp, _c in _ps():
        kids.setdefault(pp, []).append(p)
    out, todo = [], [root]
    while todo:
        for k in kids.get(todo.pop(), []):
            out.append(k)
            todo.append(k)
    return out


def identity(pid: int) -> Optional[str]:
    """A process's start time, or None if it is gone (or a zombie). Recorded
    at launch and re-checked before every signal, so a recycled pid is never
    mistaken for one we launched."""
    try:  # reap our own exited child so it doesn't linger as a zombie
        os.waitpid(pid, os.WNOHANG)
    except ChildProcessError:
        pass
    r = subprocess.run(["ps", "-o", "stat=,lstart=", "-p", str(pid)], capture_output=True, text=True)
    line = r.stdout.strip()
    if r.returncode != 0 or not line or line.startswith("Z"):
        return None
    return line.split(None, 1)[1] if " " in line else None


def same_process(pid: int, ident: Optional[str]) -> bool:
    return liveness(pid, ident) == "same"


def _ps_start_time(pid: int) -> Optional[str]:
    """`ps` view of a process: its start time, "" if it is a zombie, None if
    the read failed or returned nothing usable."""
    try:
        r = subprocess.run(["ps", "-o", "stat=,lstart=", "-p", str(pid)], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    line = r.stdout.strip()
    if r.returncode != 0 or not line:
        return None
    if line.startswith("Z"):
        return ""
    return line.split(None, 1)[1] if " " in line else None


def liveness(pid: int, ident: Optional[str]) -> str:
    """Is `pid` still the process recorded as `ident`? "same", "gone", or
    "unknown" — no recorded identity, or a process exists but its identity
    couldn't be read. Only "gone" may be treated as exited."""
    try:  # reap our own exited child so it doesn't linger as a zombie
        os.waitpid(pid, os.WNOHANG)
    except ChildProcessError:
        pass
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return "gone"  # verified absent, with or without a recorded identity
    except PermissionError:
        pass  # exists (another user's process: not ours)
    if not ident:
        return "unknown"  # a process exists there but we never recorded which one
    started = _ps_start_time(pid)
    if started is None:
        return "unknown"
    if started == "" or started != ident:
        return "gone"  # a zombie, or the pid now belongs to another process
    return "same"


def _signal(pid: int, sig: int) -> None:
    try:
        os.kill(pid, sig)
    except (ProcessLookupError, PermissionError):
        pass


# ── data dir + files ────────────────────────────────────────────────────


def data_dir() -> Path:
    """The local-only data dir: the only place screenshots, logs and change
    reports (all of which can hold real personal data) may be written."""
    raw = os.environ.get("BASEVAULT_DATA_DIR") or str(REPO / "data")
    d = Path(raw).resolve()
    if not d.is_dir():
        raise HarnessError(f"data dir {d} not found (symlink {REPO / 'data'} or set BASEVAULT_DATA_DIR)")
    if d == REPO or REPO in d.parents:
        raise HarnessError(f"data dir {d} is inside the repo; refusing to write real data there")
    r = subprocess.run(["git", "-C", str(d), "remote"], capture_output=True, text=True)
    if r.returncode != 0 or r.stdout.strip():
        raise HarnessError(f"data dir {d} must be a git repo with NO remote (found: {r.stdout.strip() or r.stderr.strip()})")
    return d


def make_run_dir(base: Path) -> Path:
    """Create this run's folder under the data dir. Every component is
    created fresh or must be a real directory: a symlink anywhere on the
    path would let real data land outside the local-only dir."""
    parent = base / "harness-runs" / REPO.name
    cur = base
    for part in parent.relative_to(base).parts:
        cur = cur / part
        try:
            os.mkdir(cur, 0o700)
        except FileExistsError:
            pass
        if cur.is_symlink() or not cur.is_dir():
            raise HarnessError(f"{cur} is not a plain directory; refusing to write there")
    # The run's own folder must be newly created by this call: concurrent
    # runs from one worktree in the same second get distinct folders.
    stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    for n in range(1, 1000):
        run = parent / (stamp if n == 1 else f"{stamp}-{n}")
        try:
            os.mkdir(run, 0o700)
            break
        except FileExistsError:
            continue
    else:
        raise HarnessError(f"couldn't allocate a run folder under {parent}")
    (run / "shots").mkdir(mode=0o700)
    if run.resolve() != run or base not in run.resolve().parents:
        raise HarnessError(f"run dir {run} resolves outside the data dir")
    return run


def open_new(path: Path, mode: str = "w"):
    """Open a file that must not exist yet, never following a symlink."""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    return os.fdopen(fd, mode)


def watched_roots(home: Path) -> List[Path]:
    roots = [home / ".basevault"]
    vault = home / "Documents" / "BaseVault"
    try:
        cfg = json.loads((home / ".basevault" / "config.json").read_text())
        if str(cfg.get("obsidian_vault_path") or "").strip():
            vault = Path(cfg["obsidian_vault_path"].strip()).expanduser()
    except (OSError, ValueError):
        pass
    roots.append(vault)
    return [r for r in roots if r.exists()]


def file_index(roots: Iterable[Path]) -> Dict[str, List[int]]:
    idx: Dict[str, List[int]] = {}
    for root in roots:
        for dirpath, _dirs, files in os.walk(root):
            for name in files:
                p = os.path.join(dirpath, name)
                try:
                    st = os.lstat(p)
                except OSError:
                    continue
                idx[p] = [st.st_mtime_ns, st.st_size]
    return idx


def change_report(before: Dict[str, List[int]], after: Dict[str, List[int]]) -> Dict[str, List[str]]:
    return {
        "created": sorted(set(after) - set(before)),
        "modified": sorted(p for p in set(after) & set(before) if after[p] != before[p]),
        "deleted": sorted(set(before) - set(after)),
    }


def describe_dialog(d: Dict[str, Any], limit: int = 100) -> str:
    """One line for a dialog record: its kind, title, message (shortened) and
    answer; or, for an answer spent unused, the answer."""
    if d.get("kind") == "unknown":
        return "app records"
    if d.get("kind") == "unused":
        return f"scripted {d.get('answer')}" + (f" for {d['expect']!r}" if d.get("expect") else "") + " (unused)"
    if d.get("answer") == "person":  # the person opened it: shown to them for real
        title = f" {d['title']!r}" if d.get("title") else ""
        return f"{d.get('kind')}{title} → shown to the person"
    msg = " ".join(str(d.get("message") or "").split())
    msg = msg if len(msg) <= limit else msg[:limit - 1] + "…"
    title = f" {d['title']!r}" if d.get("title") else ""
    return f"{d.get('kind')}{title} {msg!r} → {d.get('answer')}"


def blocked_message(blocked: List[Dict[str, Any]]) -> str:
    """What a step's blocked actions were and what to do about them."""
    parts = []
    pickers = [b for b in blocked if b["class"] == PERSON_ONLY]
    if pickers:
        parts.append(", ".join(b["cmd"] for b in pickers) + " opens a native file or folder picker, which only "
                     "a person can answer; to add files from a step, use `drop`")
    rest = [b for b in blocked if b["class"] != PERSON_ONLY]
    if rest:
        classes = sorted({b["class"] for b in rest})
        parts.append("blocked action(s) — not allowed in this session: " +
                     ", ".join(f"{b['cmd']} ({b['class']})" for b in rest) +
                     f". Allow with --allow {','.join(classes)} if the scenario intends it")
    return "; ".join(parts) + "."


def record_key(r: Dict[str, Any]) -> Any:
    """A record's identity: its driver sequence number."""
    return r["seq"] if r.get("seq") is not None else json.dumps(r, sort_keys=True)


def dialog_failure(bad: Iterable[Dict[str, Any]]) -> str:
    return ("; ".join(f"{describe_dialog(d)}: {d.get('error') or 'failed'}" for d in bad)
            + ". Script it right before the input that opens it: 'dialog accept --expect TEXT' before a click "
              "on the tagged control that asks, or 'dialog decline' before any click, key, typing or drop.")


def dialog_failures(shown: Iterable[Dict[str, Any]], mine: Optional[str], every: bool) -> List[Dict[str, Any]]:
    """The failed dialog records a step owns: those of no scripted answer or
    of its own (`mine`), or all of them (`every`). Another attached command's
    answer is that command's to report (it finds the record in the session)."""
    return [d for d in shown if d.get("error") and (every or d.get("answer_id") in (None, mine))]


def trailing_unused(answer: Dict[str, Any]) -> Dict[str, Any]:
    return {"kind": "unused", "expect": answer.get("expect"), "answer_id": answer.get("id"),
            "answer": "accept" if answer.get("accept") else "decline",
            "error": "the scripted answer wasn't used: no click, key, typing or drop followed it"}


def summarize_changes(rep: Dict[str, List[str]], home: str, limit: int = 15) -> str:
    lines = []
    for kind in ("created", "modified", "deleted"):
        paths = rep[kind]
        groups: Dict[str, int] = {}
        for p in paths:
            rel = p.replace(home, "~", 1)
            key = "/".join(rel.split("/")[:3])
            groups[key] = groups.get(key, 0) + 1
        lines.append(f"    {kind}: {len(paths)}" + ("" if not groups else "  (" + ", ".join(
            f"{k} {n}" for k, n in sorted(groups.items(), key=lambda kv: -kv[1])) + ")"))
        for p in paths[:limit]:
            lines.append("        " + p.replace(home, "~", 1))
        if len(paths) > limit:
            lines.append(f"        … {len(paths) - limit} more")
    return "\n".join(lines)


# ── the single harness slot ─────────────────────────────────────────────


def session_paths(state: Dict[str, Any]):
    """(session file, lock file) for a session: the single real-folder slot,
    or — for an isolated run — one pair per data folder, so runs on
    different fixtures never contend and two on the same one can't coexist."""
    if state.get("isolated"):
        key = hashlib.sha256(str(state["home"]).encode()).hexdigest()[:16]
        d = STATE_DIR / SESSIONS_DIR_NAME
        return d / f"{key}.json", d / f"{key}.lock"
    return SESSION_FILE, SLOT_LOCK


def home_arg(home: Optional[str]) -> Optional[str]:
    """`--home` as given: None when absent; an explicitly empty value (e.g.
    an unset shell variable) is an error, never "the real folder"."""
    if home is None:
        return None
    if not str(home).strip():
        raise HarnessError("--home is empty; pass a fixture folder, or leave --home out for the real folder")
    return str(Path(home).resolve())


def _overlaps(a: str, b: str) -> bool:
    pa, pb = Path(a), Path(b)
    return pa == pb or pa in pb.parents or pb in pa.parents


def isolated_sessions() -> List[Dict[str, Any]]:
    d = STATE_DIR / SESSIONS_DIR_NAME
    out = []
    for f in sorted(d.glob("*.json")) if d.exists() else []:
        try:
            out.append(json.loads(f.read_text()))
        except (OSError, ValueError):
            continue
    return out


def session_file_for(home: Optional[str]) -> Path:
    """The session file a command addresses: the real-folder slot without
    --home, else that data folder's isolated session."""
    home = home_arg(home)
    return session_paths({"isolated": True, "home": home} if home is not None else {})[0]


class _SlotLock:
    """Exclusive lock for every session state transition (reserve, launch,
    stop), so a stop can't release a slot mid-start."""

    def __init__(self, lock_path: Optional[Path] = None):
        self.path = lock_path or SLOT_LOCK

    def __enter__(self):
        for d in (STATE_DIR, self.path.parent):
            d.mkdir(mode=0o700, exist_ok=True)
            if d.is_symlink() or d.stat().st_uid != os.getuid():
                raise HarnessError(f"{d} must be a directory owned by you")
            os.chmod(d, 0o700)
        self.f = open(self.path, "a+")
        fcntl.flock(self.f, fcntl.LOCK_EX)
        return self

    def __exit__(self, *exc):
        self.f.close()  # releases the flock


def _read_session(path: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    try:
        return json.loads((path or SESSION_FILE).read_text() or "{}")
    except (OSError, ValueError):
        return None


def _write_session(state: Dict[str, Any], path: Optional[Path] = None) -> None:
    path = path or SESSION_FILE
    tmp = path.with_suffix(".tmp")
    if tmp.exists():
        tmp.unlink()
    with open_new(tmp) as f:
        f.write(json.dumps(state))
    os.replace(tmp, path)


def validate_fixture_home(home: Path, real_home: Path) -> None:
    """`--home` must isolate every store the app will touch. Refuse, before
    anything is spawned, if any symlink in the fixture resolves outside it,
    or its config points a write target (vault folder, export folder)
    outside it — a copied config can carry the real vault's absolute path."""
    h = home.resolve()
    rh = real_home.resolve()
    if h == rh or h in rh.parents:
        raise HarnessError(f"--home {h} is the real home (or contains it); that is not a fixture")
    problems = []
    for dirpath, dirs, files in os.walk(h):  # does not follow symlinks
        for n in dirs + files:
            p = Path(dirpath) / n
            if p.is_symlink():
                t = p.resolve()
                if not (t == h or h in t.parents):
                    problems.append(f"symlink {p} -> {t}")
    cfg_path = h / ".basevault" / "config.json"
    if cfg_path.exists():
        try:
            cfg = json.loads(cfg_path.read_text())
        except ValueError as e:
            raise HarnessError(f"fixture config {cfg_path} is not valid JSON: {e}")
        for key in ("obsidian_vault_path", "export_dir"):
            v = str(cfg.get(key) or "").strip()
            if not v:
                continue
            t = Path(v)
            if not t.is_absolute():
                problems.append(f"config {key} is not an absolute path: {v!r}")
            elif not (t.resolve() == h or h in t.resolve().parents):
                problems.append(f"config {key} points outside the fixture: {v}")
    if problems:
        raise HarnessError("--home fixture is not isolated; refusing before launch:\n  " + "\n  ".join(problems))


def launch_env(extra: Dict[str, str]) -> Dict[str, str]:
    """The launch environment: the caller's, minus any inherited BASEVAULT_*
    overrides (several redirect stores, e.g. BASEVAULT_VAULT_ROOT), plus the
    driver's own variables."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("BASEVAULT_")}
    env.update(extra)
    return env


_OPEN_STATES = {"pending", "running"}
_KNOWN_STATES = _OPEN_STATES | {"completed", "failed", "cancelled", "paused"}


def ledger_open_jobs(home: Path) -> Optional[List[Dict[str, Any]]]:
    """Jobs the app's job ledger records as in flight, read the way the
    engine reads it (engine/job_ledger.py): pending/running, plus legacy
    rows with no state and no finish time. None means UNKNOWN (unreadable or
    not the expected shape), which must never be taken as idle. A ledger
    that doesn't exist yet means no job was ever recorded: known-empty."""
    path = home / ".basevault" / "jobs-manifest.json"
    raw: Any = None
    for _ in range(5):  # the app may be replacing it as we read
        try:
            raw = json.loads(path.read_text())
            break
        except FileNotFoundError:
            return []
        except (OSError, ValueError):
            time.sleep(0.2)
    else:
        return None
    if not isinstance(raw, list):
        return None
    open_jobs = []
    for e in raw:
        # The engine skips malformed rows; so do we.
        if not isinstance(e, dict) or not all(isinstance(e.get(k), str) for k in ("job_id", "kind", "started_at")):
            continue
        state = e.get("state", e.get("outcome"))
        if isinstance(state, str) and state in _KNOWN_STATES:
            is_open = state in _OPEN_STATES
        elif isinstance(state, str) and state:
            is_open = False  # unknown non-empty legacy outcome: the engine reads it as completed
        else:
            is_open = e.get("finished_at") is None  # legacy open row
        if is_open:
            open_jobs.append(e)
    return open_jobs


def recorded_pids(st: Dict[str, Any], with_reserver: bool) -> Dict[str, Optional[str]]:
    """Every PID a session recorded, with its identity if one was stored:
    the tracked processes, the app (even if its identity never was), and
    optionally the process that reserved the slot. The one inventory both
    reservation and teardown decide from; only entries with a verified
    identity are ever signalled."""
    pids: Dict[str, Optional[str]] = dict(st.get("procs") or {})
    if st.get("app_pid"):
        pids.setdefault(str(st["app_pid"]), None)
    if with_reserver and int(st.get("reserver_pid") or -1) > 0:
        pids.setdefault(str(st["reserver_pid"]), st.get("reserver_ident"))
    return {p: ident for p, ident in pids.items() if int(p) > 0}


def target_dir() -> Path:
    """Cargo's target dir for this worktree (CARGO_TARGET_DIR if set)."""
    env = os.environ.get("CARGO_TARGET_DIR")
    return Path(env).resolve() if env else REPO / "src-tauri" / "target"


def source_key(repo: Path = REPO) -> str:
    """Identifies the binary a build would produce: the worktree (a debug
    build bakes in its absolute python/ and sidecar paths), HEAD, and every
    uncommitted change, untracked files included."""
    def git(*args: str) -> bytes:
        return subprocess.run(["git", "-C", str(repo), *args], capture_output=True).stdout
    h = hashlib.sha256()
    h.update(str(repo.resolve()).encode())
    h.update(git("rev-parse", "HEAD"))
    h.update(git("diff", "HEAD", "--binary"))
    for rel in sorted(git("ls-files", "--others", "--exclude-standard", "-z").split(b"\0")):
        f = repo / rel.decode(errors="replace")
        if rel and f.is_file() and not f.is_symlink():
            h.update(rel)
            h.update(f.read_bytes())
    return h.hexdigest()[:16]


def ensure_harness_binary(h: "Harness", log=print) -> Path:
    """Select (building if needed) the worktree's debug app binary with the
    frontend embedded, and record it in `h`'s session before the build lock
    is released — that record is the lease pruning honours. Built once per
    source state and shared by the worktree's isolated runs; builds reuse
    the existing target dir (no second one). Prerequisites run here, once,
    under the same lock."""
    bins = target_dir() / HARNESS_BIN_DIR_NAME
    bins.mkdir(parents=True, exist_ok=True)
    with open(bins / ".build.lock", "a+") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        key = source_key()  # after the wait: what's built is what's checked out now
        binary = bins / key / "basevault"
        if not binary.exists():
            prereq = subprocess.run([str(REPO / "scripts" / "dev-prereqs.sh")], capture_output=True, text=True)
            if prereq.returncode != 0:
                raise HarnessError("dev-prereqs.sh failed:\n" + prereq.stdout + prereq.stderr)
            free_gb = shutil.disk_usage(bins).free / 1e9
            if free_gb < MIN_FREE_GB:
                raise HarnessError(f"only {free_gb:.1f} GB free; refusing to build under {MIN_FREE_GB} GB")
            log(f"app-harness: building the isolated-run app for this worktree ({key})")
            r = subprocess.run(["npm", "run", "tauri", "build", "--", "--debug", "--no-bundle"], cwd=REPO,
                               env=launch_env({"BASEVAULT_HARNESS_BUILD": build_tag(key)}),
                               capture_output=True, text=True)
            built = target_dir() / "debug" / "basevault"
            if r.returncode != 0 or not built.exists():
                raise HarnessError("isolated-run build failed:\n" + (r.stdout + r.stderr)[-3000:])
            staging = bins / f".staging-{key}-{os.getpid()}"
            shutil.rmtree(staging, ignore_errors=True)
            staging.mkdir()
            shutil.copy2(built, staging / "basevault")
            problem = ("the worktree changed while the isolated-run app was building" if source_key() != key
                       else built_by_this_build(staging / "basevault", key))
            if problem:
                shutil.rmtree(staging, ignore_errors=True)
                raise HarnessError(f"{problem}; not publishing it. Start again.")
            (staging / "worktree").write_text(str(REPO))
            os.replace(staging, binary.parent)
        # The lease, written before the lock is released: the path and the
        # copy's generation (inode), so eviction never takes a newer copy.
        h._update({"binary": str(binary), "binary_ino": binary.stat().st_ino})
        _prune_binaries(bins, keep=binary)
    return binary


def build_tag(key: str) -> str:
    """Baked into a harness build (BASEVAULT_HARNESS_BUILD, read with
    option_env! by the debug-only driver) and reported on ping: ties a
    binary to the source key it was built for."""
    return f"bvh-build-{key}"


def built_by_this_build(binary: Path, key: str) -> Optional[str]:
    """None if `binary` is a harness build for source key `key`, else why
    not. `target/debug/basevault` is shared: any cargo build into the same
    target dir (another worktree's, a dev build, an edit since) can replace
    it after ours returns, and none of those carries this key's tag."""
    if build_tag(key).encode() not in binary.read_bytes():
        return "the build output isn't the one built for this source state (a shared target dir was rebuilt meanwhile)"
    return None


def evict_binary(h: "Harness") -> None:
    """Drop the copy `h` leased after it failed a launch check, so the next
    start rebuilds. Under the build lock; only the generation `h` leased;
    never while another live session leases it (each checks for itself)."""
    if not h.state.get("binary"):
        return
    b = Path(h.state["binary"])
    bins = target_dir() / HARNESS_BIN_DIR_NAME
    if b.parent.parent != bins or not _KEY_RE.match(b.parent.name) or b.parent.is_symlink():
        return
    with open(bins / ".build.lock", "a+") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        try:
            if b.stat().st_ino != h.state.get("binary_ino"):
                return  # already replaced by another generation
        except OSError:
            return
        for st in isolated_sessions():
            if (st.get("token") != h.state.get("token") and st.get("binary") == str(b)
                    and _session_state(st) != "gone"):
                return
        shutil.rmtree(b.parent, ignore_errors=True)


PRUNE_AFTER_S = 24 * 3600  # another worktree's copy is left alone unless untouched this long
_KEY_RE = re.compile(r"^[0-9a-f]{16}$")


def _prune_binaries(bins: Path, keep: Path) -> None:
    """Remove harness-owned copies no session leases: this worktree's older
    builds, and any worktree's build untouched for PRUNE_AFTER_S. Anything
    without the harness's name shape and owner marker is left alone."""
    in_use = {keep.resolve()}
    for st in isolated_sessions():
        if st.get("binary") and _session_state(st) != "gone":
            in_use.add(Path(st["binary"]).resolve())
    for d in bins.iterdir():
        b = d / "basevault"
        if not d.is_dir() or d.is_symlink() or not _KEY_RE.match(d.name) or b.resolve() in in_use:
            continue
        try:
            owner = (d / "worktree").read_text().strip()
        except OSError:
            continue  # not recognisably the harness's
        stale = time.time() - d.stat().st_mtime > PRUNE_AFTER_S
        if owner == str(REPO) or stale:
            shutil.rmtree(d, ignore_errors=True)


def _established(st: Dict[str, Any]) -> bool:
    """Did start finish every launch check? Sessions recorded by an older
    harness have no flag; for them, the phase said it."""
    if "established" in st:
        return bool(st["established"])
    return st.get("phase") in ("running", "stopping")


def _session_state(st: Dict[str, Any]) -> str:
    """"live" if any process of that session is verified alive, "unknown" if
    any can't be verified either way, else "gone"."""
    states = {liveness(int(p), ident) for p, ident in recorded_pids(st, with_reserver=True).items()}
    return "live" if "same" in states else "unknown" if "unknown" in states else "gone"


def reserve_slot(state: Dict[str, Any]) -> None:
    """Atomically claim the one harness slot, or raise. Runs the "anything
    else running?" checks under an exclusive lock so two concurrent starts
    can't both pass them."""
    if state.get("isolated"):
        # Validation keeps every write target a run configures inside its
        # HOME, so two fixtures can share a store only if one HOME contains
        # the other. One registry lock makes the overlap check and the claim
        # atomic across all isolated reservations.
        with _SlotLock(STATE_DIR / SESSIONS_DIR_NAME / "registry.lock"):
            # A fixture run started by an older harness lives in the global
            # session file. Real-folder sessions there (home == real home)
            # don't overlap fixtures; anything else is a fixture reservation.
            legacy = _read_session(SESSION_FILE) if SESSION_FILE.exists() else None
            if (legacy and legacy.get("home") and Path(legacy["home"]).resolve() != Path.home().resolve()
                    and _overlaps(legacy["home"], state["home"]) and _session_state(legacy) != "gone"):
                raise HarnessError(f"a fixture run on {legacy['home']} (started by an older harness) is active, "
                                   f"and it overlaps {state['home']}; use a separate fixture copy")
            for other in isolated_sessions():
                if other.get("home") == state["home"] or not _overlaps(other.get("home") or "/", state["home"]):
                    continue  # the same folder is handled by its own session file below
                if _session_state(other) != "gone":
                    raise HarnessError(f"an isolated run on {other['home']} is active, and it overlaps "
                                       f"{state['home']}; use a separate fixture copy")
            _reserve_in(state)
        return
    _reserve_in(state)


def _reserve_in(state: Dict[str, Any]) -> None:
    sf, lk = session_paths(state)
    with _SlotLock(lk):
        if sf.exists():
            old = json.loads(sf.read_text() or "{}")
            prior = _session_state(old)
            if prior == "live":
                raise HarnessError(f"a harness session is already running (from {old.get('worktree')}); "
                                   "run `scripts/app-harness stop` there first")
            if prior == "unknown":
                raise HarnessError(f"can't verify whether the previous harness session (from {old.get('worktree')}) "
                                   "is gone, so its slot is kept; run `scripts/app-harness stop` there, or try again")
            sf.unlink()  # stale: every one of its processes is verified gone
        if state.get("isolated"):
            # Its own data folder, no dev server, no port: other apps (a dev
            # app on 1420, a real-folder run, other isolated runs) don't matter.
            _claim(state, sf)
            return
        # Real-folder run: nothing else may use the real store. Processes that
        # belong to isolated runs (other data folders) are not in the way.
        theirs = set()
        for other in isolated_sessions():
            for pid, ident in recorded_pids(other, with_reserver=False).items():
                if liveness(int(pid), ident) == "same":  # a reused or unreadable PID proves nothing
                    theirs.add(int(pid))
                    theirs.update(descendants(int(pid)))
        busy = live_app_processes(exclude=theirs)
        if busy:
            raise HarnessError("another BaseVault instance is running — the harness only runs one app at a "
                               "time and never stops one it didn't start:\n" +
                               "\n".join(f"  pid {p}: {c[:140]}" for p, c in busy))
        for port in DEV_PORTS:
            if port_listeners(port):
                raise HarnessError(f"port {port} is in use (pids {port_listeners(port)}); another dev server is up")
        _claim(state, sf)


def _claim(state: Dict[str, Any], session_file: Path) -> None:
    """Record this process as the slot's owner (under the slot lock)."""
    me = identity(os.getpid())
    if not me:  # a slot whose owner can't later be verified could never be recovered
        raise HarnessError("couldn't read this process's own identity; not reserving the slot")
    state["reserver_pid"] = os.getpid()
    state["reserver_ident"] = me
    state["phase"] = "starting"
    with open_new(session_file) as f:
        f.write(json.dumps(state))


# ── session ─────────────────────────────────────────────────────────────


class Harness:
    """The one live harness session on this machine."""

    def __init__(self, state: Dict[str, Any]):
        self.state = state
        # Found at stop, after the steps' own checks; callers fail the run on
        # them (`raise_late_failures`). Blocked writes first, then dialogs.
        self.late_failures: List[str] = []
        self.late_blocked: List[str] = []

    # lifecycle ----------------------------------------------------------

    @classmethod
    def start(cls, allow: Iterable[str] = (), settle: float = 3.0, home: Optional[str] = None,
              launch_timeout: float = 900.0, log=print) -> "Harness":
        allow = sorted(set(allow))
        unknown = set(allow) - set(CLASSES)
        if unknown:
            raise HarnessError(f"unknown --allow class(es) {sorted(unknown)}; known: {', '.join(CLASSES)}")
        real_home = Path.home()
        home = home_arg(home)
        app_home = Path(home) if home else real_home
        if not app_home.is_dir():
            raise HarnessError(f"--home {app_home} is not a directory")
        isolated = home is not None
        if isolated:
            # Any explicit --home is validated — including one that resolves
            # to the real home, which the validator rejects.
            validate_fixture_home(app_home, real_home)
            # Whole-store wipes only reach the fixture's own data there.
            allow = sorted(set(allow) | {"destructive"})
        free_gb = shutil.disk_usage(REPO).free / 1e9
        if free_gb < MIN_FREE_GB:
            raise HarnessError(f"only {free_gb:.1f} GB free; refusing to build under {MIN_FREE_GB} GB")
        base = data_dir()
        sid = secrets.token_hex(4)
        state: Dict[str, Any] = {
            "worktree": str(REPO), "run_dir": None, "allow": allow, "home": str(app_home),
            "socket": str(STATE_DIR / f"{sid}.sock"), "token": secrets.token_hex(16),
            "launcher_pid": None, "app_pid": None, "procs": {}, "started": time.time(),
            "isolated": isolated, "binary": None,
            # Set only once start has finished every launch check; teardown
            # phases never touch it.
            "established": False,
        }
        reserve_slot(state)
        h = cls(state)
        try:
            run_dir = make_run_dir(base)
            h._update({"run_dir": str(run_dir)})
            if isolated:
                ensure_harness_binary(h, log)
            else:
                prereq = subprocess.run([str(REPO / "scripts" / "dev-prereqs.sh")], capture_output=True, text=True)
                if prereq.returncode != 0:
                    raise HarnessError("dev-prereqs.sh failed:\n" + prereq.stdout + prereq.stderr)
            roots = watched_roots(app_home)
            with open_new(run_dir / ".before.json") as f:
                f.write(json.dumps(file_index(roots)))
            env = launch_env({
                "BASEVAULT_UI_DRIVER_SOCKET": state["socket"],
                "BASEVAULT_UI_DRIVER_TOKEN": state["token"],
                "BASEVAULT_UI_DRIVER_SHOTS": str(run_dir / "shots"),
                "BASEVAULT_UI_DRIVER_ALLOW": ",".join(allow),
            })
            if app_home != real_home:
                # Isolated fixture: the app's stores follow HOME, the toolchain must not.
                env.update(HOME=str(app_home), CARGO_HOME=os.environ.get("CARGO_HOME", str(real_home / ".cargo")),
                           RUSTUP_HOME=os.environ.get("RUSTUP_HOME", str(real_home / ".rustup")),
                           npm_config_cache=str(real_home / ".npm"))
            log_f = open_new(run_dir / "app.log")
            proc = h._claim_and_launch(env, log_f)
            log(f"app-harness: launching {REPO.name} {'isolated build' if isolated else 'dev build'} against "
                f"{'the REAL data folder' if app_home == real_home else app_home} (log: {run_dir / 'app.log'})")
            h._await_driver(proc, launch_timeout)
            h._await_page()
            time.sleep(settle)  # the app's own launch housekeeping runs before the guard arms
            h._arm_and_prove_guard()
            if isolated:  # (reads need the armed guard)
                # The integrity check that matters: an isolated app must show
                # its embedded bundle. A dev build in its place would load
                # whatever serves the dev port.
                origin = (h._read("viewport") or {}).get("origin")
                if origin != EMBEDDED_ORIGIN:
                    evict_binary(h)
                    raise HarnessError(f"the isolated app's page comes from {origin!r}, not its embedded "
                                       f"frontend ({EMBEDDED_ORIGIN}); refusing to run on a dev build")
            with open_new(run_dir / ".armed.json") as f:
                f.write(json.dumps(file_index(roots)))
            h._remember_children()
            h._update({"phase": "running", "established": True})
        except BaseException as launch_error:
            # Clean up what this launch started, but report the launch error,
            # not whatever cleanup ran into.
            try:
                h._abort_start(log)
            except BaseException as cleanup_error:  # noqa: BLE001
                log(f"app-harness: cleanup after the failed start also failed: {cleanup_error}")
            raise launch_error
        log(f"app-harness: ready (pid {state['app_pid']}); write guard proven active; "
            f"writes allowed: {', '.join(allow) or 'none'}"
            + (" (destructive: implied on an isolated fixture)" if isolated else ""))
        return h

    @classmethod
    def attach_ready(cls, home: Optional[str] = None) -> "Harness":
        """attach() for steps: only once `start` has finished every launch
        check (guard proven, page origin verified) and marked it running."""
        h = cls.attach(home)
        if h.state.get("phase") != "running" or not _established(h.state):
            raise HarnessError(f"the session is {h.state.get('phase') or 'not ready'}, not running; "
                               "steps wait until `start` has finished (status and stop work meanwhile)")
        return h

    @classmethod
    def attach(cls, home: Optional[str] = None) -> "Harness":
        """The session for the real folder, or — with `home` — for that
        isolated data folder."""
        sf = session_file_for(home)
        if not sf.exists():
            where = f"--home {home}" if home else "the real folder"
            raise HarnessError(f"no harness session for {where}; run `scripts/app-harness start` first")
        return cls(json.loads(sf.read_text()))

    def __enter__(self) -> "Harness":
        return self

    def __exit__(self, *exc) -> None:
        self.stop()
        if exc[0] is None:
            self.raise_late_failures()

    def _update(self, fields: Dict[str, Any], must_own: bool = True,
                input_entry: Optional[Dict[str, Any]] = None,
                new_procs: Optional[Dict[str, str]] = None,
                dialog_entries: Iterable[Dict[str, Any]] = ()) -> None:
        """Merge `fields` (and/or one input-log entry) into THIS session's
        file under the slot lock, keeping every other field as the file has
        it — other attached commands write to the same session. Never creates
        a session file and never touches another session's. If the slot was
        lost or a stop was requested, an owner that must keep it aborts."""
        sf, lk = session_paths(self.state)
        with _SlotLock(lk):
            cur = _read_session(sf)
            if not cur or cur.get("token") != self.state.get("token"):
                if must_own:
                    raise HarnessError("lost ownership of the harness slot; aborting")
                return
            if must_own and cur.get("phase") == "stopping" and fields.get("phase") != "stopping":
                raise HarnessError("a stop was requested for this session; aborting")
            cur.update(fields)
            if new_procs:  # ownership records are only ever added, never replaced from a stale copy
                procs = cur.setdefault("procs", {})
                for pid, ident in new_procs.items():
                    procs.setdefault(pid, ident)
            if input_entry is not None:
                cur.setdefault("input_log", []).append(input_entry)
            cur.setdefault("dialogs", []).extend(dialog_entries)
            _write_session(cur, sf)
        self.state.update(cur)

    def _claim_and_launch(self, env: Dict[str, str], log_f) -> subprocess.Popen:
        """Spawn the dev app, but only while this session still owns a
        'starting' slot — checked and recorded under the slot lock, so a
        concurrent stop either refuses (nothing launched yet) or wins and
        this start aborts without launching."""
        sf, lk = session_paths(self.state)
        with _SlotLock(lk):
            cur = _read_session(sf)
            if not cur or cur.get("token") != self.state["token"] or cur.get("phase") != "starting":
                raise HarnessError("the harness slot was released while this start was preparing; "
                                   "nothing was launched")
            # Own process group, so nothing we launch shares a group with
            # anything we didn't. Isolated runs start the shared built binary
            # (no dev server); real-folder runs launch the way a person does.
            cmd = [self.state["binary"]] if self.state.get("isolated") else ["npm", "run", "tauri", "dev"]
            proc = subprocess.Popen(cmd, cwd=REPO, env=env,
                                    stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True)
            self.state["launcher_pid"] = proc.pid
            self.state["procs"][str(proc.pid)] = identity(proc.pid)
            cur.update(launcher_pid=proc.pid, procs=self.state["procs"], phase="launching")
            _write_session(cur, sf)
            self.state.update(cur)
        return proc

    def _await_driver(self, proc: subprocess.Popen, timeout: float) -> None:
        sock = Path(self.state["socket"])
        deadline = time.time() + timeout
        while time.time() < deadline:
            if proc.poll() is not None:
                tail = Path(self.state["run_dir"], "app.log").read_text(errors="replace")[-3000:]
                raise HarnessError(f"dev app exited before the driver came up (code {proc.returncode}):\n{tail}")
            v = None
            if sock.exists():
                try:
                    v = self.request({"op": "ping"}, timeout=5)
                except (OSError, HarnessError):
                    pass  # socket bound, app still starting
            if v is not None:
                # The app answering must be OUR launch: right marker, right
                # session token, and a descendant of the process we started.
                if v.get("marker") != MARKER or v.get("token") != self.state["token"]:
                    raise HarnessError(f"driver on {sock} is not this session's: {v}")
                if self.state.get("isolated"):
                    want = build_tag(Path(self.state["binary"]).parent.name)
                    if v.get("build") != want:
                        evict_binary(self)
                        raise HarnessError(f"the launched app is build {v.get('build')!r}, not {want!r}; "
                                           "refusing it (the cached copy is dropped so the next start rebuilds)")
                launcher = self.state["launcher_pid"]
                if v.get("pid") != launcher and v.get("pid") not in descendants(launcher):
                    raise HarnessError(f"driver pid {v.get('pid')} is not a child of our launch")
                ident = identity(v["pid"])
                if not ident:
                    raise HarnessError(f"couldn't verify the app's process identity (pid {v['pid']})")
                # The only place app_pid is written, together with its verified identity.
                self._update({"app_pid": v["pid"]}, new_procs={str(v["pid"]): ident})
                self._remember_children()
                return
            time.sleep(1)
        raise HarnessError(f"driver did not come up within {timeout:.0f}s (still compiling?)")

    def _await_page(self, timeout: float = 120) -> None:
        # `ready` is a fixed check the driver allows before arming (caller JS
        # isn't, since it could invoke commands).
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                if self.request({"op": "ready"}):
                    return
            except (OSError, HarnessError):
                pass
            time.sleep(0.5)
        raise HarnessError(f"the app page did not finish loading within {timeout:.0f}s")

    def _arm_and_prove_guard(self) -> None:
        """Arm the dispatch-level write guard, then prove it: invoke the probe
        command from the page through the normal IPC path. Anything but the
        guard's own denial means writes are NOT provably blocked — refuse."""
        armed = self.request({"op": "arm"})
        if sorted(armed.get("allow") or []) != self.state["allow"]:
            raise HarnessError(f"guard armed with {armed} but this session asked for {self.state['allow']}")
        r = self.request({"op": "probe"})
        err = (r or {}).get("error") or ""
        if not err.startswith(DENIED):
            raise HarnessError("refusing to run: could not prove the write guard is active "
                               f"(probe returned {r!r}). Nothing was driven.")
        # Record (and so acknowledge) the probe's own denial as expected; any
        # other denial stays to be reported by the first check.
        self._mark_reported([r for r in self._take_denied() if r.get("class") == "probe"])

    def _remember_children(self, must_own: bool = True) -> None:
        launcher = self.state.get("launcher_pid")
        new: Dict[str, str] = {}
        if launcher and same_process(launcher, self.state["procs"].get(str(launcher))):
            for p in descendants(launcher):
                if str(p) not in self.state["procs"]:
                    ident = identity(p)
                    if ident:
                        new[str(p)] = ident
        self._update({}, must_own=must_own, new_procs=new)

    def _owned_alive(self) -> List[int]:
        return [int(p) for p, ident in self.state["procs"].items() if same_process(int(p), ident)]

    def stop(self, log=print, force: bool = False) -> Optional[Dict[str, Any]]:
        """Quit an established session's app like a person closing it, then
        make sure everything this session launched is gone.

        Best effort, it first waits (with progress, up to JOB_WAIT) until the
        app shows no running job (its job ledger) and no streaming chat
        answer, then asks it to quit. Unless forced, nothing is signalled
        while the app may still be alive: if idle isn't reached or the app
        isn't confirmed to have exited, it is LEFT RUNNING and stop raises
        (run it again later, or force=True). Work that starts in the instant
        between the check and the quit can still be interrupted, as when a
        person quits; the app settles interrupted jobs on its next launch.
        Only signals processes whose identity still matches what was
        recorded at launch."""
        st = self.state
        sf, lk = session_paths(self.state)
        with _SlotLock(lk):
            cur = _read_session(sf)
            if cur and cur.get("token") == st.get("token"):
                reserver = int(cur.get("reserver_pid") or -1)
                starting = cur.get("phase") in ("starting", "launching")
                if starting and reserver > 0 and reserver != os.getpid():  # <= 0: no start process recorded
                    r = liveness(reserver, cur.get("reserver_ident"))
                    if r != "gone":  # alive, or can't tell: not ours to clean up
                        raise HarnessError(
                            f"a harness start is still in progress (pid {reserver}"
                            + ("" if r == "same" else ", state unverifiable")
                            + "); interrupt that start (Ctrl-C), which cleans up after itself, or stop again later.")
                st.update(cur)
        if not _established(st):
            # Never established (a start that didn't finish, its process
            # gone): nothing was driven, so this is startup cleanup, not a quit.
            return self._abort_start(log)
        self._update({"phase": "stopping"}, must_own=False)
        try:
            self._remember_children(must_own=False)
            app = st.get("app_pid")
            app_ident = st.get("procs", {}).get(str(app)) if app else None
            state = liveness(int(app), app_ident) if app else "unknown"
            if state == "unknown" and not force:
                raise HarnessError("the app's process can't be verified (its identity is missing or couldn't be "
                                   "read), so it may still be running; it is left as is. Run stop again, or "
                                   "stop --force to end it.")
            if state == "same":
                # Only an app confirmed gone ends the wait; one that can't be
                # verified is waited on like a live one.
                self._wait_until_idle(force, log, lambda: liveness(int(app), app_ident) != "gone")
                # Records since the last check, for the report and the verdict.
                # Anything uncertain goes into the session ledger, not just
                # this process: a stop that fails later leaves it for its retry.
                try:
                    pending, _ = self._take_dialogs()
                    if pending:
                        # An answer an input already armed (its step interrupted
                        # before its dialog came). Recorded as unresolved first,
                        # then spent, so the driver records its unused outcome,
                        # which supersedes this one.
                        self._update({}, must_own=False, dialog_entries=[{
                            "kind": "unused", "answer_id": pending, "provisional": True,
                            "error": "a scripted answer was live in the app when it was stopped, and what "
                                     "became of it couldn't be confirmed"}])
                        self._take_dialogs(clear=pending)
                except (OSError, HarnessError) as e:  # unknown is not clean
                    self._update({}, must_own=False, dialog_entries=[{
                        "kind": "unknown", "error": f"the app's dialog records couldn't be read before it quit "
                                                    f"({e}), so dialogs after the last step are unknown"}])
                try:
                    self._take_denied()
                except (OSError, HarnessError) as e:
                    self._update({}, must_own=False, dialog_entries=[{
                        "kind": "unknown", "error": f"the app's blocked-action records couldn't be read before "
                                                    f"it quit ({e}), so writes after the last step are unknown"}])
                try:
                    self.request({"op": "quit"}, timeout=READ_TIMEOUT_S)
                except (OSError, HarnessError):
                    pass  # the app may exit before it replies; its exit is what's checked
                if not self._app_exited(int(app), app_ident, QUIT_WAIT) and not force:
                    raise HarnessError("the app wasn't confirmed to have exited after it was asked to quit; it is "
                                       "left running. Run stop again, or stop --force to end it.")
            # The app is gone (or force): end what remains of our launch.
            self._end_processes(first_wait=0 if force else QUIT_WAIT)
        except HarnessError:
            self._update({"phase": "running"}, must_own=False)  # left running; stop stays retryable
            raise
        self._collect_late_failures()
        return self._finish_session(log)

    def _collect_late_failures(self) -> None:
        """Before the session file goes: every failure recorded in it and not
        yet reported (whoever recorded it, whether or not the app could still
        be read), and a `dialog` step no input followed. Collected for the
        caller to raise (`raise_late_failures`), never marked reported here:
        a stop that fails before this point leaves them for its retry."""
        blocked, bad = self._unreported(None, True)
        if blocked:
            self.late_blocked.append(blocked_message(blocked))
        self.late_failures += [dialog_failure([d]) for d in bad]
        try:
            trailing = self._pop_dialog(allow_stopping=True)
        except HarnessError:  # the session file is already gone: nothing left to claim
            trailing = None
        if trailing is not None:
            rec = trailing_unused(trailing)
            self._update({}, must_own=False, dialog_entries=[rec])  # for the report
            self.late_failures.append(dialog_failure([rec]))

    def _abort_start(self, log) -> Optional[Dict[str, Any]]:
        """Clean up a start that didn't finish. Nothing was driven in it, so
        there is no idle wait: ask the app to quit if the driver ever
        answered, then end the processes this launch started."""
        phase = self.state.get("phase")
        self._update({"phase": "stopping"}, must_own=False)
        try:
            self._remember_children(must_own=False)
            if self.state.get("app_pid"):
                try:
                    self.request({"op": "quit"}, timeout=3)
                except (OSError, HarnessError):
                    pass
            self._end_processes(first_wait=QUIT_WAIT)
        except HarnessError:
            self._update({"phase": phase or "launching"}, must_own=False)  # retryable as startup cleanup
            raise
        return self._finish_session(log)

    def _app_exited(self, pid: int, ident: Optional[str], timeout: float) -> bool:
        """True only once the app is confirmed gone; unknown keeps waiting."""
        deadline = time.time() + timeout
        while True:
            if liveness(pid, ident) == "gone":
                return True
            if time.time() >= deadline:
                return False
            time.sleep(0.25)

    def _end_processes(self, first_wait: float) -> None:
        """Give what this session launched `first_wait` to exit on its own,
        then TERM, then KILL — identity-checked every time."""
        for sig, wait in ((None, first_wait), (signal.SIGTERM, 10), (signal.SIGKILL, 5)):
            if sig is not None:
                for p in self._owned_alive():
                    _signal(p, sig)
            deadline = time.time() + wait
            while self._owned_alive() and time.time() < deadline:
                time.sleep(0.25)
            if not self._owned_alive():
                break
        # Completion is decided from ONE final snapshot: every tracked process
        # must be verified gone. Alive or unverifiable keeps the session.
        final = {int(p): liveness(int(p), ident)
                 for p, ident in recorded_pids(self.state, with_reserver=False).items()}
        alive = [p for p, v in final.items() if v == "same"]
        unverified = [p for p, v in final.items() if v == "unknown"]
        if alive:
            raise HarnessError(f"could not stop harness-launched pids {alive}")
        if unverified:
            raise HarnessError(f"couldn't verify that harness-launched pids {unverified} are gone; the session "
                               "is kept. Run stop again.")

    def _finish_session(self, log) -> Optional[Dict[str, Any]]:
        st = self.state
        sock = Path(st.get("socket") or "/nonexistent")
        if sock.exists():
            sock.unlink()
        sf, lk = session_paths(self.state)
        with _SlotLock(lk):
            cur = _read_session(sf)
            if cur and cur.get("token") == st.get("token"):
                st.update(cur)
                sf.unlink()
        return self._report(log)

    def _chat_streaming(self) -> Optional[bool]:
        """True while a chat answer is streaming (its stop button shows);
        None if that can't be read."""
        try:
            return self.count('[data-testid="chatbot-helper-stop"]') > 0
        except (OSError, HarnessError):
            return None

    def _wait_until_idle(self, force: bool, log, app_alive=lambda: True) -> None:
        home = Path(self.state.get("home") or Path.home())
        if force:
            open_jobs = ledger_open_jobs(home)
            interrupted = (["unknown (the job ledger couldn't be read)"] if open_jobs is None
                           else [f"{e.get('kind')} {e.get('job_id')}" for e in open_jobs])
            if self._chat_streaming():
                interrupted.append("a streaming chat answer")
            if interrupted:
                self._update({"interrupted_jobs": interrupted}, must_own=False)
                log("app-harness: WARNING: --force quits now, interrupting: " + ", ".join(interrupted))
            return
        deadline = time.time() + JOB_WAIT
        last_note = 0.0
        while True:
            if not app_alive():  # quit by hand, or crashed: nothing left to wait for
                log("app-harness: the app exited while stop was waiting for it to finish")
                return
            open_jobs = ledger_open_jobs(home)
            chat = self._chat_streaming()
            if open_jobs == [] and chat is False:
                return
            busy = (["the job ledger can't be read"] if open_jobs is None
                    else [f"{e.get('kind')} {e.get('job_id')}" for e in open_jobs])
            if chat is None:
                busy.append("the chat panel can't be read")
            elif chat:
                busy.append("a streaming chat answer")
            if time.time() > deadline:
                raise HarnessError(
                    f"the app still isn't idle after {JOB_WAIT / 60:.0f} min ({', '.join(busy)}); it is left "
                    "running. Run stop again later, or stop --force to quit now, which interrupts that work "
                    "(the next launch settles interrupted jobs, but not every one is guaranteed to be redone).")
            if time.time() - last_note > 30:
                log("app-harness: waiting for the app to finish before quitting: " + ", ".join(busy))
                last_note = time.time()
            time.sleep(2)

    def _report(self, log) -> Optional[Dict[str, Any]]:
        if not self.state.get("run_dir"):
            return None
        run_dir = Path(self.state["run_dir"])
        before_f, armed_f = run_dir / ".before.json", run_dir / ".armed.json"
        if not before_f.exists():
            return None
        home = self.state.get("home") or str(Path.home())
        before = json.loads(before_f.read_text())
        armed = json.loads(armed_f.read_text()) if armed_f.exists() else None
        after = file_index(watched_roots(Path(home)))
        rep: Dict[str, Any] = {"launch": change_report(before, armed if armed is not None else after)}
        if armed is not None:
            rep["steps"] = change_report(armed, after)
        slow = [e for e in self.state.get("input_log", [])
                if e["outcome"] != "ok" or (e.get("queued_s") or 0) >= FREEZE_REPORT_S]
        rep["diagnostics"] = {"input_waits": slow, "interrupted_jobs": self.state.get("interrupted_jobs", [])}
        rep["dialogs"] = self.state.get("dialogs", [])
        before_f.unlink()
        if armed_f.exists():
            armed_f.unlink()
        with open_new(run_dir / "changes.json") as f:
            f.write(json.dumps(rep, indent=1))
        text = f"app-harness: stopped. Files changed under {home} (full list: {run_dir / 'changes.json'}):\n"
        text += "  during launch (the app's own startup, before the guard armed):\n"
        text += summarize_changes(rep["launch"], home)
        if "steps" in rep:
            text += "\n  during the steps:\n" + summarize_changes(rep["steps"], home)
        if slow:
            text += "\n  input that waited on a busy app (main-thread wait before it ran, or its outcome):\n" + \
                "\n".join(f"    {e['op']}: {e['outcome']}" + (f", waited {e['queued_s']:.1f}s" if e.get("queued_s") is not None else "")
                          for e in slow)
        if rep["dialogs"]:
            text += "\n  dialogs the app opened (answered by the harness, never shown):\n" + \
                "\n".join(f"    {describe_dialog(d)}" + (f"  [FAILED: {d['error']}]" if d.get("error") else "")
                          for d in rep["dialogs"])
        if self.state.get("interrupted_jobs"):
            text += ("\n  INTERRUPTED job(s) (the next launch settles them; not all are guaranteed to be redone): "
                     + ", ".join(self.state["interrupted_jobs"]))
        log(text)
        return rep

    # wire ---------------------------------------------------------------

    def request(self, req: Dict[str, Any], timeout: Optional[float] = None,
                start_s: Optional[float] = None) -> Any:
        """One driver op. It must start on the app's main thread within
        `start_s` and finish within `timeout` (both enforced in the app)."""
        total = timeout if timeout is not None else 150.0
        start = min(start_s if start_s is not None else 30.0, total)
        self.last_queued_ms = None
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(total + 0.5)  # the app enforces `total`; this only covers transport
        sent = False
        try:
            s.connect(self.state["socket"])
            s.sendall((json.dumps(dict(req, token=self.state["token"], start_ms=int(start * 1000),
                                       total_ms=int(total * 1000))) + "\n").encode())
            sent = True
            buf = b""
            while not buf.endswith(b"\n"):
                chunk = s.recv(1 << 16)
                if not chunk:
                    raise OSError("driver closed the connection")
                buf += chunk
        except OSError as e:
            if sent:  # it may have acted: never treat this as "didn't happen"
                raise OutcomeUnknown(f"{req.get('op')}: {UNKNOWN}: the reply was lost after it was sent ({e})")
            raise
        finally:
            s.close()
        reply = json.loads(buf)
        self.last_queued_ms = reply.get("queued_ms")
        if not reply.get("ok"):
            err = str(reply.get("error"))
            kind = (WriteBlocked if err.startswith(DENIED) else InputExpired if err.startswith(EXPIRED)
                    else OutcomeUnknown if err.startswith(UNKNOWN) else HarnessError)
            raise kind(f"{req.get('op')}: {err}")
        return reply.get("value")

    def _note_input(self, op: str, outcome: str) -> None:
        """Record what happened to one input op, measured by the driver (how
        long it waited for the main thread), without claiming it ran unless
        it did. Persisted so separate CLI commands add to one report."""
        q = self.last_queued_ms
        entry = {"op": op, "outcome": outcome, "queued_s": None if q is None else q / 1000, "at": time.time()}
        self.state.setdefault("input_log", []).append(entry)
        if outcome != "ok" or (entry["queued_s"] or 0) >= FREEZE_REPORT_S:
            print(f"app-harness: note: {op}: {outcome}"
                  + (f" after waiting {entry['queued_s']:.1f}s for the app's main thread" if q is not None else ""),
                  file=sys.stderr)
        self._update({}, must_own=False, input_entry=entry)

    def _input(self, req: Dict[str, Any], aim=None, dialog: Optional[Dict[str, Any]] = None) -> Any:
        """Send one input op. Expired input (never started, so never run) is
        retried — re-aimed first via `aim()` when given, since the page may
        have changed — until INPUT_BUDGET_S. Input that started but didn't
        finish has an unknown outcome and is never retried.

        `dialog` is the answer for the dialog this input opens. It rides on
        the op itself: the driver arms it only once the input has run, and
        expires it DIALOG_WAIT_S later, so an input that never ran (or a
        lookup that failed before sending one) leaves no answer behind."""
        if dialog is not None:
            req = dict(req, dialog=dict(dialog, wait_ms=int(DIALOG_WAIT_S * 1000)))
        t0 = time.time()
        while True:
            try:
                if aim is not None:  # a busy app can expire the lookup too: same retry
                    req = dict(req, **aim())
                if dialog is not None:
                    req = dict(req, dialog=dict(req["dialog"], origin=req.get("origin")))
                    if dialog.get("accept") and not req.get("origin"):
                        raise HarnessError(
                            f"dialog: a scripted accept rides only on a click on a control with a data-testid "
                            f"(the app tags its dialogs with it); this {req['op']} has none. The answer was "
                            "spent; give the control a data-testid, or decline instead.")
                v = self.request(req, timeout=30.0, start_s=INPUT_START_S)
            except InputExpired:
                self._note_input(req["op"], "expired")
                if time.time() - t0 > INPUT_BUDGET_S:
                    raise
                continue
            except OutcomeUnknown:
                self._note_input(req["op"], "unknown")
                if dialog is not None:  # it may have run and armed the answer: spend it
                    try:
                        self._take_dialogs(clear=dialog["id"])
                    except (OSError, HarnessError):
                        pass  # the driver expires it anyway
                raise
            except HarnessError:
                self._note_input(req["op"], "error")
                raise
            self._note_input(req["op"], "ok")
            return v

    def _read(self, kind: str, **args: Any) -> Any:
        """One of the driver's fixed, read-only DOM queries, bounded by
        READ_TIMEOUT_S or the enclosing wait's own deadline, if sooner."""
        limit = READ_TIMEOUT_S
        deadline = getattr(self, "_wait_deadline", None)
        if deadline is not None:
            limit = min(limit, deadline - time.time())
            if limit <= 0:
                raise WaitTimeout("the wait's deadline passed before this read")
        return self.request({"op": "read", "kind": kind, "args": args}, timeout=limit)

    def _check_blocked(self, settle: float = 0.4, timeout: float = READ_TIMEOUT_S,
                       mine: Optional[str] = None, every: bool = False,
                       own: Iterable[Dict[str, Any]] = ()) -> None:
        """Read the app's new denials and dialog records, then fail on every
        recorded one nobody has reported yet that is this step's: all blocked
        writes, and the dialog failures of no scripted answer or of `mine`
        (all of them with `every`). Blocked writes lead the message: the
        app's error alerts often follow a denied command. Both reads share
        one deadline, `timeout` from now (after `settle`). A failure already
        recorded is raised even if a read fails; a read failure with nothing
        to report is raised as itself. `own` failures (the step's own answer
        going wrong) count even if another command has already reported them."""
        time.sleep(settle)  # handlers often await before they invoke
        deadline = time.time() + timeout
        read_error: Optional[BaseException] = None
        try:
            self._take_dialogs(timeout=self._left(deadline))
            self._take_denied(timeout=self._left(deadline))
        except (OSError, HarnessError) as e:
            read_error = e
        self._raise_unreported(mine, every, read_error, own)
        if read_error is not None:
            raise read_error

    def _raise_unreported(self, mine: Optional[str], every: bool,
                          read_error: Optional[BaseException] = None,
                          own: Iterable[Dict[str, Any]] = ()) -> None:
        blocked, bad = self._unreported(mine, every)
        keys = {record_key(d) for d in bad}
        bad += [d for d in own if d.get("error") and record_key(d) not in keys]
        if not blocked and not bad:
            return
        self._mark_reported(blocked + bad)
        note = f" (a later read also failed: {read_error})" if read_error is not None else ""
        if blocked:
            raise WriteBlocked(blocked_message(blocked) + (f" Also: {dialog_failure(bad)}" if bad else "") + note)
        raise DialogUnanswered(dialog_failure(bad) + note)

    def _unreported(self, mine: Optional[str], every: bool) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Recorded failures no step has reported yet: (blocked writes, dialog
        failures). Kept in the session file, so a failure one attached
        command recorded but didn't own is still there for the next check,
        `finish_steps` and `stop`."""
        cur = self._session_view()
        done = set(cur.get("reported") or [])
        blocked = [r for r in cur.get("denied_log") or [] if record_key(r) not in done]
        log_ = cur.get("dialogs") or []
        # A provisional record (an outcome stop couldn't confirm) is resolved
        # once the driver's own record for that answer is in.
        resolved = {d.get("answer_id") for d in log_ if not d.get("provisional") and d.get("answer_id")}
        log_ = [d for d in log_ if not (d.get("provisional") and d.get("answer_id") in resolved)]
        bad = [d for d in dialog_failures(log_, mine, every) if record_key(d) not in done]
        return blocked, bad

    def _mark_reported(self, recs: List[Dict[str, Any]]) -> None:
        def apply(cur: Dict[str, Any]) -> None:
            cur["reported"] = list(dict.fromkeys((cur.get("reported") or []) + [record_key(r) for r in recs]))
        try:
            self._session_txn(apply, allow_stopping=True)
        except HarnessError:  # no session file (a detached handle)
            apply(self.state)

    def _session_view(self) -> Dict[str, Any]:
        cur = _read_session(session_paths(self.state)[0]) or {}
        return cur if cur.get("token") == self.state.get("token") else self.state

    @staticmethod
    def _left(deadline: float) -> float:
        left = deadline - time.time()
        if left <= 0:
            raise WaitTimeout("the deadline passed before the blocked-action and dialog check")
        return left

    def _after_input(self, settle: float = 0.4, answer: Optional[Dict[str, Any]] = None) -> None:
        """After a click, key, typing or drop. If it carried a dialog answer,
        establish that answer's outcome — used by a dialog, or spent unused
        (the driver expires it DIALOG_WAIT_S after the input) — within one
        budget, or fail; then fail on blocked writes and dialog failures."""
        if answer is not None:
            aid = answer["id"]
            deadline = time.time() + DIALOG_WAIT_S + DIALOG_SLACK_S
            try:
                while self._answer_outcome(aid) is None:
                    self._take_dialogs(timeout=min(READ_TIMEOUT_S, self._left(deadline)))
                    if self._answer_outcome(aid) is not None:
                        break
                    if self._unreported(aid, False)[1]:  # another dialog failed first: fail now
                        self._take_dialogs(clear=aid, timeout=min(READ_TIMEOUT_S, self._left(deadline)))
                        break
                    time.sleep(0.1)
            except (OSError, HarnessError) as e:
                outcome = self._answer_outcome(aid)
                self._raise_unreported(aid, False, e, [outcome] if outcome else [])
                raise DialogUnanswered(
                    f"dialog: the outcome of the scripted {'accept' if answer['accept'] else 'decline'} "
                    f"couldn't be established ({e}); the step fails rather than assume it") from e
            # The step's own verdict: its answer's outcome, even if another
            # attached command recorded and reported it first.
            outcome = self._answer_outcome(aid)
            self._check_blocked(settle, mine=aid, own=[outcome] if outcome else [])
            return
        self._check_blocked(settle)

    def _answer_outcome(self, answer_id: str) -> Optional[Dict[str, Any]]:
        """The record of what happened to answer `answer_id`, from the
        session's dialog log (whichever attached command drained it)."""
        return next((d for d in self._session_view().get("dialogs") or []
                     if d.get("answer_id") == answer_id and not d.get("provisional")), None)

    def _take_dialogs(self, clear: Optional[str] = None,
                      timeout: float = READ_TIMEOUT_S) -> tuple[Optional[str], List[Dict[str, Any]]]:
        """Print and record the dialogs answered (and answers spent unused)
        that no attached command has recorded yet. Returns the live answer's
        id (or None) and those records. `clear` spends the live answer if it
        has that id."""
        v = self.request({"op": "dialogs", "clear": clear, "ack": self._seen("dialog_seq")}, timeout=timeout)
        shown = self._record_new(v.get("shown") or [], "dialog_seq", "dialogs")
        for d in shown:
            print("dialog: " + describe_dialog(d) + (f"  [FAILED: {d['error']}]" if d.get("error") else ""))
        return v.get("pending"), shown

    def _take_denied(self, timeout: float = READ_TIMEOUT_S) -> List[Dict[str, Any]]:
        """The blocked actions no attached command has recorded yet."""
        v = self.request({"op": "denied", "ack": self._seen("denied_seq")}, timeout=timeout)
        return self._record_new(v or [], "denied_seq", "denied_log")

    # The driver keeps each record until a later read acknowledges it (the
    # highest `seq` recorded, kept in the session file), so a reply lost on
    # the way never erases one: the next read returns it again.
    def _seen(self, key: str) -> int:
        return int(self._session_view().get(key) or 0)

    def _record_new(self, recs: List[Dict[str, Any]], key: str, log_key: str) -> List[Dict[str, Any]]:
        """Of `recs`, those not recorded yet, recorded now (one locked update,
        so two attached commands never both take the same record)."""
        def apply(cur: Dict[str, Any]) -> List[Dict[str, Any]]:
            seen = int(cur.get(key) or 0)
            new = [r for r in recs if r.get("seq") is None or r["seq"] > seen]
            seqs = [r["seq"] for r in new if r.get("seq") is not None]
            if seqs:
                cur[key] = max(seqs)
            if new:
                cur.setdefault(log_key, []).extend(new)
            return new
        try:
            return self._session_txn(apply, allow_stopping=True)
        except HarnessError:  # no session file (a detached handle): keep it in memory
            return apply(self.state)

    def _session_txn(self, fn, allow_stopping: bool = False) -> Any:
        """Run `fn(session)` as one read-modify-write of THIS session's file
        under the slot lock; refuses a lost session, or (unless
        `allow_stopping`) one being stopped."""
        sf, lk = session_paths(self.state)
        with _SlotLock(lk):
            cur = _read_session(sf)
            if not cur or cur.get("token") != self.state.get("token"):
                raise HarnessError("this harness session is gone (stopped or replaced)")
            if cur.get("phase") == "stopping" and not allow_stopping:
                raise HarnessError("this harness session is being stopped")
            out = fn(cur)
            _write_session(cur, sf)
        self.state.update(cur)
        return out

    def dialog(self, accept: bool, expect: Optional[str] = None) -> None:
        """Answer the dialog the next click, key, typing or drop opens."""
        if accept and not expect:
            # Which input opened a dialog isn't knowable; its text is.
            raise HarnessError("dialog accept needs --expect TEXT (part of the dialog's title or message), "
                               "so the accept can only go to that dialog")
        def reserve(cur: Dict[str, Any]) -> None:
            if cur.get("dialog_next"):
                raise HarnessError("dialog: an answer is already waiting for the next click, key, typing or drop")
            cur["dialog_next"] = {"id": secrets.token_hex(8), "accept": accept, "expect": expect or None}
        self._session_txn(reserve)

    def _pop_dialog(self, allow_stopping: bool = False) -> Optional[Dict[str, Any]]:
        """Claim the scripted answer for this input step, if any: exactly one
        command gets it. Claimed at the start of the step, so it is spent
        whether or not the step succeeds."""
        return self._session_txn(lambda cur: cur.pop("dialog_next", None), allow_stopping)

    def raise_late_failures(self) -> None:
        """Fail on what `stop` found after the steps' own checks."""
        if self.late_blocked:
            raise WriteBlocked("after the last step: " + "; ".join(self.late_blocked + self.late_failures))
        if self.late_failures:
            raise DialogUnanswered("; ".join(self.late_failures))

    def _claim_dialog(self) -> Optional[Dict[str, Any]]:
        """The scripted answer for the input this step is about to send. A
        dialog still arriving from an earlier input could otherwise meet it,
        so the step first fails on any dialog or blocked write that came in
        since the last check."""
        answer = self._pop_dialog()
        if answer is not None:
            # Let an earlier input's dialog show up (and fail the step) before
            # this answer goes live: the app must have had no harness input
            # for DIALOG_QUIET_S.
            last = max((e.get("at") or 0 for e in self._session_view().get("input_log") or []), default=0)
            time.sleep(max(0.0, last + DIALOG_QUIET_S - time.time()))
            self._check_blocked(settle=0)
        return answer

    def finish_steps(self) -> None:
        """End of a run's steps: dialogs and blocked writes that came after the
        last step's check fail the run, as does an answer no input used."""
        trailing = self._pop_dialog()
        self._check_blocked(every=True)
        if trailing is not None:
            rec = trailing_unused(trailing)
            self._update({}, must_own=False, dialog_entries=[rec])
            self._mark_reported([rec])
            raise DialogUnanswered(dialog_failure([rec]))

    def _resolve(self, selector: Optional[str], text: Optional[str], nth: Optional[int],
                 contains: bool, for_click: bool) -> Dict[str, Any]:
        if not selector and not text:
            raise HarnessError("give a CSS selector or --text")
        r: Dict[str, Any] = {}
        for _ in range(6):
            r = self._read("find", selector=selector, text=text, nth=nth, contains=contains, forClick=for_click)
            if r.get("error"):
                raise HarnessError(r["error"])
            if r["inView"]:
                return r
            # Out of view: scroll natively, as a person would, over the
            # target's own column so its scroll container is the one moved.
            x = min(max(r["x"], 5), r["vw"] - 5)
            y = min(max(r["y"], 5), r["vh"] - 5)
            dy = (r["top"] + r["bottom"]) / 2 - r["vh"] / 2
            self._input({"op": "scroll", "x": x, "y": y, "vh": r["vh"], "dy": dy, "dx": 0})
            time.sleep(0.3)
        raise HarnessError(f"{r.get('desc')} is out of view and scrolling did not bring it in")

    # actions ------------------------------------------------------------

    def _aim(self, selector, text, nth, contains, for_click):
        """Fresh coordinates for a target, recomputed for every attempt."""
        holder: Dict[str, Any] = {}

        def aim() -> Dict[str, Any]:
            t = self._resolve(selector, text, nth, contains, for_click=for_click)
            holder["desc"] = t["desc"]
            # The data-testid of the control hit (nearest tagged ancestor): a
            # scripted accept is bound to it.
            return {"x": t["x"], "y": t["y"], "vh": t["vh"], "origin": t.get("origin")}
        return aim, holder

    def click(self, selector: Optional[str] = None, text: Optional[str] = None, nth: Optional[int] = None,
              contains: bool = False, count: int = 1, takes_dialog: bool = True,
              right: bool = False) -> str:
        answer = self._claim_dialog() if takes_dialog else None
        aim, target = self._aim(selector, text, nth, contains, True)
        req = {"op": "click", "count": count}
        if right:
            req["button"] = "right"
        self._input(req, aim=aim, dialog=answer)
        self._after_input(answer=answer)
        return target["desc"]

    def hover(self, selector: Optional[str] = None, text: Optional[str] = None, nth: Optional[int] = None,
              contains: bool = False) -> str:
        aim, target = self._aim(selector, text, nth, contains, False)
        self._input({"op": "hover"}, aim=aim)
        return target["desc"]

    def scroll(self, dy: float, dx: float = 0, selector: Optional[str] = None, text: Optional[str] = None,
               nth: Optional[int] = None) -> None:
        def aim() -> Dict[str, Any]:
            if selector or text:
                t = self._read("find", selector=selector, text=text, nth=nth, contains=False, forClick=False)
                if t.get("error"):
                    raise HarnessError(t["error"])
                return {"x": t["x"], "y": t["y"], "vh": t["vh"]}
            v = self._read("viewport")
            return {"x": v["w"] / 2, "y": v["h"] / 2, "vh": v["h"]}
        self._input({"op": "scroll", "dy": dy, "dx": dx}, aim=aim)

    def type(self, text: str, into: Optional[str] = None, into_text: Optional[str] = None) -> None:
        answer = self._claim_dialog()
        if into or into_text:
            self.click(selector=into, text=into_text, takes_dialog=False)  # focusing; the answer is the typing's
        self._input({"op": "type", "text": text}, dialog=answer)
        self._after_input(answer=answer)

    def press(self, key: str, mods: Iterable[str] = ()) -> None:
        answer = self._claim_dialog()
        self._input({"op": "key", "key": key, "mods": list(mods)}, dialog=answer)
        self._after_input(answer=answer)

    def drop(self, paths: Iterable[str]) -> None:
        answer = self._claim_dialog()
        if "files" not in self.state["allow"]:
            raise WriteBlocked("drop adds files to the vault; start the session with --allow files")
        abs_paths = [str(Path(p).resolve()) for p in paths]
        missing = [p for p in abs_paths if not Path(p).exists()]
        if missing:
            raise HarnessError(f"no such file(s): {missing}")
        self._input({"op": "drop", "paths": abs_paths}, dialog=answer)
        self._after_input(settle=1.0, answer=answer)

    # observation --------------------------------------------------------

    def text(self, selector: Optional[str] = None) -> Optional[str]:
        return self._read("text", selector=selector)

    def texts(self, selector: str) -> List[str]:
        return self._read("texts", selector=selector)

    def count(self, selector: str) -> int:
        return self._read("count", selector=selector)

    def attrs(self, selector: str, name: str) -> List[Optional[str]]:
        """The `name` attribute of every element matching `selector`."""
        return self._read("attrs", selector=selector, name=name)

    def query(self, selector: Optional[str] = None, text: Optional[str] = None, nth: Optional[int] = None,
              contains: bool = False) -> Dict[str, Any]:
        r = self._read("inspect", selector=selector, text=text, nth=nth, contains=contains)
        if r.get("error"):
            raise HarnessError(r["error"])
        return r

    def wait_for(self, check, what: str, timeout: float = 30) -> Any:
        """Poll `check()` (built from the fixed reads) until it is truthy."""
        deadline = time.time() + timeout
        last_err = None
        outer = getattr(self, "_wait_deadline", None)
        self._wait_deadline = deadline if outer is None else min(outer, deadline)
        try:
            while time.time() < deadline:
                try:
                    v = check()
                    if v and time.time() < deadline:  # a late answer doesn't stretch the wait
                        self._check_blocked(settle=0, timeout=deadline - time.time())
                        if time.time() <= deadline:
                            return v
                except (WriteBlocked, DialogUnanswered):
                    raise
                except (OSError, HarnessError) as e:  # page mid-reload
                    last_err = e
                time.sleep(0.25)
        finally:
            self._wait_deadline = outer
        raise WaitTimeout(f"timed out after {timeout:.0f}s waiting for {what}"
                          + (f" (last error: {last_err})" if last_err else ""))

    def wait(self, text: Optional[str] = None, gone_text: Optional[str] = None, selector: Optional[str] = None,
             timeout: float = 30) -> None:
        if text is not None:
            self.wait_for(lambda: text in (self.text() or ""), f"text {text!r}", timeout)
        elif gone_text is not None:
            self.wait_for(lambda: gone_text not in (self.text() or ""), f"text {gone_text!r} to disappear", timeout)
        elif selector is not None:
            self.wait_for(lambda: self.count(selector) > 0, f"selector {selector!r}", timeout)
        else:
            raise HarnessError("wait needs --text, --gone-text or --selector")

    def snap(self, name: str) -> Path:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,60}", name) or name.endswith(".png"):
            raise HarnessError("snap takes a short name (letters, digits, . _ -), not a path; "
                               "screenshots always go to this run's local-only folder")
        v = self.request({"op": "snapshot", "name": f"{time.strftime('%H%M%S')}-{name}"}, timeout=60)
        return Path(v["path"])



# ── CLI ─────────────────────────────────────────────────────────────────


def _target_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("selector", nargs="?", help="CSS selector")
    p.add_argument("--text", help="visible text / aria-label / placeholder of the element")
    p.add_argument("--contains", action="store_true", help="match --text as a substring")
    p.add_argument("--nth", type=int, help="pick the Nth (0-based) when several match")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="app-harness", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    for name in ("run", "start"):
        p = sub.add_parser(name)
        p.add_argument("--allow", default="", help=f"comma list of write classes: {','.join(CLASSES)}")
        p.add_argument("--settle", type=float, default=3.0, help="seconds after page load before the guard arms")
        p.add_argument("--home", help="run against this data folder instead of the real one (isolated: "
                                      "own app build, no dev server, runs alongside other apps)")
        if name == "run":
            p.add_argument("steps", nargs="*", help="steps, each one quoted subcommand, e.g. 'click --text Settings'")
            p.add_argument("--keep", action="store_true", help="leave the app running after the steps")
    p = sub.add_parser("stop")
    p.add_argument("--home", help="the isolated run's data folder (default: the real-folder session)")
    p.add_argument("--force", action="store_true",
                   help="quit even if the app is busy (interrupts running jobs; see the usage doc)")
    p = sub.add_parser("status")
    p.add_argument("--home", help="the isolated run's data folder (default: the real-folder session)")

    _target_args(sub.add_parser("click"))
    sub.choices["click"].add_argument("--double", action="store_true")
    sub.choices["click"].add_argument(
        "--right", action="store_true",
        help="right-click (the page must handle it: WebKit's own menu would hold the app)")
    _target_args(sub.add_parser("hover"))
    p = sub.add_parser("scroll")
    _target_args(p)
    p.add_argument("--dy", type=float, default=300)
    p.add_argument("--dx", type=float, default=0)
    p = sub.add_parser("type")
    p.add_argument("value", help="text to type (no newlines; use `press Enter`)")
    p.add_argument("--into", help="CSS selector to click first")
    p.add_argument("--into-text", help="visible text / placeholder of the field to click first")
    p = sub.add_parser("press")
    p.add_argument("key", help="Enter, Tab, Escape, Backspace, Arrow*, or one character")
    p.add_argument("--mods", default="", help="comma list: cmd,shift,alt,ctrl")
    p = sub.add_parser("drop")
    p.add_argument("files", nargs="+")
    p = sub.add_parser("dialog", help="answer the dialog (confirm / ask / message) the next click, key, "
                                      "typing or drop opens")
    p.add_argument("answer", choices=("accept", "decline"))
    p.add_argument("--expect", help="text the dialog's title or message must contain (required to accept); "
                                    "another dialog is declined and fails the step")
    p = sub.add_parser("text")
    p.add_argument("selector", nargs="?")
    _target_args(sub.add_parser("query"))
    p = sub.add_parser("wait")
    p.add_argument("--text")
    p.add_argument("--gone-text")
    p.add_argument("--selector")
    p.add_argument("--timeout", type=float, default=30)
    p = sub.add_parser("snap")
    p.add_argument("name")
    for name, sp in sub.choices.items():
        if name not in ("run", "start", "stop", "status"):
            sp.add_argument("--home", help="the isolated run's data folder (default: the real-folder session)")
    return ap


def do_step(h: Harness, a: argparse.Namespace) -> Any:
    c = a.cmd
    if c == "click":
        return ("right-clicked " if a.right else "clicked ") + h.click(
            a.selector, a.text, a.nth, a.contains, count=2 if a.double else 1, right=a.right)
    if c == "hover":
        return "hovered " + h.hover(a.selector, a.text, a.nth, a.contains)
    if c == "scroll":
        h.scroll(a.dy, a.dx, a.selector, a.text, a.nth)
        return f"scrolled dy={a.dy}"
    if c == "type":
        h.type(a.value, a.into, a.into_text)
        return f"typed {len(a.value)} chars"
    if c == "press":
        h.press(a.key, [m for m in a.mods.split(",") if m])
        return f"pressed {a.key}"
    if c == "drop":
        h.drop(a.files)
        return f"dropped {len(a.files)} file(s)"
    if c == "dialog":
        h.dialog(a.answer == "accept", a.expect)
        return f"the next dialog will be {'accepted' if a.answer == 'accept' else 'declined'}" + (f" if it contains {a.expect!r}" if a.expect else "")
    if c == "text":
        return h.text(a.selector)
    if c == "query":
        return h.query(a.selector, a.text, a.nth, a.contains)
    if c == "wait":
        h.wait(a.text, a.gone_text, a.selector, a.timeout)
        return "ok"
    if c == "snap":
        return f"screenshot (local only — never attach to GitHub): {h.snap(a.name)}"
    raise HarnessError(f"{c} is not a step")


def _emit(v: Any) -> None:
    if v is None:
        return
    print(v if isinstance(v, str) else json.dumps(v, indent=1))


EXIT = {WriteBlocked: 3, WaitTimeout: 4}


def main(argv: Optional[List[str]] = None) -> int:
    ap = build_parser()
    a = ap.parse_args(argv)
    try:
        if a.cmd in ("run", "start"):
            allow = [x for x in a.allow.split(",") if x]
            if a.cmd == "start":
                Harness.start(allow, a.settle, a.home)
                return 0
            steps = [ap.parse_args(shlex.split(s)) for s in a.steps]
            for s in steps:
                if s.cmd in ("run", "start", "stop", "status"):
                    raise HarnessError(f"'{s.cmd}' can't be a step")
                if getattr(s, "home", None) is not None:
                    raise HarnessError("a step can't take --home; give --home to `run` itself")
            h = Harness.start(allow, a.settle, a.home)
            try:
                for raw, s in zip(a.steps, steps):
                    print(f"> {raw}")
                    _emit(do_step(h, s))
                print("> snap final")
                _emit(do_step(h, ap.parse_args(["snap", "final"])))
                h.finish_steps()
            finally:
                if not a.keep:
                    h.stop()
            h.raise_late_failures()
            return 0
        if a.cmd in ("stop", "status"):
            if not session_file_for(a.home).exists():
                print("app-harness: no session" + (f" for --home {a.home}" if a.home is not None else ""))
                return 0
        if a.cmd == "stop":
            h = Harness.attach(a.home)
            h.stop(force=a.force)
            h.raise_late_failures()
            return 0
        if a.cmd == "status":
            h = Harness.attach(a.home)
            st = {k: v for k, v in h.state.items() if k != "token"}
            st["alive"] = h._owned_alive()
            if st["alive"]:
                st["window"] = h.request({"op": "window"})
            _emit(st)
            return 0
        _emit(do_step(Harness.attach_ready(a.home), a))
        return 0
    except HarnessError as e:
        print(f"app-harness: {e}", file=sys.stderr)
        return EXIT.get(type(e), 1)


if __name__ == "__main__":
    sys.exit(main())
