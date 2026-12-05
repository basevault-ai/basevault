"""Interactive session: plain text is chat, verbs are slash commands.

Input history persists at ``~/.basevault/cli-history.json`` (commands
and chat lines, arrow-key recall across launches). ``/load`` runs its
fast→full chain on a background thread so chat stays live while a
pipeline runs; job output is prefixed ``[load]`` and interleaves with
the prompt — pause/resume/stop act on the shared jobs ledger, so they
cover these background jobs and app-spawned ones alike.

Exiting with a load still in flight PAUSES it (scoped to this REPL's
own children — a concurrently-running app's jobs are untouched), the
same contract as closing the app: the interpreter's exit would kill
the thread reading the runner's stdout pipe, and an unread pipe can
abort the run mid-stage. A paused load resumes with ``resume``.
"""
from __future__ import annotations

import json
import os
import shlex
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from cli import verbs
from cli.chat import ChatClient

_HISTORY_LIMIT = 1000

_HELP = """commands:
  /load FILE [FILE…]   ingest (fast→full); same path again = incremental re-ingest
  /delete FILE         delete a file from the vault
  /status              files + jobs + log locations
  /pause | /resume     pause / resume all jobs
  /stop                cancel all jobs
  /session             show which session this REPL is bound to
  /help                this help
  /exit                leave (Ctrl-D works too)
anything else is a chat message against your vault."""


def _history_path() -> Path:
    override = os.environ.get("BASEVAULT_CLI_HISTORY")
    if override:
        return Path(override)
    return Path.home() / ".basevault" / "cli-history.json"


def _load_history() -> list[dict]:
    try:
        items = json.loads(_history_path().read_text(encoding="utf-8"))
        return items if isinstance(items, list) else []
    except (OSError, ValueError):
        return []


def _append_history(items: list[dict], text: str) -> None:
    items.append({
        "ts": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "input": text,
    })
    del items[:-_HISTORY_LIMIT]
    path = _history_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(items, indent=2) + "\n", encoding="utf-8")
        tmp.replace(path)
    except OSError:
        pass


def _setup_readline(items: list[dict]) -> None:
    try:
        import readline
    except ImportError:  # non-readline platform — recall degrades, input works
        return
    for it in items:
        text = it.get("input")
        if isinstance(text, str) and text.strip():
            readline.add_history(text)


def _make_prompt_reader(items: list[dict]):
    """A prompt-toolkit reader when interactive: the prompt stays
    pinned at the bottom and everything printed — background [load]
    progress, chat streams — appears ABOVE it instead of garbling the
    input line. None when unavailable or stdin isn't a TTY (piped
    agent use), where the plain-input path is the right behavior."""
    import sys
    if not sys.stdin.isatty():
        return None
    try:
        from prompt_toolkit import PromptSession
        from prompt_toolkit.history import InMemoryHistory
        from prompt_toolkit.patch_stdout import patch_stdout
    except ImportError:
        return None
    history = InMemoryHistory()
    for it in items:
        text = it.get("input")
        if isinstance(text, str) and text.strip():
            history.append_string(text)
    session = PromptSession(history=history)

    def read(prompt: str) -> str:
        with patch_stdout():
            return session.prompt(prompt)

    return read


def _background_load(paths: list[str], mode: str | None,
                     subject: str | None, procs: list) -> threading.Thread:
    def _run() -> None:
        code = verbs.load(paths, mode=mode, subject=subject, procs=procs)
        print(f"[load] {'finished' if code == 0 else f'failed (exit {code})'}",
              flush=True)

    t = threading.Thread(target=_run, name="cli-load", daemon=True)
    t.start()
    return t


def _pause_own_loads(procs: list, loads: list[threading.Thread]) -> None:
    """REPL-exit contract for in-flight loads: pause them (they stay
    resumable), scoped strictly to this process's own runner children.
    Goes through ``pause_pids`` (direct child signal + run-dir stamp),
    NOT the ledger-scoped pause — a just-started child may not have a
    ledger row yet."""
    # A /load issued right before exit may not have spawned its child
    # yet — give live threads a moment to register it so the pause
    # can't miss a just-started runner.
    deadline = time.monotonic() + 2.0
    while (time.monotonic() < deadline
           and any(t.is_alive() for t in loads)
           and not any(p.poll() is None for p in procs)):
        time.sleep(0.05)
    live_pids = {p.pid for p in procs if p.poll() is None}
    if not live_pids:
        return
    print(f"pausing {len(live_pids)} in-flight load job(s) — "
          "`basevault resume` continues them")
    verbs.pause_pids(live_pids)
    for t in loads:
        t.join(timeout=10)


def run_repl(mode: str | None = None, subject: str | None = None,
             session_dir: Path | None = None) -> int:
    items = _load_history()
    reader = _make_prompt_reader(items)
    if reader is None:
        _setup_readline(items)
        reader = input
    print(f"basevault — mode {mode or verbs.default_mode()} · "
          "/help for commands · plain text chats")
    chat: ChatClient | None = None
    loads: list[threading.Thread] = []
    procs: list = []  # runner children spawned by this REPL's /load
    try:
        while True:
            try:
                line = reader("basevault> ").strip()
            except EOFError:
                print()
                break
            except KeyboardInterrupt:
                print()  # clear the ^C line; Ctrl-D or /exit leaves
                continue
            if not line:
                continue
            _append_history(items, line)
            if line.startswith("/"):
                try:
                    parts = shlex.split(line)  # quoted paths stay whole
                except ValueError as e:
                    print(f"parse error: {e}")
                    continue
                cmd, args = parts[0], parts[1:]
                if cmd == "/exit":
                    break
                elif cmd == "/help":
                    print(_HELP)
                elif cmd == "/load":
                    if not args:
                        print("usage: /load FILE [FILE…]")
                    else:
                        loads.append(
                            _background_load(args, mode, subject, procs))
                elif cmd == "/delete":
                    if len(args) != 1:
                        print("usage: /delete FILE")
                    else:
                        verbs.delete(args[0])
                elif cmd == "/session":
                    if session_dir is not None:
                        print(f"session {session_dir.name[-4:]}  "
                              f"{session_dir.name}")
                        print(f"  dir: {session_dir}")
                    else:
                        print("prod — the primary vault (~/.basevault); "
                              "no session bound")
                elif cmd == "/status":
                    verbs.status()
                elif cmd == "/pause":
                    verbs.pause()
                elif cmd == "/resume":
                    verbs.resume()
                elif cmd == "/stop":
                    verbs.stop()
                else:
                    print(f"unknown command {cmd} — /help lists commands")
            else:
                if chat is None:
                    chat = ChatClient()
                chat.turn(line)
    finally:
        if chat is not None:
            chat.close()
        _pause_own_loads(procs, loads)
    return 0
