"""Chat client over the ``engine.host`` frame protocol.

Spawns the sidecar once and keeps it alive across turns (the attested
TEE client inside is built lazily on the first turn and reused), the
same lifecycle the app shell uses. One ``{"kind": "turn", …}`` frame
per message on stdin; ``chatbot_*`` JSON events stream back on stdout.
With no binding env set, the sidecar binds to the most-recent
non-empty run store — the same default rule the app resolves.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

from engine.common.utils import iso_z_at, short_id

_PYTHON_ROOT = Path(__file__).resolve().parents[1]

_ALIAS_PREFIX = "cli-chat-"
_TRANSCRIPT = "transcript.json"


def _chats_root() -> Path:
    """The active chats root: a bound session's ``chats/``
    (``BASEVAULT_CHATS_ROOT``, set by ``cli.sessions``) else the app's
    ``~/.basevault/chats`` — the same root the app's own conversations
    use."""
    override = os.environ.get("BASEVAULT_CHATS_ROOT")
    return Path(override) if override else Path.home() / ".basevault" / "chats"


def _next_alias(root: Path) -> str:
    """The next ``cli-chat-<N>`` cosmetic alias — one past the highest
    already assigned in this chats root. Aliases live in each convo's
    ``transcript.json`` (the app's rename field), not the dir name
    (an opaque perma-id), so we scan the transcripts."""
    highest = 0
    for transcript in root.glob(f"*/{_TRANSCRIPT}"):
        try:
            alias = json.loads(
                transcript.read_text(encoding="utf-8")).get("alias", "")
        except (OSError, ValueError):
            continue
        suffix = alias[len(_ALIAS_PREFIX):]
        if alias.startswith(_ALIAS_PREFIX) and suffix.isdigit():
            highest = max(highest, int(suffix))
    return f"{_ALIAS_PREFIX}{highest + 1}"


def _mint_convo_dir() -> Path:
    """Mint a fresh conversation for this CLI chat session and return its
    dir — where the sidecar scopes its telemetry
    (``BASEVAULT_CHATBOT_CONVO_DIR``). The dir is the app's
    ``<iso-z>-<short-id>`` perma-id, so a CLI convo is a first-class
    conversation the app can list and resolve; the friendly incrementing
    ``cli-chat-<N>`` is seeded as the cosmetic ``alias`` in
    ``transcript.json`` — the same rename field the app reads."""
    root = _chats_root()
    root.mkdir(parents=True, exist_ok=True)
    alias = _next_alias(root)
    sid, full_id = _unique_perma_id(root)
    convo = root / full_id
    convo.mkdir(parents=True)
    _seed_transcript(convo, full_id, sid, alias)
    return convo


def _unique_perma_id(root: Path) -> tuple[str, str]:
    """A ``(short_id, <iso-z>-<short-id>)`` whose 20-char ISO-Z prefix is
    unused among ``root``'s conversations. The app keys a conversation on
    that prefix (not the full dir name), so two chats started in the same
    second must not share it — advance the second until it is free,
    mirroring the shell's ``create_convo``."""
    taken = {p.name[:20] for p in root.iterdir() if p.is_dir()}
    secs = int(time.time())
    while iso_z_at(secs) in taken:
        secs += 1
    sid = short_id()
    return sid, f"{iso_z_at(secs)}-{sid}"


def _seed_transcript(convo: Path, full_id: str, short_id: str,
                     alias: str) -> None:
    """Write the identity seed the shell stamps into ``transcript.json``
    (``cid``/``created``/``label``/``short_id``/``alias`` alongside the
    empty ``{open, turns}`` the client owns) so a CLI-minted convo reads
    back as a first-class conversation. Mirrors the shell's
    ``write_convo_transcript``; the perma-id is minted once here."""
    created, label = full_id[:20], full_id[21:]
    convo.joinpath(_TRANSCRIPT).write_text(
        json.dumps({
            "open": True, "turns": [],
            "cid": created, "created": created,
            "label": label, "short_id": short_id, "alias": alias,
        }, indent=2) + "\n", encoding="utf-8")


class ChatClient:
    def __init__(self):
        self._proc: subprocess.Popen | None = None
        self._turn_id = 0
        self.history: list[dict] = []
        self.bound_run: str | None = None
        # One conversation per client: minted once here and reused across
        # every turn (and any sidecar respawn), so a REPL's whole session
        # — or a one-shot verb — is a single conversation.
        self._convo_dir = _mint_convo_dir()
        # The app-shaped transcript turns, rewritten after each turn so the
        # app renders this conversation's contents (not just its title).
        self._turns: list[dict] = []

    def __enter__(self) -> "ChatClient":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _ensure_proc(self) -> subprocess.Popen:
        if self._proc is None or self._proc.poll() is not None:
            self._proc = subprocess.Popen(
                [sys.executable, "-m", "engine.host"],
                cwd=str(_PYTHON_ROOT),
                # Prewarm (writes a local-cache-warmup job record) and
                # attestation verification are app-only concerns; a CLI
                # chat must do neither. The first turn pays the cold cost.
                env={**os.environ, "BASEVAULT_CHATBOT_CLI": "1"},
                stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL, text=True,
            )
            # Scope the host to this CLI session's conversation as the
            # FIRST frame — the same in-process ``rebind`` the app shell
            # uses (the spawn-time convo env var is gone; session scope
            # is frame state now). Ordered ahead of any turn by the
            # host's serial chat queue.
            assert self._proc.stdin is not None
            self._proc.stdin.write(json.dumps(
                {"kind": "rebind", "convo_dir": str(self._convo_dir)}
            ) + "\n")
            self._proc.stdin.flush()
        return self._proc

    def turn(self, query: str) -> str | None:
        """Run one conversational turn; streams the reply to stdout and
        returns the full text (None on error)."""
        proc = self._ensure_proc()
        self._turn_id += 1
        started_ms = int(time.time() * 1000)
        # convo_turn_id = self._turn_id: for the CLI the fence id IS the
        # transcript turn id (_record_turn writes this same id), so the
        # after-response chat ingest keys on the exact turn (#1181).
        frame = {"kind": "turn", "query": query,
                 "history": self.history, "turn_id": self._turn_id,
                 "convo_turn_id": self._turn_id}
        assert proc.stdin is not None and proc.stdout is not None
        try:
            proc.stdin.write(json.dumps(frame) + "\n")
            proc.stdin.flush()
        except BrokenPipeError:
            print("chat: sidecar exited unexpectedly", file=sys.stderr)
            return None

        text_parts: list[str] = []
        for line in proc.stdout:
            try:
                ev = json.loads(line)
            except ValueError:
                continue
            tid = ev.get("turn_id")
            if tid is not None and tid != self._turn_id:
                continue  # late event from a previous turn
            kind = ev.get("event")
            if kind == "chatbot_bound":
                self.bound_run = ev.get("run")
                label = self.bound_run or "no corpus (unbound)"
                print(f"[chat bound: {label}]", flush=True)
            elif kind == "chatbot_retrieving":
                print(f"[retrieving: {ev.get('query', '')}]", flush=True)
            elif kind == "chatbot_chunk":
                delta = ev.get("delta", "")
                text_parts.append(delta)
                print(delta, end="", flush=True)
            elif kind == "chatbot_replace":
                text_parts = [ev.get("text", "")]
                print("\n" + text_parts[0], end="", flush=True)
            elif kind == "chatbot_done":
                print(flush=True)
                text = "".join(text_parts)
                self.history.append({"role": "user", "content": query})
                self.history.append({"role": "assistant", "content": text})
                self._record_turn(query, text, started_ms, ev)
                return text
            elif kind == "chatbot_error":
                print(f"\nchat error: {ev.get('message', '')}",
                      file=sys.stderr, flush=True)
                return None
        print("chat: sidecar stream ended mid-turn", file=sys.stderr)
        return None

    def _record_turn(self, query: str, answer: str, started_ms: int,
                     done: dict) -> None:
        """Append the just-finished turn to ``transcript.json`` in the
        SAME shape the app persists a done turn (ChatbotHelper's turn
        record), so an app-opened CLI conversation renders identically to
        one the app produced. Best-effort — a persistence hiccup must
        never break the chat."""
        self._turns.append({
            "id": self._turn_id, "q": query, "a": answer,
            "ts": started_ms, "status": "done",
            "durationMs": int(time.time() * 1000) - started_ms,
            "runId": done.get("run") or self.bound_run,
            "resources": done.get("resources"),
            "refused": done.get("refused") is True,
            "retrieving": False, "retrievingQuery": "",
            "lookupLog": [], "lookupLogExpanded": False, "thinking": False,
        })
        path = self._convo_dir / _TRANSCRIPT
        try:
            seed = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            seed = {}
        seed["open"], seed["turns"] = False, self._turns
        try:
            tmp = path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(seed, indent=2) + "\n", encoding="utf-8")
            tmp.replace(path)
        except OSError:
            pass

    def close(self) -> None:
        if self._proc is None:
            return
        try:
            if self._proc.stdin:
                self._proc.stdin.close()  # EOF ends the sidecar cleanly
            self._proc.wait(timeout=5)
        except Exception:
            self._proc.kill()
        self._proc = None
