"""Isolated CLI sessions: ``~/.basevault/cli-sessions/<full-id>/``.

Each session dir is a miniature ``~/.basevault`` root — a ``vault/``
and a ``jobs/`` (chats and the two manifests materialize on first
write) — so every engine surface resolves inside it through the same
env overrides the test suite proves out. ``jobs/`` holds the session's
pipeline runs, so any attestation / prewarm record the CLI writes lands
there too.

Session ids are the engine's ``<iso-z>-<4char>`` perma-id shape; the
CLI addresses by the 4-char suffix (or the full id). The mint checks
existing session dirs so the 4-char resolves uniquely. The dir is the
durable state — loaded files and pipeline output persist across
attach/detach; a session ends only when its dir is removed.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

# Prod-config keys that reference prod vault content; a fresh session
# starts with an empty vault, so these must not carry over. Everything
# else (mode, subject, models, toggles) inherits.
_CONTENT_KEYS = ("sets", "vault_files", "inputs", "run_aliases")


_ID_RE = re.compile(r"[0-9A-Za-z-]+")


def sessions_root() -> Path:
    """Where sessions live. ``BASEVAULT_CLI_SESSIONS_ROOT`` relocates the whole
    store — e.g. an eval points it inside its run dir so a session's vault +
    job logs are co-located with the run's other artifacts."""
    override = os.environ.get("BASEVAULT_CLI_SESSIONS_ROOT")
    if override:
        return Path(override).expanduser()
    return Path.home() / ".basevault" / "cli-sessions"


def valid_id(session_id: str) -> bool:
    """Whether ``session_id`` is a usable session name — the perma-id alphabet
    (alphanumeric + dash). Gates both resolution and caller-named creation so a
    path-shaped value can never escape the sessions root."""
    return bool(_ID_RE.fullmatch((session_id or "").strip()))


def _seed_config(session_dir: Path) -> None:
    cfg: dict = {}
    prod = Path.home() / ".basevault" / "config.json"
    try:
        loaded = json.loads(prod.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            cfg = {k: v for k, v in loaded.items()
                   if k not in _CONTENT_KEYS}
    except (OSError, ValueError):
        pass
    (session_dir / "config.json").write_text(
        json.dumps(cfg, indent=2) + "\n", encoding="utf-8")


def create(name: str | None = None) -> tuple[str, Path]:
    """Mint a new session: dir skeleton + seeded config. With ``name`` the id
    is that caller-chosen name (a meaningful/test name — must be a
    ``valid_id``); otherwise a collision-checked ``<iso-z>-<4char>`` perma-id.
    Returns ``(full_id, session_dir)``."""
    root = sessions_root()
    root.mkdir(parents=True, exist_ok=True)
    if name is not None:
        full_id = name.strip()
        # Validate HERE, not only at the CLI boundary: this is the named-
        # session creation API, and `root / full_id` would otherwise let a
        # path-shaped name (``../outside``) escape the sessions root.
        if not valid_id(full_id):
            raise ValueError(f"invalid session name: {name!r}")
    else:
        from engine.common.utils import new_id
        while True:
            short_id, full_id = new_id()
            if not list(root.glob(f"*-{short_id}")):
                break
    session_dir = root / full_id
    (session_dir / "vault").mkdir(parents=True)
    (session_dir / "jobs").mkdir()
    _seed_config(session_dir)
    return full_id, session_dir


def resolve(session_id: str) -> Path | None:
    """Session dir for a 4-char or full id; None when there is no
    (single) match. Ids are validated to the perma-id alphabet
    (alphanumeric + dash) BEFORE any join or glob — a path-shaped
    value (``..``, separators, dots) must never escape the sessions
    root and bind some other dir as a "session"."""
    root = sessions_root()
    sid = (session_id or "").strip()
    if not valid_id(sid):
        return None
    full = root / sid
    if full.is_dir():
        return full
    matches = [d for d in root.glob(f"*-{sid}") if d.is_dir()]
    return matches[0] if len(matches) == 1 else None


def env_overrides(session_dir: Path) -> dict[str, str]:
    """The store-root env set that scopes every engine surface the CLI
    drives into the session dir."""
    d = str(session_dir)
    return {
        "BASEVAULT_VAULT_DIR": f"{d}/vault",
        "BASEVAULT_VAULT_ROOT": f"{d}/obsidian",
        "BASEVAULT_JOBS_ROOT": f"{d}/jobs",
        "BASEVAULT_APP_CONFIG": f"{d}/config.json",
        "BASEVAULT_JOBS_MANIFEST": f"{d}/jobs-manifest.json",
        "BASEVAULT_FILES_MANIFEST": f"{d}/files-manifest.json",
        "BASEVAULT_CHATS_ROOT": f"{d}/chats",
        "BASEVAULT_LLM_CACHE_DIR": f"{d}/cache",
        "BASEVAULT_SHAREABLE_ROOT": f"{d}/shareable",
        "BASEVAULT_SESSION_DIR": f"{d}/session",
        # CLI-internal (not an engine var): the REPL's input history
        # rides the session so recall is per-sandbox.
        "BASEVAULT_CLI_HISTORY": f"{d}/cli-history.json",
    }


def activate(session_dir: Path) -> None:
    """Export the session's store roots into this process — before any
    engine import or runner spawn, so in-process reads and inherited
    child envs agree."""
    os.environ.update(env_overrides(session_dir))


def list_sessions() -> list[tuple[str, Path]]:
    root = sessions_root()
    if not root.is_dir():
        return []
    return sorted(
        ((d.name, d) for d in root.iterdir() if d.is_dir()),
        key=lambda t: t[0])
