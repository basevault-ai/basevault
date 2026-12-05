"""After-every-response trigger: ingest a just-finished chat turn.

Called from the shared engine-host turn seam (``host._run``, the one path
both the app and the CLI drive), so app and CLI ingest identically — no
frontend-specific logic, no drift (#1181). Conversation scope comes from
the host's ``rebind``-frame-set ``_CONVO_DIR`` (#1177), not a spawn-time
env var.

Robustness across host respawns: the persisted ``transcript.json`` is
the source of truth for prior turns (a respawn loses in-memory state, and
``ingest_convo`` replaces the whole convo — so ingesting only the turns we
happen to hold in memory would delete earlier turns' rows). We read the
transcript for turns 1..N-1 and overlay the just-finished turn N (which the
frontend may not have persisted yet) so the latest turn is retrievable with
no one-turn lag and no data loss.

Isolation (#1150/#1158): the write target resolves through
``vault.vault_dir``/``set_db_path`` (BASEVAULT_VAULT_DIR-guarded), so a
CLI-session or test chat lands in its relocated vault, never prod.
"""
from __future__ import annotations

import json
from pathlib import Path

from engine.chat_ingest import load_convo
from engine.chat_vault import EmbedFn, ingest_convo
from engine.rag_vector_store import EMBEDDING_DIM


def _read_transcript(convo_dir: Path) -> dict:
    try:
        with (convo_dir / "transcript.json").open() as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _canonical_cid(convo_dir_name: str, transcript: dict) -> str:
    """The convo's immutable identity = the 20-char ISO-Z id the app
    navigates and deletes by (``convos.rs``: "Immutable identity = the
    20-char ISO-Z creation prefix"). Prefer the transcript's ``cid``;
    else the dir name's ISO-Z prefix (dir name is ``<iso-z>-<short_id>``).
    Forcing this keeps ``file_id=chat:<cid>`` identical across the first
    turn (no transcript yet) and later turns, and matches the id the
    delete cascade passes — no orphaned rows."""
    tc = transcript.get("cid")
    if isinstance(tc, str) and tc.strip():
        return tc.strip()
    name = convo_dir_name
    if len(name) >= 20 and name[19] == "Z" and name[10] == "T":
        return name[:20]
    return name


def _overlay_current_turn(transcript: dict, turn: dict) -> dict:
    """Return transcript with `turn` merged into `turns` by id (replacing a
    same-id entry the frontend may have already written, else appended).
    Leaves the original dict untouched."""
    turns = list(transcript.get("turns") or [])
    tid = turn.get("id")
    merged = [t for t in turns if not (isinstance(t, dict) and t.get("id") == tid)]
    merged.append(turn)
    merged.sort(key=lambda t: t.get("id", 0) if isinstance(t, dict) else 0)
    out = dict(transcript)
    out["turns"] = merged
    return out


def _fallback_turn_id(transcript: dict) -> int:
    """``maxId+1`` over the persisted turns — the fallback current-turn id
    when the caller passes no explicit ``turn_id`` (e.g. the argv one-shot
    path). The deterministic path threads the client's actual transcript
    turn id through the frame (see ``ingest_turn``'s ``turn_id``): the
    React app persists the streaming turn BEFORE the host ingests, so
    deriving from the transcript here would key on the already-present
    current turn and mint ``@N+1`` for a turn the UI calls ``N``. Only used
    when no id was supplied."""
    ids = [t["id"] for t in (transcript.get("turns") or [])
           if isinstance(t, dict) and isinstance(t.get("id"), int)]
    return (max(ids) + 1) if ids else 1


def ingest_turn(
    convo_dir: str | Path | None,
    *,
    query: str,
    answer: str,
    resources: list | None,
    embed_fn: EmbedFn,
    now_ms: int,
    turn_id: int | None = None,
    dim: int = EMBEDDING_DIM,
) -> int:
    """Ingest the conversation up to and including the just-finished turn.
    Returns chat records written (0 when there is no convo scope). Never
    raises for a missing/partial transcript — worst case it ingests only
    the current turn.

    ``turn_id`` is the client's ACTUAL transcript id for this turn, threaded
    through the turn frame (app: ``queryIdRef``; CLI: ``self._turn_id``) so
    the chat row keys on the exact turn the UI shows — deterministic even
    when the app has already persisted the streaming turn. Absent → fall
    back to ``maxId+1``."""
    if not convo_dir:
        return 0
    convo_dir = Path(convo_dir)
    if not convo_dir.name:
        return 0

    transcript = _read_transcript(convo_dir)
    # Force the canonical 20-char ISO-Z cid so first-turn (no transcript)
    # and later turns agree on file_id=chat:<cid> and match the delete key.
    transcript["cid"] = _canonical_cid(convo_dir.name, transcript)
    current = {
        "id": turn_id if isinstance(turn_id, int)
        else _fallback_turn_id(transcript),
        "q": query,
        "a": answer,
        "ts": now_ms,
        "status": "done",
        "resources": resources or [],
    }
    merged = _overlay_current_turn(transcript, current)
    convo = load_convo(merged)
    return ingest_convo(convo, embed_fn, dim=dim)
