"""Persist ingested chat turns into the bound ``set:vault`` store.

The content core (``chat_ingest``) turns a transcript into per-turn embed
payloads; this module embeds each chunk and writes it into the vault
vector DB, and removes a conversation's rows when it is deleted.

Store model (reuses the per-file machinery verbatim, #1181):
  * ``file_id = chat:<cid>`` — the delete/replace key for one convo.
  * ``record_id = chat:<cid>@<turn>`` (``#<n>`` suffixed for a turn that
    chunked into multiple windows) — the per-chunk citation target.
  * kind ``chat``; written to the ``vault`` set (the everything-index the
    chatbot binds to) via ``vault.propagate_file`` — the same idempotent
    delete-then-insert files use, so re-ingesting a grown convo never
    duplicates and a deleted convo's rows cascade out of every set db.

Isolation (#1150/#1158): the write target is resolved through
``vault.set_db_path`` / ``vault_dir`` (``BASEVAULT_VAULT_DIR``-guarded),
so a CLI-session or test chat lands in its relocated vault, never prod.

``embed_fn`` is injected (the chat turn's own embedder at the sidecar
seam) so this module has no model dependency and stays unit-testable.
"""
from __future__ import annotations

from collections.abc import Callable

from engine import vault
from engine.chat_ingest import (
    ChatConvo,
    chunk_payload,
    enrich_chunk,
    question_anchor,
    turn_payload,
)
from engine.rag_vector_store import EMBEDDING_DIM, StoredRecord, open_store


EmbedFn = Callable[[list[str]], list[list[float]]]


def build_chat_records(convo: ChatConvo) -> list[StoredRecord]:
    """One StoredRecord per chunk of every answered turn. ``text`` is the
    graph-enriched embed input (question anchor + references + body);
    ``display_text`` is the bare turn payload the model reads back."""
    if not convo.cid:
        return []
    file_id = f"chat:{convo.cid}"
    records: list[StoredRecord] = []
    for turn in convo.turns:
        payload = turn_payload(turn)
        chunks = chunk_payload(payload)
        if not chunks:
            continue
        anchor = question_anchor(turn)
        base_id = f"{file_id}@{turn.index}"
        for i, chunk in enumerate(chunks):
            record_id = base_id if i == 0 else f"{base_id}#{i}"
            records.append(StoredRecord(
                kind="chat",
                record_id=record_id,
                text=enrich_chunk(chunk, anchor, turn.refs),
                file_id=file_id,
                source_ref=record_id,
                topic="chat",
                char_offset=i,
                extra={
                    "cid": convo.cid,
                    "title": convo.title,
                    "chat_date": convo.date,
                    "file_date": convo.date,
                    "turn_index": turn.index,
                    "ts": turn.ts,
                },
                display_text=chunk,
            ))
    return records


def ingest_convo(
    convo: ChatConvo,
    embed_fn: EmbedFn,
    dim: int = EMBEDDING_DIM,
) -> int:
    """Sync a conversation's turns into the ``vault`` set INCREMENTALLY:
    embed only records whose enriched text is new or changed, leave
    unchanged rows (and their vectors) in place, and drop rows for turns
    that no longer exist. Returns the number of records (re)embedded this
    call (0 when nothing changed). An emptied convo clears its rows.

    Each turn's embed text is self-contained (its own question anchor + its
    own cited references — no cross-turn dependency), so under the
    every-response trigger only the just-finished turn embeds; prior turns
    are reused, not re-embedded. Self-healing: a turn missing from the
    store (e.g. a prior ingest that failed) is treated as new and embedded
    on the next turn."""
    file_id = f"chat:{convo.cid}" if convo.cid else ""
    if not file_id:
        return 0
    desired = build_chat_records(convo)
    if not desired:
        vault.remove_file(file_id, dim=dim)
        return 0

    path = vault.set_db_path(vault.VAULT)
    # Short read: what's stored now (record_id -> enriched text).
    with open_store(path, dim=dim) as store:
        existing = {r.record_id: r.text for r in store.filter_select(
            limit=1_000_000, kinds=("chat",), file_ids=(file_id,))}
    # (Re)embed a record only when its text is new or changed.
    to_write = [r for r in desired if existing.get(r.record_id) != r.text]
    desired_ids = {r.record_id for r in desired}
    # Remove rows for dropped turns, plus the stale copies of changed
    # records (re-inserted fresh below).
    remove_ids = [rid for rid in existing if rid not in desired_ids]
    remove_ids += [r.record_id for r in to_write if r.record_id in existing]

    # Embed with NO db connection held: keeps the write lock uncontended
    # during the slow embed, and — critically — if embed fails we have not
    # deleted anything yet, so retrieval never sees a transient hole.
    vectors = embed_fn([r.text for r in to_write]) if to_write else []
    if len(vectors) != len(to_write):
        raise ValueError(
            f"embed_fn returned {len(vectors)} vectors for "
            f"{len(to_write)} records")
    if not remove_ids and not to_write:
        return 0
    # Short write: delete stale/changed rows, insert the fresh ones.
    with open_store(path, dim=dim) as store:
        if remove_ids:
            store.delete_records(file_id, remove_ids)
        if to_write:
            store.add(to_write, vectors)
    return len(to_write)


def delete_convo(cid: str, dim: int = EMBEDDING_DIM) -> int:
    """Cascade a conversation's rows out of every set db (convo deleted or
    reset). Returns rows removed; missing dbs are a no-op."""
    if not cid:
        return 0
    return vault.remove_file(f"chat:{cid}", dim=dim)
