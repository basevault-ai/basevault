"""Ingest BaseVault's own chatbot conversations back into the vault.

A finished chat turn (user question + the assistant's final answer) is
durable, retrievable content: "who is Alice", "what did we conclude last
week". Today those transcripts (``~/.basevault/chats/<cid>/
transcript.json``) are never embedded, so anything discussed in a prior
chat evaporates at session end. This module turns a transcript into the
per-turn embed payloads the vault store indexes.

Spec § RAG Enrichment / Chats:

  * Metadata: title + date of the chat.
  * Turn payload: user question + final LLM response. Chunk it only when
    it exceeds ``TURN_CHUNK_TOKENS`` (512-token windows, 64 overlap).
  * Enrich each chunk with the last ``QUESTION_ANCHOR_TOKENS`` tokens of
    the user question (re-anchors every window to what was asked) plus a
    rendered reference for each record the turn cited (chunk / fact /
    entity / pattern / insight / action).

Trust boundary: chat chunks are embed-only and only *link to* existing
vault records via their references — nothing here derives new facts from
chat text, so the model's own prior answers can never re-enter the graph
as user-authored ground truth.

This module is pure (transcript dict -> payload/enrichment strings). The
embed + store write (``file_id = chat:<cid>``, kind ``chat``) and the
after-every-response trigger live in their own modules so this stays
unit-testable with no store or model dependency.
"""
from __future__ import annotations

from dataclasses import dataclass

from engine.rag_chunker import CHUNK_TOKENS, OVERLAP_TOKENS
from engine.schema import Document, SourceType
from engine.tokens import CHARS_PER_TOKEN, count_tokens


# A turn payload up to this size embeds as a single chunk; larger ones are
# sliced into CHUNK_TOKENS windows (OVERLAP_TOKENS overlap), reusing the
# retrieval chunker's window/stride knobs.
TURN_CHUNK_TOKENS = 1000
# Tail of the user question prepended to every chunk of a turn so a window
# that fell in the middle of the answer still carries what was asked.
QUESTION_ANCHOR_TOKENS = 64

# Stable prefix for a chat's vault provenance id. `file_id = chat:<cid>`
# is the delete/replace key (one convo's rows), keyed on the immutable
# ISO-Z convo id so a rename (which only touches `alias`) never orphans
# rows. `record_id = chat:<cid>@<turn>` identifies a single turn's chunk.
CHAT_FILE_PREFIX = "chat:"


@dataclass(frozen=True)
class ChatRef:
    """One record a turn cited. ``summary`` is the record's preview (its
    display content) — the stable text ``build_resources`` provides for
    every kind, used as the enrichment body. Kept as plain fields (not the
    concrete record classes) so rendering is testable without the store.

    Richer per-field enrichment (entity canonical/aliases/role, fact source
    section, pattern kind/topic — the spec's full list) needs the turn's
    full retrieved records threaded through the trigger; that's a follow-up.
    ``build_resources`` only exposes ``preview`` today, so the reference
    body is that preview."""

    kind: str
    record_id: str
    summary: str = ""


@dataclass(frozen=True)
class ChatTurn:
    """One answered turn: the assistant's final answer plus every user
    question that led to it — this turn's own question preceded by any
    immediately-prior questions that got no response (consolidated
    forward). ``index`` is the source turn id the answer came from."""

    index: int
    questions: tuple[str, ...]
    answer: str
    ts: int
    refs: tuple[ChatRef, ...] = ()


@dataclass(frozen=True)
class ChatConvo:
    cid: str
    title: str
    date: str
    turns: tuple[ChatTurn, ...] = ()


def _clean(s: object) -> str:
    return s.strip() if isinstance(s, str) else ""


def _turn_has_answer(turn: dict) -> bool:
    """A turn contributes an assistant answer worth embedding when it has
    non-empty prose AND was not refused/errored. A refused or empty turn's
    question is not lost — it rolls forward into the next answered turn."""
    if not isinstance(turn, dict):
        return False
    if turn.get("refused"):
        return False
    status = turn.get("status")
    if status not in (None, "", "done"):
        return False
    return bool(_clean(turn.get("a")))


def convo_title(transcript: dict) -> str:
    """Spec: no generated title — use alias / label / id, first present."""
    for key in ("alias", "label", "short_id", "cid"):
        val = _clean(transcript.get(key))
        if val:
            return val
    return ""


def _iso_date_from_cid(cid: str) -> str:
    """`2026-07-20T01-36-34Z-34v9` -> `2026-07-20`. The cid's leading
    ISO-Z prefix is the creation date; empty if it isn't shaped like one."""
    if len(cid) >= 10 and cid[4] == "-" and cid[7] == "-":
        return cid[:10]
    return ""


def consolidate_turns(raw_turns: list) -> list[ChatTurn]:
    """Fold a transcript's turns into answered turns, consolidating
    consecutive unanswered user questions into the next answered turn
    (spec: "consolidate consecutive user questions without responses …
    it goes in the next turn"). A trailing run of unanswered questions
    (no answer follows yet) is dropped — it will be embedded once the
    turn that answers it lands on a later ingest."""
    pending: list[str] = []
    out: list[ChatTurn] = []
    for turn in raw_turns or []:
        if not isinstance(turn, dict):
            continue
        q = _clean(turn.get("q"))
        if _turn_has_answer(turn):
            # Dedup identical questions: a common case is an errored turn
            # whose question the user simply re-asked on the next (answered)
            # turn — consolidating both would put "User: X\n\nUser: X" in
            # the payload. dict.fromkeys keeps order, drops repeats.
            questions = tuple(dict.fromkeys(x for x in (*pending, q) if x))
            pending = []
            out.append(ChatTurn(
                index=int(turn.get("id", len(out) + 1)),
                questions=questions,
                answer=_clean(turn.get("a")),
                ts=int(turn.get("ts", 0) or 0),
                refs=_refs_from_resources(turn.get("resources")),
            ))
        elif q:
            pending.append(q)
    return out


def _refs_from_resources(resources: object) -> tuple[ChatRef, ...]:
    """Build a minimal ChatRef per cited resource from the transcript's
    persisted ``resources[]`` (kind + record_id only). The store-backed
    trigger enriches these with full per-kind fields from the turn's
    retrieved records; parsing alone keeps enough to render a fallback."""
    out: list[ChatRef] = []
    if not isinstance(resources, list):
        return ()
    for r in resources:
        if not isinstance(r, dict):
            continue
        kind = _clean(r.get("kind"))
        rid = _clean(r.get("record_id"))
        if not kind or not rid:
            continue
        # `preview` is the stable field build_resources persists for every
        # kind; `label` is added client-side (absent live) so it is NOT
        # used — keying on it would re-embed the turn once it's persisted.
        out.append(ChatRef(kind=kind, record_id=rid,
                           summary=_clean(r.get("preview"))))
    return tuple(out)


def load_convo(transcript: dict) -> ChatConvo:
    """Parse a transcript.json dict into a ChatConvo (identity, title,
    date, consolidated answered turns)."""
    cid = _clean(transcript.get("cid")) or _clean(transcript.get("short_id"))
    return ChatConvo(
        cid=cid,
        title=convo_title(transcript),
        date=_iso_date_from_cid(cid),
        turns=tuple(consolidate_turns(transcript.get("turns"))),
    )


def turn_payload(turn: ChatTurn) -> str:
    """The user question(s) + the assistant's final response, as the text
    that gets chunked and embedded for one turn."""
    parts: list[str] = []
    for q in turn.questions:
        parts.append(f"User: {q}")
    if turn.answer:
        parts.append(f"Assistant: {turn.answer}")
    return "\n\n".join(parts).strip()


def _last_tokens(text: str, n_tokens: int) -> str:
    """Approximate tail of `text` at ~n_tokens (char-budget, the single
    CHARS_PER_TOKEN approximation used across chunker/splitter)."""
    text = (text or "").strip()
    budget = n_tokens * CHARS_PER_TOKEN
    if len(text) <= budget:
        return text
    return text[len(text) - budget:].lstrip()


def question_anchor(turn: ChatTurn) -> str:
    """Last QUESTION_ANCHOR_TOKENS tokens of the turn's user question(s)."""
    joined = " ".join(turn.questions).strip()
    return _last_tokens(joined, QUESTION_ANCHOR_TOKENS)


def chunk_payload(text: str) -> list[str]:
    """One chunk if the payload fits TURN_CHUNK_TOKENS; otherwise sliding
    CHUNK_TOKENS windows with OVERLAP_TOKENS overlap (spec: 512 / 64)."""
    text = (text or "").strip()
    if not text:
        return []
    if count_tokens(text) <= TURN_CHUNK_TOKENS:
        return [text]
    size = CHUNK_TOKENS * CHARS_PER_TOKEN
    stride = (CHUNK_TOKENS - OVERLAP_TOKENS) * CHARS_PER_TOKEN
    out: list[str] = []
    start = 0
    n = len(text)
    while start < n:
        piece = text[start:min(start + size, n)].strip()
        if piece:
            out.append(piece)
        if start + size >= n:
            break
        start += stride
    return out


def render_reference(ref: ChatRef) -> str:
    """One cited record as a compact enrichment line: ``<kind>: <preview>``.
    Uses the record's preview (``summary``) — the stable text
    ``build_resources`` provides for every kind — so the enriched embed
    text is identical whether the turn is ingested live or re-read from the
    persisted transcript (no spurious re-embed). Falls back to the bare
    record id when a record carries no preview."""
    body = " ".join((ref.summary or "").split())  # collapse newlines
    return f"{ref.kind}: {body}" if body else f"{ref.kind}: {ref.record_id}"


def enrich_chunk(chunk_text: str, anchor: str, refs: tuple[ChatRef, ...]) -> str:
    """Build a chunk's embed text: question anchor + rendered references +
    the bare chunk. Mirrors the pipeline's enriched-prefix-then-body shape
    so chat chunks retrieve on their grounding, not only their surface."""
    lines: list[str] = ["Type: chat"]
    if anchor:
        lines.append(f"Question: {anchor}")
    for ref in refs:
        rendered = render_reference(ref)
        if rendered:
            lines.append(rendered)
    prefix = "\n".join(lines)
    return f"{prefix}\n\n{chunk_text}".strip()


def chat_documents(convo: ChatConvo, source_path: str = "") -> list[Document]:
    """One Document per answered turn — the unit the store keys and cites.
    ``file_id = chat:<cid>`` (the delete/replace key), ``id =
    chat:<cid>@<turn>`` (the per-turn citation target)."""
    file_id = f"{CHAT_FILE_PREFIX}{convo.cid}"
    docs: list[Document] = []
    for turn in convo.turns:
        payload = turn_payload(turn)
        if not payload:
            continue
        docs.append(Document(
            id=f"{file_id}@{turn.index}",
            source_path=source_path or file_id,
            source_type=SourceType.BASEVAULT_CHAT,
            content=payload,
            title=convo.title,
            date=convo.date,
            file_id=file_id,
            metadata={
                "cid": convo.cid,
                "turn_index": turn.index,
                "ts": turn.ts,
                "n_questions": len(turn.questions),
            },
        ))
    return docs
