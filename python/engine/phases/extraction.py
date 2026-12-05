"""
Content Extractor — produces structured ExtractedItems (Facts) from raw
Document text.

Each item is one of six atomic types:
  fact       — default; durable statement about reality
  decision   — explicit choice or commitment
  event      — thing that happened in time
  emotion    — explicit felt state
  signal     — specific observable behavior that may matter later (not a pattern)
  open_loop  — unresolved risk, question, or required follow-up

Each item also carries an `affect` dimension — the emotional register the
source EXPRESSED (joy, anxiety, grief, …), distinct from the `emotion` item
type. Affect is source-expressed tone, not inferred mood, and is empty when
the content reads as neutral; the model abstains rather than fabricate tone.

Extraction is source-grounded: every item traces back to an exact quote in
the document. No inference, interpretation, or cross-document synthesis.
Pattern-level reasoning (principles, fears, traits) belongs in the
Patterns stage, not here.

Documents fed to extract_items are expected to be at-or-below the model's
input budget (the splitter handles this). Each call processes one whole
Document; topics + people are emitted per item directly (no shared
document-level metadata stage).

Usage:
    from engine.phases.extraction import extract_items
    from engine.schema import ExtractedItem
    items = extract_items(docs, mode=Mode.TEE)
"""
from __future__ import annotations

from pathlib import Path

import json
import re
from difflib import SequenceMatcher

# Prefer rapidfuzz when available (C-backed, 20-100x faster on the fuzzy
# fallback path in _resolve_span). Fall back to stdlib difflib so dev
# machines without the dep still run — the only cost is wall-clock on
# large chunks with many paraphrased quotes.
try:
    from rapidfuzz import fuzz as _rf_fuzz
    _HAS_RAPIDFUZZ = True
except ImportError:
    _HAS_RAPIDFUZZ = False

from engine.schema import Document, Entity, EntityRef, EvidenceSpan, ExtractedItem
from engine.common.utils import strip_fences as _strip_fences


def _log_exception_for_stage(stage: str, ctx: str, exc: BaseException) -> None:
    """Mirror of the per-stage `_log_exception` shape used by other
    pipeline modules (insights/actions/dedupe/patterns). Routes
    through the module's `_log_info` so the runner-side log hook
    catches it."""
    import traceback
    head = f"  [{stage}] LLM call raised ({ctx}): {type(exc).__name__}: {exc}"
    _log_info(head)
    for line in traceback.format_exc().rstrip().splitlines():
        _log_info(f"    {line}")


# ── IR types ──────────────────────────────────────────────────────────────────

ITEM_TYPES = [
    "fact", "decision", "event", "emotion", "signal", "open_loop",
]
ENTITY_TYPES = ["person", "place", "org", "concept", "other"]
ROLES = ["subject", "object", "mentioned"]

# Affect / expressed-sentiment taxonomy. A general, bounded set of common
# emotional registers source content can EXPRESS. Distinct from the
# `emotion` item type: emotion is a fact whose CONTENT is a felt state;
# affect is a dimension on ANY item, recording the register in which the
# source expressed it. Kept deliberately general — no corpus-specific
# registers. An empty affect list means no clear register was expressed
# (the neutral / abstain answer); the model is never forced to pick one.
AFFECT_REGISTERS: tuple[str, ...] = (
    "joy", "love", "hope", "pride", "gratitude", "relief",
    "anger", "frustration", "anxiety", "fear", "sadness", "grief",
    "shame", "disgust", "surprise",
)
_AFFECT_REGISTER_SET = frozenset(AFFECT_REGISTERS)
# Cap per item to bound hallucination — real content rarely expresses more
# than two distinct registers at once; beyond that is usually over-labeling.
# The prompt asks for 0-2 and the parser enforces the ceiling.
_MAX_AFFECT = 2

# Default topic taxonomy. Items emit topics from this list; topics drive
# the patterns stage's per-topic synthesis. Settings → General → Categories
# can override at runtime via `app_config.categories`; `_topics_for_run`
# resolves the effective list. The default seeds a fresh install and is
# the fallback when the config field is absent / empty / wrong-shape.
_DEFAULT_TOPICS: tuple[str, ...] = (
    "admin", "education", "family", "finance", "health",
    "housing", "legal", "logistics", "other", "relationships",
    "spirituality", "travel", "work",
)


def _topics_for_run() -> list[str]:
    """Return the active topic taxonomy for this run.

    Reads `app_config.categories` (string list) and falls back to
    `_DEFAULT_TOPICS` when the field is absent, empty, or not a list of
    non-empty strings. The pipeline calls this at extract-prompt-build
    time and at output-filter time so the same taxonomy gates input
    instructions and output validation.
    """
    from engine.config import _read_app_config
    raw = _read_app_config().get("categories")
    if not isinstance(raw, list):
        return list(_DEFAULT_TOPICS)
    cleaned = [str(t).strip() for t in raw if isinstance(t, str) and str(t).strip()]
    return cleaned if cleaned else list(_DEFAULT_TOPICS)




# ── Default models ────────────────────────────────────────────────────────────




# ── Prompts ───────────────────────────────────────────────────────────────────

_SYSTEM = """\
You extract durable, pattern-ready information from arbitrary source content \
(chat, journal, notes, technical docs, medical reports, self-reflective \
essays, curated personal OS documents, etc.).

Hard rules:
- Extract everything that would still matter weeks or months from now.
- Calibrate density to the document: dense, already-curated content yields
  many items per page; coordination-heavy chat yields few.
- Noise (scheduling, greetings, ephemeral status, restatements of the obvious)
  is NOT extractable on its own.
- Durable content mentioned inside noisy text IS extractable — mine it out.
- Self-reflective narrative IS NOT noise. Self-observations about one's
  own state, behavior, or history are durable facts about the author.
  Record them as grounded facts/emotions/events — do NOT promote them
  into principles, fears, or other pattern types here. Pattern synthesis
  is a later stage and works on the grounded facts you produce.
- DO NOT synthesize patterns, traits, beliefs, principles, or fears
  across items or within a single item. Emit only grounded statements.
- Summaries must stay as close as possible to what is explicitly supported
  by evidence.
- If interpreting internal meaning, use hedged wording: "appears to",
  "describes feeling", "frames as".
- Never convert symbolism, desire, or emotional intensity into objective fact.
- DO NOT turn contextual guesses into facts. If a detail is not explicitly
  supported by evidence, stay generic or omit it.
- DO NOT output anything outside the JSON schema.
- DO NOT emit reasoning, chain-of-thought, plans, or commentary. The
  schema below is your entire response. The first non-whitespace
  character of your response must be `{` and the last must be `}`.
- Use ONLY the fields named in the schema below. Do not add any other
  fields. If you would naturally include extra metadata, omit it.\
"""

_TASK = """\
Extract only significant, durable items from the document below. Be selective
about transient noise, but do not miss durable content embedded inside it.

Document title: {title}
Document date: {date}

Item types — use ONLY these exact values. "fact" is the default when no
more specific type applies. Principles, beliefs, fears, and other
synthesizable patterns belong to a later stage and should NOT be emitted
here — record the grounded statements instead and the pattern stage will
surface the synthesis.
- fact       : default. Durable factual statement about a person, place,
               situation, constraint, or relationship that does not fit
               a more specific type below.
- decision   : significant choice or commitment with lasting impact
- event      : notable thing that happened — milestones, incidents, meetings with context
- emotion    : explicit felt state
- signal     : specific observable behavior that may matter later — must be concrete,
               NOT a trait or pattern
- open_loop  : unresolved risk, follow-up, or question with real stakes

Durable vs noise — the core distinction:
- Durable: anything that remains true, relevant, or meaningful beyond the
  immediate moment. Facts about who someone is, their family, health, work,
  constraints, commitments, preferences; stated principles, beliefs, wounds,
  values; emotions tied to significant events, recurring states, or
  identity-relevant insight; self-observations about recurring patterns.
- Noise: coordination and scheduling that vanishes once the moment passes,
  filler prose, greetings, confirmations, trivial status updates, obvious
  restatements, unimportant observations.
- Durable is NOT only objective facts. Subjective, emotional, relational, and
  textural content — how something felt, what it meant, the tone in which it
  was expressed, the quality of a moment or relationship — is durable
  substance in its own right, co-equal with logistical or factual statements.
  Do not down-rank a statement because it is felt rather than factual; the
  emotional and relational texture is often exactly what makes the record
  worth keeping. Under-extracting it is as much a miss as dropping a hard fact.

Document annotations (do not confuse with content):
- Bracketed dates like [YYYY-MM-DD] are metadata timestamps on entries —
  don't extract them as events; use them to populate occurred_at on the
  underlying durable statement.
- Wiki-links like [[some-name]] and hashtags like #essential are author
  annotations — they point at related content but aren't themselves items.
- Markdown headings and list bullets are structure. Extract from the substance
  inside them, not from the structural markers.

Mining density — calibrate to the input:
- A scheduling chat may yield 0-3 items per thousand tokens.
- A journal entry may yield 5-15.
- A distilled personal-OS / self-reflective document can yield 30+ —
  nearly every declarative line is a durable fact, event, or emotion.
- If the document is substantive (more than a few hundred tokens of real
  content) and you are returning an empty array, you are almost certainly
  filtering too hard. Re-read for grounded statements before emitting [].

Topic taxonomy — assign relevant topics per item, ONLY these exact values:
{topics}

Affect dimension — the emotional register the SOURCE expressed:
- Separate from the `emotion` item type. The `emotion` TYPE is for items whose
  content IS a felt state. `affect` is a DIMENSION on any item — fact,
  decision, event, signal, etc. — recording the emotional register in which
  the source expressed it.
- Use ONLY these registers, ONLY these exact values: {affect_registers}
- Assign 0-2 registers per item, drawn from the source's own wording — the
  register the author expressed, NOT your reaction to it and NOT an inferred
  mood.
- Neutral content takes an EMPTY affect list. Dry, factual, logistical, or
  unemotional statements express no register — emit []. Empty is the correct,
  expected answer; do NOT invent affect to fill the field.
- Abstain over fabricate: include a register only when the wording reasonably
  supports it. When unsure, leave it out — a missing affect is always better
  than a fabricated one.

Respond with ONLY a single JSON object with this exact shape:
{{
  "split_summaries": [
    {{
      "id": "{doc_id}",
      "summary": "<1-2 sentence durable summary of this split's content>"
    }}
  ],
  "items": [
    {{
      "type": "<item type>",
      "summary": "<atomic 1-sentence statement>",
      "evidence": [
        {{
          "text": "<exact verbatim quote from the document>",
          "source_ref": "{doc_id}"
        }}
      ],
      "occurred_at_text": "<raw date mention from text, or null>",
      "occurred_at": "<YYYY-MM-DD if inferrable from text or document date, or null>",
      "entities": [
        {{
          "name": "<canonical name>",
          "entity_type": "person|place|org|concept|other",
          "role": "subject|object|mentioned"
        }}
      ],
      "topics": ["<topic from taxonomy>"],
      "affect": ["<affect register from taxonomy>"],
      "tags": ["<tag>", ...],
      "confidence": <0.0-1.0>,
      "relation_candidate": {{
        "from": "<entity name>",
        "to": "<entity name>",
        "verb": "<short verb phrase paraphrasing the stated relation>",
        "confidence": <0.0-1.0>
      }} or null
    }}
  ]
}}

Split summary rules:
- Emit the split_summaries array FIRST in your response so it is preserved
  if the output is truncated.
- Capture what the split is ABOUT in 1-2 sentences: topics covered,
  key actors, decisions, or events. Stay durable — skip ephemeral
  coordination chatter. Do NOT restate facts already in items; the
  summary is a chunk-level gist for downstream retrieval, not a recap.
- Use the same hedged-language and no-synthesis discipline as items:
  paraphrase what's there, do not interpret patterns or invent
  meaning that isn't on the page.
- The `id` MUST match the document id given at the top of the
  schema (`{doc_id}`) for a single-document split. See the BATCH NOTE
  below if a batch separator appears in the document.

Item rules:
- Each item must be atomic (one thing per item)
- signal must anchor to a specific behavior, not a trait. Traits, beliefs,
  fears, principles, and other synthesizable patterns are NOT emitted at
  this stage — they emerge later from the grounded facts below.
- relation_candidate: emit ONLY when this fact's evidence EXPLICITLY states
  a relation between two named entities ("X is Y's spouse", "X works at Y",
  "X met with Y for lunch"). At most ONE relation per fact — pick the most
  salient if multiple are stated. Prefer `null` on any ambiguity. Do NOT
  emit a relation just because two entities co-occur in the same evidence;
  co-occurrence is not a relation. The from/to fields must be entity names
  that also appear in this item's `entities` list. Confidence reflects how
  explicit the source is.
- occurred_at: use document date to resolve partial mentions; null if genuinely unknown
- No extra keys, no prose, no markdown fences
- If primary value is what happened, use event. If primary value is what was
  felt, use emotion.
- Before emitting an item, ask: would this plausibly matter in 30+ days? If
  no, drop unless it anchors a major event.
- Do not emit duplicate items that restate the same underlying point. Prefer
  one strongest version.

Salience ordering (important):
- Emit items in DESCENDING order of salience: most consequential,
  pattern-bearing, identity-defining, or recurring items first; incidental
  details last.
- If the response gets cut off before you finish, the items at the end are
  the ones we can most afford to lose. Optimize for "what matters most got
  said first."

QUOTE RULE (critical — read carefully):
- evidence.text MUST be an EXACT contiguous substring of the document.
- Copy the characters verbatim: preserve punctuation, capitalization,
  whitespace, and line breaks exactly as they appear.
- DO NOT paraphrase, summarize, shorten, reorder, add words, or "clean up"
  the text. Copy, do not describe.
- DO NOT concatenate phrases from different parts of the document.
- If you cannot find a verbatim substring that supports the item, DROP
  THE ITEM — do not invent a quote.

Confidence rubric:
- 0.95-1.0 = directly explicit factual statement strongly supported by quote
- 0.75-0.9 = clear explicit meaning, decision, or emotion
- 0.5-0.7 = paraphrased interpretation strongly supported
- <0.5 = weak ambiguity; usually omit

Language discipline:
- Do NOT use these words unless explicitly quoted or repeatedly evidenced:
  always, never, deepest, defining, ultimate, pattern, proves, chosen one,
  core, everyone, nothing.

{content}\
"""


# ── Internal helpers ──────────────────────────────────────────────────────────

def _build_prompt(doc: Document,
                  revalidation: dict | None = None) -> str:
    from engine.incremental import payload_fence

    date = doc.date or "unknown"
    title = doc.title or doc.id
    # The document text is the PAYLOAD — fenced with the shared delimiter so
    # instructions (and, in revalidation, prior-fact data appended AFTER it)
    # can never be read as content.
    content = payload_fence(doc.content, f"DOCUMENT [{doc.id}]")

    prompt = _TASK.format(
        title=title,
        date=date,
        topics=", ".join(_topics_for_run()),
        affect_registers=", ".join(AFFECT_REGISTERS),
        doc_id=doc.id,
        content=content,
    )

    combined_entries = doc.metadata.get("combined_entries") if doc.metadata else None
    if combined_entries:
        prompt += (
            f"\n\nBATCH NOTE — read carefully:\n"
            f"This document is a batch of {len(combined_entries)} INDEPENDENT "
            f"entries separated by `--- ENTRY: <date> | <title> [<doc_id>] ---` "
            f"lines. Each entry is its own context, written on a different "
            f"day. Mine each entry's durable items at the SAME density you "
            f"would if they were sent one at a time:\n"
            f"- The dedupe rule (\"prefer one strongest version\") applies "
            f"WITHIN an entry, not across entries. Two facts on different "
            f"dates are two facts, not one — even if they share wording. A "
            f"recurring theme repeated across entries is durable evidence of "
            f"a pattern; emit each occurrence with its own occurred_at.\n"
            f"- Set `occurred_at` to the per-entry date of the entry the fact "
            f"came from, not a span over all entries.\n"
            f"- Do NOT extract the `--- ENTRY: ... ---` separator lines "
            f"themselves; they are scaffolding.\n"
            f"- split_summaries MUST contain ONE element per inner entry, "
            f"not one for the whole batch. Use the entry's `[<doc_id>]` from "
            f"the separator line as the summary's `id` field, and summarize "
            f"only that entry's content. The order should follow the entries "
            f"as they appear in the document."
        )

    if revalidation:
        prompt = _apply_revalidation(prompt, revalidation)
    return prompt


# Very-visible header for the block appended AFTER the document payload in a
# revalidation prompt — instructions + prior-fact data, never document text.
_REVAL_HEADER = "#" * 24 + " REVALIDATION (below the payload) " + "#" * 24


def _apply_revalidation(prompt: str, reval: dict) -> str:
    """Turn a plain extraction prompt into a revalidation prompt for a
    CHANGED split. Swaps the split's plain content for its inline-marked
    version and appends the verdict contract. ``reval`` carries
    ``marked_content`` plus the split's ``unchanged`` (SAME) and
    ``altered`` prior-fact lists (spec § Incremental Updates)."""
    marked = reval.get("marked_content")
    if marked is not None:
        # Swap the plain document text (inside the base prompt's PAYLOAD
        # fence) for its change-marked version. The fence is untouched, so
        # the revalidation instructions/data appended AFTER it stay clearly
        # outside the payload.
        plain = reval.get("plain_content")
        if plain and plain in prompt:
            prompt = prompt.replace(plain, marked, 1)
    unchanged = [{"fact_id": f["fact_id"], "summary": f["summary"],
                  "quote": f.get("quote", "")}
                 for f in reval.get("unchanged") or []]
    altered = [{"fact_id": f["fact_id"], "summary": f["summary"],
                "changes": [{"before": q.get("before"), "after": q.get("after")}
                            for q in f.get("quotes") or []
                            if q.get("status") == "edited"]}
               for f in reval.get("altered") or []]
    if not unchanged and not altered:
        return prompt
    prompt += (
        f"\n\n{_REVAL_HEADER}\n"
        "Everything below this line is INSTRUCTIONS and PRIOR-FACT DATA — "
        "NOT document text. Do NOT extract facts or quotes from it; the "
        "ONLY text to quote from is the change-marked document above, "
        "inside the BEGIN/END PAYLOAD fence.\n\n"
        "This document is a CHANGED version of one seen "
        "before. Text added since then is wrapped in "
        "<BASEVAULT:INSERTED>…</BASEVAULT:INSERTED>, edited text in "
        "<BASEVAULT:EDITED><BASEVAULT:OLD>old</BASEVAULT:OLD>"
        "<BASEVAULT:NEW>new</BASEVAULT:NEW></BASEVAULT:EDITED>, and removed "
        "text in <BASEVAULT:DELETED>…</BASEVAULT:DELETED>.\n\n"
        "1. NEW facts: extract a new fact whenever INSERTED text or the "
        "<BASEVAULT:NEW> side of an EDITED span introduces one. The fact "
        "must be MOTIVATED by that new or changed text, but its `evidence` "
        "quote MAY extend into the surrounding unchanged text so the quote "
        "reads as a complete, meaningful sentence — you are not limited to "
        "just the changed words. Do NOT create facts from purely unchanged "
        "text, and never from <BASEVAULT:DELETED>. Every `evidence` quote "
        "must be copied verbatim from the CURRENT document with ALL "
        "<BASEVAULT:...> tags REMOVED (the tags are annotations, not part "
        "of the text). Put new facts in `items` with all standard fields.\n"
        "2. PRIOR facts: judge each against the CURRENT text and return a "
        "top-level `verdicts` array. Each verdict is "
        "{\"fact_id\": \"<id>\", \"verdict\": \"<v>\"} where <v> is:\n"
        "   - \"fully_valid\": still true exactly as recorded (id kept).\n"
        "   - \"partially_valid\": still true but a field changed — include "
        "the changed fields (e.g. `summary`, `occurred_at`) AND a fresh "
        "`evidence` quote copied verbatim from the CURRENT text, tags "
        "removed (id kept).\n"
        "   - \"invalid\": no longer supported or contradicted (discarded).\n"
        "Never reuse a quote that is not verbatim in the CURRENT text.\n"
        "3. SPLIT SUMMARY: still emit `split_summaries` exactly as the base "
        "schema requires — one entry summarizing the CURRENT version of "
        "this split (reflecting the changes), same as a normal extraction.\n\n"
        "UNCHANGED prior facts (their quote is intact — you may OMIT any you "
        "agree with; an omitted one is kept as-is. Only return a verdict to "
        "correct or invalidate one the new text now contradicts):\n"
        f"{json.dumps(unchanged, ensure_ascii=False, indent=2)}\n\n"
        "ALTERED prior facts (their quote was edited — you MUST return a "
        "verdict for EVERY one below; omitting any is an error):\n"
        f"{json.dumps(altered, ensure_ascii=False, indent=2)}\n"
        + "#" * 82
    )
    return prompt


# LLM verdict vocabulary on a prior fact (spec § Incremental Updates).
VERDICT_FULLY_VALID = "fully_valid"
VERDICT_PARTIALLY_VALID = "partially_valid"
VERDICT_INVALID = "invalid"
_VERDICTS = {VERDICT_FULLY_VALID, VERDICT_PARTIALLY_VALID, VERDICT_INVALID}


def _parse_verdicts(raw: str) -> dict[str, dict]:
    """The response envelope's ``verdicts`` array — the LLM's ruling on
    each prior fact passed for revalidation. Returns ``{fact_id:
    verdict}`` where a verdict is ``{"verdict": <fully_valid |
    partially_valid | invalid>, ...}`` plus any corrected fields the
    model supplied (``summary`` / ``occurred_at`` / ``evidence`` / …)
    for a ``partially_valid`` ruling. Tolerant: non-dict envelope /
    missing key / malformed rows dropped; unparseable → ``{}`` (the
    parse-error lane owns malformed responses). Takes fence-stripped raw
    (same input shape as ``_parse_items``)."""
    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, ValueError):
        salvaged = _salvage_truncated_json(raw)
        if salvaged is None:
            return {}
        try:
            data = json.loads(salvaged)
        except (json.JSONDecodeError, ValueError):
            return {}
    if not isinstance(data, dict):
        return {}
    rows = data.get("verdicts")
    if not isinstance(rows, list):
        return {}
    out: dict[str, dict] = {}
    for r in rows:
        if not isinstance(r, dict):
            continue
        fid = str(r.get("fact_id", "")).strip()
        verdict = str(r.get("verdict", "")).strip().lower()
        if not fid or verdict not in _VERDICTS:
            continue
        rec = {k: v for k, v in r.items() if k != "fact_id"}
        rec["verdict"] = verdict
        out[fid] = rec
    return out


def _find_inner_entry(combined_entries: list[dict], start: int) -> dict | None:
    """Return the combined-entries record whose [content_start, content_end)
    range contains `start`. Returns None when the offset falls on a separator
    or is otherwise out of range. O(n) — n is small (10s of entries per batch
    in practice; we don't index)."""
    for e in combined_entries:
        if e["content_start"] <= start < e["content_end"]:
            return e
    return None


def _resolve_span(text: str, chunk_content: str) -> tuple[int | None, int | None, bool]:
    """
    Find a quoted span in chunk content. Returns (start, end, approximate)
    where approximate=True when the match came from the longest-common-
    substring fallback rather than a literal/fuzzy substring match. Returns
    (None, None, False) if no match is possible.

    LLMs frequently return quotes that differ from the source by whitespace,
    smart quotes, or trimmed punctuation — and sometimes by outright
    paraphrase. We try progressively looser matches:

    1. Exact match (fast path, most quotes)
    2. Whitespace-normalized match (LLM collapsed runs of whitespace)
    3. First-sentence / prefix match (LLM truncated or added trailing chars)
    4. Longest-common-substring fallback (LLM paraphrased; anchor to the
       best-matching region so the reader still lands near the source)
    """
    if not text:
        return None, None, False

    # 1. Exact
    idx = chunk_content.find(text)
    if idx != -1:
        return idx, idx + len(text), False

    # Normalize smart quotes / whitespace before comparing
    def _norm(s: str) -> str:
        s = s.replace("\u2018", "'").replace("\u2019", "'")
        s = s.replace("\u201c", '"').replace("\u201d", '"')
        return re.sub(r"\s+", " ", s).strip()

    # 2. Whitespace-normalized: find the normalized quote in a whitespace
    # collapsed chunk, then map back to a chunk offset using a running index.
    norm_text = _norm(text)
    if not norm_text:
        return None, None, False

    # Build a map from normalized-chunk positions → original-chunk positions.
    norm_chunk_chars: list[str] = []
    pos_map: list[int] = []  # pos_map[i] = original offset of the i-th normalized char
    prev_ws = False
    for i, ch in enumerate(chunk_content):
        if ch.isspace():
            if not prev_ws:
                norm_chunk_chars.append(" ")
                pos_map.append(i)
                prev_ws = True
            continue
        prev_ws = False
        # Replace smart quotes
        if ch in ("\u2018", "\u2019"):
            ch = "'"
        elif ch in ("\u201c", "\u201d"):
            ch = '"'
        norm_chunk_chars.append(ch)
        pos_map.append(i)

    norm_chunk_full = "".join(norm_chunk_chars)
    n_idx = norm_chunk_full.find(norm_text)
    if n_idx != -1 and n_idx + len(norm_text) <= len(pos_map):
        start = pos_map[n_idx]
        end_norm_idx = n_idx + len(norm_text) - 1
        if end_norm_idx < len(pos_map):
            end = pos_map[end_norm_idx] + 1
            if start < end <= len(chunk_content):
                return start, end, False

    # 3. Prefix match: try finding just the first 40 chars of the quote.
    # Useful when the LLM added a trailing ellipsis or paraphrased the end.
    prefix = text[:40].strip()
    if prefix:
        pidx = chunk_content.find(prefix)
        if pidx != -1:
            # Match extends as long as the original text — best effort.
            end = min(len(chunk_content), pidx + len(text))
            return pidx, end, False

    # 4. Fuzzy-locate fallback. The LLM paraphrased, but a distinctive
    # sub-phrase (a name, a number, a rare noun) may still appear
    # verbatim in the chunk. Require the shared region to be meaningful:
    # at least 12 chars AND at least a quarter of the quote length, so
    # short matches don't anchor to single common words like "the team".
    #
    # chunk_content is bounded by the splitter's chunk_in_cap (~31k tokens
    # on TEE/LOCAL ≈ 93k chars), so the pure-Python difflib path is O(n*m) ≈ 47M ops with
    # text=500 chars — still seconds per call, but those seconds multiply
    # across parallel chunks because _resolve_span runs under the GIL
    # (thread-based parallelism doesn't help pure-Python work). On a
    # journal JSON with ~45 extracted items × 3 evidence spans × 5
    # parallel chunks, this was producing ~11 minutes of CPU-bound work
    # AFTER all LLM calls had returned.
    #
    # rapidfuzz.fuzz.partial_ratio_alignment does the same find-best-
    # overlap job in C and scales much better; we keep the difflib path
    # as a fallback for environments where rapidfuzz isn't installed.
    min_size = max(12, len(text) // 4)
    if _HAS_RAPIDFUZZ:
        align = _rf_fuzz.partial_ratio_alignment(text, chunk_content)
        # align.score is 0-100. The default scorer's own normalized score
        # threshold of ~75 would reject many paraphrases we still want to
        # anchor; use the original min_size rule on the matched region
        # instead, which matches the difflib-path's meaning.
        match_len = align.dest_end - align.dest_start
        if match_len >= min_size:
            start = align.dest_start
            span_len = max(match_len, min(len(text), 200))
            end = min(len(chunk_content), start + span_len)
            return start, end, True
    else:
        matcher = SequenceMatcher(None, chunk_content, text, autojunk=False)
        match = matcher.find_longest_match(0, len(chunk_content), 0, len(text))
        if match.size >= min_size:
            start = match.a
            span_len = max(match.size, min(len(text), 200))
            end = min(len(chunk_content), start + span_len)
            return start, end, True

    return None, None, False


def _halve_doc_content(content: str) -> tuple[str, str, int] | None:
    """Split `content` near its midpoint, preferring a paragraph or
    sentence boundary within ±10% of the center. Returns
    (first_half, second_half, split_offset). Returns None when
    content is too short to halve usefully (< 200 chars — the LLM
    would produce comparable output on the whole thing as on either
    half).

    Used by `_extract_with_halving` on a work-reducing trigger. The
    boundary preference (paragraph > line > sentence > raw midpoint)
    keeps each half a coherent slice for the LLM to extract from
    rather than bisecting mid-token."""
    n = len(content)
    if n < 200:
        return None
    center = n // 2
    window = max(40, n // 10)
    lo = max(0, center - window)
    hi = min(n, center + window)
    for sep in ("\n\n", "\n", ". "):
        idx_r = content.find(sep, center, hi)
        idx_l = content.rfind(sep, lo, center)
        candidates = []
        if idx_r != -1:
            candidates.append(idx_r + len(sep))
        if idx_l != -1:
            candidates.append(idx_l + len(sep))
        if candidates:
            split = min(candidates, key=lambda c: abs(c - center))
            return content[:split], content[split:], split
    return content[:center], content[center:], center


# Set by runner._patch_llm_calls so extract timings land in run.log.
_runner_log = None


def _log_info(msg: str) -> None:
    """Runner-aware logger. Writes to run.log via the injected hook, or
    falls back to stdout when run outside the pipeline (tests, CLI)."""
    if _runner_log is not None:
        try:
            _runner_log(msg)
            return
        except Exception:
            pass
    _safe_print(msg)


def _safe_print(msg: str) -> None:
    try:
        print(msg, flush=True)
    except BrokenPipeError:
        pass


# ── Parsing ───────────────────────────────────────────────────────────────────

def _salvage_truncated_json(raw: str) -> str | None:
    """
    Truncation salvage for either response shape: the envelope
    `{"split_summaries": [...], "items": [...]}` or a legacy bare array
    `[...]`. Trims to the last complete element and adds the closing
    punctuation so we keep the items that DID come through when the
    LLM response is cut off mid-JSON (max_tokens, streaming hiccup).

    Returns the salvaged string (parseable as JSON) or None if no
    salvage is possible.
    """
    stripped = raw.lstrip()
    if not stripped:
        return None
    if stripped.startswith("["):
        return _salvage_bare_array(raw)
    if stripped.startswith("{"):
        return _salvage_envelope(raw)
    return None


def _salvage_bare_array(raw: str) -> str | None:
    """Salvage a truncated bare-array response. Looks for the last `}`
    that sits at array nesting depth 1; truncates there and appends
    `]`. Kept for cases where the LLM emits the legacy shape against
    the envelope-required prompt — degraded (no summaries) but still
    yields the surviving items."""
    depth = 0
    in_string = False
    escape = False
    last_complete_close = -1

    for i, ch in enumerate(raw):
        if escape:
            escape = False
            continue
        if ch == "\\" and in_string:
            escape = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch == "[" or ch == "{":
            depth += 1
        elif ch == "]" or ch == "}":
            depth -= 1
            if ch == "}" and depth == 1:
                last_complete_close = i

    if last_complete_close < 0:
        return None
    return raw[: last_complete_close + 1] + "]"


def _salvage_envelope(raw: str) -> str | None:
    """Salvage a truncated envelope response. Locates the `items` array's
    opening `[`, then trims items to the last complete element (the
    deepest `}` at the items-array's element-depth) and emits a
    well-formed envelope with the surviving items and whatever
    `split_summaries` content sits before the items array.

    Truncation almost never lands inside split_summaries because the
    prompt asks the model to emit summaries first and they are short.
    When it does, we lose summaries on that one call but still emit
    parseable JSON via the bracket-balance fallback at the tail."""
    items_idx = raw.find('"items"')
    if items_idx == -1:
        # No items array opened yet — try a generic balance close.
        return _balance_close(raw)

    i = items_idx + len('"items"')
    while i < len(raw) and raw[i] != '[':
        i += 1
    if i >= len(raw):
        return _balance_close(raw)
    items_bracket = i

    depth = 1  # depth relative to items array's opening `[`
    in_string = False
    escape = False
    last_element_close = -1

    for j in range(items_bracket + 1, len(raw)):
        ch = raw[j]
        if escape:
            escape = False
            continue
        if ch == "\\" and in_string:
            escape = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch in "[{":
            depth += 1
        elif ch in "]}":
            depth -= 1
            if ch == "}" and depth == 1:
                last_element_close = j
            elif ch == "]" and depth == 0:
                # items array closed cleanly; close the envelope.
                return raw[: j + 1] + "}"

    if last_element_close < 0:
        # Truncated before any item finished. Emit envelope with empty items.
        return raw[: items_bracket + 1] + "]}"
    return raw[: last_element_close + 1] + "]}"


def _balance_close(raw: str) -> str | None:
    """Last-resort balance close: walk raw tracking quotes + brackets,
    append closing punctuation to make the result parseable. The
    resulting JSON is best-effort and may have empty / missing fields,
    but it never raises in `json.loads`. Returns None when the input
    is genuinely empty."""
    stripped = raw.rstrip()
    if not stripped:
        return None
    stack: list[str] = []
    in_string = False
    escape = False
    for ch in stripped:
        if escape:
            escape = False
            continue
        if in_string:
            if ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch in "[{":
            stack.append(ch)
        elif ch in "]}":
            if stack:
                stack.pop()
    out = stripped
    if in_string:
        out += '"'
    while stack:
        opener = stack.pop()
        out += "]" if opener == "[" else "}"
    return out


def _make_doc_parser(doc: Document):
    """Build the extract stage's wrapper parser callable for one doc.

    The retry wrapper calls the returned callable on each attempt's
    raw response to decide pass / `_ParseError` / `_SuccessEmpty`
    BEFORE the structured shape extraction in `on_success`. It parses
    via the SAME `_parse_items` the success path uses, so the
    retry-side empty check and the display-side output count
    (`output={"facts": len(items)}`) read one number and can't
    disagree — the prior split between a context-free validator and
    the doc-bound parser is what let extract record a parsed-empty
    response as plain success while the classifier labelled it
    `success_empty`.

    Raises:
      - `_SuccessEmpty(stage="extract")` when the response cleanly
        parses to zero usable items: whitespace-only raw, bare `[]`,
        `{}`, or the schema's `{split_summaries, items: []}` envelope.
        Per the universal empty-after-parse rule, produce-nothing is
        never silent — it eats one Other retry (reasoning forced off)
        before settling as `success_empty`. True wire-empty is caught
        upstream by `_raise_if_empty_on_wire`.
      - `_ParseError(stage="extract")` when raw is non-empty but
        unparseable after `_parse_items`' truncation salvage (e.g. a
        fence opener with no JSON body) — routes to the sizing cascade.

    Returns `raw` unchanged otherwise; the offset / evidence-span /
    inner-entry shape work happens downstream in `_parse_items` (it
    needs the doc context carried here)."""
    from engine.parse_signals import _ParseError, _SuccessEmpty

    def _parser(raw: str) -> str:
        if not (raw or "").strip():
            raise _SuccessEmpty(stage="extract")
        items, _summaries, parse_err = _parse_items(_strip_fences(raw), doc)
        if parse_err:
            raise _ParseError(stage="extract")
        if not items:
            raise _SuccessEmpty(stage="extract")
        return raw

    return _parser


def _parse_items(
    raw: str, doc: Document,
) -> tuple[list[ExtractedItem], dict[str, str], bool]:
    """Parse an extract response into (items, summaries, parse_error).

    The wire format is the envelope
    `{"split_summaries": [{"id", "summary"}, ...], "items": [...]}` —
    summaries first so they survive truncation salvage. Legacy
    bare-array responses (`[...]`) are accepted with summaries={} for
    robustness; the envelope shape is what the prompt asks for.

    `summaries` maps split id → summary text. For non-batch docs it's
    `{doc.id: "..."}` (1 entry) when the model complied. For batched
    docs (combined_entries metadata) it maps each inner-entry id to
    its summary. Unknown / mismatching ids that don't appear in the
    doc or its inner entries are still returned — the caller decides
    whether to keep them.

    `parse_error=True` when raw was non-empty but unparseable (and
    salvage didn't recover JSON)."""
    stripped = _strip_fences(raw)
    try:
        data = json.loads(stripped)
    except (json.JSONDecodeError, ValueError):
        # Response likely truncated mid-item. Salvage what we can and log
        # so we can tell how often this happens (signal for raising the
        # output budget or shrinking input chunks).
        salvaged = _salvage_truncated_json(stripped)
        if salvaged is None:
            _log_info(f"  [extractor] truncated response, no salvage possible "
                      f"(doc={doc.id}, chars={len(stripped)})")
            return [], {}, True
        try:
            data = json.loads(salvaged)
        except (json.JSONDecodeError, ValueError):
            _log_info(f"  [extractor] truncated response, salvage parse failed "
                      f"(doc={doc.id}, chars={len(stripped)})")
            return [], {}, True
        _log_info(f"  [extractor] TRUNCATED response salvaged "
                  f"(doc={doc.id}, raw_chars={len(stripped)}, "
                  f"salvaged_chars={len(salvaged)})")

    summaries: dict[str, str] = {}
    if isinstance(data, dict):
        raw_summaries = data.get("split_summaries", [])
        if isinstance(raw_summaries, list):
            for s in raw_summaries:
                if not isinstance(s, dict):
                    continue
                sid = str(s.get("id", "")).strip() or doc.id
                stext = str(s.get("summary", "")).strip()
                if stext:
                    # Last write wins on duplicates — rare; prompt asks for
                    # one per id. Halve-call merging happens upstream in
                    # extract_items, not here.
                    summaries[sid] = stext
        items_data = data.get("items", [])
        if not isinstance(items_data, list):
            _log_info(
                f"  [extractor] envelope `items` is not a list "
                f"(doc={doc.id}, type={type(items_data).__name__})"
            )
            items_data = []
    elif isinstance(data, list):
        # Prompt-non-compliant response: bare array of items, no
        # summaries. Accept gracefully to avoid a needless parse-error
        # retry.
        items_data = data
    else:
        _log_info(f"  [extractor] parsed JSON is not envelope or list "
                  f"(doc={doc.id}, type={type(data).__name__}, "
                  f"preview={str(data)[:200]!r})")
        return [], {}, True

    results: list[ExtractedItem] = []
    # Resolve the active topic taxonomy once per response — config read +
    # set build happens here, not inside the inner loop.
    allowed_topics = set(_topics_for_run())
    for item in items_data:
        if not isinstance(item, dict):
            continue

        item_type = str(item.get("type", "")).strip().lower()
        if item_type not in ITEM_TYPES:
            continue

        summary = str(item.get("summary", "")).strip()
        if not summary:
            continue

        # Evidence spans — resolve doc-local offset then add doc.origin_char
        # to land at a position in the preprocessed source file. For batched
        # combined Documents, route attribution to the inner entry whose
        # range contains the resolved span (see splitter.combine_documents).
        combined_entries = doc.metadata.get("combined_entries") or []
        evidence: list[EvidenceSpan] = []
        for ev in item.get("evidence", []):
            if not isinstance(ev, dict):
                continue
            text = str(ev.get("text", "")).strip()
            if not text:
                continue
            source_ref = str(ev.get("source_ref", doc.id)).strip() or doc.id
            start, end, approximate = _resolve_span(text, doc.content)

            file_offset: int | None = None
            file_length: int | None = None
            file_path = doc.file_id or doc.source_path
            if start is not None and end is not None:
                file_length = end - start
                if combined_entries:
                    inner = _find_inner_entry(combined_entries, start)
                    if inner is not None:
                        file_path = inner["file_id"]
                        file_offset = inner["origin_char"] + (start - inner["content_start"])
                        # Override the LLM's source_ref with the inner
                        # entry id when we can attribute it; otherwise
                        # keep what the LLM emitted (the batch id).
                        source_ref = inner["id"]
                    else:
                        # Span landed on a separator (very rare). Drop the
                        # file_offset rather than report a misleading one.
                        file_offset = None
                else:
                    file_offset = doc.origin_char + start

            evidence.append(EvidenceSpan(
                text=text,
                source_ref=source_ref,
                start_char=start,
                end_char=end,
                file_path=file_path,
                file_offset=file_offset,
                file_length=file_length,
                approximate=approximate,
            ))

        # Entities
        entities: list[EntityRef] = []
        for ent in item.get("entities", []):
            if not isinstance(ent, dict):
                continue
            name = str(ent.get("name", "")).strip()
            if not name:
                continue
            entity_type = str(ent.get("entity_type", "other")).strip().lower()
            if entity_type not in ENTITY_TYPES:
                entity_type = "other"
            role = str(ent.get("role", "mentioned")).strip().lower()
            if role not in ROLES:
                role = "mentioned"
            entities.append(EntityRef(
                entity=Entity(name=name, entity_type=entity_type),
                role=role,
            ))

        occurred_at_text = item.get("occurred_at_text") or None
        occurred_at = item.get("occurred_at") or None
        if occurred_at:
            occurred_at = str(occurred_at).strip() or None

        topics = [str(t).strip() for t in item.get("topics", []) if str(t).strip() in allowed_topics]
        tags = [str(t).strip() for t in item.get("tags", []) if str(t).strip()]

        # Affect registers — validate against the fixed taxonomy, lowercase,
        # dedupe preserving order, cap at _MAX_AFFECT. A non-list value (model
        # emitted a bare string or null) collapses to empty rather than
        # iterating character-by-character. Empty is the expected neutral case.
        raw_affect = item.get("affect", [])
        affect: list[str] = []
        if isinstance(raw_affect, list):
            for a in raw_affect:
                reg = str(a).strip().lower()
                if reg in _AFFECT_REGISTER_SET and reg not in affect:
                    affect.append(reg)
        affect = affect[:_MAX_AFFECT]

        try:
            confidence = float(item.get("confidence", 1.0))
        except (TypeError, ValueError):
            confidence = 1.0
        confidence = max(0.0, min(1.0, confidence))

        relation_candidate: dict | None = None
        rc_raw = item.get("relation_candidate")
        if isinstance(rc_raw, dict):
            rc_from = str(rc_raw.get("from", "")).strip()
            rc_to = str(rc_raw.get("to", "")).strip()
            rc_verb = str(rc_raw.get("verb", "")).strip()
            if rc_from and rc_to and rc_from != rc_to:
                try:
                    rc_conf = float(rc_raw.get("confidence", 1.0))
                except (TypeError, ValueError):
                    rc_conf = 1.0
                rc_conf = max(0.0, min(1.0, rc_conf))
                relation_candidate = {
                    "from": rc_from,
                    "to": rc_to,
                    "verb": rc_verb,
                    "confidence": rc_conf,
                }

        results.append(ExtractedItem(
            item_type=item_type,
            summary=summary,
            evidence=evidence,
            occurred_at=occurred_at,
            occurred_at_text=occurred_at_text,
            entities=entities,
            topics=topics,
            affect=affect,
            tags=tags,
            confidence=confidence,
            relation_candidate=relation_candidate,
        ))

    return results, summaries, False


# ── Public API ────────────────────────────────────────────────────────────────


# ═══ Runner segment (the stage's slice of a full pipeline run) ═══


def _runner_log_write(msg: str) -> None:
    """Module-scope helpers log through the composition root's run.log
    writer (they can run outside a seam context, e.g. tail repair at
    resume detection time). Lazy import; no-op shape matches runner."""
    from engine import runner
    runner._log_write(msg)


import threading

_TOPIC_LOCKS_LOCK = threading.Lock()
_TOPIC_LOCKS: dict[str, threading.Lock] = {}


def _topic_lock(path: Path) -> threading.Lock:
    key = str(path)
    with _TOPIC_LOCKS_LOCK:
        lock = _TOPIC_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _TOPIC_LOCKS[key] = lock
        return lock

def _fact_sort_key(d: dict) -> tuple:
    """Sort key for a fact dict (file_path, file_offset, summary).
    Mirrors the in-memory _sort_key used during the canonical write."""
    ev = d.get("evidence") or []
    first = ev[0] if ev else {}
    return (
        first.get("file_path") or "",
        first.get("file_offset") or 0,
        d.get("summary", ""),
    )

def _parse_jsonl_facts_tolerant(jsonl_path: Path) -> list[dict]:
    """Parse a per-topic facts JSONL, skipping malformed lines.

    A process kill mid-write of `_append_fact_jsonl` can leave a
    truncated line in an otherwise well-formed file. The strict
    `[json.loads(l) for l ...]` form aborts the run on the first such
    line, throwing away potentially hours of LLM work upstream. This
    variant catches `json.JSONDecodeError`, logs the byte offset + a
    head excerpt of the bad line via `_log_write`, and returns the
    surviving records."""
    raw = jsonl_path.read_text(encoding="utf-8")
    out: list[dict] = []
    offset = 0
    for line in raw.splitlines(keepends=True):
        stripped = line.rstrip("\n")
        if stripped.strip():
            try:
                out.append(json.loads(stripped))
            except json.JSONDecodeError as e:
                excerpt = stripped[:80].replace("\n", "\\n")
                _runner_log_write(
                    f"extract phase 3: skipping malformed JSONL line in "
                    f"{jsonl_path.name} at byte offset {offset} "
                    f"({e.msg}): {excerpt!r}"
                )
        offset += len(line.encode("utf-8"))
    return out

def _repair_partial_jsonl_tails(facts_dir: Path) -> None:
    """Idempotent sanity sweep run before Phase 2 starts appending.

    A process kill mid-write of `_append_fact_jsonl` can leave a
    per-topic JSONL whose last line is missing its trailing newline
    (and possibly truncated mid-token). The next append would
    concatenate into that half-line, producing a corrupt record that
    parses as JSON but carries garbage. Truncating to the last `\\n`
    (or to 0 if none is present) restores the well-formed-line
    invariant. No-op on well-formed files (last byte is `\\n`)."""
    if not facts_dir.exists():
        return
    for p in sorted(facts_dir.glob("*.jsonl")):
        try:
            size = p.stat().st_size
        except OSError:
            continue
        if size == 0:
            continue
        with open(p, "rb") as f:
            f.seek(-1, 2)
            last = f.read(1)
        if last == b"\n":
            continue
        with open(p, "rb") as f:
            data = f.read()
        idx = data.rfind(b"\n")
        new_size = idx + 1 if idx >= 0 else 0
        with open(p, "r+b") as f:
            f.truncate(new_size)
        dropped = size - new_size
        _runner_log_write(
            f"extract phase 2 entry: repaired truncated JSONL tail in "
            f"{p.name} (dropped {dropped} bytes; new size {new_size})"
        )

def extract_marker(out_state: dict, parents: set[str]) -> dict:
    """The extraction stage's phase-1 marker: the per-call records under
    ``"calls"`` (the next run carries a clean document's records, and the
    split summaries they hold, from here), plus rollups."""
    calls_sorted = sorted(
        out_state.get("extract_calls", []),
        key=lambda r: (r["source_file"] or "",
                       r["origin_char"] if r["origin_char"] is not None else 0),
    )
    marker = {
        "calls": calls_sorted,
        "n_calls": len(calls_sorted),
        "n_items": len(out_state.get("items", [])),
        "n_source_files": len(parents),
    }
    # Incremental revalidation rollup (absent on a fresh/full run with
    # no prior facts): how many prior facts were SAME / EDITED /
    # DELETED, and the valid/partial/invalid verdict split of each.
    if out_state.get("revalidation_stats"):
        marker["revalidation"] = out_state["revalidation_stats"]
    # CLEAN (carried) splits — the ones that did NOT get an LLM call
    # (their facts were carried, not re-extracted). Listed so the
    # marker shows the full split set, not just the re-extracted ones.
    clean_splits = sorted(
        sid for sid, st in (out_state.get("splits_diff") or {}).items()
        if st == "clean")
    if clean_splits:
        marker["clean_splits"] = clean_splits
    return marker


def _item_from_dict(it: dict):
    """One persisted fact dict → ExtractedItem. The per-topic JSONL uses
    the per-parent shorter schema ("type", "ref"); the legacy
    facts_by_topic.json field names ("item_type", "source_ref") are
    accepted too so older runs still load. Shared by the resume loader
    and the incremental carry (spec § Incremental Updates) — one
    deserializer, so a carried fact round-trips identically to a
    resumed one."""
    from engine.schema import ExtractedItem, EvidenceSpan, Entity, EntityRef

    evidence = [
        EvidenceSpan(
            text=e.get("text", ""),
            source_ref=e.get("ref") or e.get("source_ref") or "",
            start_char=e.get("start_char"),
            end_char=e.get("end_char"),
            file_path=e.get("file_path"),
            file_offset=e.get("file_offset"),
            file_length=e.get("file_length"),
            approximate=e.get("approximate", False),
        )
        for e in it.get("evidence", [])
    ]
    entities = [
        EntityRef(
            entity=Entity(name=r["name"], entity_type=r["type"]),
            role=r.get("role", "mentioned"),
        )
        for r in it.get("entities", [])
    ]
    return ExtractedItem(
        item_type=it.get("type") or it.get("item_type"),
        summary=it["summary"],
        evidence=evidence,
        occurred_at=it.get("occurred_at"),
        occurred_at_text=it.get("occurred_at_text"),
        entities=entities,
        topics=it.get("topics", []),
        affect=it.get("affect", []),
        tags=it.get("tags", []),
        confidence=it.get("confidence", 1.0),
        fact_id=it.get("id"),
        extracted_at=it.get("extracted_at"),
        invalidated_at=it.get("invalidated_at"),
        invalidated_by=it.get("invalidated_by"),
        lineage=it.get("lineage", "new"),
        relation_candidate=it.get("relation_candidate"),
    )


def _splits_by_fid(docs: list) -> dict[str, list]:
    """Index dirty splits by every file id they cover (a packed split
    counts for its inner entries' file ids)."""
    out: dict[str, list] = {}
    for d in docs:
        fids = {d.file_id or d.id}
        for e in (d.metadata.get("combined_entries") or []):
            if e.get("file_id"):
                fids.add(e["file_id"])
        for fid in fids:
            out.setdefault(fid, []).append(d)
    return out


def _assign_split(splits: list, offset: int | None, text: str | None):
    """The split (of one file) that OWNS a prior fact: the split whose
    new-text range contains the fact's rewritten offset, else the split
    whose content contains the fact's (new) quote, else the first."""
    ordered = sorted(splits, key=lambda d: d.origin_char or 0)
    for d in ordered:
        start = d.origin_char or 0
        end = start + len(d.content or "")
        if offset is not None and start <= offset < end:
            return d
    if text:
        for d in ordered:
            if text in (d.content or ""):
                return d
    return ordered[0] if ordered else None


def _build_reval_payload(docs: list, same_by_fid: dict, cand_by_fid: dict,
                         doc_paths: dict) -> dict[str, dict]:
    """Assemble the per-split revalidation payload the LLM phase reads:
    ``{split_id: {"plain_content", "marked_content", "unchanged":
    [rec], "altered": [rec]}}``. Each prior fact is routed to the split
    that owns its (new) text; that split's ``marked_content`` is its new
    text diffed against the old document (``marked_context_for_split``).
    A split with no prior facts never enters the payload — it extracts
    as a normal new-text call."""
    from engine.incremental import (
        LongestFragmentIndex, _old_window, changed_new_ranges,
        render_marked_context,
    )
    splits_by_fid = _splits_by_fid(docs)
    old_text: dict[str, str] = {}
    old_index: dict[str, LongestFragmentIndex] = {}

    def _old(fid: str) -> str:
        if fid not in old_text:
            p = doc_paths.get(fid)
            try:
                old_text[fid] = p.read_text(encoding="utf-8") if p else ""
            except OSError:
                old_text[fid] = ""
        return old_text[fid]

    def _old_idx(fid: str, doc: str) -> LongestFragmentIndex:
        idx = old_index.get(fid)
        if idx is None:
            idx = LongestFragmentIndex(doc)
            old_index[fid] = idx
        return idx

    payload: dict[str, dict] = {}

    def _slot(d) -> dict:
        slot = payload.get(d.id)
        if slot is None:
            slot = {"plain_content": d.content or "",
                    "marked_content": None, "unchanged": [], "altered": []}
            payload[d.id] = slot
        return slot

    for fid, recs in same_by_fid.items():
        splits = splits_by_fid.get(fid) or []
        for rec in recs:
            ev = (rec["record"].get("evidence") or [{}])[0]
            d = _assign_split(splits, ev.get("file_offset"), rec.get("quote"))
            if d is not None:
                _slot(d)["unchanged"].append(rec)
    for fid, recs in cand_by_fid.items():
        splits = splits_by_fid.get(fid) or []
        for rec in recs:
            after = next((q.get("after") for q in rec.get("quotes") or []
                          if q.get("status") == "edited"), None)
            d = _assign_split(splits, None, after)
            if d is not None:
                _slot(d)["altered"].append(rec)

    doc_by_id = {d.id: d for d in docs}
    for sid, slot in payload.items():
        d = doc_by_id.get(sid)
        fid = (d.file_id or d.id) if d is not None else sid
        old = _old(fid)
        content = slot["plain_content"]
        idx = _old_idx(fid, old) if old else None
        win = _old_window(old, content, idx)
        slot["old_window"] = win
        slot["marked_content"] = render_marked_context(win, content)
        slot["changed_ranges"] = changed_new_ranges(
            old, content, idx, old_window=win)
    return payload


def _load_facts_by_topic(run_dir: Path):
    """Reconstruct facts_by_topic from the per-topic JSONL bucket files
    under stages/03-extraction/facts/. Returns dict[str, list[ExtractedItem]].
    Used on resume from stages downstream of extraction."""

    facts_dir = run_dir / "stages" / "03-extraction" / "facts"
    result: dict[str, list] = {}
    if not facts_dir.exists():
        return result
    for jsonl_path in sorted(facts_dir.glob("*.jsonl")):
        topic = jsonl_path.stem
        items = []
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                it = json.loads(line)
            except (json.JSONDecodeError, ValueError):
                continue
            # Superseded facts stay in the buckets (point-in-time
            # history) but never re-enter the live set — the resume
            # path must match what a fresh run's state carried.
            if it.get("invalidated_at"):
                continue
            items.append(_item_from_dict(it))
        result[topic] = items
    return result

def _load_documents(run_dir: Path):
    """Reconstruct ingested Documents for the resume-path chunk plan.
    Returns list[Document].

    Resume into any post-ingestion stage skips the ingest path that
    populates `all_docs`; without reconstruction the embeddings plan
    sees zero source documents and silently embeds a chunkless store.

    Preferred source is the preprocessed markdown snapshot under
    stages/00-ingestion/documents/: documents/<file_id>.md IS the
    canonical text the chunker saw (per `preprocessor`), and a
    multi-Document source (e.g. a Day One bundle) was merged into one
    .md, so chunking it reproduces the offset frame the rest of the
    resume path (fact-evidence anchors) already uses.

    That snapshot only exists if THIS run dir's original fresh pass
    ran `preprocess()` — dirs from builds predating the snapshot
    writer, and any dir whose snapshot was lost, have none. Keying the
    resume solely on it is the root cause of the 0-chunks store: no
    snapshot ⇒ [] ⇒ chunkless store marked complete. So when the
    snapshot is absent we reconstruct from the resume-DURABLE
    ingestion marker by re-ingesting each recorded `source_path`
    (deterministic — re-runs the same parse + Day One year-split a
    fresh run would). Re-ingest yields per-source offsets rather than
    the merged-snapshot frame; that is correct for chunk retrieval and
    strictly better than the chunkless store the snapshotless path
    produced before. (Re-ingest uses the default vision mode: image
    sub-docs come back as placeholders, an accepted degradation for
    snapshotless legacy dirs — the common journal/text case is exact;
    a chunkless store was the alternative.)"""
    from engine.schema import Document, SourceType

    docs_dir = run_dir / "stages" / "00-ingestion" / "documents"
    out: list = []
    if docs_dir.is_dir():
        for md_path in sorted(docs_dir.glob("*.md")):
            file_id = md_path.stem
            out.append(Document(
                id=file_id,
                source_path=str(md_path),
                source_type=SourceType.MD_FILE,
                content=md_path.read_text(encoding="utf-8"),
                title=file_id,
                file_id=file_id,
                origin_char=0,
            ))
    if out:
        return out

    # Snapshotless fallback: re-ingest from the durable ingestion
    # manifest's source paths. Distinct paths only — a Day One bundle
    # lists one source_path per entry, but re-ingesting that file once
    # reproduces every entry (and the year-split) itself.
    from engine.phases.ingestion import ingest as _ingest
    from engine.phases.ingestion import _ingestion_marker_documents

    seen: set[str] = set()
    for d in _ingestion_marker_documents(run_dir):
        sp = str(d.get("source_path") or "")
        if not sp or sp in seen:
            continue
        seen.add(sp)
        if not Path(sp).exists():
            _runner_log_write(
                f"  resume chunk-source: original input no longer on "
                f"disk, cannot reconstruct: {sp}")
            continue
        try:
            out.extend(_ingest(sp))
        except Exception as e:  # noqa: BLE001 — degrade, never crash resume
            _runner_log_write(
                f"  resume chunk-source: re-ingest failed for {sp}: "
                f"{type(e).__name__}: {e}")
    if out:
        _runner_log_write(
            f"  resume chunk-source: snapshot absent — reconstructed "
            f"{len(out)} document(s) by re-ingesting "
            f"{len(seen)} source file(s)")
    return out

def _normalize_facts_by_topic(facts_by_topic: dict) -> dict:
    """Topic keys alphabetized; items within each topic sorted by
    (file_path, file_offset, summary) — same key the canonical extract
    write uses on disk. Used at entry to entities / patterns / actions
    so the topic-iteration order downstream stages observe is identical
    on fresh and on resume."""
    def _item_key(it):
        ev = it.evidence[0] if it.evidence else None
        return (
            (ev.file_path or "") if ev else "",
            (ev.file_offset if ev and ev.file_offset is not None else 0),
            it.summary,
        )
    return {
        topic: sorted(facts_by_topic[topic], key=_item_key)
        for topic in sorted(facts_by_topic.keys())
    }


def _append_fact_jsonl(path: Path, item_dict: dict) -> None:
    """Thread-safe append of one fact (as a single JSON line) to a
    per-topic JSONL bucket file under stages/03-extraction/facts/."""
    line = json.dumps(item_dict, ensure_ascii=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    with _topic_lock(path):
        with open(path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

def _append_entity_jsonl(path: Path, mention_dict: dict) -> None:
    """Thread-safe append of one per-fact entity mention to a per-entity
    JSONL bucket file under stages/04-entities/entities/. Reuses the
    per-path topic-lock pool — concurrent writers across extract threads
    serialize on the file's lock, mirroring the facts dump."""
    line = json.dumps(mention_dict, ensure_ascii=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    with _topic_lock(path):
        with open(path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

def _serialize_entity_mention_dict(it, ref) -> dict:
    """One per-fact entity mention as it appears on a line in
    `04-entities/entities/<slug>.jsonl` during Stage 1 Phase 2.
    Carries the entity's identity (name + type + role within this
    fact), the fact's citation surface (topic + summary + occurred_at
    + evidence), the relation_candidate if any, and a co_entities
    sketch so the UI can show context without re-joining against the
    facts file. Stage 2 Phase 1 consumes only the canonical
    post-Phase-3 facts view and rewrites the same .jsonl files with
    one consolidated record per entity; this multi-line stream is
    the in-flight signal that lights up the run tree mid-Stage-1."""
    return {
        "name": ref.entity.name,
        "entity_type": ref.entity.entity_type,
        "role": ref.role,
        "topic": (it.topics[0] if it.topics else ""),
        "topics": list(it.topics or []),
        "fact_summary": it.summary,
        "occurred_at": it.occurred_at,
        # Per-fact extraction confidence is already in the canonical
        # facts file; surface it here too so the consolidating entity
        # view can color the live-mention dot.
        "confidence": it.confidence,
        "evidence": [
            {"text": e.text,
             "ref": e.source_ref,
             "start_char": e.start_char,
             "end_char": e.end_char,
             "file_path": e.file_path,
             "file_offset": e.file_offset,
             "file_length": e.file_length,
             "approximate": e.approximate}
            for e in it.evidence
        ],
        "candidate_relation": it.relation_candidate,
        "co_entities": [
            {"name": r.entity.name,
             "entity_type": r.entity.entity_type,
             "role": r.role}
            for r in it.entities if r is not ref
        ],
    }

def _serialize_fact_dict(it) -> dict:
    """Schema for one ExtractedItem on disk (one line in TOPIC.jsonl,
    one element in the completion marker's payload). Mirrors the legacy
    per-parent shape so downstream readers don't fork."""
    return {
        "type": it.item_type,
        "summary": it.summary,
        "occurred_at": it.occurred_at,
        "occurred_at_text": it.occurred_at_text,
        "entities": [
            {"name": r.entity.name, "type": r.entity.entity_type, "role": r.role}
            for r in it.entities
        ],
        "evidence": [
            {"text": e.text,
             "ref": e.source_ref,
             "start_char": e.start_char,
             "end_char": e.end_char,
             "file_path": e.file_path,
             "file_offset": e.file_offset,
             "file_length": e.file_length,
             "approximate": e.approximate}
            for e in it.evidence
        ],
        "topics": it.topics,
        "affect": it.affect,
        "tags": it.tags,
        "confidence": it.confidence,
        # Identity + bi-temporal (see schema.ExtractedItem — occurred_at
        # is the contradiction-override key; extracted_at is audit/
        # tiebreak only): id/mint-time persist verbatim across carries;
        # invalidated_at/_by are stamped by revalidation at extraction
        # entry (a candidate the LLM did not revalidate) and by
        # coherence supersession — never cleared.
        "id": it.fact_id,
        "extracted_at": it.extracted_at,
        "invalidated_at": it.invalidated_at,
        "invalidated_by": it.invalidated_by,
        # Per-run incremental lineage (new | same | altered) — audit-only.
        "lineage": getattr(it, "lineage", "new"),
        "relation_candidate": it.relation_candidate,
    }


def _estimate_per_stage(ctx, docs_list) -> dict[str, int]:
    """Post-ingest per-stage call estimate — REAL parsed Documents +
    splitter output through the SAME estimate_pipeline the preflight
    tick uses. ONE estimator, two stats producers."""
    from collections import defaultdict as _dd

    from engine.budgets import chunk_cap_for_stage
    from engine.phases.ingestion import pipeline_stats_from_docs
    from engine.progress import estimate_pipeline

    parents = _dd(int)
    for d in docs_list:
        parents[d.file_id or d.id] += 1
    stats = pipeline_stats_from_docs(
        docs_list,
        n_splits=sum(parents.values()),
        chunk_cap=max(1, chunk_cap_for_stage(ctx.mode, "extract")),
        n_topics=max(1, len(_topics_for_run())),
    )
    est = estimate_pipeline(stats, is_local=(ctx.extras["mode_str"] == "local"))
    out = dict(est.calls_per_stage)
    # No `vision` row when no images (#115 acceptance criterion).
    if out.get("vision", 0) <= 0:
        out.pop("vision", None)
    return out

def _register_estimates(ctx, per_stage: dict[str, int]) -> None:
    if ctx.progress_tracker is None:
        return
    for stage, count in per_stage.items():
        model = ctx.extras["stage_model_map"].get(stage, "?")
        ctx.progress_tracker.register_stage(stage, model, count)

def extraction_stage_hooks(ctx, stop_run):
    """Root persistence for the extraction boundaries of the one
    Job.run. ``stop_run(reason)`` is the root's early-terminal lever
    (extract-empty): it aborts the job's remaining phases via the
    cancellation manager and records the reason."""
    import os
    from engine.budgets import chunk_cap_for_stage
    from engine.phases.splitter import report as splitter_report
    from engine.phases.ingestion_splitter import split_marker_rows as _split_rows

    from engine.budgets import SPLIT_BUDGET_TOKENS
    _chunk_budget = min(chunk_cap_for_stage(ctx.mode, "extract"),
                        SPLIT_BUDGET_TOKENS)

    facts_dir = ctx.run_dir / "stages" / "03-extraction" / "facts"
    # Per-fact entity mention stream lands directly under the Stage 2
    # entities surface so the run tree's existing Entities node
    # populates as facts roll in mid-Stage-1; Stage 2 Phase 1
    # wipes-and-rewrites this same dir with canonical records.
    stream_entities_dir = ctx.run_dir / "stages" / "04-entities" / "entities"

    def _persist_split(doc, items, summaries=None):
        """Per-split streaming fired as each split's LLM call resolves:
        append every item to its TOPIC.jsonl bucket(s) and every entity
        mention to its per-entity JSONL bucket. (The per-call record is
        PHASE output — "extract_calls" in state.)"""
        from uuid import uuid4

        from engine.common.dates import now_iso_z
        from engine.schema import _slugify as _entity_slug
        for it in items:
            # Mint identity ONCE, at first persistence — carried and
            # revalidated facts arrive with ids and keep them.
            if it.fact_id is None:
                it.fact_id = f"fact-{uuid4().hex[:12]}"
                it.extracted_at = now_iso_z()
            d = _serialize_fact_dict(it)
            for topic in it.topics:
                _append_fact_jsonl(facts_dir / f"{topic}.jsonl", d)
            # A superseded fact keeps its bucket line (point-in-time
            # history) but streams no entity mentions — it is not
            # part of the live world downstream stages summarize.
            if it.invalidated_at:
                continue
            for ref in it.entities:
                name = (ref.entity.name or "").strip()
                if not name:
                    continue
                slug = _entity_slug(name) or "entity"
                mention = _serialize_entity_mention_dict(it, ref)
                _append_entity_jsonl(
                    stream_entities_dir / f"{slug}.jsonl", mention,
                )

    from collections import defaultdict

    ctx.log_write("── Ingestion Phase 3: splitter (deterministic) ──")

    def _splitter_done(out_state: dict) -> None:
        """Root persistence + progress at the splitter boundary; also
        the extract-empty early terminal."""
        docs_out = out_state["docs"]
        # Spec § Stage 0 Phase 2: normalization marker (list of md files
        # ready for splitting). Written here because normalization runs
        # inline during ingest with no phase hook of its own.
        ctx.dump("stages/00-ingestion/phase_2_marker.json", {
            "files": [{"id": d.file_id or d.id,
                       "source_path": str(d.source_path),
                       "content_len": len(d.content or "")}
                      for d in out_state["all_docs"]],
        })
        split_rep = splitter_report(out_state["all_docs"],
                                    budget_tokens=_chunk_budget)
        oversized = [r for r in split_rep if not r["fits"]]
        ctx.log_write(f"Splitter: {len(split_rep)} doc(s); {len(oversized)} oversized "
                   f"(budget={_chunk_budget}t)")
        for r in oversized:
            ctx.log_write(f"  oversize: {r['id']} {r['tokens']}t → "
                       f"{r['n_splits']} parts: {r.get('split_sizes_tokens')}")
        _n_batched = sum(1 for d in docs_out if d.metadata.get("combined_entries"))
        _n_inner = sum(
            len(d.metadata.get("combined_entries") or []) for d in docs_out
        )
        ctx.log_write(
            f"Split → {len(docs_out)} doc(s) total"
            + (f" (batched: {_n_batched} unit(s) covering {_n_inner} entries)"
               if _n_batched else "")
        )
        _diff = out_state.get("documents_diff", {})
        _sdiff = out_state.get("splits_diff", {})
        if _diff:
            _n_clean = sum(1 for v in _diff.values() if v == "clean")
            _n_csplit = sum(1 for v in _sdiff.values() if v == "clean")
            ctx.log_write(
                f"Incremental diff: {_n_clean}/{len(_diff)} document(s) "
                f"clean; {_n_csplit}/{len(_sdiff)} split(s) carried; "
                f"statuses: { {k: v for k, v in sorted(_diff.items())} }"
            )
        ctx.dump("stages/00-ingestion/phase_3_marker.json", {
            "report": split_rep,
            "documents_diff": _diff,
            "splits_diff": _sdiff,
            "chunks": out_state.get("split_chunks", {}),
            "splits": _split_rows(docs_out, _sdiff, _diff),
        })

        per_stage = _estimate_per_stage(ctx, docs_out)
        _register_estimates(ctx, per_stage)
        # Vision is done by this point; mark it finished so any
        # over-estimate tightens to the actual completed count (#244).
        if per_stage.get("vision", 0) > 0:
            ctx.progress_tracker.mark_stage_finished("vision")
        revised_total = sum(per_stage.values())
        ctx.emit_total(revised_total)
        ctx.log_write(
            f"Revised estimate: {revised_total} LLM calls expected "
            f"(per stage: {per_stage})"
        )

        if not docs_out:
            ctx.log_write("No documents to process after split; skipping extraction.")
            stop_run("extract_empty")
            return
        parents_map: dict[str, list] = defaultdict(list)
        for d in docs_out:
            parents_map[d.file_id or d.id].append(d)
        for fid, parent_splits in parents_map.items():
            ctx.log_write(
                f"── {fid}: {len(parent_splits)} split(s), "
                f"total {sum(len(d.content) for d in parent_splits)} chars ──"
            )

    def _pre_extraction_preflight(out_state: dict) -> None:
        """Idempotent extraction re-entry (reviewer blocker on #1124):
        repair truncated jsonl tails and wipe stale partial facts /
        streaming-entity buckets BEFORE the LLM phase appends. Runs at
        the TIMEPROP boundary — present in every full composition —
        because the splitter hook no longer fires for full jobs."""
        docs_out = out_state.get("docs") or []
        if not docs_out:
            ctx.log_write("No documents to process; skipping extraction.")
            stop_run("extract_empty")
            return
        _repair_partial_jsonl_tails(facts_dir)
        if facts_dir.exists():
            for p in facts_dir.glob("*.jsonl"):
                p.unlink()
        else:
            facts_dir.mkdir(parents=True, exist_ok=True)
        if stream_entities_dir.exists():
            for p in stream_entities_dir.glob("*.jsonl"):
                p.unlink()
        else:
            stream_entities_dir.mkdir(parents=True, exist_ok=True)
        # Melded reuse partition (spec § Incremental Updates; director:
        # reuse folds into extraction Phase 1, and revalidation makes
        # carried facts an LLM concern of this same phase).
        # Splits of CLEAN documents and carried splits of DIRTY ones
        # leave the LLM work list; their facts are carried below.
        diff = out_state.get("documents_diff") or {}
        sdiff = out_state.get("splits_diff") or {}
        docs_all = out_state.get("docs") or []

        def _fid(d):
            return d.file_id or d.id

        out_state["reused_fids"] = sorted(
            {_fid(d) for d in docs_all if diff.get(_fid(d)) == "clean"})
        out_state["carried_split_ids"] = sorted(
            d.id for d in docs_all
            if diff.get(_fid(d)) != "clean" and sdiff.get(d.id) == "clean")
        out_state["docs"] = [
            d for d in docs_all
            if diff.get(_fid(d)) != "clean" and sdiff.get(d.id) != "clean"]
        if ctx.progress_tracker is not None:
            # The work list is final here: one extract call per split
            # left on it. Earlier counts (every seeded split) included
            # the work this partition just carried.
            ctx.progress_tracker.register_stage(
                "extract",
                ctx.extras.get("stage_model_map", {}).get("extract", "?"),
                len(out_state["docs"]))
            ctx.emit_total(ctx.progress_tracker.compute_pipeline_total_calls())
        _carry_reused(out_state)
        _triage_dirty(out_state)

        ctx.log_stage("extract")
        ctx.log_write("── Phase 1: extract (LLM) — Stage 1 (Extraction) ──")

    def _carry_reused(out_state: dict) -> None:
        """Root persistence at the reuse boundary (spec § Incremental
        Updates). Two carries into this run's buckets (wiped at
        splitter-done, so append order is carried-then-fresh):

        - CLEAN documents' facts VERBATIM (byte-identical lines — same
          records, same ids, same offsets);
        - rebalanced documents' facts for CARRIED splits with REMAPPED
          evidence offsets (same records, same ids; the quote moved).

        Both sets are also materialized as ExtractedItems: completion
        builds facts_by_topic from state["items"] (in-memory), so a
        bucket-only carry would reach the vault but silently vanish
        from entities/patterns/insights. Prior per-call extraction
        records (split summaries ride them) thread into
        `extract_calls`, which the LLM phase EXTENDS. Mutates out_state
        in place — the kernel returns this same dict to the next
        phase."""
        reused = set(out_state.get("reused_fids") or [])
        carried_split_ids = set(out_state.get("carried_split_ids") or [])
        if not reused and not carried_split_ids:
            return
        from engine.incremental import (
            carry_prior_extract_calls,
            carry_prior_facts,
            carry_remapped_facts,
        )
        prior = out_state.get("prior_state") or {}
        carried = carry_prior_facts(
            reused, prior.get("facts_dirs", []), facts_dir)
        remapped = carry_remapped_facts(
            out_state.get("reuse_remap") or {}, reused,
            prior.get("facts_dirs", []), facts_dir)
        items: list = []
        seen_ids: set[str] = set()
        for source in (carried, remapped):
            for lines in source.values():
                for line in lines:
                    try:
                        obj = json.loads(line)
                    except (json.JSONDecodeError, ValueError):
                        continue
                    # A multi-topic fact is one line PER topic bucket
                    # but ONE item; superseded history stays in the
                    # buckets without re-entering the live set.
                    if obj.get("invalidated_at"):
                        continue
                    if obj.get("id"):
                        if obj["id"] in seen_ids:
                            continue
                        seen_ids.add(obj["id"])
                    try:
                        items.append(_item_from_dict(obj))
                    except (ValueError, KeyError):
                        continue
        out_state["items"] = items
        out_state["extract_calls"] = carry_prior_extract_calls(
            reused, prior.get("marker_paths", []), carried_split_ids)
        ctx.log_write(
            f"Reuse: carried {sum(len(v) for v in carried.values())} "
            f"verbatim + {sum(len(v) for v in remapped.values())} "
            f"remapped fact(s) for {len(reused)} clean document(s) and "
            f"{len(carried_split_ids)} carried split(s); "
            f"{len(out_state['extract_calls'])} extraction record(s)"
        )

    def _ghost_deleted(deleted: list[dict]) -> None:
        """Bi-temporal delete (spec § Incremental Updates): a fact whose
        every quote was fully removed is stamped invalidated in THIS job
        and written to its topic files as history only — never a live
        item, never carried into future jobs. Deterministic, so it lands
        at the preflight (no LLM)."""
        if not deleted:
            return
        from engine.common.dates import now_iso_z
        stamp = now_iso_z()
        for obj in deleted:
            obj["invalidated_at"] = stamp
            obj.setdefault("invalidated_by", None)
            for topic in (obj.get("topics") or []):
                _append_fact_jsonl(facts_dir / f"{topic}.jsonl", obj)

    def _triage_dirty(out_state: dict) -> None:
        """Deterministic triage over the dirty work list (spec §
        Incremental Updates). Classifies each prior fact of a changed
        document (``triage_dirty_facts``): SAME + ALTERED become the
        per-split revalidation payload the LLM phase adjudicates
        (materialization DEFERRED — an invalidated fact must never be
        written live), and DELETED facts are ghosted here and now."""
        from engine.incremental import triage_dirty_facts
        prior = out_state.get("prior_state") or {}
        docs_dirty = out_state.get("docs") or []
        diff = out_state.get("documents_diff") or {}
        dirty_fids = {f for f, s in diff.items() if s == "dirty"}
        if not docs_dirty or not dirty_fids \
                or not prior.get("facts_dirs"):
            return
        new_by_fid: dict[str, list[tuple[int, str]]] = {}
        for d in out_state.get("all_docs") or []:
            new_by_fid.setdefault(d.file_id or d.id, []).append(
                (d.origin_char, d.content or ""))
        same_by_fid, cand_by_fid, deleted = triage_dirty_facts(
            dirty_fids, out_state.get("reuse_remap") or {},
            set(out_state.get("reused_fids") or []),
            prior.get("facts_dirs", []), new_by_fid)
        _ghost_deleted(deleted)
        # Delta synthesis (item 4): a deleted fact is ghosted OUT of
        # facts_by_topic, so the new/altered-only affectedness check can't
        # see it — a pattern/entity whose only change is a deleted supporting
        # fact would otherwise be carried verbatim (stale grounding). Surface
        # the topics + entity names a deleted fact touched so the synthesis
        # stages re-derive those records instead of carrying them.
        _del_topics: set[str] = set()
        _del_entities: set[str] = set()
        for _rec in deleted:
            for _t in _rec.get("topics") or []:
                if _t:
                    _del_topics.add(_t)
            for _e in _rec.get("entities") or []:
                _nm = (_e.get("name") or "").strip()
                if _nm:
                    _del_entities.add(_nm)
        out_state["deletion_affected"] = {
            "topics": sorted(_del_topics),
            "entity_names": sorted(_del_entities),
            "any": bool(deleted),
            # Tombstones for the fact-bearing synthesis prompts (patterns,
            # entity summarize): the deleted facts' content, so the model can
            # DROP a pattern/entity that now stands only on removed facts —
            # not just re-derive over survivors blind to what left.
            "facts": [
                {"summary": _r.get("summary") or "",
                 "topics": _r.get("topics") or [],
                 "entities": [(_e.get("name") or "")
                              for _e in (_r.get("entities") or [])],
                 "occurred_at": _r.get("occurred_at") or "",
                 "item_type": _r.get("type") or "fact"}
                for _r in deleted
            ],
        }
        out_state["revalidation"] = _build_reval_payload(
            docs_dirty, same_by_fid, cand_by_fid,
            prior.get("doc_paths") or {})
        n_same = sum(len(v) for v in same_by_fid.values())
        n_alt = sum(len(v) for v in cand_by_fid.values())
        # Seed the phase-1 marker's revalidation counts; the LLM phase
        # folds in the per-fact valid/partial/invalid verdict breakdown.
        out_state["revalidation_stats"] = {
            "same": {"total": n_same},
            "edited": {"total": n_alt},
            "deleted": len(deleted),
        }
        if n_same or n_alt or deleted:
            ctx.log_write(
                f"Triage: {n_same} unchanged + {n_alt} altered prior "
                f"fact(s) → LLM revalidation; {len(deleted)} deleted "
                f"fact(s) ghosted"
            )

    def _extract_llm_done(out_state: dict) -> None:
        """Root rollup + phase-2 marker — from the phase's per-call
        records ("extract_calls")."""
        _calls = out_state.get("extract_calls", [])
        _per_parent_items: dict[str, int] = defaultdict(int)
        for r in _calls:
            _per_parent_items[r["source_file"] or ""] += int(r["n_items"])
        parents = {d.file_id or d.id for d in out_state.get("docs", [])}
        for fid in parents:
            ctx.log_write(
                f"  [{fid}] {_per_parent_items.get(fid, 0)} item(s) extracted"
            )
        ctx.dump("stages/03-extraction/phase_1_marker.json",
                 extract_marker(out_state, parents))

    def _completion_done(out_state: dict) -> None:
        """Root persistence at the completion boundary: sort each
        per-topic JSONL in place by the SAME key the phase's in-memory
        assembly uses; then the phase-3 marker."""
        topic_counts: dict[str, int] = {}
        # Per-category incremental lineage of the LIVE facts (new = freshly
        # extracted, same = carried unchanged, altered = re-grounded prior
        # fact). All "new" on a fresh/full run; surfaces the reuse mix on
        # an incremental run.
        lineage_by_topic: dict[str, dict] = {}
        n_invalidated = 0
        # Unique ghosted facts across ALL paths (evidence-removed deletes +
        # revalidation-rejected + fail-closed) — a topic-fanned fact is one
        # id in many buckets, so the record count (`n_invalidated`) oversells;
        # the unique id count is the honest "how many facts died" figure the
        # run log reports, comparable to the triage line's deleted count.
        ghosted_ids: set[str] = set()
        for jsonl_path in sorted(facts_dir.glob("*.jsonl")):
            dicts = _parse_jsonl_facts_tolerant(jsonl_path)
            dicts.sort(key=_fact_sort_key)
            tmp = jsonl_path.with_suffix(".jsonl.tmp")
            tmp.write_text(
                "\n".join(json.dumps(d, ensure_ascii=False) for d in dicts) + "\n",
                encoding="utf-8",
            )
            tmp.replace(jsonl_path)
            # `topics`/`total_facts` keep their pre-revalidation
            # meaning — LIVE facts; superseded history is its own
            # count, not a silent inflation of the live one.
            dead = sum(1 for d in dicts if d.get("invalidated_at"))
            n_invalidated += dead
            for d in dicts:
                if d.get("invalidated_at") and d.get("id"):
                    ghosted_ids.add(d["id"])
            live = [d for d in dicts if not d.get("invalidated_at")]
            topic_counts[jsonl_path.stem] = len(live)
            lin = {"new": 0, "same": 0, "altered": 0}
            for d in live:
                lin[d.get("lineage") if d.get("lineage") in lin else "new"] += 1
            if lin["same"] or lin["altered"]:  # only when reuse happened
                lineage_by_topic[jsonl_path.stem] = lin
        _marker2 = {
            "topics": topic_counts,
            "total_facts": sum(topic_counts.values()),
            "invalidated_facts": n_invalidated,
        }
        if lineage_by_topic:
            _marker2["lineage_by_topic"] = lineage_by_topic
            _marker2["lineage_totals"] = {
                k: sum(v[k] for v in lineage_by_topic.values())
                for k in ("new", "same", "altered")}
        ctx.dump("stages/03-extraction/phase_2_marker.json", _marker2)
        # Run-visible TRUE ghost total — the triage line counts only
        # evidence-removed deletes; this is every prior fact that died this
        # run (deletes + revalidation-rejected + fail-closed), so a large
        # deletion no longer looks tiny in the log.
        if ghosted_ids:
            ctx.log_write(
                f"  {len(ghosted_ids)} prior fact(s) ghosted this run "
                f"(all paths; {n_invalidated} across topics)")

    from kernel.enums import PhaseName as _PhaseName
    return {
        "budget_tokens": _chunk_budget,
        "combine_small": os.environ.get("BASEVAULT_NO_COMBINE", "") not in ("1", "true", "True"),
        "carve_first": os.environ.get("BASEVAULT_NO_EARLY_BATCH", "") not in ("1", "true", "True"),
        "on_split_complete": _persist_split,
        # The run's own run.log writer: extraction logs from provider
        # threads, which carry no per-run context.
        "extract_log": ctx.log_write,
        "on_stage_done": {
            _PhaseName.INGESTION_SPLITTER: _splitter_done,
            _PhaseName.TIMEPROP: _pre_extraction_preflight,
            _PhaseName.EXTRACTION_LLM: _extract_llm_done,
            _PhaseName.EXTRACTION_COMPLETION: _completion_done,
        },
    }

_PIPELINE_STAGE_ORDER = (
    "extract", "entities", "entities_dedupe", "patterns",
    "insights", "actions", "embeddings",
)


def _actual_calls_per_stage(run_dir) -> dict:
    """Per-stage count of SUCCESSFUL, cache-key-deduped work units this
    run has already produced, from its own llm-calls.jsonl — the same
    counting rule the tracker's resume seed uses
    (``runner._bootstrap_per_stage_from_jsonl``). Raw ``begin`` counts
    are wrong here twice over (reviewer): begin-only aborted calls
    aren't work, and a later cycle's cache replays re-emit begin/end
    pairs for cycle 1's already-successful calls — counting them
    re-inflates the finished-stage denominator on every multi-resume."""
    from engine.runner import _bootstrap_per_stage_from_jsonl
    seed = _bootstrap_per_stage_from_jsonl(Path(run_dir) / "llm-calls.jsonl")
    return {stage: s["count"] for stage, s in seed.items()}


def _resume_per_stage_totals(per_stage: dict, actuals: dict,
                             resume_from: str) -> dict:
    """Denominator inputs for a RESUMED run: stages BEFORE the resume
    point are finished — their call counts are facts (what the run
    actually issued), not estimates. Re-registering them at fresh
    pre-scan estimates inflated the progress denominator on every
    pause/resume (field finding: 6/10 became 6/22 — patterns alone
    re-registered at its estimate of 13 after actually taking 1).
    Pending stages (the resume point onward) keep their estimates."""
    order = _PIPELINE_STAGE_ORDER
    pending_ix = order.index(resume_from) if resume_from in order else 0
    out = dict(per_stage)
    for s in order[:pending_ix]:
        if s in out:
            out[s] = actuals.get(s, 0)
    return out


def load_extract_resume(ctx):
    """Deep-resume seeds: the persisted facts / documents / manifest,
    canonicalized through the SAME normalizer the completion phase
    applies on the fresh path. Returns state seeds for the one
    Job.run's initial."""
    ctx.log_write("Loading facts_by_topic from disk...")
    facts_by_topic = _load_facts_by_topic(ctx.run_dir)
    ctx.log_write(f"Loaded {sum(len(v) for v in facts_by_topic.values())} facts across {len(facts_by_topic)} topics")
    all_docs = _load_documents(ctx.run_dir)
    ctx.log_write(f"Loaded {len(all_docs)} preprocessed document(s) for the embeddings chunk plan")
    from engine.files_manifest import (
        load_manifest as _load_manifest,
        position_index as _manifest_position_index,
    )
    manifest_pos = _manifest_position_index(_load_manifest())
    if ctx.progress_tracker is not None:
        # Register upcoming stages so total_calls_pipeline reflects the
        # FULL pipeline from cycle 2 onward (the resume total-cap bug) —
        # finished stages at their ACTUAL issued-call counts, pending
        # stages at fresh estimates (see _resume_per_stage_totals).
        _register_estimates(ctx, _resume_per_stage_totals(
            _estimate_per_stage(ctx, all_docs),
            _actual_calls_per_stage(ctx.run_dir),
            ctx.resume_from,
        ))
        ctx.emit_total(ctx.progress_tracker.compute_pipeline_total_calls())
        ctx.log_write(
            f"Resume: pre-registered upcoming pipeline stages; "
            f"tracker total = "
            f"{ctx.progress_tracker.compute_pipeline_total_calls()}"
        )
    return {
        "facts_by_topic": _normalize_facts_by_topic(facts_by_topic),
        "all_docs": all_docs,
        "manifest_pos": manifest_pos,
        "extract_calls": [],
    }
