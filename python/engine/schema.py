"""Pipeline artifact types — the data contract between stages.

One home for every cross-stage type: the ingestion input contract
(``Document`` / ``SourceType``) and each stage's output artifact
(extraction facts, entity records, patterns, insights, actions).
Downstream consumers (runner, phases, embeddings, RAG, tests) import
their result types from here; the stage modules own the logic that
produces them.

Types only — plus the handful of small deterministic helpers over
these types shared across stages (name normalization, fact provenance
keys, the entities prompt-context block). Anything that calls an LLM,
reads config, or belongs to one stage's algorithm lives with its
stage, not here.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from enum import Enum


# ── Ingestion input contract ─────────────────────────────────────────────────


class SourceType(str, Enum):
    WHATSAPP = "whatsapp"
    MD_FILE = "md_file"
    TXT = "txt"
    DAYONE_JSON = "dayone_json"
    PDF = "pdf"
    DOCX = "docx"
    IMAGE = "image"
    CLAUDE_WEB_CONVERSATION = "claude_web_conversation"
    CLAUDE_WEB_PROJECT = "claude_web_project"
    CLAUDE_CODE_SESSION = "claude_code_session"
    CLAUDE_CODE_HISTORY = "claude_code_history"
    CODEX_SESSION = "codex_session"
    CODEX_HISTORY = "codex_history"
    CHATGPT_CONVERSATION = "chatgpt_conversation"
    # BaseVault's OWN chatbot conversations (~/.basevault/chats/<cid>/
    # transcript.json), ingested back into the vault so past chats are
    # retrievable. Distinct from the *external* chat-export kinds above:
    # these are trusted-provenance user turns + the assistant's own
    # answers, embedded (context) but never re-derived into facts.
    BASEVAULT_CHAT = "basevault_chat"
    UNKNOWN = "unknown"


@dataclass
class Document:
    id: str
    source_path: str
    source_type: SourceType
    content: str
    title: str = ""
    date: str = ""
    # Stable short identifier for the source file (relative path from the
    # picked input dir, or basename for single-file ingests). Unchanged by
    # segmentation — all sub-docs from the same file share the same file_id.
    # Defaults to `id` when not set explicitly (top-level ingested docs).
    file_id: str = ""
    # Offset of this document's content within the original ingested file.
    # 0 for top-level ingested docs; >0 for sub-documents created by the
    # segmenter when splitting a bundle.
    origin_char: int = 0
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        if not self.file_id:
            self.file_id = self.id


# ── Extraction output ────────────────────────────────────────────────────────


@dataclass
class Entity:
    name: str
    entity_type: str   # person | place | org | concept | other


@dataclass
class EntityRef:
    entity: Entity
    role: str          # subject | object | mentioned


@dataclass
class EvidenceSpan:
    text: str
    source_ref: str    # chunk.id — logical path through the pipeline
    start_char: int | None = None  # offset within chunk content
    end_char: int | None = None    # offset within chunk content
    # Canonical ref into the original ingested file: path + (offset, length).
    # Populated at extraction time by summing the offset chain
    # (seg_doc → section → chunk → span).
    file_path: str | None = None
    file_offset: int | None = None
    file_length: int | None = None
    # True when the span came from the longest-common-substring fallback
    # rather than a direct or whitespace-normalized substring match. The
    # anchor still points to a reasonable region but the quote is not a
    # literal substring of the source — the vault renders a "≈" marker.
    approximate: bool = False


@dataclass
class ExtractedItem:
    item_type: str                   # one of ITEM_TYPES
    summary: str
    evidence: list[EvidenceSpan]
    occurred_at: str | None = None       # ISO YYYY-MM-DD
    occurred_at_text: str | None = None  # raw mention
    entities: list[EntityRef] = field(default_factory=list)
    topics: list[str] = field(default_factory=list)   # from runtime topic taxonomy
    # Expressed-sentiment registers (subset of AFFECT_REGISTERS), capped at
    # _MAX_AFFECT. Empty = no register expressed (neutral / abstained). This is
    # the source's expressed tone on this item, NOT the `emotion` item type.
    affect: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    confidence: float = 1.0
    # ── Durable identity + bi-temporal tracking (spec § Incremental
    # Updates; Graphiti-style two-axis model). VALID time — when the
    # fact was true in the subject's world — is `occurred_at` above,
    # and it is the PRIMARY override key for contradiction resolution:
    # of two contradicting facts, the one true LATER in the world wins.
    # extracted_at is the tiebreaker ONLY when occurred_at is missing or
    # approximate — never the primary key, because it tracks IMPORT
    # order, not truth order (backfilling a 2015 export next month mints
    # a fresh extracted_at, and extraction-recency would let 2015 claims
    # override current ones). TRANSACTION time fields:
    #   fact_id       — minted ONCE at first persistence, preserved
    #                   verbatim through every carry and revalidation
    #                   (a fact surviving an edit keeps its id even when
    #                   its backing quote changes).
    #   extracted_at  — transaction start (ISO Z, mint time): powers
    #                   point-in-time queries + audit, and the
    #                   occurred_at tiebreak above.
    #   invalidated_at — transaction end: set when a newer fact
    #                   supersedes this one (coherence steps SUPERSEDE,
    #                   never delete — history stays queryable). None
    #                   while current.
    #   invalidated_by — the superseding fact's fact_id: supersession
    #                   carries its evidence (the diff UX renders the
    #                   link; audits get the why, not just the when).
    # All None on legacy items that predate identity minting.
    fact_id: str | None = None
    extracted_at: str | None = None
    invalidated_at: str | None = None
    invalidated_by: str | None = None
    # Per-run incremental lineage: how this fact entered THIS run's set —
    # "new" (freshly extracted), "same" (a prior fact carried unchanged),
    # or "altered" (a prior fact whose evidence changed, re-grounded/
    # revalidated). Always "new" on a first/full extraction. Audit-only:
    # never part of identity or contradiction resolution.
    lineage: str = "new"
    # AT MOST ONE explicitly-stated relation per fact. None when no
    # relation between two named entities is stated unambiguously in
    # this fact's evidence. Shape: {"from": str, "to": str, "verb": str,
    # "confidence": float}. The from/to strings are entity names that
    # the entities stage resolves to canonical_ids; unresolvable
    # candidates are dropped at grouping time.
    relation_candidate: dict | None = None


# ── Entities output ──────────────────────────────────────────────────────────


@dataclass
class EntityRecord:
    canonical_id: str
    canonical_name: str
    entity_type: str                 # person | place | org | concept | other
    aliases: list[str] = field(default_factory=list)
    role: str = ""                   # "subject" | "friend" | "spouse" | "organization" | "concept" | ...
    description: str = ""            # 1 short sentence, role-bearing
    mention_count: int = 0
    topics: list[str] = field(default_factory=list)
    evidence_fact_refs: list[tuple[str, int]] = field(default_factory=list)


@dataclass
class RelationEdge:
    from_id: str
    to_id: str
    relation: str                    # short snake_case label
    confidence: float = 1.0
    evidence_fact_refs: list[tuple[str, int]] = field(default_factory=list)


@dataclass
class SubjectRef:
    canonical_id: str
    display: str
    # Tier of subject resolution:
    #   "argmax"                   — argmax is_subject_likelihood across entities
    #   "mention_count_fallback"   — every is_subject_likelihood was 0 / missing;
    #                                fall back to most-mentioned person
    # runner.py treats "mention_count_fallback" as untrustworthy when the
    # CLI subject string is generic.
    source: str = "unknown"


@dataclass
class EntitiesOutput:
    subject: SubjectRef | None = None
    entities: list[EntityRecord] = field(default_factory=list)
    relations: list[RelationEdge] = field(default_factory=list)

    def by_id(self) -> dict[str, EntityRecord]:
        return {e.canonical_id: e for e in self.entities}


# ── Synthesis outputs (patterns → insights → actions) ───────────────────────


@dataclass
class Pattern:
    name: str
    description: str
    domain: str                       # topic (e.g. "health", "work")
    kind: str | None = None           # one of PATTERN_KINDS, or None (untyped)
    count: int = 1                    # rough recurrence count across facts
    # Weighted refs into facts_by_topic[domain]. (index, confidence).
    # Sorted by confidence desc.
    source_facts: list[tuple[int, float]] = field(default_factory=list)
    # Number of fact IDs the LLM returned that were out of range.
    hallucinated_ref_count: int = 0
    # ── Per-stage revalidation (spec) ──────────────────────────────────
    # Stable id minted once ("pattern-<uuid12>"), preserved across runs so a
    # KEPT pattern reproduces byte-for-byte; empty on records minted before
    # ids shipped (bootstrap → treated as new that run).
    id: str = ""
    # Dependency ids = the fact_ids this pattern rests on (the id-stable form
    # of source_facts). The next run resolves each to a state
    # (UNCHANGED/ALTERED/DELETED) to decide if this pattern must revalidate.
    fact_deps: list[str] = field(default_factory=list)
    # Ranking within its stage (lower = more important); load-bearing for
    # insights/actions ordering, carried like any other field.
    rank: int = 0


@dataclass
class Insight:
    name: str
    description: str
    mechanism: str
    implication: str
    domains: list[str]
    # Shape kind: one of INSIGHT_KINDS, or empty string when the LLM
    # didn't emit one (older runs, prompt drift). Scope (cross_domain
    # vs critical) is encoded by which list this Insight lives in
    # inside InsightOutput, not by this field.
    kind: str = ""
    proposed_actions: list[str] = field(default_factory=list)
    # Refs back to within-theme patterns: (topic, index, confidence).
    source_patterns: list[tuple[str, int, float]] = field(default_factory=list)
    hallucinated_ref_count: int = 0
    # ── Per-stage revalidation (spec), mirroring Pattern ───────────────
    id: str = ""                      # "insight-<uuid12>", preserved on keep
    pattern_deps: list[str] = field(default_factory=list)  # pattern_ids
    rank: int = 0


@dataclass
class InsightOutput:
    cross_domain: list[Insight] = field(default_factory=list)
    critical: list[Insight] = field(default_factory=list)


@dataclass
class Action:
    recommendation: str          # imperative title, ≤80 chars, glanceable
    objective: str               # durable state this aims at (noun-ish)
    why: str                     # reasoning grounded in source insights
    immediate_action: str        # one concrete first step, this week
    habit: str                   # recurring behavior to sustain
    success_metric: str          # how you'd know it's working

    horizon: str                 # "short" | "medium" | "long"
    review_date: str             # ISO date — next CHECK-IN, not a deadline

    # Action shape kind — one of ACTION_KINDS, or empty string when the
    # LLM didn't emit a recognized value. Drives variety; surfaced in
    # stats so a run dominated by one kind shows up.
    kind: str = ""

    # Scoring dims, 0.0-1.0. Reversibility was dropped — it actively
    # rewarded waffling over commitment; the new axes pull in opposing
    # directions (consequence wants real cost; generativity wants
    # productive output; decisiveness wants single-shot moves rather
    # than maintenance loops). Spread across these is what produces
    # output diversity.
    regret_reduction: float = 0.0   # cost of NOT doing — costly to ignore
    leverage: float = 0.0           # downstream impact unlocked
    consequence: float = 0.0        # how committal / load-bearing the move is
    generativity: float = 0.0       # produces something new (artifact, capability, opportunity)
    decisiveness: float = 0.0       # single-shot move vs. maintenance loop
    time_to_feedback: float = 0.0   # how quickly success/failure is visible
    constraint_fit: float = 0.0     # fits the subject's actual constraints

    confidence: float = 0.0         # overall confidence, 0.0-1.0

    # Refs back to insights: (scope, index_in_list, edge_conf).
    # scope ∈ {"cross_domain", "critical"}. Sorted by edge_conf desc.
    source_insights: list[tuple[str, int, float]] = field(default_factory=list)
    hallucinated_ref_count: int = 0
    # ── Per-stage revalidation (spec), mirroring Pattern/Insight ───────
    id: str = ""                      # "action-<uuid12>", preserved on keep
    insight_deps: list[str] = field(default_factory=list)  # insight_ids
    rank: int = 0

    @property
    def score(self) -> float:
        """Weighted score. Regret + leverage + consequence carry; the
        generativity / decisiveness axes are the diversity producers
        and modulate around them. time_to_feedback and constraint_fit
        are tiebreakers, not load-bearing."""
        return (
            0.25 * self.regret_reduction
            + 0.20 * self.leverage
            + 0.15 * self.consequence
            + 0.15 * self.generativity
            + 0.10 * self.decisiveness
            + 0.075 * self.time_to_feedback
            + 0.075 * self.constraint_fit
        )


# ── Deterministic cross-stage helpers over these types ──────────────────────


def _normalize_name(name: str) -> str:
    """Fold case, strip accents, collapse punctuation/whitespace.
    Used for grouping — never shown to users."""
    if not name:
        return ""
    n = unicodedata.normalize("NFKD", name)
    n = "".join(c for c in n if not unicodedata.combining(c))
    n = n.lower().strip()
    n = re.sub(r"[^\w\s]", " ", n)
    n = re.sub(r"\s+", " ", n).strip()
    return n


def _slugify(name: str) -> str:
    """Kebab-case slug for canonical_id."""
    n = _normalize_name(name).replace(" ", "-")
    n = re.sub(r"-+", "-", n).strip("-")
    return n or "entity"


def _fact_file_id(item: ExtractedItem) -> str | None:
    for ev in item.evidence:
        if ev.file_path:
            return ev.file_path
    return None


def _fact_provenance_key(item: ExtractedItem) -> tuple | None:
    """Identity for a fact independent of which category file it is filed
    under. A fact extracted under several categories is fanned out to one
    identical record per category; those copies share the same evidence
    provenance (source file + byte span), item type, and date. Keying on
    that provenance — never on the summary text alone — lets the entity
    view collapse the fan-out into one row while keeping two same-text
    facts from DIFFERENT extractions (different provenance) visibly
    separate, so a genuine duplicate-extraction anomaly is never silently
    merged away. Returns None when the fact carries no evidence to key on;
    those facts are never collapsed."""
    spans = tuple(
        (ev.file_path, ev.file_offset, ev.file_length, ev.start_char, ev.end_char)
        for ev in item.evidence
        if ev.file_path is not None
    )
    if not spans:
        return None
    return (item.item_type, item.occurred_at, spans)


def _collapse_cross_category_fact_refs(
    refs: list[tuple[str, int]],
    facts_by_topic: dict[str, list[ExtractedItem]],
) -> list[tuple[str, int]]:
    """Collapse references pointing to the SAME fact fanned out across
    categories into one reference, anchored to the alphabetically-first
    category. References whose facts share no provenance key (or carry no
    provenance) are left untouched and stay visible.

    This builds the entity's UI-facing citation list only. It is applied
    when writing the per-entity (derived) view, NOT to the canonical
    aggregate: the full reference list stays the authoritative fact→entity
    mention map for patterns context and the RAG graph, and per-category
    fact arrays / (topic, index) addressing are never touched."""
    by_key: dict[object, list[tuple[str, int]]] = {}
    order: list[object] = []
    for ref in refs:
        topic, idx = ref
        items = facts_by_topic.get(topic) or []
        item = items[idx] if 0 <= idx < len(items) else None
        key = _fact_provenance_key(item) if item is not None else None
        if key is None:
            # No shared identity to key on — keep this ref as its own row.
            key = ("\x00unkeyed", topic, idx)
        if key not in by_key:
            by_key[key] = []
            order.append(key)
        by_key[key].append(ref)
    return [min(by_key[key], key=lambda r: r[0]) for key in order]


def _is_bundle(facts_by_topic: dict[str, list[ExtractedItem]]) -> bool:
    """True when facts span more than one file_id."""
    files: set[str] = set()
    for items in facts_by_topic.values():
        for it in items:
            fid = _fact_file_id(it)
            if fid:
                files.add(fid)
            if len(files) > 1:
                return True
    return False


def build_context_block(
    output: EntitiesOutput,
    max_entities: int = 20,
    entity_subset_ids: set[str] | None = None,
    entity_states: dict[str, str] | None = None,
    deleted_entities: list | None = None,
) -> str:
    """Compact ``Entities reference`` block injected into Patterns /
    Insights / Actions prompts. Empty output → empty string.

    `max_entities` is the cap on the rendered entity list. Callers
    compute it stage-aware: `max(100, x/10)` for the run-scoped block
    consumed by insights + actions; `max(50, x/10)` for per-topic
    blocks consumed by patterns. `x` is the population at the scope
    (run-wide entity count for insights/actions; distinct entities
    referenced in a topic's fact set for patterns).

    `entity_subset_ids` (when set) restricts the candidate set to
    entities whose canonical_id is in the subset — patterns uses this
    to render a per-topic slice of the global inventory. `None` means
    run-wide. Relations are filtered to the same subset so the per-
    topic block stays internally consistent (no dangling endpoints).

    Entities are sorted by mention count descending, then by
    canonical_id for stability, and capped at `max_entities`. The
    omitted-tail tally reports the remaining count after the subset
    filter is applied, so the LLM sees an accurate "more omitted"
    signal scoped to what was actually relevant."""
    if not output.entities:
        return ""

    candidates = output.entities
    if entity_subset_ids is not None:
        candidates = [e for e in candidates if e.canonical_id in entity_subset_ids]
    if not candidates:
        return ""

    candidates = sorted(
        candidates,
        key=lambda e: (-int(e.mention_count or 0), e.canonical_id),
    )

    lines: list[str] = ["Entities reference:"]
    if output.subject is not None:
        lines.append(f"  subject: {output.subject.display} ({output.subject.canonical_id})")
    lines.append("  entities:")

    shown = candidates[:max_entities]

    def _erow(e) -> str:
        role_part = f"[{e.role}] " if e.role else ""
        desc = (e.description or "").strip() or "(no description)"
        aliases = f" aliases: {', '.join(e.aliases[:4])}" if e.aliases else ""
        return (f"    - {e.canonical_id} {role_part}({e.entity_type}, "
                f"mentions={e.mention_count}){aliases} — {desc}")

    # Delta path (item 4): group the entities by state since the last run
    # (UNCHANGED/NEW/UPDATED) + a DELETED tombstone list, so a synthesis stage
    # can drop a record whose only entity was removed. None → flat, identical.
    if entity_states is not None or deleted_entities:
        from engine.synthesis_delta import sectioned_records
        rendered = [((entity_states or {}).get(e.canonical_id, "unchanged"),
                     _erow(e)) for e in shown]
        dlines = [f"    - {getattr(d, 'canonical_id', '')} — "
                  f"{(getattr(d, 'description', '') or '').strip()}"
                  for d in (deleted_entities or [])]
        lines.append(sectioned_records(
            rendered,
            {"unchanged": "  UNCHANGED:", "new": "  NEW:",
             "updated": "  UPDATED (description changed):"},
            deleted_lines=dlines or None,
            deleted_note="  DELETED (removed since last run):"))
    else:
        for e in shown:
            lines.append(_erow(e))
    if len(candidates) > max_entities:
        lines.append(f"    … ({len(candidates) - max_entities} more entities omitted)")

    if output.relations:
        if entity_subset_ids is not None:
            shown_rels = [
                r for r in output.relations
                if r.from_id in entity_subset_ids and r.to_id in entity_subset_ids
            ]
        else:
            shown_rels = list(output.relations)
        if shown_rels:
            lines.append("  relations:")
            for r in shown_rels[:40]:
                lines.append(
                    f"    - {r.from_id} --{r.relation}--> {r.to_id} "
                    f"(conf {r.confidence:.2f})"
                )
    return "\n".join(lines)


def build_patterns_context_block(
    patterns_by_topic: dict[str, list[Pattern]],
    detail_keys: set[tuple[str, str]] | None = None,
) -> str:
    """``Patterns reference`` block injected into the Actions prompt so
    action selection can ground in the underlying patterns, not just
    the insight summaries on top of them. Empty input → empty string.

    Per-topic grouping; every pattern is rendered (no per-topic cap,
    no description truncation). Per-pattern row: kind + name + count +
    facts (= number of distinct supporting facts) + description. The
    facts annotation is the salience signal — patterns with higher
    fact counts represent stronger recurrence; singletons may inform
    but shouldn't dominate.

    When `detail_keys` is set (the WR-sample cascade's escape valve),
    only patterns whose (topic, name) appears in the set render the
    description suffix — all other patterns still appear by name +
    count + facts so the model never loses sight of an entry, just
    its detail. `None` (default) means every pattern gets full
    detail.
    """
    if not patterns_by_topic:
        return ""

    lines: list[str] = ["Patterns reference:"]
    for topic in sorted(patterns_by_topic.keys()):
        pats = patterns_by_topic[topic] or []
        if not pats:
            continue
        ranked = sorted(pats, key=lambda p: (-p.count, p.name))
        lines.append(f"  {topic} ({len(pats)} pattern{'s' if len(pats) != 1 else ''}):")
        for p in ranked:
            kind_part = f"[{p.kind}] " if p.kind else ""
            facts_n = len(p.source_facts)
            head = (
                f"    - {kind_part}{p.name} "
                f"(count={p.count}, facts={facts_n})"
            )
            if detail_keys is not None and (topic, p.name) not in detail_keys:
                lines.append(head)
                continue
            desc = (p.description or "").strip().replace("\n", " ")
            lines.append(head + (f": {desc}" if desc else ""))
    if len(lines) <= 1:
        # No patterns rendered (every topic was empty) — return empty
        # so the caller skips the prepend.
        return ""
    lines.append(
        "Weight by recurrence: patterns with higher `facts` counts "
        "carry stronger recurrence signal. Singletons (facts=1) are "
        "observations that may inform but shouldn't dominate the "
        "synthesis."
    )
    return "\n".join(lines)
