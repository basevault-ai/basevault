"""Embeddings phase on the kernel (issue #912).

EMBEDDINGS is BATCHED: the kernel batch data model is one call carrying N
texts and one ``LlmResponse`` carrying N vectors
(``LlmResponse.payload: list[list[float]]``), so the phase groups records
into ``DEFAULT_BATCH_SIZE`` chunks, fires one embed call per batch, and maps
each batch's vectors back to its records POSITIONALLY (``results[i]`` ↔
``calls[i]``; the embed API keeps ``vectors[j]`` ↔ ``input[j]``). This is the
~20-32x wire-call reduction over one-call-per-record — the legacy stage's
batching, now on the kernel. The plan build (``build_embeddings_plan`` →
``StoredRecord``s) and the vector-store write stay in the caller; the phase
owns only the batched embed calls + the unit-norm invariant
(``_assert_unit_norm``, reused verbatim).

Provider dispatch is by model: the embedding spec's ``model()`` is
``"nomic-embed-text"``, which both ``TinfoilProvider`` (TEE) and
``OllamaProvider`` (LOCAL) special-case to their embeddings branch (a list of
inputs → a vector per input). MLX has no embeddings path — LOCAL embeds via
Ollama.

Sizing: every record's embed text is held under the model's token window
(the env's model spec) before it is sent; records with unbounded text, like
a file's document card listing every section, are trimmed and logged. The
kernel does NOT halve embedding batches (it collects halve-tree leaves in
completion order, which would scramble the positional vector↔record
mapping); instead ``run_main`` re-embeds a failed batch one record at a
time, shrinks a record the provider still rejects for size, and reports
any record it cannot embed (``embed_not_embedded``).

Concurrency: batches are independent, so the phase fans them all out via
``execution_env.run_all(calls)`` — the kernel scheduler embeds up to
``max_parallelism`` batches concurrently.
"""
from __future__ import annotations

import hashlib
import math
import json

from engine.rag_vector_store import VectorStore

from pathlib import Path

from typing import override

from kernel.abstractions import Job, LlmCall, Phase, PhaseResult
from kernel.enums import LlmStatus, PhaseName
from kernel.execution_env import BoundExecutionEnv

from engine.item_numbers import fact_pages, item_numbers, record_number_key
from engine.llm_cache import load_embedding, save_embedding
from engine.phases.stage_run import fire_stage_done
from engine.tokens import CHARS_PER_TOKEN



# Versions the chunking STRATEGY for the embedding-reuse key — bump
# when chunk boundaries would move (window/overlap sizes, section
# rules), which correctly invalidates all prior chunk reuse.
CHUNKER_VERSION = 1


def reuse_key(model_id: str, text: str) -> str:
    h = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return f"{model_id}|{CHUNKER_VERSION}|{h}"


def card_budget_chars(mode) -> int:
    """A document card's character budget: the window of the run's
    embedding model (the spec the env registers for this phase, so the
    same window the phase guard enforces), at the conservative estimate."""
    from engine.models import embedding_spec_for_mode
    return embedding_spec_for_mode(mode).context_window() * CHARS_PER_TOKEN


def stamp_reuse_keys(records: list, model_id: str) -> None:
    """Stamp every chunk record's embedding-reuse key. Used by BOTH
    the fast phase and the full/legacy embeddings stage — a full
    ingestion REPLACES a file's rows in the set dbs, so its rows must
    carry keys or the replacement would destroy the reuse index the
    fast path depends on.

    The key hashes the chunk's BARE content (``display_text``), not
    the graph-enriched embed text: enrichment state is not content
    identity (Addendum-1: model | chunker | CONTENT hash). A fast
    re-add after a full ingest therefore reuses the ENRICHED vector —
    a quality upgrade; the full/legacy stage stamps keys but never
    consumes reuse, so it always re-embeds fresh enriched text."""
    for r in records:
        if r.kind == "chunk":
            r.extra["reuse_key"] = reuse_key(
                model_id, (r.display_text or r.text),
            )


def existing_chunk_vectors(model_id: str, dim: int) -> dict[str, list[float]]:
    """reuse_key → vector for every chunk row in ``set-vault.db`` (the
    everything index doubles as the reuse source). Missing db (fresh
    install) → empty map, everything embeds."""
    from engine.vault import set_db_path
    from engine.vault import VAULT

    path = set_db_path(VAULT)
    if not path.exists():
        return {}
    out: dict[str, list[float]] = {}
    with VectorStore(path, dim=dim) as store:
        rows = store.conn.execute(
            "SELECT r.rowid, r.extra_json, v.embedding "
            "FROM records r JOIN vectors v ON v.rowid = r.rowid "
            "WHERE r.kind = 'chunk'"
        ).fetchall()
        from engine.rag_vector_store import _unpack
        for _rowid, extra_json, blob in rows:
            try:
                key = json.loads(extra_json).get("reuse_key")
            except (json.JSONDecodeError, ValueError):
                continue
            if key:
                out[key] = _unpack(blob, dim)
    return out


class EmbeddingsPhase(Phase):
    def __init__(self, job: Job):
        super().__init__(job)
        self._records: list = []
        self._plan = None
        self._on_dispatch = None

    @override
    def name(self) -> PhaseName:
        return PhaseName.EMBEDDINGS

    @override
    def init_from_memory(self, input: PhaseResult) -> bool:
        self._state = dict(input.data)
        # Control hook, not phase data: pop so the callable never
        # propagates into the output PhaseResult splat.
        on_planned = self._state.pop("on_embed_planned", None)
        self._on_dispatch = self._state.pop("on_embed_dispatch", None)
        self._reused: list[tuple] = []
        self._edges: list = []
        self._counts: dict = {}

        # PER-JOB LOGIC, stated honestly (no subclass, no state-key
        # laundering): the fast job embeds a PLAIN plan (docs only)
        # behind a content-hash reuse filter; every other composition
        # embeds the ENRICHED plan from accumulated state. Store
        # placement (01- vs 08-) stays with each job's composition
        # root — a job property, never decided here.
        from kernel.enums import JobName
        job_name = self.job.name() if self.job is not None else None
        if job_name is JobName.FILE_INGESTION_FAST:
            # Chunk the SPLIT docs the splitter produced (state["docs"]),
            # not the whole-file job docs: split-contained chunks share
            # boundaries with the incremental chunk classification, so a
            # carried split's chunks keep their content hash across runs
            # and the reuse filter below actually hits. Whole-file
            # sliding windows would cascade every downstream chunk under
            # a single edit and reuse ~nothing (parity with the full
            # lane, which already embeds the split docs).
            plan_docs = self._state.get("docs") or self.job.docs
            plan = build_embeddings_plan(
                docs=plan_docs, facts_by_topic=None,
                entities_output=None, patterns_by_topic=None,
                insight_output=None, action_list=None,
                card_chars=card_budget_chars(self._state["mode"]),
            )
            stamp_reuse_keys(plan.records, self.job.model_id)
            to_embed: list = []
            for r in plan.records:
                key = r.extra.get("reuse_key")
                if key and key in self.job.prior_vectors:
                    self._reused.append((r, self.job.prior_vectors[key]))
                else:
                    to_embed.append(r)
            self._records = to_embed
            self._edges = list(plan.edges)
            self._counts = plan.counts_by_kind()
            return True

        records = self._state.get("embed_records")
        if records is None:
            # Pipeline path: no pre-built records — derive the embeddings
            # plan from the accumulated upstream artifacts (the runner's
            # build_embeddings_plan), reused verbatim. The plan rides the
            # output state ("embed_plan") for the root's store writes.
            run_dir = self._state.get("run_dir")
            self._plan = build_embeddings_plan(
                numbers=(item_numbers(Path(run_dir) / "stages")
                         if run_dir else None),
                docs=self._state.get("all_docs", []),
                facts_by_topic=self._state.get("facts_by_topic"),
                entities_output=self._state.get("entities_output"),
                entity_groups=self._state.get("groups"),
                patterns_by_topic=self._state.get("patterns_by_topic"),
                insight_output=self._state.get("insight_output"),
                action_list=self._state.get("action_list"),
                extract_calls=self._state.get("extract_calls"),
                card_chars=card_budget_chars(self._state["mode"]),
            )
            records = list(self._plan.records)
        self._records = list(records)
        # A record whose embed text is unchanged since an earlier run is
        # answered by the call cache, one record at a time (run_main).
        if on_planned is not None and self._plan is not None:
            on_planned(self._plan)
        return True

    @override
    def init_from_disk(self) -> None:
        raise NotImplementedError("EmbeddingsPhase always inits from memory")

    @override
    def validate(self, payload) -> LlmStatus | None:
        # A well-formed batch embedding is a non-empty list of non-empty
        # vectors (payload: list[list[float]] — one vector per input text).
        # Empty → LOAD is handled upstream (``compute_status`` returns LOAD when
        # payload is falsy); a malformed shape is a wire error.
        if (
            not isinstance(payload, list)
            or not payload
            or not all(isinstance(v, list) and v for v in payload)
        ):
            return LlmStatus.OTHER
        return None

    @override
    def halve_llm_call(self, call: LlmCall) -> list[LlmCall]:
        # Embeddings batches are NOT halved by the kernel: the kernel collects
        # halve-tree leaf responses in COMPLETION order (execution_env's
        # maybe_combine_futures extends new_responses as each child resolves),
        # which would scramble the positional vector[i] <-> record[i] mapping a
        # batch relies on. run_main owns sizing instead — a wrong-sized batch is
        # re-embedded one record at a time (_embed_in_batches), order preserved.
        return []

    @override
    def sample_llm_call(self, call: LlmCall) -> LlmCall | None:
        raise NotImplementedError("embeddings is non-degrading; it never samples")

    @override
    def checkpoint(self) -> None:
        pass

    @override
    def run_main(self, execution_env: BoundExecutionEnv | None) -> PhaseResult:
        assert execution_env is not None
        # Phase logic lives IN the phase: the chunkless-store refusal.
        # If ingestion recorded content-bearing documents (the root sets
        # "chunks_expected" from the resume-durable ingestion marker) but
        # the derived plan has zero chunk records, refuse to embed — a
        # chunkless vectors.db is the exact silent failure that shipped
        # (the chatbot binds it and retrieves nothing while the run looks
        # complete). The root reads "embed_refused" and marks the run
        # terminal-failed.
        if (self._plan is not None and self._state.get("chunks_expected")
                and self._plan.counts_by_kind().get("chunk", 0) == 0):
            out_state = {
                **self._state, "pairs": [], "embedding_pairs": [],
                "embed_plan": self._plan,
                "embed_refused": (
                    "Embeddings: source documents were ingested but the chunk "
                    "plan is empty — refusing to write a chunkless store (the "
                    "chatbot would retrieve nothing from the raw input). The "
                    "resume chunk-source could not be reconstructed (original "
                    "input file(s) missing or unreadable); re-run the pipeline "
                    "on the original input."
                ),
            }
            fire_stage_done(self._state, PhaseName.EMBEDDINGS, out_state)
            return PhaseResult(out_state)

        records = [r for r in self._records if (getattr(r, "text", "") or "")]
        self._trimmed: dict[int, dict] = {}
        self._not_embedded: list[dict] = []
        # The estimate over-counts tokens, so text within it fits the model's
        # window; a miss is caught by the size-rejection shrink below.
        max_chars = execution_env.model_spec.context_window() * CHARS_PER_TOKEN
        items = [(r, self._fit(r, r.text, max_chars)) for r in records]
        # The call cache answers each record whose exact text was embedded
        # before under this model; only the rest are batched and sent.
        mode = self._state.get("mode")
        model = (execution_env.model_spec.name()
                 if execution_env.caching_hook is not None and mode is not None
                 else None)
        cached: list[tuple] = []
        self._unverified: set[int] = set()
        if model:
            dim = embedding_spec_for_run(mode).embedding_dim
            missed = []
            for r, text in items:
                vector = load_embedding(model, text)
                # A malformed entry is a miss: the fresh vector replaces it.
                if _usable(vector, dim):
                    cached.append((r, vector))
                else:
                    missed.append((r, text))
            items = missed
        if self._on_dispatch is not None:
            self._on_dispatch(-(-len(items) // DEFAULT_BATCH_SIZE))
        fresh = self._embed_in_batches(
            items, DEFAULT_BATCH_SIZE, execution_env
        )
        if model:
            sent = dict((id(r), t) for r, t in items)
            for r, vector in fresh:
                text = sent.get(id(r))
                note = self._trimmed.get(id(r))
                # A record shrunk after a size rejection was sent a shorter
                # prefix than ``text``: its vector is not of ``text``. A
                # vector from a response that did not succeed is not cached.
                if (text is not None and id(r) not in self._unverified
                        and (note is None
                             or note.get("sent_chars") == len(text))):
                    save_embedding(model, text, vector)
        self._cache_hits, self._sent = len(cached), len(items)
        fresh = cached + fresh
        # Reused pairs (input-driven plain-mode reuse) ride alongside
        # the freshly embedded ones; consumers that care about the
        # split (fast driver's logging/propagation) read fresh/reused.
        pairs = fresh + self._reused
        out_state = {**self._state, "pairs": pairs, "embedding_pairs": pairs,
                     "fresh_pairs": fresh, "reused_pairs": self._reused,
                     "embed_cache_hits": self._cache_hits,
                     "embed_sent": self._sent,
                     "embed_plan_edges": self._edges,
                     "embed_counts": self._counts,
                     "embed_plan": self._plan,
                     "embed_trimmed": list(self._trimmed.values()),
                     "embed_not_embedded": self._not_embedded}
        fire_stage_done(self._state, PhaseName.EMBEDDINGS, out_state)
        return PhaseResult(out_state)

    def _fit(self, record, text: str, max_chars: int) -> str:
        # Only the embed input shrinks; the stored text and display text
        # keep the whole record.
        if len(text) <= max_chars:
            return text
        sent = _shorten(text, max_chars)
        self._trimmed[id(record)] = {
            **_record_note(record), "sent_chars": len(sent),
        }
        return sent

    def _batch_call(self, batch: list) -> LlmCall:
        # One call per batch: N user messages, one per (record, embed text).
        # The provider embeds them in a single wire call and returns N vectors
        # (payload: list[list[float]]); context carries the batch for backoff.
        return self.new_call(
            [{"role": "user", "content": text} for _, text in batch],
            0, None, context=batch,
        )

    def _embed_in_batches(
        self, items: list, batch_size: int,
        execution_env: BoundExecutionEnv,
    ) -> list[tuple]:
        # Batch the (record, embed text) items (DEFAULT_BATCH_SIZE per call,
        # ~20-32x fewer wire calls than one-per-record), fire one call per
        # batch, and map each batch's N vectors back to its N records
        # POSITIONALLY: run_all keeps results[i] <-> calls[i], and the embed
        # API keeps vectors[j] <-> input[j]. A batch that returns wrong-sized /
        # empty is re-embedded one record at a time so a single oversize
        # record never drops the whole group.
        if not items:
            return []
        batches = [
            items[i:i + batch_size]
            for i in range(0, len(items), batch_size)
        ]
        results = execution_env.run_all([self._batch_call(b) for b in batches])

        pairs: list[tuple] = []
        for batch, responses in zip(batches, results):
            vectors = self._vectors_from(responses)
            if vectors is not None and len(vectors) == len(batch):
                _assert_unit_norm(vectors)  # fail-loud unit-norm invariant (#784)
                pairs.extend(zip((r for r, _ in batch), vectors))
                if self._supplier(responses).status is not LlmStatus.OK:
                    getattr(self, "_unverified", set()).update(
                        id(r) for r, _ in batch)
            elif len(batch) == 1:
                pair = self._embed_shrinking(*batch[0], responses, execution_env)
                if pair is not None:
                    pairs.append(pair)
            else:
                pairs.extend(self._embed_in_batches(batch, 1, execution_env))
        return pairs

    def _embed_shrinking(
        self, record, text: str, responses: list,
        execution_env: BoundExecutionEnv,
    ) -> tuple | None:
        # A size rejection is deterministic: resending the same text fails
        # the same way, so each retry sends a strictly shorter prefix. Any
        # other failure, or running out of shrinks, leaves the record
        # unembedded — reported, never dropped silently.
        for _ in range(MAX_SIZE_SHRINKS):
            if not _size_rejected(responses):
                break
            shorter = self._fit(record, text, len(text) // 2)
            if not shorter or len(shorter) >= len(text):
                break  # no strictly shorter nonempty prefix left to try
            text = shorter
            [responses] = execution_env.run_all(
                [self._batch_call([(record, text)])])
            vectors = self._vectors_from(responses)
            if vectors is not None and len(vectors) == 1:
                _assert_unit_norm(vectors)
                return record, vectors[0]
        self._trimmed.pop(id(record), None)
        self._not_embedded.append({
            **_record_note(record), "error": _last_error(responses),
        })
        return None

    @staticmethod
    def _supplier(responses: list):
        # The response a batch's vectors come from: the last one carrying a
        # well-formed list-of-vectors payload (a later retry supersedes an
        # earlier failure).
        supplier = None
        for response in responses:
            p = response.payload
            if isinstance(p, list) and p and all(
                isinstance(v, list) and v for v in p
            ):
                supplier = response
        return supplier

    @staticmethod
    def _vectors_from(responses: list) -> list | None:
        supplier = EmbeddingsPhase._supplier(responses)
        return supplier.payload if supplier is not None else None


def persist_embeddings(
    plan,
    pairs,
    store_path,
    src_by_id: dict[str, str] | None = None,
    *,
    mode,
):
    """Root persistence for the embeddings boundary: store writes + edge
    filtering + result shaping, VERBATIM, from the phase's outputs
    (``embed_plan`` + ``pairs``). Returns an ``EmbeddingsStageResult``.
    Note: the kernel embed path does not use the per-record embedding
    cache yet (every record is embedded fresh) — correctness-fine, a
    perf follow-up."""
    from engine.rag_vector_store import VectorStore

    spec = embedding_spec_for_run(mode)
    counts = plan.counts_by_kind()

    def _propagate_to_set_dbs(records_in, vectors_in, dim) -> None:
        # Member-set resolution: config-backed sets are keyed by source
        # path; `src_by_id` (file_id → source path, from the ingested
        # docs) maps rows to their sets. Without it, propagation falls
        # back to vault-only — which silently starved member sets of
        # full-ingest rows (caught live: golden.db had no facts).
        # Live per-set dbs (vault included): replace each file's rows
        # in every set db it belongs to. File-derived rows only —
        # run-global rows (empty file_id: cross-file entities/patterns/
        # insights/actions) stay job-db-only until set-scoped synthesis
        # gives them a set identity.
        from engine import vault as vault_dbs
        by_file: dict[str, list[int]] = {}
        for i, r in enumerate(records_in):
            if r.file_id and not r.set_id:
                by_file.setdefault(r.file_id, []).append(i)
        from engine import vault as _sets_store
        for file_id, idxs in by_file.items():
            src = (src_by_id or {}).get(file_id, "")
            vault_dbs.propagate_file(
                file_id,
                [records_in[i] for i in idxs],
                [vectors_in[i] for i in idxs],
                dim,
                set_ids=_sets_store.sets_for_file(src) if src else None,
            )

    if not plan.records:
        with VectorStore(store_path, dim=spec.embedding_dim):
            pass
        return EmbeddingsStageResult(
            calls=0, counts=counts, model=spec.model_id,
            dim=spec.embedding_dim, store_path=str(store_path),
            batch_size=plan.batch_size, edges_count=0,
            dead_end_anchors=dict(plan.dead_end_anchors),
            entity_alias_drift_count=len(plan.entity_alias_drift),
        )

    edges_inserted = 0
    persisted: set[tuple[str, str]] = set()
    vault_entities: list[str] = []
    with VectorStore(store_path, dim=spec.embedding_dim) as store:
        if pairs:
            records_in = [r for r, _ in pairs]
            vectors_in = [v for _, v in pairs]
            # Chunk rows carry the embedding-reuse key in every store
            # (job db + the live set dbs this stage propagates into):
            # a full/legacy embed REPLACES a file's set-db rows, and
            # unkeyed replacements would destroy the fast path's
            # reuse index.
            stamp_reuse_keys(records_in, spec.model_id)
            store.add(records_in, vectors_in)
            for r in records_in:
                persisted.add((r.kind, r.record_id))
            _propagate_to_set_dbs(records_in, vectors_in, spec.embedding_dim)
            vault_entities = sorted({r.record_id for r in records_in
                                     if r.kind == "entity" and r.file_id and not r.set_id})
        live_edges = [
            e for e in plan.edges
            if (e[0], e[1]) in persisted and (e[2], e[3]) in persisted
        ]
        edges_inserted = store.add_edges(live_edges)

    return EmbeddingsStageResult(
        # `calls` is the number of batched WIRE calls (ceil(records/batch_size)),
        # NOT len(pairs) (the per-record vector count) — batching means one call
        # covers up to batch_size records, matching the legacy stage's metric.
        calls=plan.num_calls, counts=counts, edges_count=edges_inserted,
        dead_end_anchors=dict(plan.dead_end_anchors),
        entity_alias_drift_count=len(plan.entity_alias_drift),
        model=spec.model_id, dim=spec.embedding_dim,
        store_path=str(store_path), batch_size=plan.batch_size,
        vault_entities=vault_entities,
    )


# ═══ Embeddings stage logic (dissolved from engine/embeddings.py) ═══
# (imports carried from the dissolved monolith)
from dataclasses import dataclass, field
from typing import TYPE_CHECKING
from engine.models import EMBED_LOCAL_CONTEXT, LOCAL_EMBED_MODEL_ID, Mode, Provider
from engine.rag_enricher import (
    Edge,
    build_action_display,
    build_action_text,
    build_chunk_display,
    build_chunk_text,
    build_document_display,
    build_document_text,
    build_edges,
    build_entity_display,
    build_entity_text,
    build_fact_display,
    build_fact_text,
    build_graph_view,
    build_insight_display,
    build_insight_text,
    build_pattern_display,
    build_pattern_text,
    count_dead_end_anchors,
)
from engine.rag_vector_store import (
    RECORD_KINDS,
    StoredRecord,
)



if TYPE_CHECKING:
    from engine.schema import (
        Action,
        Document,
        EntitiesOutput,
        ExtractedItem,
        InsightOutput,
        Pattern,
    )


@dataclass(frozen=True)
class EmbeddingSpec:
    """Per-(provider, model_id) record for an embedding model. Parallel
    to llm.py's chat/vision ModelSpec — embedding models have no output-
    token cap, no streaming knob, and no reasoning analogue, so the
    chat-shaped fields don't apply and a parallel record keeps both
    sides honest.

    `context_window` is the per-input token cap the model advertises;
    `embedding_dim` is the vector dimensionality returned per input.
    """
    provider: Provider
    model_id: str
    context_window: int
    embedding_dim: int


# Registered model id for the Tinfoil-hosted nomic embedding. Used at
# every site that looks up the spec or stamps an llm-calls.jsonl event;
# centralising the literal here means a wire-protocol-id correction
# (e.g. the served wire name vs the HF id nomic-ai/nomic-embed-text-v1.5)
# lands in one place rather than threading through stage code + tests.
TINFOIL_NOMIC_MODEL_ID = "nomic-embed-text"


# Nomic Embed Text v1.5 (nomic-ai/nomic-embed-text-v1.5): 8192-token
# input, 768-dim output. Apache-2.0, Matryoshka representation learning
# so the 768-dim output can be truncated to smaller dims downstream if
# needed. The id above is the Tinfoil router's wire-protocol name
# (``nomic-embed-text``, the served-model-name; not the upstream HF id
# ``nomic-ai/nomic-embed-text-v1.5``) so the registry key,
# the auth probe, the proxy.models lookup, and the embeddings.create
# call all resolve to the same enclave.
_TINFOIL_NOMIC_EMBED_TEXT = EmbeddingSpec(
    provider=Provider.TINFOIL,
    model_id=TINFOIL_NOMIC_MODEL_ID,
    context_window=8192,
    embedding_dim=768,
)


# Ollama registry tag for the same nomic-embed-text-v1.5. On Apple
# Silicon Ollama runs the embed model on the Metal GPU by default — the
# GPU-accelerated local runtime the LOCAL stack mandates. The tag string
# is deliberately identical to the Tinfoil wire id: it is the SAME model
# at the same default/standard quant, so (per the settled human
# ruling) the two providers' vectors are cosine-compatible and a shared
# embedding-cache key across providers is correct, not a collision. A
# cache hit performs zero network I/O regardless of provider, so reusing
# a prior run's vector never weakens LOCAL's "the query never leaves the
# machine" posture.
OLLAMA_NOMIC_MODEL_ID = "nomic-embed-text"

# The in-process llama.cpp route records its serving identity (HF id +
# window, see engine.models.LOCAL_EMBED_MODEL_ID). Same v1.5 space as the
# routes above, but reuse keys carry the identity, so a vector made at a
# different window is never reused.
LLAMACPP_NOMIC_MODEL_ID = LOCAL_EMBED_MODEL_ID


_OLLAMA_NOMIC_EMBED_TEXT = EmbeddingSpec(
    provider=Provider.OLLAMA,
    model_id=OLLAMA_NOMIC_MODEL_ID,
    context_window=8192,
    embedding_dim=768,
)


# Per-(provider, model_id) registry for embedding models. Lookup +
# registration discipline mirrors the chat model-spec registry
# (engine.models): every embedding model the pipeline can
# call MUST appear here so its quirks (input cap, output dim) are
# respected uniformly.
_LLAMACPP_NOMIC_EMBED_TEXT = EmbeddingSpec(
    provider=Provider.LLAMACPP,
    model_id=LLAMACPP_NOMIC_MODEL_ID,
    context_window=EMBED_LOCAL_CONTEXT,
    embedding_dim=768,
)


_EMBEDDING_SPECS: dict[tuple[Provider, str], EmbeddingSpec] = {
    (Provider.TINFOIL, TINFOIL_NOMIC_MODEL_ID): _TINFOIL_NOMIC_EMBED_TEXT,
    (Provider.OLLAMA, OLLAMA_NOMIC_MODEL_ID): _OLLAMA_NOMIC_EMBED_TEXT,
    (Provider.LLAMACPP, LLAMACPP_NOMIC_MODEL_ID): _LLAMACPP_NOMIC_EMBED_TEXT,
}


# Config `mode` strings → the embedding provider. Only LOCAL forks off
# the attested default; tee (and an unset / unreadable config) keep
# the Tinfoil path. Mirrors runner.py's mode-string map so the two
# never drift.
def embedding_spec_for_run(mode) -> EmbeddingSpec:
    """The EmbeddingSpec of a run's mode: the identity its vectors are
    embedded, stamped, reused and read under. Taken from the RUN, never
    the app preference, so a vector is always filed under the route and
    window that produced it (a LOCAL run under a TEE preference, or a
    preference changed mid-run, cannot mix namespaces).

    LOCAL → in-process llama.cpp-Metal nomic v1.5. Any other mode → the
    attested Tinfoil route (eval modes embed there too)."""
    if mode is None:
        raise ValueError("embedding_spec_for_run: the run's mode is required")
    if str(getattr(mode, "value", mode)).strip().lower() == Mode.LOCAL.value:
        return _LLAMACPP_NOMIC_EMBED_TEXT
    return _TINFOIL_NOMIC_EMBED_TEXT


def embedding_spec_for(provider: Provider, model_id: str) -> EmbeddingSpec:
    """Look up the EmbeddingSpec for (provider, model_id). Raises
    KeyError on miss — every model used by the pipeline must be
    registered."""
    return _EMBEDDING_SPECS[(provider, model_id)]


def tinfoil_embedding_attest_model_ids() -> list[str]:
    """Tinfoil embedding model ids covered by the attestation chain.
    Kept separate from the chat/vision spec registry because the spec
    records differ (`EmbeddingSpec` has no streaming / output-token /
    reasoning fields); the attestation panel resolves its model set
    through the kernel env (`attestation_view.build_attestation_env`).
    """
    return sorted(
        m for (p, m) in _EMBEDDING_SPECS.keys() if p == Provider.TINFOIL
    )


# Tolerance for the unit-norm guard below. The cosine vec0 store ranks
# by `1 - dot(a,b)` and is only well-defined on unit-normalized vectors;
# the embedder ships unit-norm already, but the guard catches a future
# model swap or wire-shape regression before non-unit vectors silently
# degrade the cosine ranking. Tolerance picked wide enough to absorb
# float32-roundtrip noise without admitting genuinely non-unit responses.
_UNIT_NORM_TOLERANCE = 1e-3


def _usable(vector, dim: int) -> bool:
    """A cached vector fit to use: ``dim`` finite numbers of unit norm."""
    if not isinstance(vector, list) or len(vector) != dim:
        return False
    if not all(isinstance(x, (int, float)) and not isinstance(x, bool)
               and math.isfinite(x) for x in vector):
        return False
    return abs(sum(x * x for x in vector) - 1.0) <= _UNIT_NORM_TOLERANCE


def _assert_unit_norm(vectors: list[list[float]]) -> None:
    """Verify every embedding is unit-normalized (L2 norm ≈ 1.0). The
    cosine distance the vec0 store ranks on is meaningful only on
    unit-norm vectors; a non-unit vector silently demotes itself in
    ranking by a factor of its norm. Raise on a first miss so the
    deviation surfaces loud at the wire instead of compounding into
    retrieval quality."""
    for i, v in enumerate(vectors):
        norm_sq = sum(x * x for x in v)
        if abs(norm_sq - 1.0) > _UNIT_NORM_TOLERANCE:
            raise ValueError(
                f"embedding[{i}] is not unit-normalized "
                f"(|v|^2 = {norm_sq:.6f}); cosine ranking requires unit vectors"
            )


# Stage name used both for the runner's `_log_stage` transition and for
# the begin/end events streamed into `llm-calls.jsonl`. Kept as a module
# constant so the runner and the stage driver can never drift.
STAGE_NAME = "embeddings"


# Default top-level batch size — how many records the planner packs
# into one `embed()` call's `input=[...]`. Sized to Tinfoil's nomic-
# router cap (32 inputs per call); larger batches trip the router's
# 413 "batch size N > maximum allowed batch size 32" error. A batch
# that fails for any reason is re-embedded one record at a time by
# `EmbeddingsPhase._embed_in_batches`.
DEFAULT_BATCH_SIZE = 32


# Case-insensitive substrings of a provider error that rejects one input as
# longer than the model's token window. Wording varies by serving stack:
# vLLM answers 400 "maximum context length is 8192 tokens", TEI answers
# 413 "`inputs` must have less than 8192 tokens".
_CONTEXT_EXCEEDED_KEYWORDS = (
    "context length",
    "context window",
    "context_length",
    "maximum context",
    "input length",
    "input too long",
    "input is too long",
    "exceeds the maximum",
    "exceed the maximum",
    "token limit",
    "too many tokens",
    "must have less than",
)

# Halvings of a size-rejected record's embed text before it is reported as
# not embedded: the pre-flight estimate is conservative, so a miss is small
# and one or two halvings recover it.
MAX_SIZE_SHRINKS = 4


def _size_rejected(responses: list) -> bool:
    # A 429 can carry token wording ("too many tokens" per minute); a shorter
    # input does not fix throttling, so it is never treated as a size miss.
    return any(
        r.exception is not None
        and not _is_rate_limit(r.exception)
        and any(k in str(r.exception).lower() for k in _CONTEXT_EXCEEDED_KEYWORDS)
        for r in responses
    )


def _is_rate_limit(exc: BaseException) -> bool:
    return (getattr(exc, "status_code", None) == 429
            or type(exc).__name__ == "RateLimitError")


def _last_error(responses: list) -> str:
    for r in reversed(responses):
        if r.exception is not None:
            return str(r.exception)[:300]
    return "no vectors returned"


def _shorten(text: str, max_chars: int) -> str:
    """Longest prefix of ``text`` within ``max_chars``, cut at the last line
    break when there is one so a listed item is never half-embedded."""
    head = text[:max_chars]
    cut = head.rfind("\n")
    return (head[:cut] if cut > 0 else head).rstrip() or head


def _record_note(record) -> dict:
    return {
        "kind": getattr(record, "kind", ""),
        "record_id": getattr(record, "record_id", ""),
        "chars": len(record.text),
    }


def log_embed_adjustments(out_state: dict, log_write) -> None:
    """Write the phase's cache use, trimmed and not-embedded records to the
    run log."""
    log_write(f"  embeddings: {out_state.get('embed_cache_hits', 0)} record(s) "
              f"from the cache, {out_state.get('embed_sent', 0)} sent")
    for n in out_state["embed_trimmed"]:
        log_write(
            f"  embed text trimmed to the model window: {n['kind']} "
            f"{n['record_id']} ({n['chars']} → {n['sent_chars']} chars)"
        )
    for n in out_state["embed_not_embedded"]:
        log_write(
            f"⚠ WARNING: not embedded, missing from the index: {n['kind']} "
            f"{n['record_id']} ({n['chars']} chars) — {n['error']}"
        )




@dataclass(frozen=True)
class EmbeddingsBatchPlan:
    """Result of `build_embeddings_plan`. Records are partitioned into
    fixed-size batches; `num_calls` is the embed() call count the
    progress tracker should register on. `edges` carries the
    derivation/mention adjacency between records as 5-tuples to be
    written to the vector-store edges table after vectors are persisted;
    `dead_end_anchors` is the per-anchor-kind count of records with zero
    outgoing edges, surfaced into the phase marker for #387-class
    corruption observability. `entity_alias_drift` captures the human-
    invariant-1 verification: per-canonical records of category-copies
    whose entity-mention sets disagree, surfaced as warnings at stage
    run.
    """
    records: list[StoredRecord]
    batch_size: int
    edges: list[Edge] = field(default_factory=list)
    dead_end_anchors: dict[str, int] = field(default_factory=dict)
    entity_alias_drift: list[dict] = field(default_factory=list)

    @property
    def num_calls(self) -> int:
        if not self.records:
            return 0
        return (len(self.records) + self.batch_size - 1) // self.batch_size

    def counts_by_kind(self) -> dict[str, int]:
        out: dict[str, int] = {k: 0 for k in RECORD_KINDS}
        for r in self.records:
            out[r.kind] = out.get(r.kind, 0) + 1
        return out


@dataclass(frozen=True)
class EmbeddingsStageResult:
    """Returned by `persist_embeddings`. The shape matches the phase
    marker payload one-to-one so the runner can pass it straight
    through to `_dump`.
    """
    calls: int
    counts: dict[str, int]
    model: str
    dim: int
    store_path: str
    batch_size: int = DEFAULT_BATCH_SIZE
    edges_count: int = 0
    dead_end_anchors: dict[str, int] = field(default_factory=dict)
    entity_alias_drift_count: int = 0
    # The entities whose rows were written and copied into the vault with
    # their file's (embedded, and owned by one file); what the app may
    # offer as searchable there.
    vault_entities: list[str] = field(default_factory=list)


def _entities_from_groups(groups: list) -> "EntitiesOutput":
    """The entities a grouping-only run shows in its tree (one per
    canonical id), as records with no LLM description."""
    from engine.phases.entities import _slugify
    from engine.schema import EntitiesOutput, EntityRecord

    out: dict[str, EntityRecord] = {}
    for g in groups:
        cid = _slugify(g.canonical_name)
        if cid and cid not in out:
            out[cid] = EntityRecord(
                canonical_id=cid,
                canonical_name=g.canonical_name,
                entity_type=g.entity_type,
                # Grouping counts the name itself among its aliases.
                aliases=sorted(a for a in g.aliases
                               if a.casefold() != g.canonical_name.casefold()),
                mention_count=g.mention_count,
                topics=sorted(g.topics),
                evidence_fact_refs=list(g.evidence_fact_refs),
            )
    return EntitiesOutput(entities=list(out.values()))


def _entity_file_id(ent, facts_by_topic, docs) -> str:
    """The file an entity's facts all quote, named as their fact rows name
    it, or "" when they quote several input files (or none). One input
    split into several documents (a journal by year) is still one file:
    its document keys share a source path, and the entity takes the
    smallest, which that input's reload and Remove clear with the rest. A
    file's entity goes into the vault with that file's rows; one spanning
    files stays with its job."""
    source_of: dict[str, str] = {}
    for d in docs or []:
        src = getattr(d, "source_path", "") or ""
        for key in (getattr(d, "file_id", "") or "", src):
            if key:
                source_of[key] = src or key
    keys: set[str] = set()
    for topic, idx in getattr(ent, "evidence_fact_refs", None) or []:
        items = (facts_by_topic or {}).get(topic) or []
        if 0 <= idx < len(items):
            ev = next((e for e in getattr(items[idx], "evidence", None) or []
                       if getattr(e, "file_path", "")), None)
            if ev is not None:
                keys.add(ev.file_path)
    sources = {source_of.get(k, k) for k in keys}
    return min(keys) if len(sources) == 1 else ""


def build_embeddings_plan(
    *,
    docs: "list[Document]",
    facts_by_topic: "dict[str, list[ExtractedItem]] | None",
    entities_output: "EntitiesOutput | None",
    patterns_by_topic: "dict[str, list[Pattern]] | None",
    insight_output: "InsightOutput | None",
    action_list: "list[Action] | None",
    extract_calls: "list[dict] | None" = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    card_chars: int,
    numbers: "dict | None" = None,
    entity_groups: "list | None" = None,
) -> EmbeddingsBatchPlan:
    """Walk upstream artifacts and materialize one StoredRecord per
    embed target. Chunks come from the RAG chunker over the ingested
    documents; every other kind is one-record-one-chunk per spec § RAG
    enhancements (no sliding-window split on stage outputs).

    Each record's `text` is the GRAPH-ENRICHED embed input — bare
    record fields plus the upstream + downstream context the prefix-
    builder assembles from a one-pass GraphView of all upstream
    artifacts (per spec § RAG enhancements). `extract_calls` are the
    per-LLM-call records the runner accumulates during extraction;
    they carry split-summaries by splitter chunk id and flow into the
    chunk-kind prefix builder.

    The graph view and the per-kind builders are deterministic given
    identical upstream artifacts, so identical input produces
    identical embed input (cache-stable).

    ``numbers`` (``item_numbers.item_numbers`` of the run's stages) puts
    each item's on-screen number in its record's ``extra``. Metadata
    only: neither the embed text nor the display text carries it.

    ``entity_groups`` is the entity grouping a file job ran when it ran no
    entity summaries (``entities_output`` None): its entities still get
    rows, so the vault can search what the file's Entities tree shows.
    Only those rows see them: every other kind's text stays as it was.
    """
    view = build_graph_view(
        docs=docs,
        facts_by_topic=facts_by_topic,
        entities_output=entities_output,
        patterns_by_topic=patterns_by_topic,
        insight_output=insight_output,
        action_list=action_list,
        extract_calls=extract_calls,
    )

    records: list[StoredRecord] = []

    # Doc-date lookup the per-fact stamp consults. Each doc is keyed
    # by BOTH `file_id` and `source_path` — fact evidence carries
    # `file_path = doc.file_id or doc.source_path` (see
    # `content_extractor.py` ~1067), so a lookup keyed only on
    # `source_path` would miss every fact in the common case where
    # `file_id != source_path` (directory ingests, segmented
    # Day-One bundles).
    doc_date_lookup: dict[str, str] = {}
    for d in view.docs:
        date = d.date or ""
        if not date:
            continue
        if d.file_id:
            doc_date_lookup[d.file_id] = date
        if d.source_path:
            doc_date_lookup.setdefault(d.source_path, date)

    # One document record per ingested source file. ``docs_by_file_id``
    # is keyed by ``file_id`` (segmented sub-docs of one file collapse to
    # a single entry), so this is one record per file the user can name —
    # the record kind that answers "what files do I have?" /
    # "tell me about file X". Emitted before chunks to match RECORD_KINDS
    # order; chunk↔document edges (built in build_edges) link the two.
    for file_id in sorted(view.docs_by_file_id.keys()):
        doc = view.docs_by_file_id[file_id]
        txt = build_document_text(doc, view, card_chars)
        if not txt.strip():
            continue
        records.append(StoredRecord(
            kind="document",
            record_id=file_id,
            text=txt,
            display_text=build_document_display(doc, view, card_chars),
            file_id=file_id,
            source_ref=doc.source_path,
            extra={
                "file_date": doc.date or "",
                "chunk_count": len(view.rag_chunks_by_file_id.get(file_id, [])),
            },
        ))

    for ch in view.chunks:
        # `extra` carries the per-record metadata the embeddings stage
        # records but the dispatcher reads later — chunk length for the
        # UI's source-span highlight, file_date for the chatbot's
        # recency ranking when no semantic query is given. Old
        # embeddings without these keys fall back to the dispatcher's
        # secondary ordering (record_id) and the UI's paragraph-length
        # approximation.
        records.append(StoredRecord(
            kind="chunk",
            record_id=f"{ch.file_id}@{ch.char_offset}",
            text=build_chunk_text(ch, view),
            display_text=build_chunk_display(ch),
            file_id=ch.file_id,
            source_ref=ch.source_path,
            section_path=" › ".join(ch.section_path),
            char_offset=ch.char_offset,
            extra={"chunk_len": len(ch.text), "file_date": ch.date},
        ))

    if facts_by_topic:
        # Cross-category fact dedup: a fact in N topics today produces
        # N (topic, idx) keys (same ExtractedItem fanned across topic
        # buckets in runner._facts_by_topic). Emit ONE record per unique
        # fact at the canonical (topic, idx) the graph view picked; the
        # non-canonical aliases are skipped here, while their references
        # in upstream stages (patterns, entities) still resolve through
        # the canonical map. Human invariant 4: no neighbor edge may
        # point at a category-copy of the source fact — structurally
        # upheld by the canonical projection in `build_edges`.
        for topic in sorted(facts_by_topic.keys()):
            for i, fact in enumerate(facts_by_topic[topic]):
                if view.canonical_fact_key(topic, i) != (topic, i):
                    continue  # alias of an earlier canonical; skip.
                txt = build_fact_text(topic, i, fact, view)
                if not txt.strip():
                    continue
                # Pin the fact's recency to the most recent source
                # doc's date. Facts split out of a multi-year journal
                # otherwise have no per-record date for the dispatcher
                # to sort on. Multiple evidence spans → keep the latest
                # ISO string (lexicographic compare works for ISO dates).
                # A fact is file-scoped — its evidence quotes one source
                # file. Stamp that file_id so the `source` filter reaches
                # facts directly (facts from file X), and pin recency to
                # the most recent source doc's date (facts split out of a
                # multi-year journal otherwise have no per-record date for
                # the dispatcher to sort on; latest ISO string wins).
                fact_date = ""
                fact_file_id = ""
                for ev in getattr(fact, "evidence", None) or []:
                    fp = getattr(ev, "file_path", "") or ""
                    if fp and not fact_file_id:
                        fact_file_id = fp
                    d = doc_date_lookup.get(fp, "")
                    if d and d > fact_date:
                        fact_date = d
                extra = {
                    "item_type": getattr(fact, "item_type", ""),
                    "file_date": fact_date,
                }
                # The fact's own identity, for the UI to find the cited
                # fact on its page. `i` indexes this sorted list, while
                # the page renders facts/<topic>.jsonl in the order the
                # extraction calls returned, so an index can name a
                # different row there; the fact_id cannot.
                fact_id = getattr(fact, "fact_id", None)
                if fact_id:
                    extra["fact_id"] = fact_id
                records.append(StoredRecord(
                    kind="fact",
                    record_id=f"{topic}:{i}",
                    text=txt,
                    display_text=build_fact_display(fact, view),
                    file_id=fact_file_id,
                    topic=topic,
                    extra=extra,
                ))

    entity_view = view
    if entities_output is None and entity_groups:
        entities_output = _entities_from_groups(entity_groups)
        entity_view = build_graph_view(
            docs=docs,
            facts_by_topic=facts_by_topic,
            entities_output=entities_output,
            patterns_by_topic=patterns_by_topic,
            insight_output=insight_output,
            action_list=action_list,
            extract_calls=extract_calls,
        )
    if entities_output is not None:
        for ent in entities_output.entities:
            txt = build_entity_text(ent, entity_view)
            if not txt.strip():
                continue
            # `mention_count` is the salience signal the dispatcher
            # uses when ordering filter-only entity lookups. Falls back
            # to the evidence-fact-refs length when an upstream entity
            # didn't carry the count explicitly (older fixtures /
            # synthetic test entities).
            mention_count = (
                int(getattr(ent, "mention_count", 0) or 0)
                or len(getattr(ent, "evidence_fact_refs", []) or [])
            )
            records.append(StoredRecord(
                kind="entity",
                record_id=ent.canonical_id,
                text=txt,
                display_text=build_entity_display(ent),
                file_id=_entity_file_id(ent, facts_by_topic, docs),
                extra={
                    "entity_type": ent.entity_type,
                    "role": ent.role,
                    "mention_count": mention_count,
                },
            ))

    # Patterns, insights and actions carry their id the same way facts do:
    # a citation scrolls to it, and `i` counts this list, not the page's.
    if patterns_by_topic:
        for topic in sorted(patterns_by_topic.keys()):
            for i, pat in enumerate(patterns_by_topic[topic]):
                txt = build_pattern_text(topic, i, pat, view)
                if not txt.strip():
                    continue
                extra = {
                    "kind": pat.kind or "",
                    "mention_count": len(
                        getattr(pat, "source_facts", []) or []
                    ),
                }
                if pat.id:
                    extra["pattern_id"] = pat.id
                records.append(StoredRecord(
                    kind="pattern",
                    record_id=f"{topic}:{i}",
                    text=txt,
                    display_text=build_pattern_display(pat),
                    topic=topic,
                    extra=extra,
                ))

    if insight_output is not None:
        for scope, items in (
            ("cross_domain", insight_output.cross_domain),
            ("critical", insight_output.critical),
        ):
            for i, ins in enumerate(items):
                txt = build_insight_text(scope, i, ins, view)
                if not txt.strip():
                    continue
                extra = {"scope": scope, "kind": ins.kind or ""}
                if ins.id:
                    extra["insight_id"] = ins.id
                records.append(StoredRecord(
                    kind="insight",
                    record_id=f"{scope}:{i}",
                    text=txt,
                    display_text=build_insight_display(ins),
                    extra=extra,
                ))

    if action_list:
        for i, act in enumerate(action_list):
            txt = build_action_text(i, act, view)
            if not txt.strip():
                continue
            extra = {"kind": act.kind or "", "horizon": act.horizon}
            if act.id:
                extra["action_id"] = act.id
            records.append(StoredRecord(
                kind="action",
                record_id=str(i),
                text=txt,
                display_text=build_action_display(act, view),
                extra=extra,
            ))

    if numbers:
        pages = fact_pages(numbers)
        for r in records:
            key = record_number_key(r)
            n = numbers.get(key)
            if n is not None:
                r.extra["number"] = n
            if key and r.kind == "fact" and key[2] in pages:
                r.extra["numbers"] = dict(pages[key[2]])

    edges = build_edges(view)
    dead_ends = count_dead_end_anchors(edges, view)

    return EmbeddingsBatchPlan(
        records=records,
        batch_size=batch_size,
        edges=edges,
        dead_end_anchors=dead_ends,
        entity_alias_drift=list(view.entity_alias_drift),
    )


# ═══ Runner segment (the stage's slice of a full pipeline run) ═══

def _chunks_expected(run_dir: Path) -> bool:
    from engine.phases.ingestion import _ingestion_marker_documents
    """Whether the embeddings stage should produce chunk-kind records
    for this run dir.

    Union of two signals so the gate neither regresses nor keeps the
    #562 blind spot:
      * the resume-DURABLE ingestion marker lists ≥1 content-bearing
        document — catches legacy / snapshotless / split-multi-source
        dirs (no `documents/*.md`), the #562 fix; and
      * a `documents/*.md` snapshot exists — the original #520 signal,
        preserved so a dir that has the snapshot but (e.g.) a
        truncated / absent ingestion marker is still not whitelisted.
    Either signal ⇒ a chunkless store is incomplete, not "done"."""
    if any(int(d.get("content_len", 0)) > 0
           for d in _ingestion_marker_documents(run_dir)):
        return True
    docs_dir = run_dir / "stages" / "00-ingestion" / "documents"
    return docs_dir.is_dir() and any(docs_dir.glob("*.md"))


def embed_dispatch_hook(ctx):
    """The phase's ``on_embed_dispatch`` control hook for a run: prices
    the embeddings stage at the batches it will send once the record
    cache has answered what it can (none on an unchanged reload)."""
    def _dispatch(n_batches: int) -> None:
        if ctx.progress_tracker is not None:
            ctx.progress_tracker.plan_calls_left(STAGE_NAME, n_batches)
            ctx.emit()
    return _dispatch


def embeddings_stage_hooks(ctx, result_holder: dict) -> dict:
    """Root persistence for the embeddings boundary of the one Job.run:
    stale-store idempotency drop + collective progress at plan time,
    store writes + marker at the boundary (``result_holder["res"]``
    receives the EmbeddingsStageResult for the runner's wind-down).
    Phase logic — plan derivation (extract_calls enrichment included)
    and the chunkless refusal — is IN EmbeddingsPhase."""
    _embed_store_path = ctx.run_dir / "stages" / "08-embeddings" / "vectors.db"

    def _embed_planned(plan) -> None:
        ctx.log_stage(STAGE_NAME)
        ctx.log_write(
            f"  embedding plan: {len(plan.records)} records "
            f"({plan.counts_by_kind()}) "
            f"→ {plan.num_calls} batched embed call(s)"
        )
        # ONE collective progress unit (#581) — the real batch-call
        # count would balloon the bar's denominator; the end-of-run
        # mark_stage_finished sweep restores the real count. The time
        # remaining prices the batches actually sent (on_embed_dispatch),
        # timed from the run's own embeddings model.
        if ctx.progress_tracker is not None:
            ctx.progress_tracker.register_stage(
                STAGE_NAME,
                ctx.extras.get("stage_model_map", {}).get(
                    STAGE_NAME, TINFOIL_NOMIC_MODEL_ID),
                1)
        ctx.emit()
        # The phase writes the COMPLETE plan and VectorStore.add is
        # INSERT-only — drop any stale store so each pass is idempotent.
        if _embed_store_path.exists():
            _embed_store_path.unlink()
            ctx.log_write(
                "  cleared stale vectors.db — re-embedding the full plan")

    def _embed_done(out_state: dict) -> None:
        if out_state.get("embed_refused"):
            return  # terminal-failed close-out happens at the root
        docs = out_state.get("all_docs", [])
        src_by_id = {d.file_id: d.source_path for d in docs
                     if getattr(d, "source_path", "")}
        res = persist_embeddings(
            out_state["embed_plan"], out_state["pairs"],
            _embed_store_path, src_by_id=src_by_id, mode=ctx.mode,
        )
        result_holder["res"] = res
        ctx.log_write(
            f"  {res.calls} embedding call(s) completed → "
            f"{_embed_store_path.relative_to(ctx.run_dir)}"
        )
        log_embed_adjustments(out_state, ctx.log_write)
        ctx.record_embeddings_result(out_state["embed_not_embedded"])
        ctx.emit()
        ctx.dump("stages/08-embeddings/phase_1_marker.json", {
            "calls": res.calls,
            "counts": res.counts,
            "model": res.model,
            "dim": res.dim,
            "store_path": str(_embed_store_path.relative_to(ctx.run_dir)),
            "batch_size": res.batch_size,
            "not_embedded": out_state["embed_not_embedded"],
            "vault_entities": res.vault_entities,
        })

    from kernel.enums import PhaseName as _PhaseName
    return {
        "chunks_expected": _chunks_expected(ctx.run_dir),
        "on_embed_planned": _embed_planned,
        "on_embed_dispatch": embed_dispatch_hook(ctx),
        "on_stage_done": {_PhaseName.EMBEDDINGS: _embed_done},
    }
