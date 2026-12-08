"""Extraction LLM phase on the kernel (issue #912).

The production extraction stage as a kernel ``Phase``. REUSES the
production extraction logic verbatim — ``_build_prompt`` / ``_parse_items``
/ ``_halve_doc_content`` and the ``_SYSTEM`` system prompt from
``content_extractor`` — so the migration changes only the retry / halve
ladder PLUMBING (now owned by ``BoundExecutionEnv.run`` + ``RetryPolicy``),
not the prompt or the parser.

Extraction is non-degrading: a sizing failure (cap-hit / parse-error /
timeout-with-tokens) splits the *document* into halves and re-runs each,
never sampling. The phase recovers the document a call was built from via
the kernel's per-call ``LlmCall.context`` (no side-map), and the
system/user split carries the ``_SYSTEM`` rules as a distinct system turn
(both kernel capabilities added by human in ``78366ca``).

This is the validated template the rest of the migration follows (spike
#910 / PR #911 proved L1 ladder-equivalence + L2 eval-invariant parity).
"""
from __future__ import annotations

import datetime
import re
from dataclasses import replace
from typing import override

from kernel.abstractions import Job, LlmCall, Phase, PhaseResult
from kernel.enums import LlmStatus, PhaseName
from kernel.execution_env import BoundExecutionEnv

from engine.llm_log import record_call_counts, set_call_category
from engine.phases.stage_run import fire_stage_done
from engine.phases.timeprop import _inner_file_starts

from engine.schema import EvidenceSpan, ExtractedItem
from engine.phases.extraction import (
    _build_prompt,
    _halve_doc_content,
    _item_from_dict,
    _log_info,
    _parse_items,
    _parse_verdicts,
    VERDICT_FULLY_VALID,
    VERDICT_INVALID,
    _SYSTEM,
)
from engine.schema import Document
from engine.budgets import output_room
from engine.common.repeat_guard import RepeatGuard
from engine.common.utils import strip_fences as _strip_fences
from engine.tokens import estimate_prompt_tokens


def inject_date_context(prompt: str, date: str) -> str:
    """Prefix the extraction prompt with the split's governing date
    from the timeprop stage (spec § Stage 3 inputs). Empty date →
    prompt unchanged (byte-identical to pre-timeprop, preserving LLM
    cache hits on undated corpora)."""
    if not date:
        return prompt
    return f"Date: {date}\n\n" + prompt


# A full day. Only such a timeprop date becomes a document date: given a
# month or a year there, the model writes a made-up first-of-the-period
# day into occurred_at.
_DAY = re.compile(r"\d{4}-\d{2}-\d{2}")


def _governs_whole_split(doc: Document, date: str) -> bool:
    """Whether timeprop's split-start ``date`` can stand as the date of
    ``doc``'s whole text: a real calendar day, and no boundary inside the
    split where the date resets (a batch of independent entries, or a
    bundled file that starts after the split does)."""
    if not _DAY.fullmatch(date or ""):
        return False
    try:
        datetime.date.fromisoformat(date)
    except ValueError:
        return False
    return (not doc.metadata.get("combined_entries")
            and not any(s > 0 for s in _inner_file_starts(doc)))


def dated_prompt(doc: Document, revalidation: dict | None, date: str) -> str:
    """The extraction user prompt for a split ``doc`` with timeprop's
    governing ``date``. A split with no date of its own takes ``date`` as
    its document date, the field the prompt's dating rules name, when that
    date governs the whole split. A separate ``Date:`` line beside
    ``Document date: unknown`` is ignored by the model: text before a
    split's first dated heading came back undated. Otherwise ``date`` stays
    the line. Halves of a retried split keep the line: the date may have
    moved on before the cut."""
    if not doc.date and _governs_whole_split(doc, date):
        return _build_prompt(replace(doc, date=date), revalidation)
    return inject_date_context(_build_prompt(doc, revalidation), date)


class ExtractionPhase(Phase):
    """The extraction LLM phase as a kernel ``Phase``.

    ``run_main`` builds the prompt for the whole document, fires one LLM
    call through ``execution_env.run`` (which owns the retry / halve
    ladder), and parses every leaf response into ``ExtractedItem``s.
    """

    # Set by run_main; calls are only guarded while a run is in progress.
    _env: BoundExecutionEnv | None = None
    _max_tokens_override: int | None = None
    # The run's run.log writer when the pipeline supplies one.
    _log = staticmethod(_log_info)

    def __init__(self, job: Job):
        super().__init__(job)
        self._docs: list[Document] = []
        # Explicit per-call output budget (eval runners pin one); None →
        # size each call against the model spec it is bound to.
        self._max_tokens_override: int | None = None
        self._mode = None
        self.items: list[ExtractedItem] = []

    @override
    def name(self) -> PhaseName:
        return PhaseName.EXTRACTION_LLM

    @override
    def init_from_memory(self, input: PhaseResult) -> bool:
        self._state = dict(input.data)
        # Control hook, not phase data: pop it so the non-serializable
        # callable never propagates into the output PhaseResult splats.
        self._on_split_complete = self._state.pop("on_split_complete", None)
        self._log = self._state.pop("extract_log", None) or _log_info
        self._docs = list(input.data["docs"])
        self._max_tokens_override = input.data.get("max_tokens")
        self._mode = input.data.get("mode")
        return True

    def _max_tokens_for(self, messages: list[dict], fallback: int) -> int:
        """The rest of the bound model's output window after this exact
        prompt (extraction output grows with the facts found, not with
        input size). Outside a run, `fallback`."""
        if self._max_tokens_override:
            return int(self._max_tokens_override)
        if self._env is None:
            return fallback
        return output_room(self._env.model_spec, estimate_prompt_tokens(messages))

    def _guard(self, call: LlmCall) -> LlmCall:
        """Stop `call`'s answer once it starts repeating itself
        (`RepeatGuard`); the provider reports that as a cap hit and the
        kernel halves the call."""
        if self._env is not None:
            call.stream_handler = RepeatGuard(call, self._env, self._log)
        return call

    @override
    def init_from_disk(self) -> None:
        # Crash recovery is the LLM cache's job (spike gaps report #6): a
        # cancel→restart replays every completed call from cache. The
        # phase always inits from memory.
        raise NotImplementedError("ExtractionPhase always inits from memory")

    @override
    def validate(self, payload: str | list[float]) -> LlmStatus | None:
        """Phase-specific validation — the kernel's seam for the parser.

        Mirrors ``content_extractor._make_doc_parser``: empty →
        success-empty; non-empty-unparseable → parse-error;
        clean-parse-zero-items → success-empty; otherwise OK (``None``).

        DOC-INSENSITIVE: ``_parse_items`` keeps every type+summary-valid
        item regardless of whether its span resolves in the doc, so
        validating against any doc (``self._docs[0]``) yields the same
        decision for every doc's call — which is what lets the multi-doc
        fan-out share one ``validate``. The redesigned revalidation
        completeness check does NOT live here (validate cannot see which
        split a response belongs to): ``run_main`` checks, per split,
        that every altered prior fact got a verdict, keyed by the split's
        known candidate set — the one place the mapping exists.
        """
        if not isinstance(payload, str):
            return LlmStatus.PARSE_ERROR
        if not payload.strip():
            return LlmStatus.SUCCESS_EMPTY
        ref_doc = self._docs[0]
        stripped = _strip_fences(payload)
        items, _summaries, parse_err = _parse_items(stripped, ref_doc)
        if parse_err:
            return LlmStatus.PARSE_ERROR
        if not items:
            # A pure-verdict response is legitimate ONLY when it
            # adjudicates prior facts THIS phase actually carries: every
            # verdict id must be a candidate id from the revalidation
            # payload. A hallucinated / spurious `verdicts` array on a
            # split with no candidates stays SUCCESS_EMPTY (retry path).
            # The validator is doc-insensitive, so the scope is phase-wide
            # by the carried candidate ids — the finest set available here
            # (run_main owns the per-split application).
            verdicts = _parse_verdicts(stripped)
            if verdicts and set(verdicts) <= self._revalidation_candidate_ids():
                return None
            return LlmStatus.SUCCESS_EMPTY
        return None

    def _revalidation_candidate_ids(self) -> set[str]:
        """Every prior-fact id the phase's revalidation payload carries
        (unchanged + altered, across all splits) — the id set a
        pure-verdict response is allowed to adjudicate."""
        ids: set[str] = set()
        for payload in (self._state.get("revalidation") or {}).values():
            for rec in list(payload.get("unchanged") or []) \
                    + list(payload.get("altered") or []):
                if isinstance(rec, dict) and rec.get("fact_id"):
                    ids.add(rec["fact_id"])
        return ids

    @override
    def halve_llm_call(self, call: LlmCall) -> list[LlmCall]:
        """Sizing-failure recovery: split the document, not the prompt.

        Recovers the document this call was built from via
        ``call.context`` (the kernel's per-call work-item handle), halves
        its CONTENT at a paragraph/sentence boundary (the production
        ``_halve_doc_content``), rebuilds a prompt for each half, and
        returns two child calls (each carrying its half-doc as context).
        Returns ``[]`` when the content is below the halving floor — the
        kernel reads ``[]`` as "division not possible, stop".
        """
        doc: Document | None = call.context
        if doc is None:
            return []
        pieces = _halve_doc_content(doc.content)
        if pieces is None:
            return []
        left_text, right_text, _split = pieces
        # Halving splits the CONTENT, not the split identity. Each half
        # is RE-TRIAGED (the classification is split-invariant): its
        # revalidation payload is the parent's, restricted to the facts
        # whose text landed in that half and re-marked against the old
        # window. Verdict application stays parent-level in run_main
        # (both halves share doc.id), so a fact is adjudicated by the
        # half that shows it.
        date = ((self._state.get("timeprop") or {})
                .get(doc.id) or {}).get("date") or ""
        parent = (self._state.get("revalidation") or {}).get(doc.id)
        children: list[LlmCall] = []
        for sub_doc, half_text in (
            (replace(doc, content=left_text), left_text),
            (replace(doc, content=right_text), right_text),
        ):
            sub = self._subpayload(parent, half_text) if parent else None
            messages = [
                {"role": "system", "content": _SYSTEM},
                {"role": "user",
                 "content": inject_date_context(_build_prompt(sub_doc, sub), date)},
            ]
            children.append(self._guard(self.new_call(
                messages,
                self._max_tokens_for(messages, call.max_tokens),
                call,
                context=sub_doc,
            )))
        return children

    @staticmethod
    def _after_of(rec: dict) -> str | None:
        """The (new) after-text of an altered candidate's first edited
        quote — where the fact now lives in the changed text."""
        return next((q.get("after") for q in rec.get("quotes") or []
                     if q.get("status") == "edited"), None)

    def _subpayload(self, parent: dict, half_text: str) -> dict:
        """The parent split's revalidation payload restricted to ONE
        half: the prior facts whose (new) text falls in this half, and
        the half re-marked against the old window."""
        from engine.incremental import (
            changed_new_ranges, render_marked_context,
        )
        win = parent.get("old_window", "")
        unchanged = [r for r in parent.get("unchanged", [])
                     if r.get("quote") and r["quote"] in half_text]
        altered = [r for r in parent.get("altered", [])
                   if (self._after_of(r) or "") in half_text
                   and self._after_of(r)]
        return {
            "plain_content": half_text,
            "old_window": win,
            "marked_content": render_marked_context(win, half_text),
            "changed_ranges": (changed_new_ranges(win, half_text) if win
                               else [(0, len(half_text))]),
            "unchanged": unchanged,
            "altered": altered,
        }

    @override
    def sample_llm_call(self, call: LlmCall) -> LlmCall | None:
        # Extraction is non-degrading (halve, never sample). The ABC
        # requires both hooks even though a phase uses exactly one.
        raise NotImplementedError("extraction halves; it never samples")

    @staticmethod
    def _verdict_quote(v: dict) -> str | None:
        """The fresh backing quote a partially_valid verdict supplies —
        from an ``evidence`` array or a bare ``quote`` field."""
        ev = v.get("evidence")
        if isinstance(ev, list) and ev and isinstance(ev[0], dict):
            return str(ev[0].get("text") or "").strip() or None
        return str(v.get("quote") or "").strip() or None

    def _apply_verdicts(self, doc: Document, new_items: list,
                        verdicts: dict, payload: dict | None
                        ) -> tuple[list, list[str], list[str]]:
        """Apply the LLM's per-fact verdicts and dedup the new facts
        (spec § Incremental Updates). Returns ``(live, missing,
        from_removed)``:

        - UNCHANGED (SAME) prior facts: kept by default (triage already
          rewrote their offsets); the model may correct (partially
          valid) or invalidate one it now finds contradicted.
        - ALTERED prior facts: fully_valid / partially_valid keep the
          id (re-grounded to the current text); invalid → deleted; an
          altered fact with NO verdict is flagged ``missing`` and
          deleted (fail closed).
        - NEW facts: kept only when their quote OVERLAPS a changed
          region — a fact grounded purely in unchanged text is a
          re-derivation of a kept fact and is dropped. A new fact quoting
          text the diff removed is dropped too; its quote is returned in
          ``from_removed``.

        A deleted fact is simply not returned: it is not written, and
        nothing downstream sees it."""
        if not payload:
            return list(new_items), [], []
        content = doc.content or ""
        origin = doc.origin_char or 0
        fid = doc.file_id or doc.id
        live: list = []
        missing: list[str] = []

        def _ground(item, quote):
            idx = content.find(quote) if quote else -1
            item.evidence = [EvidenceSpan(
                text=quote or "", source_ref="", file_path=fid,
                file_offset=(origin + idx) if idx != -1 else None,
                file_length=len(quote or ""), approximate=(idx == -1))]
            return item

        def _keep(it, lineage):
            it.lineage = lineage
            live.append(it)
            return it

        def _partial(obj, v, lineage):
            it = _item_from_dict(obj)
            if v.get("summary"):
                it.summary = str(v["summary"]).strip() or it.summary
            if "occurred_at" in v:
                it.occurred_at = v.get("occurred_at")
            q = self._verdict_quote(v)
            if q:
                _ground(it, q)
            _keep(it, lineage)

        for rec in payload.get("unchanged", []):
            v = verdicts.get(rec["fact_id"])
            obj = rec["record"]
            if v is None or v["verdict"] == VERDICT_FULLY_VALID:
                _keep(_item_from_dict(obj), "same")
            elif v["verdict"] != VERDICT_INVALID:
                _partial(obj, v, "same")

        for rec in payload.get("altered", []):
            v = verdicts.get(rec["fact_id"])
            obj = rec["record"]
            after = self._after_of(rec)
            if v is None:
                # FAIL CLOSED: the prompt REQUIRES a verdict for every
                # altered fact (evidence changed). An omitted verdict must
                # NOT keep the fact live with its now-stale summary against
                # the changed quote — delete it and flag it. (The
                # completeness re-fire is a later refinement; keeping it
                # live by omission is the unsafe state.)
                missing.append(rec["fact_id"])
            elif v["verdict"] == VERDICT_INVALID:
                pass  # no longer supported: deleted
            elif v["verdict"] == VERDICT_FULLY_VALID:
                _keep(_ground(_item_from_dict(obj), after), "altered")
            else:
                _partial(obj, v, "altered")

        kept_new, from_removed = self._dedup_new(
            new_items, payload.get("changed_ranges") or [], content,
            payload.get("old_window") or "")
        for it in kept_new:
            _keep(it, "new")
        return live, missing, from_removed

    def _dedup_new(self, items: list, changed_ranges: list, content: str,
                   old_window: str = "") -> tuple[list, list[str]]:
        """Keep a new fact only if one of its quotes OVERLAPS a changed
        region (inserted / edited text; a split with no old match is one
        region). A fact grounded entirely in unchanged text re-derives a
        fact we already keep → dropped, so with no changed region (the
        edit only removed text) no located quote is new. A fact with a
        quote not in the new text but found in ``old_window`` overlapping
        text the diff removed (DELETED, or the OLD side of an edit) →
        dropped, that quote returned second. A fact with any other
        unlocatable quote is kept (never silently dropped)."""
        from engine.incremental import removed_old_ranges
        removed = removed_old_ranges(old_window, content) if old_window else []
        out: list = []
        from_removed: list[str] = []
        for it in items:
            gone = None
            keep = not it.evidence
            for quote in (ev.text or "" for ev in it.evidence):
                idx = content.find(quote) if quote else -1
                if idx == -1:
                    at = old_window.find(quote) if quote and removed else -1
                    if at != -1 and any(at < b and a < at + len(quote)
                                        for a, b in removed):
                        gone = quote
                        break
                    keep = True
                elif any(idx < ce and cs < idx + len(quote)
                         for cs, ce in changed_ranges):
                    keep = True
            if gone is not None:
                from_removed.append(gone)
            elif keep:
                out.append(it)
        return out, from_removed

    @override
    def checkpoint(self) -> None:
        # No-op: resumability comes from the LLM cache (spike gaps report
        # #6), not a per-phase disk checkpoint.
        pass

    @override
    def run_main(self, execution_env: BoundExecutionEnv | None) -> PhaseResult:
        assert execution_env is not None
        self._env = execution_env
        # Each doc is an INDEPENDENT call-chain (its own halve tree) — fan
        # them all out via run_all so the kernel scheduler runs them
        # concurrently (the legacy single-pool-across-all-splits behavior).
        # Docs with no content contribute no items and no call.
        docs = [d for d in self._docs if d.content]
        if not docs:
            # Preserve the preflight's carried facts/records — an
            # all-clean re-ingest has NO dirty splits but its carried
            # items must still reach completion's facts_by_topic.
            out_state = {**self._state,
                         "items": list(self._state.get("items") or []),
                         "extract_calls": list(
                             self._state.get("extract_calls") or [])}
            fire_stage_done(self._state, PhaseName.EXTRACTION_LLM, out_state)
            return PhaseResult(out_state)

        # Spec § Stage 3: extraction consumes the timeprop marker — each
        # split's governing date (when present) is injected as context so
        # fact timestamps resolve even when the split lacks absolute dates.
        # In-split evidence outranks injected context by construction (the
        # model reads the text itself).
        timeprop = self._state.get("timeprop") or {}
        # Per-split revalidation payload (preflight triage): marked
        # context + the split's UNCHANGED / ALTERED prior facts for a
        # verdict. Absent for a split with no prior facts (normal
        # new-text extraction).
        reval = self._state.get("revalidation") or {}

        def _user_prompt(doc):
            date = (timeprop.get(doc.id) or {}).get("date") or ""
            return dated_prompt(doc, reval.get(doc.id), date)

        calls = []
        for doc in docs:
            messages = [
                {"role": "system", "content": _SYSTEM},
                {"role": "user", "content": _user_prompt(doc)},
            ]
            call = self.new_call(
                messages,
                self._max_tokens_for(messages, 1),
                None,
                context=doc,
            )
            # Per-call category column = the split name (doc.id, e.g.
            # "<file>::split_03"), matching legacy extract_items so the
            # run-details modal labels each extraction call by its split.
            set_call_category(execution_env, call, doc.id)
            calls.append(self._guard(call))

        on_split_complete = self._on_split_complete

        # Both consumers (the stream callback, on an executor thread, and
        # the state assembly below) share ONE parse per split. A new fact
        # gets its id at that parse, so the jsonl line and every later
        # stage (embeddings included) carry the same id.
        import threading
        from uuid import uuid4

        from engine.common.dates import now_iso_z
        parse_lock = threading.Lock()
        parsed_by_doc: dict = {}

        def _parse_doc(doc, responses):
            with parse_lock:
                if doc.id not in parsed_by_doc:
                    parsed_by_doc[doc.id] = _parse_doc_once(doc, responses)
                return parsed_by_doc[doc.id]

        def _parse_doc_once(doc, responses):
            new_items: list[ExtractedItem] = []
            verdicts: dict = {}
            doc_summaries: dict = {}
            for response in responses:
                payload = response.payload
                if not payload or not isinstance(payload, str):
                    continue
                stripped = _strip_fences(payload)
                parsed, summaries, _parse_err = _parse_items(stripped, doc)
                new_items.extend(parsed)
                verdicts.update(_parse_verdicts(stripped))
                if summaries:
                    doc_summaries.update(summaries)
            for it in new_items:
                if it.fact_id is None:
                    it.fact_id = f"fact-{uuid4().hex[:12]}"
                    it.extracted_at = now_iso_z()
            # Verdicts apply at parse time so BOTH consumers (stream
            # persistence and state assembly) see the same facts.
            live, missing, from_removed = self._apply_verdicts(
                doc, new_items, verdicts, reval.get(doc.id))
            return live, missing, from_removed, doc_summaries, verdicts

        # STREAM persistence per split: fire each doc's call-chain, then attach
        # a done-callback that parses + persists THAT doc as soon as it
        # resolves — so facts / entity mentions land on disk live (the run-tree
        # populates mid-stage) instead of in a burst after the whole stage.
        # A Future done-callback that raised would be swallowed by the stdlib
        # and orphan the run, so the callback never lets an exception escape;
        # the phase waits for it before returning (below). Ordered item
        # collection happens below off the blocking results (results, not
        # callback state, avoids the set_result-notifies-before-callbacks
        # race).
        def _stream_persist(doc, fut, done):
            try:
                if on_split_complete is None:
                    return
                live, _missing, _removed, doc_summaries, _v = _parse_doc(
                    doc, fut.result())
                on_split_complete(doc, live, doc_summaries)
            except Exception:
                pass
            finally:
                done.set()

        futures = [execution_env.run(c) for c in calls]
        persisted = [threading.Event() for _ in futures]
        for doc, fut, done in zip(docs, futures, persisted):
            fut.add_done_callback(
                lambda f, d=doc, e=done: _stream_persist(d, f, e)
            )

        # Block for all leaves, in input order, and assemble the return items
        # + the per-call records (phase logic: what each call saw and
        # produced — chunk id, source file, offsets, counts, and the
        # per-split summaries downstream enrichment joins on).
        results = [fut.result() for fut in futures]
        # Start from the preflight's CARRIED items — fresh extraction
        # appends, never replaces (carried facts must survive into
        # completion's facts_by_topic or they reach the vault but
        # vanish from entities/patterns/insights).
        items: list[ExtractedItem] = list(self._state.get("items") or [])
        # Start from the carried records (the preflight carry seeds the
        # previous version's per-call records for clean documents — the
        # split summaries riding them feed the embeddings enrichment).
        extract_calls: list[dict] = list(self._state.get("extract_calls") or [])
        # Per-run revalidation verdict tally (same / edited prior facts →
        # valid / partial / invalid), folded into the phase-1 marker.
        reval_counts = {"same": {"valid": 0, "partial": 0, "invalid": 0},
                        "edited": {"valid": 0, "partial": 0, "invalid": 0}}

        def _verdict_bucket(v):
            if v is None or v.get("verdict") == VERDICT_FULLY_VALID:
                return "valid"
            if v.get("verdict") == VERDICT_INVALID:
                return "invalid"
            return "partial"

        for call, doc, responses in zip(calls, docs, results):
            live, missing, from_removed, doc_summaries, verdicts = _parse_doc(
                doc, responses)
            for quote in from_removed:
                self._log(f"  [revalidation] split {doc.id}: new fact "
                          f"quoting removed text dropped: {quote[:80]!r}")
            payload = reval.get(doc.id)
            if payload:
                for rec in payload.get("unchanged", []):
                    reval_counts["same"][
                        _verdict_bucket(verdicts.get(rec["fact_id"]))] += 1
                for rec in payload.get("altered", []):
                    reval_counts["edited"][
                        _verdict_bucket(verdicts.get(rec["fact_id"]))] += 1
            if missing:
                # Fail closed — an altered fact the model left
                # unadjudicated is deleted (never kept live with a stale
                # summary). Surfaced, not silent, so a truncating model is
                # visible in the log.
                _log_info(f"  [revalidation] split {doc.id} left "
                          f"{len(missing)} altered fact(s) unadjudicated; "
                          f"deleted (fail closed)")
            items.extend(live)
            extract_calls.append({
                # The extraction unit is a SPLIT (doc.id is "<file>::split_NN")
                # — not a retrieval chunk (chunks nest inside splits). The
                # field was historically misnamed "chunk_id"; readers accept
                # both so prior-run markers still carry.
                "split_id": doc.id,
                "source_file": doc.file_id or doc.id,
                "origin_char": doc.origin_char,
                "first50": doc.metadata.get("split_first50"),
                "last50": doc.metadata.get("split_last50"),
                "n_items": len(live),
                "topics": sorted({t for it in live for t in (it.topics or [])}),
                "item_types": sorted({(it.item_type or "fact") for it in live}),
                "split_summaries": [
                    {"id": sid, "summary": text}
                    for sid, text in sorted(doc_summaries.items())
                ],
            })
            # Per-call counts event (one chunk in, N facts out), parity with
            # legacy content_extractor's record_stage_counts.
            record_call_counts(
                execution_env, call, {"chunks": 1}, {"facts": len(live)},
            )

        # A future hands its result to .result() before its done-callbacks
        # run, so a split's stream write can still be appending to its topic
        # files here. Completion reads, sorts and replaces those files as
        # soon as this phase returns: a line landing during that would be
        # lost, one landing after it left unsorted. No timeout: a write that
        # never finishes should hold the stage, not leave a short file.
        for done in persisted:
            done.wait()

        self.items = items
        out_state = {**self._state, "items": items,
                     "extract_calls": extract_calls}
        # Merge the LLM's verdict breakdown into the triage's same/edited/
        # deleted totals (set at preflight) → the phase-1 marker's
        # `revalidation` block. Absent on a fresh run (no prior facts).
        stats = dict(self._state.get("revalidation_stats") or {})
        if stats:
            stats.setdefault("same", {}).update(reval_counts["same"])
            stats.setdefault("edited", {}).update(reval_counts["edited"])
            out_state["revalidation_stats"] = stats
        fire_stage_done(self._state, PhaseName.EXTRACTION_LLM, out_state)
        return PhaseResult(out_state)
