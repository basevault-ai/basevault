"""Ingestion splitter phase on the kernel.

INGESTION_SPLITTER does NO LLM call. Per spec § Pipeline Stages it is
the deterministic final phase of the INGESTION stage (post-#1118 the
kernel maps it there — splits must exist before extraction so chunks
can nest inside them and embeddings can run first): chunk the ingested
documents to the per-call token budget and pack small consecutive
entries into batched units. Reuses ``splitter.split_documents`` /
``carve_first_batch`` VERBATIM; the relocation changes none of the
chunking logic. Emits the prepared ``list[Document]`` for
``ExtractionPhase``.
"""
from __future__ import annotations

from typing import override

from kernel.abstractions import Job, LlmCall, Phase, PhaseResult
from kernel.enums import PhaseName
from kernel.execution_env import BoundExecutionEnv

from engine.phases.splitter import carve_first_batch, split_documents
from engine.phases.stage_run import fire_stage_done


# Re-split hysteresis (spec § Rebalance splits): a merged dirty region is
# only re-split into fresh budget-sized splits when it exceeds the budget
# by this factor. Below it, the region stays ONE split — a split that grew
# a little past the limit isn't re-split until it hits LIMIT*FACTOR.
_RESPLIT_FACTOR = 1.5


def _stamp_inner_file_starts(docs: list, all_docs: list) -> None:
    """Stamp each split's ``metadata["inner_file_starts"]`` — the relative
    offsets where bundled inner files begin — computed ONCE here from the zip
    parent's authoritative ``inner_boundaries`` (looked up by ``file_id`` so it
    works for every split-construction path: standard, carried, re-split dirty
    region). This recorded field is what the Stage-0 marker persists and what
    timeprop reads to place its ``<BASEVAULT FILE>`` reset markers; timeprop
    never re-derives boundaries from content. No key is added for ordinary
    (non-zip) splits."""
    from engine.incremental import inner_file_starts

    parents: dict = {}
    for p in all_docs or []:
        parents.setdefault(p.file_id or p.id, p)
    for d in docs:
        parent = parents.get(d.file_id or d.id)
        ib = ((parent.metadata.get("inner_boundaries") if parent else None)
              or d.metadata.get("inner_boundaries"))
        starts = inner_file_starts(d.content or "", d.origin_char, ib)
        if starts:
            d.metadata["inner_file_starts"] = starts


class IngestionSplitterPhase(Phase):
    def __init__(self, job: Job):
        super().__init__(job)
        self._data: dict = {}

    @override
    def name(self) -> PhaseName:
        return PhaseName.INGESTION_SPLITTER

    @override
    def init_from_memory(self, input: PhaseResult) -> bool:
        self._data = dict(input.data)
        return True

    @override
    def init_from_disk(self) -> None:
        raise NotImplementedError("IngestionSplitterPhase always inits from memory")

    @override
    def validate(self, payload):  # no LLM call
        return None

    @override
    def halve_llm_call(self, call: LlmCall) -> list[LlmCall]:
        raise NotImplementedError("splitter does no LLM call")

    @override
    def sample_llm_call(self, call: LlmCall) -> LlmCall | None:
        raise NotImplementedError("splitter does no LLM call")

    @override
    def checkpoint(self) -> None:
        pass

    @override
    def run_main(self, execution_env: BoundExecutionEnv | None) -> PhaseResult:
        out_state = compute_stage0(self._data)
        fire_stage_done(self._data, PhaseName.INGESTION_SPLITTER, out_state)
        return PhaseResult(out_state)


def compute_stage0(state: dict) -> dict:
    from engine.incremental import (
        CLEAN,
        DIRTY,
        chunks_for_split,
        classify_chunks,
        classify_prior_splits,
        diff_documents,
    )
    from engine.schema import Document

    all_docs = state["all_docs"]
    budget = state["budget_tokens"]
    combine_small = state.get("combine_small", True)
    carve_first = state.get("carve_first", True)

    # Deterministic document diff vs the previous successful version
    # (spec § Incremental Updates: the splitter owns the TEXT-level
    # diff; facts are the extraction preflight's business). prior_state is
    # resolved by the driver from each file's canonical vault dir;
    # empty on first import → everything NEW.
    prior = state.get("prior_state") or {}
    documents_diff = diff_documents(all_docs, prior.get("doc_sha", {}))

    def _fid(d) -> str:
        return d.file_id or d.id

    def _carried_doc(src_doc, sid: str, start: int, length: int):
        """A carried split as a Document: PRIOR id (split identity
        survives the rebalance), new-coordinate origin."""
        return Document(
            id=sid, source_path=src_doc.source_path,
            source_type=src_doc.source_type,
            content=src_doc.content[start:start + length],
            title=src_doc.title, date=src_doc.date,
            origin_char=src_doc.origin_char + start,
            file_id=_fid(src_doc),
            metadata={"split_of": _fid(src_doc), "carried": True},
        )

    # ── Split-level rebalance for changed documents (spec:
    # "Rebalance splits"). A DIRTY single-Document file with a prior
    # split layout gets the carried/dirty treatment; everything else
    # (NEW docs, multi-Document fids, no prior layout) takes the
    # standard splitter path.
    by_fid: dict[str, list] = {}
    for d in all_docs:
        by_fid.setdefault(_fid(d), []).append(d)

    rebalanced: dict[str, list] = {}   # fid → ordered split Documents
    splits_diff: dict[str, str] = {}   # split_id → clean | dirty
    remap: dict[str, list[dict]] = {}  # fid → carried ranges (facts)
    standard: list = []                # docs for the standard path

    # Fast-minted splits (spec § Full Ingestion dataflow): when the
    # Stage-0 marker is present, LOAD the split layout instead of
    # re-splitting. A CLEAN document's loaded splits all carry; a DIRTY
    # document re-runs the SAME per-split diff the standard path uses
    # (``classify_prior_splits``) so only the splits that actually
    # changed re-extract — the full lane must NOT coarsely dirty every
    # split of a changed file (that would re-extract carried splits and
    # defeat the incremental fact carry / revalidation).
    loaded_docs = load_splits_from_marker(state)
    if loaded_docs is not None:
        print(f"Splitter: loaded {len(loaded_docs)} split(s) from "
              f"the Stage-0 marker (fast-minted)", flush=True)
        prior_splits = prior.get("splits") or {}
        prior_ids = {s.get("id")
                     for segs in prior_splits.values() for s in segs}
        doc_paths = prior.get("doc_paths") or {}
        new_text_by_fid = {_fid(d): (d.content or "")
                           for d in state["all_docs"]}
        by_fid_loaded: dict[str, list] = {}
        for d in loaded_docs:
            by_fid_loaded.setdefault(_fid(d), []).append(d)
        for fid, docs_f in by_fid_loaded.items():
            status = documents_diff.get(fid)
            carried_ids: set[str] = set()
            if status == DIRTY:
                prior_segs = prior_splits.get(fid) or []
                old_path = doc_paths.get(fid)
                try:
                    old_text = old_path.read_text(encoding="utf-8") \
                        if old_path else None
                except OSError:
                    old_text = None
                new_text = new_text_by_fid.get(fid)
                if prior_segs and old_text is not None \
                        and new_text is not None:
                    carried, _regions = classify_prior_splits(
                        prior_segs, old_text, new_text)
                    carried_ids = {c["id"] for c in carried}
                    remap.setdefault(fid, []).extend(carried)
            for d in docs_f:
                if status == CLEAN and d.id in prior_ids:
                    clean = True
                    remap.setdefault(fid, []).append(
                        {"id": d.id, "old_start": d.origin_char,
                         "old_len": len(d.content),
                         "new_start": d.origin_char})
                else:
                    clean = d.id in carried_ids
                splits_diff[d.id] = "clean" if clean else "dirty"
        split_chunks = {d.id: chunks_for_split(d) for d in loaded_docs}
        carried_ids = {sid for sid, st in splits_diff.items()
                       if st == "clean"}
        classify_chunks(split_chunks, carried_ids,
                        prior.get("chunk_shas") or set())
        return {**state, "docs": loaded_docs,
                "documents_diff": documents_diff,
                "splits_diff": splits_diff,
                "reuse_remap": remap,
                "split_chunks": split_chunks,
                "splits_loaded_from_marker": True}

    for fid, group in by_fid.items():
        status = documents_diff.get(fid)
        prior_segs = (prior.get("splits") or {}).get(fid) or []
        if status == CLEAN and len(group) == 1 and prior_segs:
            # Identical document: carry the ENTIRE prior split layout
            # verbatim — split ids survive even splitter-logic drift.
            doc = group[0]
            outs = []
            for seg in sorted(prior_segs,
                              key=lambda x: x.get("origin_char") or 0):
                start = seg.get("origin_char")
                length = seg.get("content_len")
                sid = seg.get("id")
                if not (isinstance(start, int) and isinstance(length, int)
                        and sid):
                    outs = []
                    break
                outs.append(_carried_doc(doc, sid, start, length))
            if outs:
                rebalanced[fid] = outs
                for d in outs:
                    splits_diff[d.id] = "clean"
                remap[fid] = [{"id": d.id, "old_start": d.origin_char,
                               "old_len": len(d.content),
                               "new_start": d.origin_char}
                              for d in outs]
                continue
            standard.append(doc)
            continue
        if status == DIRTY and len(group) == 1 and prior_segs:
            doc = group[0]
            old_path = (prior.get("doc_paths") or {}).get(fid)
            try:
                old_text = old_path.read_text(encoding="utf-8") \
                    if old_path else None
            except OSError:
                old_text = None
            if old_text is None:
                standard.append(doc)
                continue
            carried, dirty_regions = classify_prior_splits(
                prior_segs, old_text, doc.content or "")
            if not carried:
                standard.append(doc)
                continue
            # A re-split dirty span RECLAIMS the id of the prior split it
            # replaces (e.g. an edited split_00 head → "split_00::head"
            # again) instead of a synthetic "region_NN": the carried
            # splits keep their ids, and each dirty span maps back to the
            # LOST prior split(s) whose old range it covers.
            carried_ids = {c["id"] for c in carried}
            carried_by_new = sorted(carried, key=lambda c: c["new_start"])
            lost = sorted(
                (s for s in prior_segs
                 if s.get("id") and s["id"] not in carried_ids
                 and isinstance(s.get("origin_char"), int)),
                key=lambda s: s["origin_char"])

            def _reclaim_id(a: int, b: int, k: int,
                            _fid=fid, _old=old_text) -> str:
                # Reclaim the id of the LOST prior split whose old range
                # this dirty region covers (e.g. an edited split_00 head →
                # "split_00::head"). Whatever the prior split was named IS
                # the name — a stale id in the prior layout is a data
                # problem to migrate, not to second-guess here.
                prev_end = 0
                for c in carried_by_new:
                    if c["new_start"] + c["old_len"] <= a:
                        prev_end = c["old_start"] + c["old_len"]
                nxt = len(_old)
                for c in carried_by_new:
                    if c["new_start"] >= b:
                        nxt = c["old_start"]
                        break
                for s in lost:
                    if prev_end <= s["origin_char"] < nxt:
                        return s["id"]
                return f"{_fid}::region_{k:02d}"

            pieces: list[tuple[int, list]] = []
            for c in carried:
                pieces.append((c["new_start"], [_carried_doc(
                    doc, c["id"], c["new_start"], c["old_len"])]))
            from engine.tokens import count_tokens
            for k, (a, b) in enumerate(dirty_regions):
                region = Document(
                    id=_reclaim_id(a, b, k),
                    source_path=doc.source_path,
                    source_type=doc.source_type,
                    content=(doc.content or "")[a:b],
                    title=doc.title, date=doc.date,
                    origin_char=doc.origin_char + a,
                    file_id=fid,
                    metadata={"split_of": fid},
                )
                # Only actually RE-SPLIT the merged dirty region when it
                # exceeds the budget by FACTOR (hysteresis, spec: "merge
                # consecutive dirty splits and re-split using new
                # boundaries"). A split that grew a little past LIMIT stays
                # ONE split until LIMIT*FACTOR — no thrashing on small edits.
                if count_tokens(region.content or "") > budget * _RESPLIT_FACTOR:
                    fresh = split_documents([region], budget_tokens=budget,
                                            combine_small=combine_small)
                else:
                    fresh = [region]
                pieces.append((a, fresh))
            outs = [d for _, part in sorted(pieces, key=lambda p: p[0])
                    for d in part]
            rebalanced[fid] = outs
            for c in carried:
                splits_diff[c["id"]] = "clean"
            for d in outs:
                splits_diff.setdefault(d.id, "dirty")
            remap[fid] = carried
            continue
        standard.extend(group)

    docs = split_documents(
        standard, budget_tokens=budget, combine_small=combine_small
    ) if standard else []
    if carve_first and docs:
        docs = carve_first_batch(docs, rest_budget=budget)
    for d in docs:
        splits_diff.setdefault(d.id, "dirty")
    for fid in sorted(rebalanced):
        docs.extend(rebalanced[fid])

    # Record where bundled inner files start in each split (zip concat),
    # authoritatively, once — timeprop reads this off the marker, never
    # from content.
    _stamp_inner_file_starts(docs, all_docs)

    # ── Chunk minting within splits (spec: each split boundary is a
    # chunk boundary — containment by construction) + clean/dirty
    # classification against the previous version's chunk hashes.
    split_chunks: dict[str, list[dict]] = {
        d.id: chunks_for_split(d) for d in docs
    }
    carried_ids = {sid for sid, st in splits_diff.items() if st == "clean"}
    classify_chunks(split_chunks, carried_ids,
                    prior.get("chunk_shas") or set())

    return {**state, "docs": docs,
            "splits_loaded_from_marker": False,
            "documents_diff": documents_diff,
            "splits_diff": splits_diff,
            "reuse_remap": remap,
            "split_chunks": split_chunks}


def split_marker_rows(docs: list, splits_diff: dict | None = None,
                      documents_diff: dict | None = None) -> list[dict]:
    """The ONE phase_3 `splits` row schema — used by both pipelines'
    marker dumps so fast and full runs persist identical artifacts."""
    sdiff = splits_diff or {}
    ddiff = documents_diff or {}
    rows = []
    for d in docs:
        rows.append({
            "id": d.id,
            "source_path": str(d.source_path),
            "source_type": getattr(d.source_type, "value", d.source_type),
            "content_len": len(d.content or ""),
            "title": d.title,
            "date": d.date,
            "origin_char": d.origin_char,
            "split_of": d.metadata.get("split_of"),
            "split_first50": d.metadata.get("split_first50"),
            "split_last50": d.metadata.get("split_last50"),
            "combined_count": d.metadata.get("combined_count"),
            "combined_entry_ids": [
                e["id"] for e in (d.metadata.get("combined_entries") or [])
            ] or None,
            # Where bundled inner file(s) start within this split (zip
            # concat), stamped once by _stamp_inner_file_starts — persisted so
            # timeprop's date reset survives the fast→full marker load; None
            # for ordinary single-file splits.
            "inner_file_starts": d.metadata.get("inner_file_starts") or None,
            "clean": sdiff.get(d.id) == "clean"
                     or ddiff.get(d.file_id or d.id) == "clean",
        })
    return rows


def reuse_rollup(splits_diff: dict | None,
                 split_chunks: dict | None) -> dict:
    """Incremental-carry rollup for the phase-3 marker: how many splits
    were CARRIED verbatim vs re-split, and how many split-contained
    chunks were classified CLEAN vs dirty.

    These are the SPLITTER's classification counts (what is carryable),
    computed from ``splits_diff`` + the per-split chunk ``clean`` flags.
    Note they are NOT the fast-embed lane's actual reuse count: that lane
    re-chunks the whole file, so its embed reuse can be lower than the
    ``chunks.clean`` here whenever chunk boundaries shift under an edit.
    """
    sd = splits_diff or {}
    s_clean = sum(1 for v in sd.values() if v == "clean")
    s_dirty = sum(1 for v in sd.values() if v != "clean")
    c_clean = c_dirty = 0
    for chunks in (split_chunks or {}).values():
        for c in chunks or []:
            if c.get("clean"):
                c_clean += 1
            else:
                c_dirty += 1
    return {
        "splits": {"clean": s_clean, "dirty": s_dirty,
                   "total": s_clean + s_dirty},
        "chunks": {"clean": c_clean, "dirty": c_dirty,
                   "total": c_clean + c_dirty},
    }


def load_splits_from_marker(state: dict) -> list | None:
    """Spec § Full Ingestion dataflow: the fast pipeline MINTS the
    splits (Stage 0 Phase 3); the full pipeline LOADS them from the
    persisted marker + document content instead of re-splitting.
    Returns None (→ deterministic fallback) when the marker is
    absent (legacy fast runs, direct-full invocations) or contains
    packed splits, whose content is not a contiguous slice of one
    parent document."""
    import json
    from dataclasses import replace
    from pathlib import Path as _P

    run_dir = state.get("run_dir")
    if not run_dir:
        return None
    marker = (_P(run_dir) / "stages" / "00-ingestion"
              / "phase_3_marker.json")
    if not marker.exists():
        return None
    try:
        segments = json.loads(marker.read_text()).get("splits") or []
    except ValueError:
        return None
    if not segments:
        return None
    if any(s.get("combined_count") for s in segments):
        return None  # packed splits: not reconstructable by slicing
    by_fid = {}
    for d in state["all_docs"]:
        by_fid[d.file_id or d.id] = d
        by_fid.setdefault(d.id, d)
    docs = []
    for s in segments:
        fid = str(s.get("id", "")).split("::")[0]
        parent = by_fid.get(fid)
        off, ln = s.get("origin_char"), s.get("content_len")
        if parent is None or off is None or ln is None:
            return None
        content = (parent.content or "")[off:off + ln]
        if len(content) != ln:
            return None  # content drifted from the marker → re-split
        docs.append(replace(
            parent, id=s["id"], content=content, origin_char=off,
            metadata={**parent.metadata,
                      "split_first50": s.get("split_first50"),
                      "split_last50": s.get("split_last50"),
                      "inner_file_starts": s.get("inner_file_starts"),
                      "stage0_date": s.get("date") or ""},
        ))
    return docs
