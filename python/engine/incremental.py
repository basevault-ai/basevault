"""Incremental-update primitives (spec § Incremental Updates).

The deterministic diff layer between a run and the PREVIOUS successful
version of its files. Two consumers, cleanly layered per the spec:

- The SPLITTER (Stage 0) computes the TEXT-level diff — which documents
  (and, in later slices, which splits/chunks) are clean vs dirty —
  from the previous version's Stage-0 artifacts. It does nothing with
  facts.
- The extraction preflight (melded reuse) consumes the
  splitter's diff map plus the previous version's FACTS (a Stage-1
  prior) and carries the reusable ones forward VERBATIM — same records,
  same ids (identity is the deliverable; lore/coherence.md).

"Previous version" is the file's canonical vault dir (its last
successful state, `vault/file-<key>/stages/`) — the single source of
truth the vault topology already maintains; run dirs stay immutable
records.

Granularity ladder (spec):

- Document byte-identical → CLEAN: all splits/chunks/facts reuse
  wholesale.
- Document changed → SPLIT-level rebalance: prior splits whose exact
  text survives (found in order in the new text) carry with their ids
  and remapped offsets; the gaps between them are dirty regions,
  merged and re-split fresh. Facts whose every evidence span lies in
  carried ranges follow, offsets remapped, ids/mint-times intact.
- Within the final split set, CHUNKS are minted per split (boundaries
  never cross splits) and classified: carried split → clean; fresh
  split → dirty unless its content-hash existed before, edge chunks
  forced dirty (new boundary), and chunks adjacent to dirty chunks
  dirty too (the 64-token overlap contaminates neighbours).

Per-fact revalidation (same seams): facts of DIRTY documents
that the carry lanes reject are triaged by ``triage_dirty_facts`` —
quote still verbatim in the new text → kept deterministically with a
rewritten offset; quote gone → revalidation CANDIDATE, judged by the
extraction LLM against the new text (fresh backing quote required,
identity preserved). A fact the new text no longer supports (quote
gone, or not revalidated by the LLM) is deleted: it is not written to
the run's facts.
"""
from __future__ import annotations

import bisect
import difflib
import hashlib
import json
import re
from pathlib import Path

# Document diff statuses (the splitter marker's `documents_diff` values).
CLEAN = "clean"    # byte-identical to the previous version → full reuse
DIRTY = "dirty"    # existed before, content changed → re-extract
NEW = "new"        # no previous version → extract


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def prior_state_for_sources(paths: list[str], run_dir=None) -> dict:
    """The previous successful version of each source file, read from its
    canonical vault dir. Returns::

        {
          "doc_sha":   {file_id: sha256(document md content)},
          "doc_paths": {file_id: Path},  # the canonical md snapshots (old
                                         # text, read lazily by the
                                         # split-level diff for changed docs)
          "splits":    {file_id: [split dicts]},   # prior split layout
                                         # from the canonical splitter marker
          "facts_dirs": [Path, ...],   # canonical extraction facts dirs (03- new / 01- legacy)
          "marker_paths": [Path, ...], # canonical extraction call-marker paths
        }

    Empty maps when a source has never completed a run (first import).
    A source whose facts came from a different extraction model or
    reasoning setting than ``run_dir``'s gets no prior either: it is
    extracted again, like a first import (engine.produced_by).
    Read-only; tolerant of partially-populated canonical dirs."""
    from engine import produced_by
    from engine.vault import prior_state_dir

    current = produced_by.run_routing(run_dir)

    doc_sha: dict[str, str] = {}
    doc_paths: dict[str, Path] = {}
    segments: dict[str, list[dict]] = {}
    chunk_shas: set[str] = set()
    facts_dirs: list[Path] = []
    marker_paths: list[Path] = []
    for src in paths:
        fdir = prior_state_dir(src)
        if fdir is None or produced_by.changed(fdir, ("extract",), current):
            continue
        stages = Path(fdir) / "stages"
        docs_dir = stages / "00-ingestion" / "documents"
        if docs_dir.is_dir():
            for md in sorted(docs_dir.glob("*.md")):
                fid = md.name[:-3]  # strip ".md" — files are <file_id>.md
                try:
                    doc_sha[fid] = _sha(md.read_text(encoding="utf-8"))
                except OSError:
                    continue
                doc_paths[fid] = md
        # Prior split layout: the canonical splitter marker.
        for cand in (stages / "00-ingestion" / "phase_3_marker.json",):
            if not cand.is_file():
                continue
            try:
                data = json.loads(cand.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                break
            for seg in data.get("splits", []) or []:
                if not isinstance(seg, dict):
                    continue
                fid = seg.get("split_of") or seg.get("id") or ""
                # split_of is "<fid>" or "<fid>::split_NN" for
                # sub-splits; normalize to the owning file_id.
                fid = fid.split("::", 1)[0]
                if fid:
                    segments.setdefault(fid, []).append(seg)
            # Prior chunk content-hashes (slice-2 markers persist them;
            # absent on older markers → fresh chunks classify dirty).
            chunk_shas.update(prior_chunk_shas(data.get("chunks")))
            break
        facts = stages / "03-extraction" / "facts"
        if facts.is_dir():
            facts_dirs.append(facts)
        # Extraction call metadata (split summaries ride here) — new
        # marker name first, pre-#1119 spelling second.
        for name in ("phase_1_marker.json", "phase_2_marker.json"):
            m = stages / "03-extraction" / name
            if m.is_file():
                marker_paths.append(m)
                break
    return {"doc_sha": doc_sha, "doc_paths": doc_paths,
            "splits": segments, "chunk_shas": chunk_shas,
            "facts_dirs": facts_dirs, "marker_paths": marker_paths}


def diff_documents(all_docs: list, prior_doc_sha: dict) -> dict[str, str]:
    """Document-granularity deterministic diff: file_id → CLEAN | DIRTY |
    NEW, comparing each document's current content against the previous
    version's persisted md snapshot.

    Comparable-by-construction: the full job's documents come from
    ``_fast_documents_for_source``, which reads the persisted
    ``documents/<file_id>.md`` VERBATIM — one Document per file_id whose
    content is byte-equal to the snapshot the canonical prior hash was
    computed from (same ``_merge_documents`` output format on both
    sides). A file_id carried by MULTIPLE in-memory Documents (the
    legacy in-run ingest shape, where the merged snapshot is assembled
    with heading/offset logic) is conservatively DIRTY — never falsely
    clean, and the fast→full path never presents that shape."""
    by_fid: dict[str, list] = {}
    for d in all_docs:
        fid = d.file_id or d.id
        by_fid.setdefault(fid, []).append(d)
    out: dict[str, str] = {}
    for fid, group in by_fid.items():
        if fid not in prior_doc_sha:
            out[fid] = NEW
        elif len(group) == 1 \
                and _sha(group[0].content or "") == prior_doc_sha[fid]:
            out[fid] = CLEAN
        else:
            out[fid] = DIRTY
    return out


def no_longer_supported(obj: dict) -> bool:
    """A fact line saved, before such facts were deleted, for a fact its
    source no longer supported (``invalidated_at`` set). Older vaults
    still hold them: readers of saved facts skip them, and the carries
    and the consolidation copy leave them out of the files they write."""
    return bool(obj.get("invalidated_at"))


def _fact_fids(line: str) -> set[str]:
    """Every file_id a persisted fact line cites in its evidence."""
    try:
        obj = json.loads(line)
    except ValueError:
        return set()
    return {ev.get("file_path") for ev in (obj.get("evidence") or [])
            if isinstance(ev, dict) and ev.get("file_path")}


def carry_prior_facts(clean_fids: set[str], facts_dirs: list[Path],
                      dest_facts_dir: Path) -> dict[str, list[str]]:
    """Carry the previous version's facts for CLEAN documents into the
    run's fact buckets VERBATIM — the same records with the same ids
    (byte-level line copy; no parse-rewrite drift). A fact is carried
    only when EVERY document it cites is clean: a cross-document fact
    touching a dirty document belongs to the re-extraction, not the
    carry. Appends per topic (buckets were wiped at splitter-done);
    returns {topic: [carried lines]} — the caller ALSO materializes the
    lines as in-memory ExtractedItems, because completion builds
    facts_by_topic from state["items"], not from the buckets."""
    carried: dict[str, list[str]] = {}
    if not clean_fids:
        return carried
    dest_facts_dir.mkdir(parents=True, exist_ok=True)
    for facts_dir in facts_dirs:
        for src in sorted(facts_dir.glob("*.jsonl")):
            keep: list[str] = []
            try:
                lines = src.read_text(encoding="utf-8").splitlines()
            except OSError:
                continue
            for line in lines:
                if not line.strip():
                    continue
                fids = _fact_fids(line)
                if fids and fids <= clean_fids:
                    # Stamp per-run lineage (audit-only) without disturbing
                    # the bi-temporal identity crux (id / extracted_at /
                    # evidence preserved verbatim). Unparseable lines carry
                    # through untouched.
                    try:
                        obj = json.loads(line)
                    except ValueError:
                        keep.append(line)
                        continue
                    if no_longer_supported(obj):
                        continue
                    obj["lineage"] = "same"
                    keep.append(json.dumps(obj, ensure_ascii=False))
            if not keep:
                continue
            with (dest_facts_dir / src.name).open(
                    "a", encoding="utf-8") as f:
                f.write("".join(k + "\n" for k in keep))
            carried.setdefault(src.stem, []).extend(keep)
    return carried


def carry_prior_extract_calls(clean_fids: set[str],
                              marker_paths: list[Path],
                              carried_split_ids: set[str] | None = None,
                              ) -> list[dict]:
    """The previous version's per-call extraction records (the marker's
    ``"calls"``; split summaries ride them into the embeddings enrichment)
    for CLEAN
    documents — plus, for rebalanced documents, the calls of CARRIED
    splits (matched by the call's split id, which survives the rebalance;
    older markers persist it under the legacy "chunk_id" key)."""
    carried_split_ids = carried_split_ids or set()
    out: list[dict] = []
    for mp in marker_paths:
        try:
            data = json.loads(mp.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        for call in data.get("calls", []) or []:
            if not isinstance(call, dict):
                continue
            split_id = call.get("split_id") or call.get("chunk_id")
            if call.get("source_file") in clean_fids \
                    or split_id in carried_split_ids:
                out.append(call)
    return out


# ── Split-level rebalance (spec: "Rebalance splits") ─────────────────────────
#
# The split-level diff asks ONE question per prior split: did this split's
# exact text survive, and where did it land? That is a content-matching
# problem, not a minimal-edit-script problem, and the distinction is the
# whole performance story:
#
# - COMPLETENESS. A split can only carry if its text is an exact common
#   substring of old and new, of length equal to the split's own length. So
#   an occurrence finder guaranteed to find EVERY occurrence of EVERY prior
#   split's text cannot miss a carry — no alignment search is needed. A
#   char-level edit script was only ever a proxy for this question, and a
#   quadratic one: a full SequenceMatcher over a 10 MB journal does not
#   finish, and did the whole quadratic even when old ≈ new (which a
#   re-ingest always is).
# - SOUNDNESS. A carry is sound iff the new text at ``new_start`` is
#   byte-identical to the old text at ``old_start``, and carries are
#   monotone and non-overlapping in the new text. That is verifiable
#   DIRECTLY, so hashing only ever PROPOSES candidates — an exact
#   comparison decides every one of them. No heuristic reaches the output.
#
# So: index the new text once (linear, blocked so memory stays O(block)),
# verify candidates byte-exactly, then pick the carry set that maximizes
# carried characters subject to split order and non-overlap. Language- and
# script-agnostic throughout: the unit is the code point, never a word, a
# line, or a byte, so offsets stay Python ``str`` indices as the fact carry
# requires.

# Code points sampled to form one index key, and their spacing: the key
# spans SAMPLES * stride code points, where stride adapts to the SHORTEST
# split so every split is indexable by its own leading text.
_KEY_SAMPLES = 8
_KEY_MAX_STRIDE = 8
# Mixing constants (odd, well-distributed); the key is a 32-bit sum of
# multiplied code points. Collisions cost only a wasted exact comparison.
_KEY_MULT = (0x9E3779B1, 0x27D4EB4F, 0x165667B1, 0xD6E8FEB9,
             0x85EBCA77, 0xC2B2AE3D, 0x78BD642F, 0xA0B428DB)
# A split whose exact text recurs many times contributes at most this many
# candidate positions (nearest to where it sat before). A cap can only
# REDUCE carries, never create a false one.
_MAX_OCCURRENCES = 8
# New-text code points scanned per pass — memory stays O(block), not
# O(document), so a 40 MB journal peaks around 114 MB instead of ~900 MB.
_SCAN_BLOCK = 1 << 20


def _split_windows(prior_segments: list[dict], old_text: str
                   ) -> list[tuple[int, int, str]]:
    """The prior layout as ``(old_start, old_len, split_id)``, in old-text
    order, dropping records that are malformed or no longer in range."""
    windows: list[tuple[int, int, str]] = []
    for seg in prior_segments:
        start = seg.get("origin_char")
        length = seg.get("content_len")
        sid = seg.get("id")
        if not isinstance(start, int) or not isinstance(length, int) \
                or not sid:
            continue
        if length <= 0 or start < 0 or start + length > len(old_text):
            continue
        windows.append((start, length, sid))
    windows.sort()
    return windows


def _key_of(text: str, stride: int) -> int:
    """The index key of a window's leading text."""
    v = 0
    for j in range(_KEY_SAMPLES):
        v = (v + (ord(text[j * stride]) + 1) * _KEY_MULT[j]) & 0xFFFFFFFF
    return v


class _TextGroup:
    """All prior splits that share one exact text, and the places that
    text occurs in the new document.

    Grouping is what keeps a pathologically repetitive document linear: a
    paragraph duplicated across a thousand splits is verified ONCE per
    position, not once per split, and collection stops as soon as there
    are enough occurrences to serve every split in the group.

    Occurrences are collected greedily and NON-OVERLAPPING: two
    overlapping copies of the same text can never both be carried (carries
    may not overlap), and taking the earliest leaves the most room for the
    splits that follow — so the greedy list is not a sample, it is the
    best available assignment for identical splits."""

    __slots__ = ("text", "members", "positions", "next_allowed", "quota")

    def __init__(self, text: str, si: int):
        self.text = text
        self.members = [si]
        self.positions: list[int] = []
        self.next_allowed = 0
        self.quota = 0

    def seal(self) -> None:
        self.quota = len(self.members) + _MAX_OCCURRENCES

    @property
    def done(self) -> bool:
        return len(self.positions) >= self.quota

    def offer(self, pos: int, new_text: str) -> None:
        """Verify a candidate position EXACTLY and keep it if it lands
        clear of the last one kept."""
        if self.done or pos < self.next_allowed:
            return
        if new_text[pos:pos + len(self.text)] != self.text:
            return
        self.positions.append(pos)
        self.next_allowed = pos + len(self.text)

    def assign(self, cands: dict[int, list[int]], windows) -> None:
        """Hand each member split the occurrences nearest to where it sat
        in the old text — a re-ingest barely moves anything, so the true
        match is the near one."""
        for si in self.members:
            old_start = windows[si][0]
            k = bisect.bisect_left(self.positions, old_start)
            lo = max(0, k - _MAX_OCCURRENCES)
            near = self.positions[lo:k + _MAX_OCCURRENCES]
            if len(near) > _MAX_OCCURRENCES:
                near = sorted(near, key=lambda p: abs(p - old_start))
                near = sorted(near[:_MAX_OCCURRENCES])
            if near:
                cands[si] = near


def _grouped(windows, old_text: str) -> dict[str, _TextGroup]:
    """Prior splits grouped by their exact text (blank splits dropped)."""
    groups: dict[str, _TextGroup] = {}
    for si, (start, length, _sid) in enumerate(windows):
        text = old_text[start:start + length]
        if not text.strip():
            continue
        group = groups.get(text)
        if group is None:
            groups[text] = _TextGroup(text, si)
        else:
            group.members.append(si)
    for group in groups.values():
        group.seal()
    return groups


def _collect_by_scan(group: _TextGroup, new_text: str) -> None:
    """Fill one group's occurrences with ``str.find`` (C-level), used for
    texts shorter than one index key and as the no-numpy fallback."""
    pos = new_text.find(group.text)
    while pos != -1 and not group.done:
        group.offer(pos, new_text)
        pos = new_text.find(group.text, max(pos + 1, group.next_allowed))


def _occurrences(windows, old_text: str, new_text: str
                 ) -> dict[int, list[int]]:
    """Every place each prior split's EXACT text occurs in the new text,
    as ``{window index: [new_start, ...]}``.

    One linear pass over the new text keys each position by a hash of its
    leading code points; the prior splits' keys are looked up against it
    through a cheap 16-bit membership filter and an exact key compare.
    Every surviving position is then confirmed by a literal string
    comparison, so the hash is a filter and never a decision.
    """
    cands: dict[int, list[int]] = {}
    groups = _grouped(windows, old_text)
    n = len(new_text)
    if not groups or not n:
        return cands
    try:
        import numpy as np
    except ImportError:      # pragma: no cover — numpy is a bundled dep
        for group in groups.values():
            _collect_by_scan(group, new_text)
            group.assign(cands, windows)
        return cands

    stride = max(1, min(_KEY_MAX_STRIDE,
                        min(len(t) for t in groups) // _KEY_SAMPLES))
    keyspan = _KEY_SAMPLES * stride

    indexed: list[_TextGroup] = []
    keys: list[int] = []
    for text, group in groups.items():
        if len(text) < keyspan or n < keyspan:
            # Shorter than one index key: scan it directly (cheap, rare).
            _collect_by_scan(group, new_text)
            continue
        keys.append(_key_of(text, stride))
        indexed.append(group)
    if not keys:
        for group in groups.values():
            group.assign(cands, windows)
        return cands

    karr = np.array(keys, dtype=np.uint32)
    order = np.argsort(karr, kind="stable")
    sorted_keys = karr[order]
    member = np.zeros(1 << 16, dtype=bool)
    member[(sorted_keys & np.uint32(0xFFFF)).astype(np.int64)] = True

    base = 0
    while base < n - keyspan + 1:
        stop = min(n, base + _SCAN_BLOCK + keyspan - 1)
        cp = np.frombuffer(new_text[base:stop].encode("utf-32-le"),
                           dtype=np.uint32)
        width = cp.size - keyspan + 1
        if width <= 0:
            break
        h = (cp[0:width] + np.uint32(1)) * np.uint32(_KEY_MULT[0])
        for j in range(1, _KEY_SAMPLES):
            k = j * stride
            h += (cp[k:width + k] + np.uint32(1)) * np.uint32(_KEY_MULT[j])
        hot = np.flatnonzero(member[(h & np.uint32(0xFFFF)).astype(np.int64)])
        if hot.size:
            vals = h[hot]
            at = np.searchsorted(sorted_keys, vals)
            np.minimum(at, sorted_keys.size - 1, out=at)
            keep = np.flatnonzero(sorted_keys[at] == vals)
            hot, vals = hot[keep], vals[keep]
            lo = np.searchsorted(sorted_keys, vals, "left")
            hi = np.searchsorted(sorted_keys, vals, "right")
            for p, a, b in zip(hot.tolist(), lo.tolist(), hi.tolist()):
                for oi in order[a:b].tolist():
                    # The decision is an exact comparison, never the hash.
                    indexed[oi].offer(base + p, new_text)
        base += _SCAN_BLOCK
    for group in groups.values():
        group.assign(cands, windows)
    return cands


def _select_carried(cands: dict[int, list[int]], windows
                    ) -> list[tuple[int, int]]:
    """Choose at most one occurrence per split so the carry set is
    strictly increasing in split order and non-overlapping in the new
    text, maximizing carried CHARACTERS (the quantity the fact and chunk
    carry actually reuse). A weighted longest-increasing-subsequence over
    the candidate positions, via a max-prefix Fenwick tree — O(m log m).

    A split whose text moved out of order is not carryable alongside its
    neighbours: the selection keeps the alignment that reuses the most
    text and the rest fall to the dirty regions."""
    points = sorted({p for occ in cands.values() for p in occ}
                    | {p + windows[si][1]
                       for si, occ in cands.items() for p in occ})
    rank = {v: k + 1 for k, v in enumerate(points)}
    size = len(points)
    tree: list[tuple[int, tuple[int, int] | None]] = [(0, None)] * (size + 1)

    def update(i: int, value) -> None:
        while i <= size:
            if tree[i][0] < value[0]:
                tree[i] = value
            i += i & -i

    def query(i: int):
        best = (0, None)
        while i > 0:
            if tree[i][0] > best[0]:
                best = tree[i]
            i -= i & -i
        return best

    previous: dict[tuple[int, int], tuple[int, int] | None] = {}
    best_overall: tuple[int, tuple[int, int] | None] = (0, None)
    for si in sorted(cands):
        length = windows[si][1]
        pending = []
        for p in cands[si]:
            prior = query(bisect.bisect_right(points, p))
            score = prior[0] + length
            previous[(si, p)] = prior[1]
            pending.append((rank[p + length], (score, (si, p))))
            if score > best_overall[0]:
                best_overall = (score, (si, p))
        for i, value in pending:
            update(i, value)

    chain: list[tuple[int, int]] = []
    node = best_overall[1]
    while node is not None:
        chain.append(node)
        node = previous[node]
    chain.reverse()
    return chain


def _carried_records(chosen, windows, old_text: str, new_text: str
                     ) -> list[dict]:
    """The carry records, applying the START-BOUNDARY rule: a PURE insert
    at a split's start dirties it (a 1-char prepend makes the FIRST split
    dirty, not a contextless 1-char gap), while a replace/delete ending at
    its start does not — that edit is already absorbed by the preceding
    dirty region. In carry terms: text appeared before this split
    (``new`` gap) with nothing removed before it (no ``old`` gap).

    Also the last line of defence on soundness — a record survives only if
    the new text at its offset is byte-identical to the old."""
    carried: list[dict] = []
    prev_old_end = 0
    prev_new_end = 0
    for si, new_start in chosen:
        start, length, sid = windows[si]
        if start == prev_old_end and new_start != prev_new_end:
            continue                      # pure insert at the start boundary
        if new_text[new_start:new_start + length] \
                != old_text[start:start + length]:
            continue                      # unreachable by construction
        carried.append({"id": sid, "old_start": start, "old_len": length,
                        "new_start": new_start})
        prev_old_end = start + length
        prev_new_end = new_start + length
    return carried


def classify_prior_splits(prior_segments: list[dict], old_text: str,
                          new_text: str) -> tuple[list[dict], list[tuple[int, int]]]:
    """Deterministic SPLIT-LEVEL diff for one changed document (spec §
    Rebalance splits: "diff the old vs new document to understand which
    splits are dirty").

    A prior split is CLEAN when its exact text survives in the new
    document at a position consistent with its neighbours — it carries
    verbatim (facts + chunks) at its shifted offset. It is DIRTY when its
    text changed at all, or when a PURE insert lands on its start boundary
    (a 1-char prepend makes the FIRST split dirty, not a contextless
    1-char gap). A change never carves a sub-split gap: the whole
    containing split is dirty and re-extracted with its context.
    Consecutive dirty splits merge into one region (spec: "merge
    consecutive dirty splits and re-split using new boundaries").

    Linear in the document (see the module notes above): candidates come
    from one indexed pass over the new text and are confirmed by exact
    comparison, so a carried split's text is byte-identical at its new
    offset by construction, and carries never overlap or cross.

    Returns ``(carried, dirty_regions)``:
      carried       — [{"id", "old_start", "old_len", "new_start"}] in
                      new-text order; ``new_start - old_start`` is the
                      evidence-offset delta for the fact carry.
      dirty_regions — [(new_start, new_end)] new-text spans covering the
                      dirty splits (whole splits + inserted text), to be
                      re-split fresh by the caller.
    """
    windows = _split_windows(prior_segments, old_text)
    occurrences = _occurrences(windows, old_text, new_text)
    chosen = _select_carried(occurrences, windows) if occurrences else []
    carried = _carried_records(chosen, windows, old_text, new_text)

    carried.sort(key=lambda c: c["new_start"])
    dirty_regions: list[tuple[int, int]] = []
    pos = 0
    for c in carried:
        if c["new_start"] > pos:
            dirty_regions.append((pos, c["new_start"]))
        pos = c["new_start"] + c["old_len"]
    if pos < len(new_text):
        dirty_regions.append((pos, len(new_text)))
    dirty_regions = [(a, b) for a, b in dirty_regions
                     if new_text[a:b].strip()]
    return carried, dirty_regions


def remap_span(carried: list[dict], old_offset: int, old_length: int):
    """Map an OLD-text evidence span into new-text coordinates. Returns
    the new offset when the span lies ENTIRELY inside one carried
    split's old range, else None (the fact is not carryable — its text
    was changed or its region re-split)."""
    for c in carried:
        if c["old_start"] <= old_offset \
                and old_offset + old_length <= c["old_start"] + c["old_len"]:
            return old_offset + (c["new_start"] - c["old_start"])
    return None


# ── Chunk minting within splits (spec: chunks nest in splits) ────────────────


def chunks_for_split(split_doc) -> list[dict]:
    """Mint retrieval chunks for one split via the standard chunker,
    with containment by construction: the chunker sees ONLY this
    split's text, so no window ever crosses a split boundary. Returns
    marker-ready records: absolute char_offset (split origin + local),
    length, and content sha (the reuse key)."""
    from engine.rag_chunker import chunk_document

    out: list[dict] = []
    for ch in chunk_document(split_doc):
        text = getattr(ch, "text", "") or ""
        if not text.strip():
            continue
        out.append({
            "split_id": split_doc.id,
            "char_offset": getattr(ch, "char_offset", 0),
            "length": len(text),
            "sha": _sha(text),
        })
    return out


def inner_file_starts(content: str, origin_char: int,
                      inner_boundaries: list[dict] | None) -> list[int]:
    """Relative offsets within a split's ``content`` where each bundled inner
    file begins — for concatenated-zip Documents whose inner regions
    ``_parse_zip`` records in ``metadata["inner_boundaries"]``
    (``[{path,start,len,...}]``, ``start`` = the inner TEXT's offset in the
    concatenated parent). Each inner block is ``----- path -----\\n<text>``
    preceded by a 2-char ``\\n\\n`` inter-file separator, so the block starts
    at the previous inner's ``start + len + 2`` — computed here so a boundary
    leads the whole block, not just its text. Offsets are made relative to
    this split's ``origin_char`` and clipped to ``content``.

    Called ONCE at the ingestion/splitter stage (``_stamp_inner_file_starts``)
    to record ``metadata["inner_file_starts"]`` per split — the authoritative
    "which inner file starts where" that the Stage-0 marker persists and
    timeprop reads directly. Timeprop never re-derives this from content.
    Returns a list of ints; empty for non-zip splits (no ``inner_boundaries``),
    so every other pathway is untouched."""
    bounds = inner_boundaries or []
    n = len(content)
    oc = origin_char or 0
    out: list[int] = []
    for i, b in enumerate(bounds):
        try:
            block = (0 if i == 0
                     else int(bounds[i - 1]["start"])
                     + int(bounds[i - 1]["len"]) + 2)
        except (KeyError, TypeError, ValueError):
            continue
        rel = block - oc
        if 0 <= rel < n:
            out.append(rel)
    return out


def classify_chunks(split_chunks: dict[str, list[dict]],
                    carried_ids: set[str],
                    prior_chunk_shas: set[str]) -> None:
    """Stamp ``clean`` on every chunk record IN PLACE (spec rules):

    - chunks of a CARRIED split → clean (content identical by
      construction);
    - chunks of a fresh split → clean only if the same content-hash
      existed in the previous version, THEN two dirtiness overrides:
      edge chunks are dirty (they sit on a NEW split boundary), and
      any chunk adjacent to a dirty chunk is dirty (the sliding-window
      overlap makes neighbours' embed inputs change) — one propagation
      pass, per spec, not a transitive closure."""
    for sid, chunks in split_chunks.items():
        if sid in carried_ids:
            for c in chunks:
                c["clean"] = True
            continue
        for c in chunks:
            c["clean"] = c["sha"] in prior_chunk_shas
        if chunks:
            chunks[0]["clean"] = False       # new split boundary (leading)
            chunks[-1]["clean"] = False      # new split boundary (trailing)
        dirty_ix = {i for i, c in enumerate(chunks) if not c["clean"]}
        for i in sorted(dirty_ix):
            if i > 0:
                chunks[i - 1]["clean"] = False
            if i + 1 < len(chunks):
                chunks[i + 1]["clean"] = False


def prior_chunk_shas(prior_marker_chunks) -> set[str]:
    """The previous version's chunk content-hashes, from the canonical
    splitter marker's ``chunks`` payload (absent on pre-slice-2
    markers → empty set → fresh chunks read dirty, which is correct)."""
    out: set[str] = set()
    for records in (prior_marker_chunks or {}).values():
        for c in records or []:
            sha = c.get("sha") if isinstance(c, dict) else None
            if sha:
                out.add(sha)
    return out


def carry_remapped_facts(remap: dict[str, list[dict]], clean_fids: set[str],
                         facts_dirs: list[Path],
                         dest_facts_dir: Path) -> dict[str, list[str]]:
    """Carry facts from PARTIALLY-reused (rebalanced) documents: every
    evidence span must land in carried territory — a span on a clean
    document keeps its offset; a span on a rebalanced document must lie
    entirely inside one carried split's old range and gets its
    file_offset shifted by that split's delta. Any span outside carried
    territory disqualifies the fact here — ``triage_dirty_facts`` owns
    the rejects (deterministic keep or LLM revalidation).

    The rewritten line preserves everything except the remapped offsets
    — id, extracted_at, summary, quote text all intact (identity through
    movement). Facts whose spans are ALL on clean documents are skipped
    here: the byte-verbatim carry owns them. Returns {topic: [lines]}."""
    carried: dict[str, list[str]] = {}
    if not remap:
        return carried
    dest_facts_dir.mkdir(parents=True, exist_ok=True)
    for facts_dir in facts_dirs:
        for src in sorted(facts_dir.glob("*.jsonl")):
            keep: list[str] = []
            try:
                lines = src.read_text(encoding="utf-8").splitlines()
            except OSError:
                continue
            for line in lines:
                if not line.strip():
                    continue
                fids = _fact_fids(line)
                if not fids or fids <= clean_fids:
                    continue  # verbatim carry's territory (or no anchor)
                if not fids <= (clean_fids | set(remap)):
                    continue  # cites a fully-dirty document → re-extract
                try:
                    obj = json.loads(line)
                except ValueError:
                    continue
                if no_longer_supported(obj):
                    continue
                ok = True
                spans = obj.get("evidence") or []
                new_spans = []
                for ev in spans:
                    fid = ev.get("file_path")
                    off = ev.get("file_offset")
                    length = ev.get("file_length")
                    if fid in clean_fids or fid is None:
                        new_spans.append(ev)
                        continue
                    if not isinstance(off, int) or not isinstance(length, int):
                        ok = False
                        break
                    new_off = remap_span(remap.get(fid) or [], off, length)
                    if new_off is None:
                        ok = False
                        break
                    new_spans.append({**ev, "file_offset": new_off})
                if not ok:
                    continue
                obj["evidence"] = new_spans
                obj["lineage"] = "same"  # carried split, evidence shifted
                keep.append(json.dumps(obj, ensure_ascii=False))
            if not keep:
                continue
            with (dest_facts_dir / src.name).open(
                    "a", encoding="utf-8") as f:
                f.write("".join(k + "\n" for k in keep))
            carried.setdefault(src.stem, []).extend(keep)
    return carried


# ── Per-fact revalidation triage (spec § Incremental Updates) ────────────────


def _span_remappable(ev: dict, clean_fids: set[str], remap: dict) -> bool:
    """True when this evidence span is carried territory — the
    carry lanes (verbatim / remapped) already own its fact."""
    fid = ev.get("file_path")
    if fid is None or fid in clean_fids:
        return True
    off = ev.get("file_offset")
    length = ev.get("file_length")
    if not isinstance(off, int) or not isinstance(length, int):
        return False
    return remap_span(remap.get(fid) or [], off, length) is not None


# ── Changed-split fact triage: one diff, three derivations ───────────────────
# A single word-level diff of (old_text, new_text) drives everything the
# changed-split revalidation lane needs: the inline-marked new context the
# LLM reads, and the per-quote SAME / EDITED / DELETED classification. The
# classification is SPLIT-INVARIANT — the same functions run on a whole
# dirty split, on a sizing-halved sub-region, and on a completeness re-fire;
# halving only narrows the text handed in.

# Change-tag names, BASEVAULT-namespaced so they cannot collide with vault
# content (Obsidian's CriticMarkup plugin uses `{++ ++}`, so a bare marker
# is unsafe in .md corpora).
INSERTED_TAG = "BASEVAULT:INSERTED"
DELETED_TAG = "BASEVAULT:DELETED"
EDITED_TAG = "BASEVAULT:EDITED"
OLD_TAG = "BASEVAULT:OLD"
NEW_TAG = "BASEVAULT:NEW"

# Per-quote fates against the new text.
QUOTE_SAME = "same"
QUOTE_EDITED = "edited"
QUOTE_DELETED = "deleted"


# ── Consistent prompt payload delimiter ──────────────────────────────────────
# Every prompt builder (extraction, revalidation, timeprop) wraps the SOURCE
# text the model reads in this ONE open/close fence, so the model learns a
# single payload delimiter: anything BEFORE the BEGIN line or AFTER the END
# line is instructions/data, never content — and vice versa. Critical when a
# prompt puts instructions or prior-fact data AFTER the payload (revalidation).
_PAYLOAD_BAR = "=" * 22


def payload_fence(body: str, label: str = "DOCUMENT") -> str:
    """Wrap ``body`` (the prompt's PAYLOAD — the source text to read) in the
    shared, highly-visible BEGIN/END fence. Instructions/data outside the
    fence can never be mistaken for content, and the payload can never be
    mistaken for instructions."""
    return (f"{_PAYLOAD_BAR} BEGIN PAYLOAD: {label} {_PAYLOAD_BAR}\n"
            f"{body}\n"
            f"{_PAYLOAD_BAR} END PAYLOAD: {label} {_PAYLOAD_BAR}")

_WORD_RUN = re.compile(r"\s+|\w+|[^\w\s]+")


def _mark_tokens(text: str) -> list[tuple[int, int]]:
    """Char spans of word / whitespace / punctuation runs — the diff unit.
    A word-level diff maps cleanly back to char offsets for quote
    remapping, and keeps the marked output readable (no mid-word tags)."""
    return [(m.start(), m.end()) for m in _WORD_RUN.finditer(text)]


def diff_align(old: str, new: str) -> list[tuple[str, int, int, int, int]]:
    """Word-level SequenceMatcher opcodes as per-opcode CHAR spans over
    (old, new) — the single alignment both the marked context and the
    per-quote classification derive from. Returns
    ``[(tag, o_start, o_end, n_start, n_end)]`` in new-text order."""
    o = _mark_tokens(old)
    n = _mark_tokens(new)
    sm = difflib.SequenceMatcher(
        None, [old[s:e] for s, e in o], [new[s:e] for s, e in n],
        autojunk=False)
    spans: list[tuple[str, int, int, int, int]] = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        o_s = o[i1][0] if i1 < len(o) else len(old)
        o_e = o[i2 - 1][1] if i2 > i1 else o_s
        n_s = n[j1][0] if j1 < len(n) else len(new)
        n_e = n[j2 - 1][1] if j2 > j1 else n_s
        spans.append((tag, o_s, o_e, n_s, n_e))
    return spans


def _escape_markup(text: str) -> str:
    """Neutralize any literal change tag in source text so the injected
    markup stays unambiguous (collision-proofing the namespace)."""
    return text.replace("<BASEVAULT:", "&lt;BASEVAULT:")


def _coalesce_render(spans: list, old: str, new: str) -> list:
    """Merge word-level changes joined only by whitespace into single
    blocks, so a wholesale rewrite renders as ONE edit instead of a
    stutter of per-word edits (cosmetic for the LLM — classification is
    computed separately and unaffected). Pure-deletion runs are left
    un-merged: their shared whitespace lives in the new text and must
    still render."""
    out: list = []
    i, n = 0, len(spans)
    while i < n:
        if spans[i][0] == "equal":
            out.append(spans[i])
            i += 1
            continue
        run = [spans[i]]
        j = i
        while j + 2 < n and spans[j + 1][0] == "equal" \
                and not new[spans[j + 1][3]:spans[j + 1][4]].strip() \
                and spans[j + 2][0] != "equal":
            run += [spans[j + 1], spans[j + 2]]
            j += 2
        o_s, n_s = run[0][1], run[0][3]
        o_e, n_e = run[-1][2], run[-1][4]
        if not new[n_s:n_e].strip():
            out.extend(run)  # pure delete — keep the shared whitespace
        else:
            out.append(("replace" if old[o_s:o_e].strip() else "insert",
                        o_s, o_e, n_s, n_e))
        i = j + 1
    return out


def render_marked_context(old: str, new: str,
                          spans: list | None = None) -> str:
    """The new text with ``<BASEVAULT:*>`` change tags inline: unchanged
    runs verbatim, inserts / deletes / edits wrapped. The LLM extracts
    new facts only from ``INSERTED`` and the ``NEW`` side of ``EDITED``;
    ``DELETED`` is context only."""
    spans = diff_align(old, new) if spans is None else spans
    spans = _coalesce_render(spans, old, new)
    out: list[str] = []
    for tag, o_s, o_e, n_s, n_e in spans:
        o_txt = _escape_markup(old[o_s:o_e])
        n_txt = _escape_markup(new[n_s:n_e])
        if tag == "equal":
            out.append(n_txt)
        elif tag == "insert":
            out.append(f"<{INSERTED_TAG}>{n_txt}</{INSERTED_TAG}>")
        elif tag == "delete":
            out.append(f"<{DELETED_TAG}>{o_txt}</{DELETED_TAG}>")
        else:  # replace
            out.append(
                f"<{EDITED_TAG}><{OLD_TAG}>{o_txt}</{OLD_TAG}>"
                f"<{NEW_TAG}>{n_txt}</{NEW_TAG}></{EDITED_TAG}>")
    return "".join(out)


def _expand_to_lines(text: str, a: int, b: int, cap: int) -> tuple[int, int]:
    """Widen ``[a, b)`` outward to the enclosing line boundaries so an
    edited span's ``after`` is a readable window, capped so a huge line
    doesn't drag in unrelated text."""
    ls = text.rfind("\n", 0, a) + 1
    le = text.find("\n", b)
    le = len(text) if le == -1 else le
    if b - a >= cap:
        return a, b
    return max(ls, a - cap), min(le, b + cap)


# ── Longest surviving fragment: an exact, indexable find_longest_match ────────
# Two revalidation lanes ask the same question against a whole document:
# "where is the longest contiguous run of THIS short text (a split, a prior
# quote) that survives in the document, and how long is it." difflib's
# ``find_longest_match`` answers it but is O(needle * document) — on the
# ``b2j`` posting lists, a run per shared character — so a big-file re-ingest
# ran it per split / per quote over the whole document and hit the same wall
# as the split-level diff. (The old ``_old_window`` reached for ``autojunk``
# above 50 KB, i.e. the very heuristic the split-level rewrite rejected: it
# changes which fragment anchors, and misfires on non-English / repetitive
# text.)
#
# The exact, index-once replacement mirrors the split-level engine above:
# hash every ANCHOR_K-length window of the document once, then per needle
# look its own windows up and extend each match maximally by direct
# comparison. The hash only PROPOSES an anchor; character comparison decides,
# so the result is exact. Thresholded queries (both callers reject a fragment
# below a floor) are exact whenever the floor is >= ANCHOR_K, which both
# floors are (``_old_window`` >= 12, ``classify_quote`` >= 8): a surviving
# fragment of length >= floor contains a shared ANCHOR_K window, so it is
# always found; a fragment shorter than ANCHOR_K is below the floor anyway.
# The returned ``(a, b, size)`` matches difflib's own tie-break (leftmost in
# the needle, then leftmost in the document).

_ANCHOR_K = 8
_ANCHOR_MULT = (0x9E3779B1, 0x27D4EB4F, 0x165667B1, 0xD6E8FEB9,
                0x85EBCA77, 0xC2B2AE3D, 0x78BD642F, 0xA0B428DB)


class _Match:
    __slots__ = ("a", "b", "size")

    def __init__(self, a: int, b: int, size: int):
        self.a, self.b, self.size = a, b, size


def _anchor_hashes(text: str):
    """uint32 rolling hash of every ``_ANCHOR_K``-length code-point window."""
    import numpy as np
    cp = np.frombuffer(text.encode("utf-32-le"), dtype=np.uint32)
    m = cp.size - _ANCHOR_K + 1
    keys = (cp[0:m] + np.uint32(1)) * np.uint32(_ANCHOR_MULT[0])
    for j in range(1, _ANCHOR_K):
        keys += (cp[j:m + j] + np.uint32(1)) * np.uint32(_ANCHOR_MULT[j])
    return keys


class LongestFragmentIndex:
    """A document indexed for repeated longest-surviving-fragment queries.
    Built once per document; ``longest(needle)`` is exact for fragments of
    length >= ``_ANCHOR_K`` (see the module note above). Falls back to a
    direct scan if numpy is unavailable."""

    def __init__(self, doc: str):
        self.doc = doc
        self.n = len(doc)
        self.sorted_keys = None
        self.positions = None
        if self.n < _ANCHOR_K:
            return
        try:
            import numpy as np
        except ImportError:      # pragma: no cover — numpy is a bundled dep
            return
        keys = _anchor_hashes(doc)
        order = np.argsort(keys, kind="stable")
        self.positions = order.astype(np.int64)
        self.sorted_keys = keys[order]

    def longest(self, needle: str) -> _Match:
        s = len(needle)
        doc, n = self.doc, self.n
        if s < _ANCHOR_K or self.sorted_keys is None:
            return self._brute(needle)
        import numpy as np
        nkeys = np.asarray(_anchor_hashes(needle))
        sk, pos = self.sorted_keys, self.positions
        lo = np.searchsorted(sk, nkeys, "left")
        hi = np.searchsorted(sk, nkeys, "right")
        best_a = best_b = best = 0
        # Maximal runs already found, keyed by diagonal (b - a): an anchor
        # inside a known run on its diagonal need not be re-extended.
        seen: dict[int, list[tuple[int, int]]] = {}
        for i in range(nkeys.size):
            a0, b0 = int(lo[i]), int(hi[i])
            if a0 == b0:
                continue
            for j in pos[a0:b0].tolist():
                if doc[j:j + _ANCHOR_K] != needle[i:i + _ANCHOR_K]:
                    continue                        # hash collision
                diag = j - i
                runs = seen.get(diag)
                if runs and any(lo_c <= i <= hi_c for lo_c, hi_c in runs):
                    continue                        # inside a known run
                lo_i = i
                while lo_i > 0 and (j - (i - lo_i) - 1) >= 0 \
                        and needle[lo_i - 1] == doc[j - (i - lo_i) - 1]:
                    lo_i -= 1
                hi_i = i + _ANCHOR_K - 1
                while hi_i + 1 < s and (j + (hi_i - i) + 1) < n \
                        and needle[hi_i + 1] == doc[j + (hi_i - i) + 1]:
                    hi_i += 1
                seen.setdefault(diag, []).append((lo_i, hi_i))
                size = hi_i - lo_i + 1
                a, b = lo_i, j - (i - lo_i)
                if size > best or (size == best and (
                        a < best_a or (a == best_a and b < best_b))):
                    best, best_a, best_b = size, a, b
                    if best == s:                   # whole needle survives
                        return _Match(best_a, best_b, best)
        return _Match(best_a, best_b, best)

    def _brute(self, needle: str) -> _Match:
        """Needle or document shorter than one anchor (needle < 8 chars, or
        no numpy): direct scan. Rare and cheap at these sizes."""
        s, doc, n = len(needle), self.doc, self.n
        best_a = best_b = best = 0
        for i in range(s):
            for j in range(n):
                k = 0
                while i + k < s and j + k < n and needle[i + k] == doc[j + k]:
                    k += 1
                if k > best:
                    best, best_a, best_b = k, i, j
        return _Match(best_a, best_b, best)


def _old_window(old_doc: str, split_text: str,
                index: LongestFragmentIndex | None = None) -> str:
    """The LOCAL window of the old document a split best matches — so a
    split's diff stays local and the rest of the old document does not
    bleed in as spurious deletions. Anchored by the split's longest
    surviving fragment and sized to the split (plus slack for edits);
    ``""`` when nothing substantial survives (the split is new text).

    ``index`` is a ``LongestFragmentIndex`` over ``old_doc`` reused across
    the document's splits; built on demand when omitted."""
    if not old_doc:
        return ""
    floor = max(12, len(split_text) // 20)
    # A split shorter than its own acceptance floor can never clear it (the
    # longest fragment is at most the split itself), so skip the search —
    # in particular the sub-anchor brute path for a tiny split.
    if len(split_text) < floor:
        return ""
    idx = index if index is not None else LongestFragmentIndex(old_doc)
    m = idx.longest(split_text)
    if m.size < floor:
        return ""
    slack = 200
    o_start = max(0, m.b - m.a - slack)
    o_end = min(len(old_doc), m.b - m.a + len(split_text) + slack)
    return old_doc[o_start:o_end]


def marked_context_for_split(old_doc: str, split_text: str,
                             index: LongestFragmentIndex | None = None) -> str:
    """The inline-marked context for ONE split: its new text diffed
    against the local old-document window (``_old_window``). A split
    with no surviving old match renders as all-inserted."""
    return render_marked_context(
        _old_window(old_doc, split_text, index), split_text)


def removed_old_ranges(old: str, new: str) -> list[tuple[int, int]]:
    """The ``old`` char ranges the diff to ``new`` removed: each DELETED
    run and the OLD side of each EDITED one."""
    return [(o_s, o_e) for tag, o_s, o_e, _n_s, _n_e in diff_align(old, new)
            if tag != "equal" and o_e > o_s]


def changed_new_ranges(old_doc: str, split_text: str,
                       index: LongestFragmentIndex | None = None,
                       old_window: str | None = None
                       ) -> list[tuple[int, int]]:
    """The split-text char ranges that are INSERTED or EDITED vs the old
    document window — the regions a new fact must overlap to be genuinely
    new (a fact grounded only in unchanged text is a re-derivation of a
    kept fact and is dropped). Empty old window → the whole split is new
    → one range covering it.

    ``old_window`` may be supplied when the caller already computed it (via
    the same ``index``), so the fragment search is not repeated."""
    win = old_window if old_window is not None \
        else _old_window(old_doc, split_text, index)
    if not win:
        return [(0, len(split_text))] if split_text else []
    return [(n_s, n_e) for tag, o_s, o_e, n_s, n_e
            in diff_align(win, split_text)
            if tag in ("insert", "replace") and n_e > n_s]


def classify_quote(quote: str, new_text: str,
                   index: LongestFragmentIndex | None = None
                   ) -> tuple[str, dict]:
    """Fate of one prior quote in the new text.

    - verbatim substring of ``new_text`` → SAME (offset rewritten to the
      found position — parity with the pre-redesign deterministic keep).
    - else the quote's longest surviving contiguous fragment anchors the
      call: a fragment clearing the anchor floor → EDITED (its enclosing
      new-text window is the ``after``); nothing meaningful survives →
      DELETED. Offset-free, so it is immune to the punctuation-anchor
      drift a word-diff offset map suffers.

    ``index`` is a ``LongestFragmentIndex`` over ``new_text`` reused across
    a document's quotes (amortizes the one-time index build); built on
    demand when omitted.
    """
    if not quote:
        return QUOTE_DELETED, {}
    if (idx := new_text.find(quote)) != -1:
        return QUOTE_SAME, {"new_offset": idx, "length": len(quote)}
    # Anchor floor: a surviving run must be a real phrase, not a shared
    # stop-word or stray space, before we call the quote "edited". The floor
    # is >= 8 = _ANCHOR_K, so the fragment search is exact at this threshold.
    anchor = max(8, int(0.30 * len(quote.strip())))
    # A quote shorter than the floor can never clear it (it is not present
    # verbatim, so its longest fragment is strictly shorter than itself):
    # DELETED without the search, skipping the sub-anchor brute path.
    if len(quote) < anchor:
        return QUOTE_DELETED, {}
    fragments = index if index is not None else LongestFragmentIndex(new_text)
    m = fragments.longest(quote)
    if m.size < anchor:
        return QUOTE_DELETED, {}
    a, b = _expand_to_lines(new_text, m.b, m.b + m.size,
                            cap=max(len(quote) * 2, 160))
    return QUOTE_EDITED, {"before": quote, "after": new_text[a:b],
                          "new_offset": a, "length": b - a}


def triage_dirty_facts(dirty_fids: set[str], remap: dict,
                       clean_fids: set[str], facts_dirs: list[Path],
                       new_docs_by_fid: dict[str, list[tuple[int, str]]],
                       ) -> tuple[dict[str, list[dict]],
                                  dict[str, list[dict]], list[dict]]:
    """Deterministic per-fact triage for DIRTY documents' facts the
    carry lanes reject. Every prior LIVE fact citing a dirty document is
    classified by the fate of its dirty-cited quotes in the new text
    (``classify_quote``), rolled up per fact:

    - **SAME** — every dirty-cited quote survives verbatim (and every
      carried span remaps): kept by default, offsets rewritten, no LLM
      needed — but still handed to the split (keyed by the first dirty
      document it cites) so the model MAY invalidate a recontextualized
      one. Materialization is DEFERRED to the LLM phase (a fact the
      model invalidates must never be written live). → ``same``.
    - **DELETED** — the fact has NO surviving evidence (every dirty-cited
      quote gone and nothing remaps): silent delete. → ``deleted``
      (the caller leaves it out of the run's facts).
    - **ALTERED** — anything in between (some quote edited, or a mix of
      survivors and losses): revalidation CANDIDATE for the LLM, keyed
      by the first dirty document it cites, carrying each dirty quote's
      ``before``/``after`` for the verdict. → ``candidates``.

    Lines an older vault saved for facts no longer supported are SKIPPED
    (``no_longer_supported``). So are legacy id-less facts (no identity
    to preserve — they re-extract).

    ``new_docs_by_fid`` maps fid → [(origin_char, content)] over the new
    version's Documents. Returns ``(same: {fid: [record]}, candidates:
    {fid: [candidate]}, deleted: [record])`` — each ``same``/``candidate``
    record carries the prior fact (SAME with offsets rewritten) plus the
    fields the split prompt and the phase materializer need."""
    same: dict[str, list[dict]] = {}
    candidates: dict[str, list[dict]] = {}
    deleted: list[dict] = []
    if not dirty_fids:
        return same, candidates, deleted
    # A multi-topic fact cites one record; it resolves to ONE same /
    # candidate / delete (one verdict) regardless of how many topics it
    # lands in downstream.
    seen_ids: set[str] = set()
    # One fragment index per new document — reused across all of that
    # document's quotes (amortizes the one-time index build).
    indexes: dict[str, LongestFragmentIndex] = {}

    def _index_for(content: str) -> LongestFragmentIndex:
        idx = indexes.get(content)
        if idx is None:
            idx = LongestFragmentIndex(content)
            indexes[content] = idx
        return idx

    def _classify_span(ev: dict) -> tuple[str, dict | None, dict]:
        """(status, rewritten-span | None, payload) for one non-remappable
        span across the fid's new Documents. SAME wins immediately (with
        the rewritten span); else the strongest EDITED, else DELETED."""
        fid = ev.get("file_path")
        quote = ev.get("text") or ""
        best_status, best_payload = QUOTE_DELETED, {}
        for origin, content in new_docs_by_fid.get(fid) or []:
            st, payload = classify_quote(quote, content,
                                         index=_index_for(content))
            if st == QUOTE_SAME:
                return QUOTE_SAME, {
                    **ev, "file_offset": origin + payload["new_offset"],
                    "file_length": payload["length"],
                    "approximate": False}, payload
            if st == QUOTE_EDITED and best_status != QUOTE_EDITED:
                best_status, best_payload = QUOTE_EDITED, payload
        return best_status, None, best_payload

    for facts_dir in facts_dirs:
        for src in sorted(facts_dir.glob("*.jsonl")):
            try:
                lines = src.read_text(encoding="utf-8").splitlines()
            except OSError:
                continue
            for line in lines:
                if not line.strip():
                    continue
                fids = _fact_fids(line)
                dirty_cited = fids & dirty_fids
                if not dirty_cited:
                    continue  # carry lanes' territory
                try:
                    obj = json.loads(line)
                except ValueError:
                    continue
                if no_longer_supported(obj):
                    continue
                spans = obj.get("evidence") or []
                if all(_span_remappable(ev, clean_fids, remap)
                       for ev in spans):
                    continue  # carry_remapped_facts already took it
                # Classify each span; roll the fact up by worst fate.
                new_spans: list[dict] = []
                quotes: list[dict] = []
                any_edited = False
                any_survivor = False
                for ev in spans:
                    if _span_remappable(ev, clean_fids, remap):
                        new_spans.append(ev)
                        any_survivor = True
                        continue
                    st, span, payload = _classify_span(ev)
                    if st == QUOTE_SAME:
                        new_spans.append(span)
                        any_survivor = True
                        quotes.append({"before": ev.get("text") or "",
                                       "status": QUOTE_SAME})
                    elif st == QUOTE_EDITED:
                        any_edited = True
                        quotes.append({"before": ev.get("text") or "",
                                       "after": payload.get("after"),
                                       "status": QUOTE_EDITED})
                    else:  # deleted
                        quotes.append({"before": ev.get("text") or "",
                                       "status": QUOTE_DELETED})
                if obj.get("id") and obj["id"] in seen_ids:
                    continue
                anchor = sorted(dirty_cited)[0]
                # Rollup: all survivors & no edit → SAME (deferred keep);
                # no survivor at all → DELETED; else → ALTERED candidate.
                if not any_edited and any_survivor and new_spans \
                        and len(new_spans) == len(spans):
                    if not obj.get("id"):
                        continue  # legacy id-less: re-extracts as today
                    seen_ids.add(obj["id"])
                    obj["evidence"] = new_spans
                    same.setdefault(anchor, []).append({
                        "fact_id": obj["id"],
                        "extracted_at": obj.get("extracted_at"),
                        "summary": obj.get("summary") or "",
                        "quote": (new_spans[0].get("text") or ""),
                        "record": obj,
                    })
                    continue
                if not any_survivor and not any_edited:
                    if obj.get("id"):
                        seen_ids.add(obj["id"])
                        deleted.append(obj)
                    continue
                if not obj.get("id"):
                    continue  # legacy identity-less fact: re-extracts
                seen_ids.add(obj["id"])
                candidates.setdefault(anchor, []).append({
                    "fact_id": obj["id"],
                    "extracted_at": obj.get("extracted_at"),
                    "summary": obj.get("summary") or "",
                    "quotes": quotes,
                    "record": obj,
                })
    return same, candidates, deleted


# ── Time-propagation significance filter (spec § Stage 2) ────────────────────
# A re-derived date change dirties downstream date context only if it
# is MEANINGFUL: differs at the coarser of the two precisions.
# Precision only ever ratchets UP (a less precise re-derivation is
# discarded), which damps run-to-run precision oscillation to zero
# propagation surface.

def coarser_equal(a: str, b: str) -> bool:
    """Compare two gate-validated ISO dates at the coarser precision."""
    a, b = (a or "").strip(), (b or "").strip()
    if not a or not b:
        return a == b
    n = min(len(a), len(b))
    return a[:n] == b[:n]


def merge_date(stored: str, derived: str) -> tuple[str, bool]:
    """Apply the significance filter.

    Returns ``(value_to_store, propagate)``:
    - equal at coarser precision, derived more precise → keep derived
      (precision gain), no propagation;
    - equal at coarser precision, derived less precise → keep stored
      (ratchet up only), no propagation;
    - differs at coarser precision (incl. evidence-gone → "") →
      derived wins, propagate.
    """
    stored, derived = (stored or "").strip(), (derived or "").strip()
    if coarser_equal(stored, derived):
        return (derived if len(derived) > len(stored) else stored), False
    return derived, True
