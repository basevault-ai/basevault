"""Slice 1 of spec § Incremental Updates: exact-document reuse.

The splitter owns the deterministic TEXT diff (documents_diff);
EXTRACTION_REUSE partitions the LLM work list and carries the previous
version's facts VERBATIM for clean documents — same records, same ids.
"""
from __future__ import annotations

import difflib
import json

import pytest

from engine import incremental as I
from engine.schema import Document, SourceType


def _doc(fid: str, content: str, doc_id: str | None = None) -> Document:
    return Document(id=doc_id or fid, source_path=f"/in/{fid}",
                    source_type=SourceType.MD_FILE, content=content,
                    file_id=fid)


# ── diff_documents ───────────────────────────────────────────────────────────


def test_diff_documents_clean_dirty_new():
    prior = {"a.md": I._sha("alpha body\n"), "b.md": I._sha("beta body\n")}
    docs = [
        _doc("a.md", "alpha body\n"),          # byte-identical → clean
        _doc("b.md", "beta body CHANGED\n"),   # existed, differs → dirty
        _doc("c.md", "gamma body\n"),          # no prior → new
    ]
    assert I.diff_documents(docs, prior) == {
        "a.md": I.CLEAN, "b.md": I.DIRTY, "c.md": I.NEW,
    }


def test_diff_documents_multi_doc_fid_is_conservatively_dirty():
    # A file_id carried by multiple in-memory Documents (legacy in-run
    # ingest shape) never reads clean — the merged snapshot has
    # heading/offset assembly the concat can't reproduce.
    prior = {"j.json": I._sha("whatever")}
    docs = [_doc("j.json", "part one", doc_id="j.json::e1"),
            _doc("j.json", "part two", doc_id="j.json::e2")]
    assert I.diff_documents(docs, prior) == {"j.json": I.DIRTY}


def test_diff_documents_empty_prior_all_new():
    docs = [_doc("a.md", "x")]
    assert I.diff_documents(docs, {}) == {"a.md": I.NEW}


# ── prior_state_for_sources ──────────────────────────────────────────────────


@pytest.fixture()
def _vault(tmp_path, monkeypatch):
    monkeypatch.setenv("BASEVAULT_VAULT_DIR", str(tmp_path / "vault"))
    return tmp_path


def _canonical(src: str, docs: dict[str, str],
               facts: dict[str, list[dict]] | None = None,
               extract_calls: list[dict] | None = None):
    """Seed a source file's canonical vault dir (last successful state)."""
    from engine.vault import file_state_dir
    d = file_state_dir(src)
    docs_dir = d / "stages" / "00-ingestion" / "documents"
    docs_dir.mkdir(parents=True, exist_ok=True)
    for fid, body in docs.items():
        (docs_dir / f"{fid}.md").write_text(body, encoding="utf-8")
    if facts:
        fdir = d / "stages" / "03-extraction" / "facts"
        fdir.mkdir(parents=True, exist_ok=True)
        for topic, items in facts.items():
            (fdir / f"{topic}.jsonl").write_text(
                "".join(json.dumps(x) + "\n" for x in items),
                encoding="utf-8")
    if extract_calls is not None:
        # Through the stage's own marker writer, so the carry reads the
        # shape a real run leaves behind.
        from engine.phases.extraction import extract_marker
        calls = [{"origin_char": 0, "n_items": 0, **c} for c in extract_calls]
        mdir = d / "stages" / "03-extraction"
        mdir.mkdir(parents=True, exist_ok=True)
        (mdir / "phase_1_marker.json").write_text(json.dumps(extract_marker(
            {"extract_calls": calls}, {c["source_file"] for c in calls})),
            encoding="utf-8")
    return d


def test_prior_state_reads_canonical_dirs(_vault):
    _canonical("/in/notes.md", {"notes.md": "the body\n"},
               facts={"work": [{"summary": "s"}]},
               extract_calls=[{"source_file": "notes.md"}])
    prior = I.prior_state_for_sources(["/in/notes.md", "/in/never-seen.md"])
    assert prior["doc_sha"] == {"notes.md": I._sha("the body\n")}
    assert len(prior["facts_dirs"]) == 1
    assert len(prior["marker_paths"]) == 1


def test_prior_state_empty_for_first_import(_vault):
    prior = I.prior_state_for_sources(["/in/new.md"])
    assert prior == {"doc_sha": {}, "doc_paths": {}, "splits": {},
                     "chunk_shas": set(), "facts_dirs": [],
                     "marker_paths": []}


# ── carry_prior_facts: verbatim, id-preserving, cross-doc gated ─────────────


def test_carry_prior_facts_verbatim_lines(tmp_path, _vault):
    fact_a = {"id": "fact-001", "summary": "Alice joined Northwind in 2021",
              "evidence": [{"file_path": "a.md", "file_offset": 3,
                            "file_length": 30}]}
    fact_b = {"id": "fact-002", "summary": "about b only",
              "evidence": [{"file_path": "b.md", "file_offset": 0,
                            "file_length": 5}]}
    cross = {"id": "fact-003", "summary": "spans a and b",
             "evidence": [{"file_path": "a.md", "file_offset": 0,
                           "file_length": 5},
                          {"file_path": "b.md", "file_offset": 0,
                           "file_length": 5}]}
    d = _canonical("/in/x.md", {"a.md": "body"},
                   facts={"work": [fact_a, cross], "travel": [fact_b]})

    dest = tmp_path / "run" / "facts"
    carried = I.carry_prior_facts(
        {"a.md"}, [d / "stages" / "03-extraction" / "facts"], dest)

    # Only the fact citing exclusively-clean documents carries; the
    # cross-document fact (touches dirty b.md) belongs to re-extraction.
    assert list(carried.keys()) == ["work"] and len(carried["work"]) == 1
    lines = (dest / "work.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert lines[0] == carried["work"][0]
    # Identity crux preserved (id / evidence / all original fields) — a
    # carried fact keeps its ORIGINAL mint time so recency-based coherence
    # sees its true age; only the audit-only per-run lineage is added.
    got = json.loads(lines[0])
    assert got["lineage"] == "same"
    assert {k: v for k, v in got.items() if k != "lineage"} == fact_a
    assert not (dest / "travel.jsonl").exists()


def test_carry_prior_facts_appends_to_existing_bucket(tmp_path, _vault):
    fact = {"id": "f1", "summary": "s",
            "evidence": [{"file_path": "a.md"}]}
    d = _canonical("/in/x.md", {"a.md": "body"}, facts={"work": [fact]})
    dest = tmp_path / "facts"
    dest.mkdir()
    (dest / "work.jsonl").write_text('{"id":"fresh"}\n', encoding="utf-8")
    I.carry_prior_facts({"a.md"},
                        [d / "stages" / "03-extraction" / "facts"], dest)
    lines = (dest / "work.jsonl").read_text().splitlines()
    assert len(lines) == 2 and json.loads(lines[1])["id"] == "f1"


def test_carries_leave_out_lines_saved_as_no_longer_supported(tmp_path, _vault):
    """An older vault kept a line, with ``invalidated_at`` set, for a fact
    its file no longer supported. Reloading that file writes no such line
    into the new job's facts: neither the carry of an unchanged document
    nor the carry of an unchanged split brings it along."""
    kept = {"id": "fact-kept", "summary": "s",
            "evidence": [{"file_path": "a.md", "file_offset": 110,
                          "file_length": 20, "text": "the quote"}]}
    unsupported = dict(kept, id="fact-unsupported",
                       invalidated_at="2026-06-01T00:00:00Z",
                       invalidated_by=None)
    d = _canonical("/in/x.md", {"a.md": "body"},
                   facts={"work": [kept, unsupported]})
    prior = [d / "stages" / "03-extraction" / "facts"]

    clean = tmp_path / "clean"
    I.carry_prior_facts({"a.md"}, prior, clean)
    moved = tmp_path / "moved"
    I.carry_remapped_facts({"a.md": [{"id": "s", "old_start": 100,
                                      "old_len": 50, "new_start": 130}]},
                           set(), prior, moved)
    for dest in (clean, moved):
        ids = [json.loads(x)["id"]
               for x in (dest / "work.jsonl").read_text().splitlines()]
        assert ids == ["fact-kept"]


# ── Bi-temporal identity: mint once, round-trip forever ─────────────────────


def test_fact_identity_round_trips_through_persistence():
    from engine.phases.extraction import _item_from_dict, _serialize_fact_dict
    from engine.schema import EvidenceSpan, ExtractedItem

    it = ExtractedItem(
        item_type="fact", summary="Alice joined Northwind",
        evidence=[EvidenceSpan(text="q", source_ref="a.md",
                               file_path="a.md", file_offset=3,
                               file_length=10)],
        topics=["work"],
        fact_id="fact-abc123def456", extracted_at="2026-07-11T10:00:00Z",
    )
    d = _serialize_fact_dict(it)
    assert d["id"] == "fact-abc123def456"
    assert d["extracted_at"] == "2026-07-11T10:00:00Z"
    back = _item_from_dict(d)
    assert back.fact_id == it.fact_id
    assert back.extracted_at == it.extracted_at


def test_legacy_facts_without_identity_still_load():
    from engine.phases.extraction import _item_from_dict
    back = _item_from_dict({"summary": "old-era fact", "evidence": []})
    assert back.fact_id is None and back.extracted_at is None


def test_carry_prior_extract_calls_filters_by_source(_vault):
    d = _canonical("/in/x.md", {"a.md": "body"}, extract_calls=[
        {"source_file": "a.md", "split_summaries": [{"id": "s", "summary": "x"}]},
        {"source_file": "b.md"},
    ])
    calls = I.carry_prior_extract_calls(
        {"a.md"}, [d / "stages" / "03-extraction" / "phase_1_marker.json"])
    assert [c["source_file"] for c in calls] == ["a.md"]


def test_carry_prior_extract_calls_matches_split_id_new_and_legacy(_vault):
    """Carried-split calls match on the split id — under the new
    "split_id" key and the legacy "chunk_id" key (older markers)."""
    d = _canonical("/in/x.md", {"a.md": "body"}, extract_calls=[
        {"source_file": "a.md", "split_id": "a.md::split_00"},
        {"source_file": "z.md", "split_id": "z.md::split_07"},   # carried split
        {"source_file": "z.md", "chunk_id": "z.md::split_09"},   # legacy key
        {"source_file": "z.md", "split_id": "z.md::split_11"},   # not carried
    ])
    calls = I.carry_prior_extract_calls(
        set(), [d / "stages" / "03-extraction" / "phase_1_marker.json"],
        carried_split_ids={"z.md::split_07", "z.md::split_09"})
    got = {c.get("split_id") or c.get("chunk_id") for c in calls}
    assert got == {"z.md::split_07", "z.md::split_09"}


def _preflight(run_dir, state):
    from kernel.enums import PhaseName

    from engine.models import Mode
    from engine.phases.extraction import extraction_stage_hooks
    from engine.phases.stage_run import StageRunContext

    ctx = StageRunContext(
        run_dir=run_dir, mode=Mode.TEE, resume_from="start",
        log_write=lambda *a: None, log_stage=lambda *a: None,
        emit=lambda *a, **k: None,
        reemit_total=lambda *a: None, progress_tracker=None,
        live_hook=None, mark_run_terminal=lambda *a, **k: None,
        env=None,
    )
    hooks = extraction_stage_hooks(ctx, lambda reason: None)
    hooks["on_stage_done"][PhaseName.TIMEPROP](state)
    return state


# ── Melded reuse partition (extraction preflight) ────────────────────────────



def test_reuse_phase_partitions_docs(tmp_path):
    splits = [
        _doc("a.md", "alpha", doc_id="a.md::split_00"),
        _doc("b.md", "beta", doc_id="b.md::split_00"),
        _doc("b.md", "beta2", doc_id="b.md::split_01"),
        _doc("c.md", "gamma", doc_id="c.md::split_00"),
    ]
    out = _preflight(tmp_path, {
        "docs": splits, "all_docs": splits,
        "documents_diff": {"a.md": I.CLEAN, "b.md": I.DIRTY, "c.md": I.NEW},
    })

    assert [d.id for d in out["docs"]] == [
        "b.md::split_00", "b.md::split_01", "c.md::split_00"]
    assert out["reused_fids"] == ["a.md"]


# ── The reuse hook end-to-end: buckets seeded, items materialized ────────────


def test_reuse_hook_seeds_buckets_and_materializes_items(tmp_path, _vault):
    from engine.models import Mode
    from engine.phases.extraction import extraction_stage_hooks
    from engine.phases.stage_run import StageRunContext
    from kernel.enums import PhaseName

    fact = {"id": "fact-og-0001", "summary": "carried fact",
            "extracted_at": "2026-07-01T00:00:00Z",
            "evidence": [{"file_path": "a.md", "file_offset": 0,
                          "file_length": 7}],
            "topics": ["work"], "type": "fact",
            "entities": [{"name": "Alice", "type": "person"}]}
    _canonical("/in/x.md", {"a.md": "body"}, facts={"work": [fact]},
               extract_calls=[{"source_file": "a.md",
                               "split_summaries": []}])

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    ctx = StageRunContext(
        run_dir=run_dir, mode=Mode.TEE, resume_from="start",
        log_write=lambda *a: None, log_stage=lambda *a: None,
        emit=lambda *a, **k: None,
        reemit_total=lambda *a: None, progress_tracker=None,
        live_hook=None, mark_run_terminal=lambda *a, **k: None,
        env=None,
    )
    hooks = extraction_stage_hooks(ctx, lambda reason: None)
    preflight = hooks["on_stage_done"][PhaseName.TIMEPROP]

    d = _doc("a.md", "body", doc_id="a.md::split_00")
    out_state = {
        "docs": [d], "all_docs": [d],
        "documents_diff": {"a.md": I.CLEAN},
        "prior_state": I.prior_state_for_sources(["/in/x.md"]),
    }
    preflight(out_state)

    # Bucket seeded in the run dir with the original record + the
    # audit-only per-run lineage (carried unchanged → "same")…
    bucket = run_dir / "stages" / "03-extraction" / "facts" / "work.jsonl"
    got = json.loads(bucket.read_text().splitlines()[0])
    assert got["lineage"] == "same"
    assert {k: v for k, v in got.items() if k != "lineage"} == fact
    # …and materialized in-memory with the ORIGINAL identity — this is
    # what completion folds into facts_by_topic for entities/patterns.
    assert len(out_state["items"]) == 1
    item = out_state["items"][0]
    assert item.fact_id == "fact-og-0001"
    assert item.extracted_at == "2026-07-01T00:00:00Z"
    assert [r.entity.name for r in item.entities] == ["Alice"]
    # Carried extraction records (split summaries) threaded for the
    # embeddings enrichment.
    assert [c["source_file"] for c in out_state["extract_calls"]] == ["a.md"]


# ═══ Slice 2: split-level rebalance + chunk classification ═══════════════════


def _seg(sid, start, length):
    return {"id": sid, "origin_char": start, "content_len": length}


def test_classify_prior_splits_middle_edit():
    # Three prior splits; the middle one's text changes → its range plus
    # the inserted text becomes one dirty region; neighbours carry with
    # shifted offsets.
    a, b, c = "alpha section one. ", "beta section two. ", "gamma three."
    old = a + b + c
    new = a + "REWRITTEN middle, much longer now. " + c
    segs = [_seg("f::s0", 0, len(a)), _seg("f::s1", len(a), len(b)),
            _seg("f::s2", len(a) + len(b), len(c))]

    carried, dirty = I.classify_prior_splits(segs, old, new)

    assert [c_["id"] for c_ in carried] == ["f::s0", "f::s2"]
    assert carried[0]["new_start"] == 0                      # unshifted
    assert carried[1]["new_start"] == new.index("gamma")     # shifted
    assert dirty == [(len(a), new.index("gamma"))]           # the gap


def test_classify_prior_splits_append_only():
    old = "one. two. "
    new = old + "three appended."
    segs = [_seg("f::s0", 0, len(old))]
    carried, dirty = I.classify_prior_splits(segs, old, new)
    assert [c["id"] for c in carried] == ["f::s0"]
    assert dirty == [(len(old), len(new))]                   # dirty tail


def test_classify_prior_splits_swap_carries_at_most_one_side():
    # Two swapped blocks. A reorder cannot carry BOTH sides: carries must
    # stay in split order and must not overlap in the new text, so at most
    # one side of a swap survives and the rest is dirty.
    #
    # This asserts the INVARIANTS (no false carry, monotone, no overlap)
    # rather than a specific side, because which side survives is not a
    # property of the diff — it was a tie-break. The earlier char-level
    # SequenceMatcher carried neither here only because both blocks are 5
    # chars, `find_longest_match` breaks ties toward the earliest position
    # in the old text, and the split that won the tie happens to carry a
    # trailing space that is not in the new text. Had the tie gone the
    # other way the old code would have carried the moved block too.
    old = "AAAA. BBBB."
    new = "BBBB. AAAA."
    segs = [_seg("f::s0", 0, 6), _seg("f::s1", 6, 5)]
    carried, dirty = I.classify_prior_splits(segs, old, new)

    assert len(carried) <= 1                      # never both sides
    _assert_carries_sound(carried, old, new)
    _assert_covers_new_text(carried, dirty, new)


def _assert_carries_sound(carried, old, new):
    """The soundness invariant of a carry: byte-identical text at the new
    offset (facts remap by `new_start - old_start`, so a carry whose text
    differs would carry stale evidence), in new-text order, non-overlapping."""
    end = -1
    for c in carried:
        assert new[c["new_start"]:c["new_start"] + c["old_len"]] \
            == old[c["old_start"]:c["old_start"] + c["old_len"]]
        assert c["new_start"] >= end
        end = c["new_start"] + c["old_len"]


def _assert_covers_new_text(carried, dirty, new):
    """Carried spans + dirty regions account for every non-blank char of
    the new text — nothing is silently dropped from re-extraction."""
    covered = [False] * len(new)
    for a, b in dirty:
        for i in range(a, b):
            covered[i] = True
    for c in carried:
        for i in range(c["new_start"], c["new_start"] + c["old_len"]):
            covered[i] = True
    assert all(covered[i] for i in range(len(new)) if new[i].strip())


def test_classify_prior_splits_moved_block_is_byte_verified():
    # A block moved wholesale within a large document. Whatever carries is
    # byte-identical at its new offset and the remainder is dirty — the
    # property the fact carry depends on.
    head, mid, tail = "alpha one. " * 8, "beta two. " * 8, "gamma three. " * 8
    old = head + mid + tail
    new = head + tail + mid
    segs = [_seg("f::s0", 0, len(head)),
            _seg("f::s1", len(head), len(mid)),
            _seg("f::s2", len(head) + len(mid), len(tail))]
    carried, dirty = I.classify_prior_splits(segs, old, new)

    _assert_carries_sound(carried, old, new)
    _assert_covers_new_text(carried, dirty, new)


def test_classify_prior_splits_repeated_text_carries_in_order():
    # The same paragraph repeated many times: carries must still land in
    # split order at distinct, non-overlapping offsets (no split may steal
    # an earlier copy and cross its neighbour).
    para = "the same paragraph repeated verbatim many times over. "
    old = para * 12
    new = para * 12 + "a genuinely new tail sentence."
    segs = [_seg(f"f::s{i}", i * len(para), len(para)) for i in range(12)]
    carried, dirty = I.classify_prior_splits(segs, old, new)

    assert [c["id"] for c in carried] == [f"f::s{i}" for i in range(12)]
    assert [c["new_start"] for c in carried] == [i * len(para)
                                                 for i in range(12)]
    _assert_carries_sound(carried, old, new)
    assert dirty == [(len(old), len(new))]


def test_classify_prior_splits_large_document_is_linear():
    # The scaling wall this path exists to clear: a re-ingest of a large
    # NON-ENGLISH document. The earlier char-level SequenceMatcher was
    # O(n^2) here (~52 s at 80 KB, never finishing at 10 MB). Sized to stay
    # quick in the unit tier while still being far past the point the old
    # path became unusable.
    import time

    para = "время дом человек работа жизнь день год рука слово место. "
    old = para * 20_000                       # ~1.1 M chars
    new = old[:len(old) // 2] + "ВСТАВКА. " + old[len(old) // 2:]
    size = len(para) * 20
    segs = [_seg(f"f::s{i}", i * size, size)
            for i in range(len(old) // size)]

    t0 = time.perf_counter()
    carried, dirty = I.classify_prior_splits(segs, old, new)
    elapsed = time.perf_counter() - t0

    assert elapsed < 5.0, f"linear path regressed: {elapsed:.1f}s"
    _assert_carries_sound(carried, old, new)
    _assert_covers_new_text(carried, dirty, new)
    # Almost everything survives an insertion of nine characters.
    assert sum(c["old_len"] for c in carried) > 0.9 * len(old)


def test_classify_prior_splits_prepend_dirties_first_split_not_a_gap():
    # A 1-char insert at offset 0 makes the FIRST split dirty (re-extracted
    # WHOLE, with the new char in context) — NOT a contextless 1-char gap.
    # Unchanged later splits carry, shifted.
    a, b = "alpha section one. ", "beta section two."
    old = a + b
    new = "x" + old
    segs = [_seg("f::s0", 0, len(a)), _seg("f::s1", len(a), len(b))]
    carried, dirty = I.classify_prior_splits(segs, old, new)
    assert [c["id"] for c in carried] == ["f::s1"]          # unchanged carries
    assert carried[0]["new_start"] == new.index("beta")     # shifted +1
    assert dirty == [(0, new.index("beta"))]                # whole s0 + "x"


def test_remap_span_inside_and_straddling():
    carried = [{"id": "s", "old_start": 100, "old_len": 50, "new_start": 130}]
    assert I.remap_span(carried, 110, 20) == 140              # inside → +30
    assert I.remap_span(carried, 140, 20) is None             # straddles end
    assert I.remap_span(carried, 10, 5) is None               # outside


def test_classify_chunks_rules():
    known = {f"k{i}" for i in range(9)}
    chunks = {
        "carried-split": [{"sha": "x1"}, {"sha": "x2"}],
        "fresh-split": [{"sha": "k0"}, {"sha": "k1"}, {"sha": "k2"},
                        {"sha": "k3"}, {"sha": "NEW"}, {"sha": "k5"},
                        {"sha": "k6"}, {"sha": "k7"}, {"sha": "k8"}],
    }
    I.classify_chunks(chunks, {"carried-split"}, known)

    assert all(c["clean"] for c in chunks["carried-split"])
    flags = [c["clean"] for c in chunks["fresh-split"]]
    # Walk: hashes → [T×4, F, T×4]; edges (new split boundary) →
    # idx 0 and 8 dirty; adjacency (one pass) → neighbours of 0, 4, 8
    # (idx 1, 3, 5, 7) dirty. Interior hash-known chunks at 2 and 6
    # survive — reusable embeddings inside a rebalanced split.
    assert flags == [False, False, True, False, False,
                     False, True, False, False]


def test_reuse_rollup_counts_carried_and_clean():
    from engine.phases.ingestion_splitter import reuse_rollup

    splits_diff = {
        "f::split_00::rest": "clean",
        "f::split_01": "clean",
        "f::split_02": "clean",
        "f::region_00": "dirty",
    }
    split_chunks = {
        "f::split_00::rest": [{"clean": True}, {"clean": True}],
        "f::split_01": [{"clean": True}],
        "f::region_00": [{"clean": False}, {"clean": False}, {"clean": True}],
    }
    roll = reuse_rollup(splits_diff, split_chunks)
    assert roll["splits"] == {"clean": 3, "dirty": 1, "total": 4}
    assert roll["chunks"] == {"clean": 4, "dirty": 2, "total": 6}
    # Empty inputs are well-defined zeroes, not a crash.
    assert reuse_rollup(None, None) == {
        "splits": {"clean": 0, "dirty": 0, "total": 0},
        "chunks": {"clean": 0, "dirty": 0, "total": 0},
    }


def test_carry_remapped_facts_shifts_offsets_preserves_identity(
        tmp_path, _vault):
    fact = {"id": "fact-mv-01", "summary": "moved fact",
            "extracted_at": "2026-07-01T00:00:00Z",
            "evidence": [{"file_path": "a.md", "file_offset": 110,
                          "file_length": 20, "text": "the quote"}]}
    gone = {"id": "fact-gone", "summary": "in the rewritten region",
            "evidence": [{"file_path": "a.md", "file_offset": 10,
                          "file_length": 5}]}
    d = _canonical("/in/x.md", {"a.md": "body"},
                   facts={"work": [fact, gone]})

    remap = {"a.md": [{"id": "s", "old_start": 100, "old_len": 50,
                       "new_start": 130}]}
    dest = tmp_path / "facts"
    out = I.carry_remapped_facts(
        remap, set(), [d / "stages" / "03-extraction" / "facts"], dest)

    assert len(out.get("work", [])) == 1
    row = json.loads(out["work"][0])
    assert row["id"] == "fact-mv-01"                         # identity
    assert row["extracted_at"] == "2026-07-01T00:00:00Z"     # og mint time
    assert row["evidence"][0]["file_offset"] == 140          # +30 shift
    assert row["evidence"][0]["text"] == "the quote"         # quote intact
    # And the bucket got the same line.
    assert json.loads((dest / "work.jsonl").read_text().splitlines()[0]) == row


def test_reuse_phase_drops_carried_splits_of_dirty_docs(tmp_path):
    splits = [
        _doc("b.md", "kept text", doc_id="b.md::split_00"),   # carried
        _doc("b.md", "fresh text", doc_id="b.md::region_00::split_00"),
    ]
    out = _preflight(tmp_path, {
        "docs": splits, "all_docs": splits,
        "documents_diff": {"b.md": I.DIRTY},
        "splits_diff": {"b.md::split_00": "clean",
                        "b.md::region_00::split_00": "dirty"},
    })

    assert [d.id for d in out["docs"]] == ["b.md::region_00::split_00"]
    assert out["carried_split_ids"] == ["b.md::split_00"]
    assert out["reused_fids"] == []


def test_splitter_rebalance_end_to_end(tmp_path, _vault):
    """A document edited in the middle: prior splits carry with their
    ids, the edited region re-splits fresh, chunks classify, and the
    remap table supports the fact carry."""
    from kernel.enums import PhaseName
    from engine.jobs.pipeline_job import PipelineJob

    part_a = ("Morning pages. " * 40).strip() + "\n\n"
    part_b = ("Work notes from the office day. " * 40).strip() + "\n\n"
    part_c = ("Evening reflection on the week. " * 40).strip() + "\n"
    old = part_a + part_b + part_c
    new = part_a + ("Completely rewritten middle block. " * 45) + part_c

    # Canonical prior: the old md + a splitter marker with 3 segments.
    from engine.vault import file_state_dir
    fdir = file_state_dir("/in/j.md")
    docs_dir = fdir / "stages" / "00-ingestion" / "documents"
    docs_dir.mkdir(parents=True)
    (docs_dir / "j.md.md").write_text(old, encoding="utf-8")
    marker_dir = fdir / "stages" / "00-ingestion"
    (marker_dir / "phase_3_marker.json").write_text(json.dumps({
        "splits": [
            {"id": "j.md::split_00", "split_of": "j.md",
             "origin_char": 0, "content_len": len(part_a)},
            {"id": "j.md::split_01", "split_of": "j.md",
             "origin_char": len(part_a), "content_len": len(part_b)},
            {"id": "j.md::split_02", "split_of": "j.md",
             "origin_char": len(part_a) + len(part_b),
             "content_len": len(part_c)},
        ],
    }), encoding="utf-8")

    doc = _doc("j.md", new)
    prior = I.prior_state_for_sources(["/in/j.md"])
    job = PipelineJob({
        "all_docs": [doc], "budget_tokens": 25_000,
        "combine_small": False, "carve_first": False,
        "prior_state": prior,
    }, only=(PhaseName.INGESTION_SPLITTER,))
    out = job.run(job.initial_input(), None).data

    ids = [d.id for d in out["docs"]]
    assert "j.md::split_00" in ids and "j.md::split_02" in ids  # carried
    # The rewritten middle RECLAIMS the id of the split it replaces
    # (split_01) rather than minting a synthetic "region_NN".
    assert "j.md::split_01" in ids
    assert not any(i.startswith("j.md::region_") for i in ids)
    assert out["splits_diff"]["j.md::split_00"] == "clean"
    assert out["splits_diff"]["j.md::split_02"] == "clean"
    assert out["splits_diff"]["j.md::split_01"] == "dirty"   # reclaimed, re-split
    # Carried split 02 shifted: remap carries the delta for facts.
    (c02,) = [c for c in out["reuse_remap"]["j.md"] if c["id"] == "j.md::split_02"]
    assert c02["new_start"] == new.index(part_c)
    # Chunks exist for every split, classified.
    for i in ids:
        assert out["split_chunks"][i], f"no chunks for {i}"
        assert all("clean" in c for c in out["split_chunks"][i])
    assert all(c["clean"] for c in out["split_chunks"]["j.md::split_00"])


def test_rebalance_reclaims_head_split_id_not_region(tmp_path, _vault):
    """An edit inside split_00's head re-splits that span and RECLAIMS
    the id `split_00::head` (the prior split it replaces) instead of a
    synthetic `region_NN`; the head's rest + later splits carry."""
    from engine.phases.ingestion_splitter import compute_stage0

    head = "HEAD line.\n" * 30
    rest = "REST block.\n" * 60
    tail = "TAIL end.\n" * 30
    old = head + rest + tail
    new = old[:120] + "\ninserted\n" + old[120:]   # edit inside the head

    from engine.vault import file_state_dir
    fdir = file_state_dir("/in/j.md")
    docs_dir = fdir / "stages" / "00-ingestion" / "documents"
    docs_dir.mkdir(parents=True)
    (docs_dir / "j.md.md").write_text(old, encoding="utf-8")
    (fdir / "stages" / "00-ingestion" / "phase_3_marker.json").write_text(
        json.dumps({"splits": [
            {"id": "j.md::split_00::head", "origin_char": 0,
             "content_len": len(head)},
            {"id": "j.md::split_00::rest", "origin_char": len(head),
             "content_len": len(rest)},
            {"id": "j.md::split_01", "origin_char": len(head) + len(rest),
             "content_len": len(tail)},
        ]}), encoding="utf-8")

    out = compute_stage0({
        "all_docs": [_doc("j.md", new)], "budget_tokens": 25_000,
        "prior_state": I.prior_state_for_sources(["/in/j.md"]),
    })
    sd = out["splits_diff"]
    assert sd["j.md::split_00::head"] == "dirty"     # reclaimed, re-split
    assert sd["j.md::split_00::rest"] == "clean"     # carried
    assert sd["j.md::split_01"] == "clean"           # carried
    assert not any("region_" in i for i in sd)


def test_rebalance_resplit_only_over_factor(tmp_path, _vault):
    """A merged dirty region stays ONE split until it exceeds
    budget*FACTOR; a small dirty edit is not re-split into pieces, a large
    one is."""
    from engine.phases.ingestion_splitter import compute_stage0

    a = "alpha section. " * 4
    c = "gamma section. " * 4
    old = a + "beta. " + c

    def _run(mid: str):
        from engine.vault import file_state_dir
        fdir = file_state_dir("/in/j.md")
        docs_dir = fdir / "stages" / "00-ingestion" / "documents"
        docs_dir.mkdir(parents=True, exist_ok=True)
        (docs_dir / "j.md.md").write_text(old, encoding="utf-8")
        (fdir / "stages" / "00-ingestion" / "phase_3_marker.json").write_text(
            json.dumps({"splits": [
                {"id": "j.md::s0", "origin_char": 0, "content_len": len(a)},
                {"id": "j.md::s1", "origin_char": len(a), "content_len": 6},
                {"id": "j.md::s2", "origin_char": len(a) + 6,
                 "content_len": len(c)},
            ]}), encoding="utf-8")
        out = compute_stage0({
            "all_docs": [_doc("j.md", a + mid + c)], "budget_tokens": 40,
            "prior_state": I.prior_state_for_sources(["/in/j.md"])})
        return out["splits_diff"]

    # Small edit → the dirty middle stays ONE split.
    small = _run("beta rewritten. ")
    assert sum(1 for v in small.values() if v == "dirty") == 1

    # Large edit (well over budget*1.5) → the dirty middle re-splits.
    big = _run("rewritten clause number %d. " % 0 + "extra words here " * 200)
    assert sum(1 for v in big.values() if v == "dirty") >= 2


def test_loaded_marker_dirty_doc_carries_unchanged_splits(tmp_path, _vault):
    """Full-lane regression (9dnx): a DIRTY document whose splits are
    LOADED from the fast marker must still carry the splits that did not
    change — NOT coarsely dirty every split of the changed file (which
    would re-extract carried splits and defeat the fact carry)."""
    from engine.phases.ingestion_splitter import compute_stage0

    part_a = ("Morning pages. " * 40).strip() + "\n\n"
    part_b = ("Work notes from the office day. " * 40).strip() + "\n\n"
    part_c = ("Evening reflection on the week. " * 40).strip() + "\n"
    old = part_a + part_b + part_c
    new = part_a + ("Completely rewritten middle block. " * 45) + part_c

    # Canonical prior: old md + prior splitter marker (3 segments).
    from engine.vault import file_state_dir
    fdir = file_state_dir("/in/j.md")
    docs_dir = fdir / "stages" / "00-ingestion" / "documents"
    docs_dir.mkdir(parents=True)
    (docs_dir / "j.md.md").write_text(old, encoding="utf-8")
    (fdir / "stages" / "00-ingestion" / "phase_3_marker.json").write_text(
        json.dumps({"splits": [
            {"id": "j.md::split_00", "split_of": "j.md",
             "origin_char": 0, "content_len": len(part_a)},
            {"id": "j.md::split_01", "split_of": "j.md",
             "origin_char": len(part_a), "content_len": len(part_b)},
            {"id": "j.md::split_02", "split_of": "j.md",
             "origin_char": len(part_a) + len(part_b),
             "content_len": len(part_c)},
        ]}), encoding="utf-8")

    # Seed the RUN dir's marker with the fast lane's NEW layout so
    # load_splits_from_marker fires (carried ids keep their names;
    # the changed middle is a region).
    run_marker = tmp_path / "stages" / "00-ingestion" / "phase_3_marker.json"
    run_marker.parent.mkdir(parents=True)
    c_start = new.index(part_c)
    run_marker.write_text(json.dumps({"splits": [
        {"id": "j.md::split_00", "split_of": "j.md",
         "origin_char": 0, "content_len": len(part_a)},
        {"id": "j.md::region_00", "split_of": "j.md",
         "origin_char": len(part_a), "content_len": c_start - len(part_a)},
        {"id": "j.md::split_02", "split_of": "j.md",
         "origin_char": c_start, "content_len": len(part_c)},
    ]}), encoding="utf-8")

    out = compute_stage0({
        "all_docs": [_doc("j.md", new)], "budget_tokens": 25_000,
        "run_dir": str(tmp_path),
        "prior_state": I.prior_state_for_sources(["/in/j.md"]),
    })

    assert out["splits_loaded_from_marker"] is True
    sd = out["splits_diff"]
    assert sd["j.md::split_00"] == "clean"   # unchanged head carries
    assert sd["j.md::split_02"] == "clean"   # unchanged tail carries
    assert sd["j.md::region_00"] == "dirty"  # only the edit re-extracts
    # Carried tail shifted; remap carries the new offset for facts.
    (c02,) = [c for c in out["reuse_remap"]["j.md"]
              if c["id"] == "j.md::split_02"]
    assert c02["new_start"] == c_start


def test_full_resume_wipes_stale_extraction_partials(tmp_path, _vault):
    """Reviewer blocker on #1124: a paused/cancelled full extraction
    leaves partial facts/entity jsonl; the TIMEPROP-boundary preflight
    must wipe them before the LLM phase appends (no duplicates on
    resume-from-start), and it must fire WITHOUT the splitter phase."""
    from kernel.enums import PhaseName

    from engine.models import Mode
    from engine.phases.extraction import extraction_stage_hooks
    from engine.phases.stage_run import StageRunContext

    run_dir = tmp_path / "run"
    facts = run_dir / "stages" / "03-extraction" / "facts"
    ents = run_dir / "stages" / "04-entities" / "entities"
    facts.mkdir(parents=True)
    ents.mkdir(parents=True)
    (facts / "work.jsonl").write_text('{"summary": "stale"}\n')
    (ents / "alice.jsonl").write_text('{"name": "stale"}\n')

    ctx = StageRunContext(
        run_dir=run_dir, mode=Mode.TEE, resume_from="start",
        log_write=lambda *a: None, log_stage=lambda *a: None,
        emit=lambda *a, **k: None,
        reemit_total=lambda *a: None, progress_tracker=None,
        live_hook=None, mark_run_terminal=lambda *a, **k: None,
        env=None,
    )
    hooks = extraction_stage_hooks(ctx, lambda reason: None)
    preflight = hooks["on_stage_done"][PhaseName.TIMEPROP]
    d = _doc("f", "body")
    preflight({"docs": [d], "all_docs": [d]})
    assert list(facts.glob("*.jsonl")) == []
    assert list(ents.glob("*.jsonl")) == []


def test_full_job_composition_is_explicit():
    from kernel.enums import PhaseName

    from engine.jobs.ingestion_full_job import IngestionFullJob

    names = [n for n, _ in IngestionFullJob({}).phase_specs()]
    assert names[0] is PhaseName.TIMEPROP
    assert PhaseName.INGESTION_SPLITTER not in names
    assert PhaseName.INGESTION_VISION not in names


def test_extraction_phase_preserves_carried_items():
    """Reviewer blocker: carried items seeded by the preflight must
    survive ExtractionPhase.run_main — the empty-docs exit (all-clean
    re-ingest) must pass them through, not blank them."""
    from kernel.abstractions import PhaseResult

    from engine.phases.extraction_llm import ExtractionPhase

    item = _item_like()
    ph = ExtractionPhase.__new__(ExtractionPhase)
    ph.init_from_memory(PhaseResult({
        "docs": [], "items": [item],
        "extract_calls": [{"chunk_id": "c"}],
    }))
    out = ph.run_main(object()).data
    assert out["items"] == [item]
    assert out["extract_calls"] == [{"chunk_id": "c"}]


def _item_like():
    from engine.phases.extraction import _item_from_dict

    return _item_from_dict({
        "id": "fact-og-0001", "summary": "carried",
        "extracted_at": "2026-07-01T00:00:00Z",
        "topics": ["work"], "type": "fact", "evidence": [],
    })


# ═══ Slice 3: per-fact revalidation (spec § Incremental Updates) ═════════════


def _fact_row(fid_evidence: list[tuple[str, int, int, str]], *,
              fact_id="fact-x", summary="s", topics=("work",), **extra):
    return {
        "id": fact_id, "summary": summary, "type": "fact",
        "extracted_at": "2026-07-01T00:00:00Z",
        "topics": list(topics),
        "evidence": [{"file_path": f, "file_offset": o,
                      "file_length": n, "text": t}
                     for f, o, n, t in fid_evidence],
        **extra,
    }


def _facts_dir_of(d):
    return d / "stages" / "03-extraction" / "facts"


def test_triage_same_edited_deleted_rollup(tmp_path, _vault):
    """Three-way classification: verbatim survivor → SAME (offset
    rewritten, deferred); edited quote → ALTERED candidate carrying
    before/after; fully-gone quote → DELETED."""
    same = _fact_row([("a.md", 10, 9, "the quote")], fact_id="fact-mv")
    edited = _fact_row([("a.md", 0, 23, "Alice was hired by Acme")],
                       fact_id="fact-ed", summary="hire")
    gone = _fact_row([("a.md", 40, 24, "Bob secretly runs a shop")],
                     fact_id="fact-gn", summary="gone")
    d = _canonical("/in/x.md", {"a.md": "old"},
                   facts={"work": [same, edited, gone]})

    new = ("prefix words the quote survives here. "
           "The board confirmed Alice was fired by Acme.")
    same_by, cands, deleted = I.triage_dirty_facts(
        {"a.md"}, {}, set(), [_facts_dir_of(d)], {"a.md": [(0, new)]})

    (kept,) = same_by["a.md"]
    assert kept["fact_id"] == "fact-mv"
    ev = kept["record"]["evidence"][0]
    assert new[ev["file_offset"]:ev["file_offset"] + ev["file_length"]] \
        == "the quote"
    assert ev["approximate"] is False

    (c,) = cands["a.md"]
    assert c["fact_id"] == "fact-ed"
    q = c["quotes"][0]
    assert q["status"] == "edited" and "fired" in q["after"]

    assert [g["id"] for g in deleted] == ["fact-gn"]


def test_triage_altered_dedup_across_topics(tmp_path, _vault):
    """A multi-topic fact resolves to ONE candidate, not one per topic."""
    edited = _fact_row([("a.md", 0, 23, "Alice was hired by Acme")],
                       fact_id="fact-ed", topics=("work", "health"))
    d = _canonical("/in/x.md", {"a.md": "old"},
                   facts={"work": [edited], "health": [edited]})
    _same, cands, _del = I.triage_dirty_facts(
        {"a.md"}, {}, set(), [_facts_dir_of(d)],
        {"a.md": [(0, "Alice was fired by Acme instead")]})
    assert [c["fact_id"] for c in cands["a.md"]] == ["fact-ed"]


def test_triage_skips_no_longer_supported_carried_and_legacy(tmp_path, _vault):
    """A line an older vault saved for a fact no longer supported is not
    carried forward; remappable spans belong to the carry lane; legacy
    id-less facts re-extract. None reaches same / candidates / deleted."""
    unsupported = _fact_row([("a.md", 0, 4, "gone")], fact_id="fact-dead",
                            invalidated_at="2026-06-01T00:00:00Z",
                            invalidated_by=None)
    remappable = _fact_row([("a.md", 110, 20, "q")], fact_id="fact-ok")
    legacy = dict(_fact_row([("a.md", 0, 9, "vanished")]), id=None)
    d = _canonical("/in/x.md", {"a.md": "old"},
                   facts={"work": [unsupported, remappable, legacy]})

    same_by, cands, deleted = I.triage_dirty_facts(
        {"a.md"},
        {"a.md": [{"id": "s", "old_start": 100, "old_len": 50,
                   "new_start": 130}]},
        set(), [_facts_dir_of(d)],
        {"a.md": [(0, "text without either quote")]})
    assert not same_by and not cands and not deleted


def test_build_reval_payload_assigns_and_marks(_vault):
    """Prior facts route to the split owning their text; each split gets
    its new text marked against the old document."""
    from engine.phases.extraction import _build_reval_payload

    _canonical("/in/x.md", {"a.md": "Alice was hired by Acme."})
    doc_paths = I.prior_state_for_sources(["/in/x.md"])["doc_paths"]
    split = _doc("a.md", "The board confirmed Alice was fired by Acme.",
                 doc_id="a.md::region_00::split_00")
    split.origin_char = 0
    cand = {"fact_id": "fact-ed", "extracted_at": "t", "summary": "hire",
            "quotes": [{"before": "Alice was hired by Acme",
                        "after": "Alice was fired by Acme",
                        "status": "edited"}],
            "record": _fact_row([("a.md", 0, 23, "Alice was hired by Acme")],
                                fact_id="fact-ed")}
    payload = _build_reval_payload([split], {}, {"a.md": [cand]}, doc_paths)

    slot = payload["a.md::region_00::split_00"]
    assert [c["fact_id"] for c in slot["altered"]] == ["fact-ed"]
    assert "<BASEVAULT:INSERTED>" in slot["marked_content"]
    assert "<BASEVAULT:EDITED>" in slot["marked_content"]
    assert slot["changed_ranges"]


def test_build_prompt_revalidation_contract():
    from engine.phases.extraction import _build_prompt

    doc = _doc("a.md", "current text", doc_id="a.md::split_00")
    plain = _build_prompt(doc)
    assert _build_prompt(doc, None) == plain           # cache-safe default

    reval = {"plain_content": "current text",
             "marked_content": "current <BASEVAULT:INSERTED>text</BASEVAULT:INSERTED>",
             "unchanged": [{"fact_id": "fact-u", "summary": "u",
                            "quote": "old u"}],
             "altered": [{"fact_id": "fact-a", "summary": "a",
                          "quotes": [{"before": "was hired",
                                      "after": "was fired",
                                      "status": "edited"}]}]}
    p = _build_prompt(doc, reval)
    assert "REVALIDATION" in p
    assert "<BASEVAULT:INSERTED>text" in p             # marked content swapped
    assert '"fact-u"' in p and '"fact-a"' in p
    assert "fully_valid" in p and "partially_valid" in p and "invalid" in p
    assert "was fired" in p                            # after in the changes
    assert "revalidates" not in p and "invalidates" not in p
    # The change-marked document is inside the shared PAYLOAD fence, and the
    # REVALIDATION block sits clearly BELOW it (payload not mid-prompt).
    assert "BEGIN PAYLOAD" in p and "END PAYLOAD" in p
    assert "REVALIDATION (below the payload)" in p
    # The payload fence closes before the revalidation block begins.
    assert p.index("END PAYLOAD") < p.index("REVALIDATION (below the payload)")
    # The marked content stayed INSIDE the payload fence (fence not re-added).
    assert p.index("BEGIN PAYLOAD") < p.index("<BASEVAULT:INSERTED>text") \
        < p.index("END PAYLOAD")
    # split_summaries still requested on a revalidation split.
    assert "split_summaries" in p and "SPLIT SUMMARY" in p


def test_parse_verdicts_tolerant():
    from engine.phases.extraction import _parse_verdicts

    v = _parse_verdicts(json.dumps({"items": [], "verdicts": [
        {"fact_id": "f1", "verdict": "fully_valid"},
        {"fact_id": "f2", "verdict": "PARTIALLY_VALID", "summary": "new"},
        {"fact_id": "f3", "verdict": "invalid"},
        {"fact_id": "", "verdict": "invalid"},          # dropped: no id
        {"fact_id": "f4", "verdict": "bogus"},          # dropped: bad verdict
    ]}))
    assert set(v) == {"f1", "f2", "f3"}
    assert v["f2"]["verdict"] == "partially_valid" and v["f2"]["summary"] == "new"
    assert _parse_verdicts(json.dumps({"items": []})) == {}
    assert _parse_verdicts("not json {{{") == {}
    assert _parse_verdicts(json.dumps({"verdicts": "f1"})) == {}


def _phase(state=None):
    from engine.phases.extraction_llm import ExtractionPhase
    ph = ExtractionPhase.__new__(ExtractionPhase)
    ph._state = state or {}
    return ph


def _same_rec(fid, quote, off=0):
    return {"fact_id": fid, "extracted_at": "2026-01-01T00:00:00Z",
            "summary": "s", "quote": quote,
            "record": _fact_row([("a.md", off, len(quote), quote)],
                                fact_id=fid)}


def _alt_rec(fid, before, after):
    return {"fact_id": fid, "extracted_at": "2026-01-01T00:00:00Z",
            "summary": "s",
            "quotes": [{"before": before, "after": after, "status": "edited"}],
            "record": _fact_row([("a.md", 0, len(before), before)],
                                fact_id=fid)}


def test_apply_verdicts_same_default_keep_and_delete_invalid():
    doc = _doc("a.md", "Alice leads Product now.", doc_id="a.md::s")
    payload = {"unchanged": [_same_rec("fact-keep", "Alice leads Product"),
                             _same_rec("fact-kill", "Alice leads Product")],
               "altered": [], "changed_ranges": []}
    # fact-keep unmentioned → kept; fact-kill explicitly invalid → deleted.
    verdicts = {"fact-kill": {"verdict": "invalid"}}
    live, missing, _removed = _phase()._apply_verdicts(doc, [], verdicts, payload)
    assert not missing
    assert [i.fact_id for i in live] == ["fact-keep"]


def test_apply_verdicts_altered_fully_partial_invalid():
    doc = _doc("a.md", "Alice was fired by Acme. Bob now leads Sales.",
               doc_id="a.md::s")
    payload = {"unchanged": [],
               "altered": [_alt_rec("fact-full", "Alice was hired by Acme",
                                    "Alice was fired by Acme"),
                           _alt_rec("fact-part", "Bob leads Ops",
                                    "Bob now leads Sales"),
                           _alt_rec("fact-inv", "Carol joined", "gone")],
               "changed_ranges": []}
    verdicts = {
        "fact-full": {"verdict": "fully_valid"},
        "fact-part": {"verdict": "partially_valid", "summary": "Bob→Sales",
                      "evidence": [{"text": "Bob now leads Sales"}]},
        "fact-inv": {"verdict": "invalid"},
    }
    live, missing, _removed = _phase()._apply_verdicts(doc, [], verdicts, payload)
    assert not missing
    full = next(i for i in live if i.fact_id == "fact-full")
    assert full.evidence[0].text == "Alice was fired by Acme"   # re-grounded
    part = next(i for i in live if i.fact_id == "fact-part")
    assert part.summary == "Bob→Sales"
    assert part.evidence[0].text == "Bob now leads Sales"
    assert {i.fact_id for i in live} == {"fact-full", "fact-part"}  # fact-inv deleted


def test_apply_verdicts_altered_missing_verdict_deletes_fail_closed():
    """FAIL CLOSED: an ALTERED fact the model never adjudicated is deleted,
    NEVER kept live with its now-stale summary against
    the changed evidence. A prior 'Alice was hired' whose quote changed to
    'Alice was fired' must not survive live by omission."""
    doc = _doc("a.md", "Alice was fired by Acme.", doc_id="a.md::s")
    payload = {"unchanged": [],
               "altered": [_alt_rec("fact-x", "Alice was hired by Acme",
                                    "Alice was fired by Acme")],
               "changed_ranges": []}
    live, missing, _removed = _phase()._apply_verdicts(doc, [], {}, payload)
    assert missing == ["fact-x"]
    assert [i.fact_id for i in live] == []              # NOT kept live


def test_apply_verdicts_stamps_per_run_lineage():
    """Each live fact records how it entered THIS run: a carried-unchanged
    prior fact is 'same', a re-grounded altered one is 'altered', a freshly
    extracted one is 'new'."""
    from engine.schema import EvidenceSpan, ExtractedItem

    content = "Alice was fired by Acme. Brand new clause here."
    doc = _doc("a.md", content, doc_id="a.md::s")
    payload = {
        "unchanged": [_same_rec("fact-same", "Alice was fired by Acme")],
        "altered": [_alt_rec("fact-alt", "Alice was hired",
                             "Alice was fired by Acme")],
        "changed_ranges": [(len("Alice was fired by Acme. "), len(content))],
    }
    verdicts = {"fact-alt": {"verdict": "fully_valid"}}
    new = ExtractedItem(item_type="fact", summary="s",
                        evidence=[EvidenceSpan(text="Brand new clause",
                                               source_ref="")],
                        fact_id="fact-new", topics=["work"])
    live, _missing, _removed = _phase()._apply_verdicts(
        doc, [new], verdicts, payload)
    lineage = {i.fact_id: i.lineage for i in live}
    assert lineage == {"fact-same": "same", "fact-alt": "altered",
                       "fact-new": "new"}


def test_dedup_new_facts_by_change_overlap():
    """A new fact grounded in unchanged text is a re-derivation → dropped;
    one overlapping a changed region is kept; an unlocatable one is kept."""
    from engine.schema import EvidenceSpan, ExtractedItem
    content = "Unchanged intro sentence. Brand new inserted clause here."
    changed = [(len("Unchanged intro sentence. "), len(content))]

    def item(text):
        return ExtractedItem(item_type="fact", summary="s",
                             evidence=[EvidenceSpan(text=text, source_ref="")],
                             topics=["work"])
    out, from_removed = _phase()._dedup_new(
        [item("Unchanged intro sentence"),         # entirely unchanged → drop
         item("Brand new inserted clause"),        # overlaps change → keep
         item("not present anywhere")],            # unlocatable → keep
        changed, content)
    assert [i.evidence[0].text for i in out] == \
        ["Brand new inserted clause", "not present anywhere"]
    assert from_removed == []


_OLD_NOTE = ("# Garden log\n\nThe allotment on Wren Lane has a new water butt."
             "\n\nThe beekeeping club meets on the second Sunday at Hollin "
             "Farm. Tomas Brandt keeps four hives there.\n\nThe tomato "
             "seedlings went into the greenhouse in May.\n")
_NEW_NOTE = ("# Garden log\n\nThe allotment on Wren Lane has a new water butt."
             "\n\nThe tomato seedlings went into the greenhouse in May.\n")


def _new_fact(quote):
    from engine.schema import EvidenceSpan, ExtractedItem
    return ExtractedItem(item_type="fact", summary="s",
                         evidence=[EvidenceSpan(text=quote, source_ref="")],
                         topics=["other"])


def test_dedup_new_drops_a_new_fact_quoting_removed_text():
    """A reload shows the model the removed paragraph as DELETED context.
    A new fact it extracts from there, quote verbatim in the removed text
    and absent from the new text, is dropped, not kept as current."""
    out, from_removed = _phase()._dedup_new(
        [_new_fact("Tomas Brandt keeps four hives there"),
         _new_fact("beekeeping club meets on the second Sunday")],
        [], _NEW_NOTE, _OLD_NOTE)
    assert out == []
    assert from_removed == ["Tomas Brandt keeps four hives there",
                            "beekeeping club meets on the second Sunday"]


def _fact_quoting(*quotes):
    from engine.schema import EvidenceSpan, ExtractedItem
    return ExtractedItem(item_type="fact", summary="s",
                         evidence=[EvidenceSpan(text=q, source_ref="")
                                   for q in quotes],
                         topics=["other"])


def test_dedup_new_checks_every_quote_of_a_fact():
    """A fact whose first quote is new text but whose second comes from
    the removed paragraph is dropped. A fact with two quotes in the new
    text is kept when either is in a changed region."""
    old = "Alice joined Northwind. Bob keeps bees at Hollin Farm. Carol paints."
    new = "Alice joined Northwind. Dana opened a bakery. Carol paints."
    changed = [(new.index("Dana"), new.index(" Carol"))]
    out, from_removed = _phase()._dedup_new(
        [_fact_quoting("Dana opened a bakery", "Bob keeps bees"),
         _fact_quoting("Alice joined Northwind", "Dana opened a bakery"),
         _fact_quoting("Alice joined Northwind", "Carol paints")],
        changed, new, old)
    assert [[e.text for e in i.evidence] for i in out] == [
        ["Alice joined Northwind", "Dana opened a bakery"]]
    assert from_removed == ["Bob keeps bees"]


def test_dedup_new_drops_a_quote_crossing_into_removed_text():
    """The word diff counts the removed paragraph's first word, "The", as
    unchanged (the next paragraph starts with it too), so a quote that
    starts there crosses from unchanged into removed text. It is still
    dropped: its old occurrence overlaps the removed text."""
    from engine.incremental import diff_align
    gone_start = _OLD_NOTE.index("The beekeeping")
    assert any(tag == "equal" and o_s <= gone_start < o_e
               for tag, o_s, o_e, _a, _b in diff_align(_OLD_NOTE, _NEW_NOTE))
    out, from_removed = _phase()._dedup_new(
        [_new_fact("The beekeeping club meets on the second Sunday")],
        [], _NEW_NOTE, _OLD_NOTE)
    assert out == []
    assert from_removed == ["The beekeeping club meets on the second Sunday"]


def test_dedup_new_keeps_slightly_off_and_insertion_only_quotes():
    """Only quotes from removed text go. A slightly-off quote (in neither
    text) is kept, as at a first extraction, and so is an old quote whose
    only change is an insertion inside it."""
    old = "Alice joined Northwind in 2021. Bob leads Sales."
    new = "Alice joined Northwind as an engineer in 2021. Bob leads Sales."
    out, from_removed = _phase()._dedup_new(
        [_new_fact("Alice joined Northwind in early 2021"),   # slightly off
         _new_fact("Alice joined Northwind in 2021")],        # insertion only
        [(len("Alice joined Northwind "),
          len("Alice joined Northwind as an engineer "))], new, old)
    assert [i.evidence[0].text for i in out] == [
        "Alice joined Northwind in early 2021",
        "Alice joined Northwind in 2021"]
    assert from_removed == []


def test_dedup_new_drops_a_rederived_fact_when_the_edit_only_removed_text():
    """A reload whose only change is a removed paragraph has no inserted or
    edited text. A new fact quoting the unchanged text re-derives a fact
    already kept, so it is dropped, not kept as a second copy."""
    from engine.incremental import changed_new_ranges
    changed = changed_new_ranges(_OLD_NOTE, _NEW_NOTE)
    assert changed == []
    out, from_removed = _phase()._dedup_new(
        [_new_fact("The allotment on Wren Lane has a new water butt."),
         _new_fact("The tomato seedlings went into the greenhouse in May.")],
        changed, _NEW_NOTE, _OLD_NOTE)
    assert out == [] and from_removed == []


def test_dedup_new_keeps_every_fact_of_a_split_with_no_old_match():
    """A wholly new split (nothing of it in the old text) is all changed
    region, so its facts are kept."""
    from engine.incremental import changed_new_ranges
    content = "Priya Raman opened a pottery studio on Mill Street in June."
    changed = changed_new_ranges(_OLD_NOTE, content)
    out, _removed = _phase()._dedup_new(
        [_new_fact("Priya Raman opened a pottery studio"),
         _new_fact("on Mill Street in June")],
        changed, content, "")
    assert [i.evidence[0].text for i in out] == [
        "Priya Raman opened a pottery studio", "on Mill Street in June"]


def test_partially_valid_prior_fact_keeps_its_id_through_a_reload():
    """A prior fact judged still true with a changed detail is updated in
    place: new summary and quote, same fact id."""
    doc = _doc("a.md", "Bob now leads Sales.", doc_id="a.md::s")
    payload = {"unchanged": [],
               "altered": [_alt_rec("fact-bob", "Bob leads Ops",
                                    "Bob now leads Sales")],
               "changed_ranges": []}
    verdicts = {"fact-bob": {"verdict": "partially_valid",
                             "summary": "Bob leads Sales",
                             "evidence": [{"text": "Bob now leads Sales"}]}}
    live, missing, _removed = _phase()._apply_verdicts(doc, [], verdicts, payload)
    assert not missing
    assert [(i.fact_id, i.summary) for i in live] == [("fact-bob", "Bob leads Sales")]


def test_validate_pure_verdict_response_scoped_to_candidate_ids():
    """A zero-items response with verdicts is OK ONLY when every verdict id
    is a candidate id the phase actually carries. A spurious verdict array
    on a split with no candidates — or fabricated / mixed ids — stays
    SUCCESS_EMPTY (retry path), so an empty extraction can't bypass it."""
    from kernel.enums import LlmStatus

    doc = _doc("a.md", "current text", doc_id="a.md::s")
    verdict = json.dumps({"items": [], "verdicts": [
        {"fact_id": "fact-old", "verdict": "invalid"}]})

    # No revalidation payload → verdict-only stays SUCCESS_EMPTY (negative
    # regression: a non-revalidation extraction can't bypass it).
    ph = _phase()
    ph._docs = [doc]
    assert ph.validate(verdict) is LlmStatus.SUCCESS_EMPTY

    # Phase carries fact-old as a candidate → the verdict is legitimate.
    ph = _phase({"revalidation": {"a.md::s": {
        "altered": [{"fact_id": "fact-old"}], "unchanged": []}}})
    ph._docs = [doc]
    assert ph.validate(verdict) is None

    # Fabricated id (not a candidate) → SUCCESS_EMPTY.
    fab = json.dumps({"items": [], "verdicts": [
        {"fact_id": "fact-hallucinated", "verdict": "invalid"}]})
    assert ph.validate(fab) is LlmStatus.SUCCESS_EMPTY
    # Real + fabricated mix → SUCCESS_EMPTY (subset check fails).
    mix = json.dumps({"items": [], "verdicts": [
        {"fact_id": "fact-old", "verdict": "invalid"},
        {"fact_id": "fact-hallucinated", "verdict": "invalid"}]})
    assert ph.validate(mix) is LlmStatus.SUCCESS_EMPTY
    # Truly empty stays SUCCESS_EMPTY.
    assert ph.validate(json.dumps({"items": []})) is LlmStatus.SUCCESS_EMPTY
    assert ph.validate("   ") is LlmStatus.SUCCESS_EMPTY


def test_preflight_builds_payload_and_deletes_fact_whose_quote_is_gone(tmp_path, _vault):
    """Dirty document through the preflight: SAME + ALTERED become the
    per-split revalidation payload (deferred, not yet in items), and a
    fact whose quote is gone is deleted: no line in this job's facts."""
    same = _fact_row([("a.md", 0, 9, "the quote")], fact_id="fact-mv")
    edited = _fact_row([("a.md", 20, 23, "Alice was hired by Acme")],
                       fact_id="fact-ed")
    gone = _fact_row([("a.md", 60, 20, "Zoe painted a mural")],
                     fact_id="fact-gn")
    _canonical("/in/x.md", {"a.md": "old"},
               facts={"work": [same, edited, gone]})

    new_text = ("the quote survives here. The board confirmed Alice was "
                "fired by Acme entirely.")
    d = _doc("a.md", new_text, doc_id="a.md::region_00::split_00")
    d.origin_char = 0
    out = _preflight(tmp_path, {
        "docs": [d], "all_docs": [d],
        "documents_diff": {"a.md": I.DIRTY},
        "splits_diff": {d.id: "dirty"},
        "prior_state": I.prior_state_for_sources(["/in/x.md"]),
    })

    slot = out["revalidation"]["a.md::region_00::split_00"]
    assert {r["fact_id"] for r in slot["unchanged"]} == {"fact-mv"}
    assert {r["fact_id"] for r in slot["altered"]} == {"fact-ed"}
    # SAME facts are deferred — NOT materialized as live items yet.
    assert "fact-mv" not in {i.fact_id for i in out.get("items") or []}
    facts = tmp_path / "stages" / "03-extraction" / "facts"
    written = [json.loads(x)["id"] for f in sorted(facts.glob("*.jsonl"))
               for x in f.read_text().splitlines() if x.strip()]
    assert written == []
    assert out["revalidation_stats"]["deleted"] == 1


def test_run_main_applies_verdicts_and_deletes_invalid():
    """run_main end-to-end with a scripted env: prompt carries the
    revalidation section; a fully_valid altered fact re-enters the live
    set with its id; an invalid one is deleted: neither streamed to the
    facts files nor in the items."""
    from unittest.mock import patch

    from kernel.abstractions import PhaseResult
    from engine.phases.extraction_llm import ExtractionPhase

    doc = _doc("a.md", "Alice was fired by Acme now.",
               doc_id="a.md::region_00::split_00")
    doc.origin_char = 0
    reval = {doc.id: {
        "plain_content": doc.content,
        "marked_content": "Alice was <BASEVAULT:EDITED><BASEVAULT:OLD>hired"
                          "</BASEVAULT:OLD><BASEVAULT:NEW>fired</BASEVAULT:NEW>"
                          "</BASEVAULT:EDITED> by Acme now.",
        "changed_ranges": [(10, 15)],
        "unchanged": [],
        "altered": [_alt_rec("fact-keep", "Alice was hired by Acme",
                             "Alice was fired by Acme"),
                    _alt_rec("fact-drop", "Alice was hired by Acme",
                             "Alice was fired by Acme")],
    }}
    response = json.dumps({"split_summaries": [], "items": [], "verdicts": [
        {"fact_id": "fact-keep", "verdict": "fully_valid"},
        {"fact_id": "fact-drop", "verdict": "invalid"},
    ]})

    persisted: list = []
    ph = ExtractionPhase.__new__(ExtractionPhase)
    ph.init_from_memory(PhaseResult({
        "docs": [doc], "max_tokens": 100, "revalidation": reval,
        "on_split_complete":
            lambda d, items, summaries: persisted.extend(items),
    }))

    def _new_call(messages, max_tokens, prev, context=None):
        c = type("C", (), {})()
        c.messages, c.max_tokens, c.context = messages, max_tokens, context
        return c
    ph.new_call = _new_call

    class _Fut:
        def result(self):
            r = type("R", (), {})()
            r.payload = response
            return [r]

        def add_done_callback(self, cb):
            cb(self)

    class _Env:
        prompts: list = []

        def run(self, call):
            _Env.prompts.append(call.messages[-1]["content"])
            return _Fut()

    with patch("engine.phases.extraction_llm.set_call_category",
               lambda *a, **k: None), \
         patch("engine.phases.extraction_llm.record_call_counts",
               lambda *a, **k: None), \
         patch("engine.phases.extraction_llm.fire_stage_done",
               lambda *a, **k: None):
        out = ph.run_main(_Env()).data

    assert "REVALIDATION" in _Env.prompts[0]
    assert [i.fact_id for i in out["items"]] == ["fact-keep"]
    assert out["items"][0].evidence[0].text == "Alice was fired by Acme"
    assert [i.fact_id for i in persisted] == ["fact-keep"]



def _run_fresh_extraction(callback_after_state: bool):
    """One split, one response with two new facts, through run_main.
    Returns (items persisted by the stream callback, state items)."""
    from unittest.mock import patch

    from kernel.abstractions import PhaseResult
    from engine.phases.extraction_llm import ExtractionPhase

    doc = _doc("a.md", "Lunch with Alice. Dinner with Bob.",
               doc_id="a.md::region_00::split_00")
    doc.origin_char = 0
    response = json.dumps({"items": [
        {"type": "fact", "summary": "Alice had lunch",
         "evidence": [{"text": "Lunch with Alice.", "source_ref": "d"}],
         "topics": ["relationships"], "affect": [], "confidence": 0.9},
        {"type": "fact", "summary": "Bob had dinner",
         "evidence": [{"text": "Dinner with Bob.", "source_ref": "d"}],
         "topics": ["relationships"], "affect": [], "confidence": 0.9},
    ]})

    persisted: list = []
    ph = ExtractionPhase.__new__(ExtractionPhase)
    ph.init_from_memory(PhaseResult({
        "docs": [doc], "max_tokens": 100,
        "on_split_complete":
            lambda d, items, summaries: persisted.extend(items),
    }))

    def _new_call(messages, max_tokens, prev, context=None):
        c = type("C", (), {})()
        c.messages, c.max_tokens, c.context = messages, max_tokens, context
        return c
    ph.new_call = _new_call

    deferred: list = []

    def _run_deferred(*a, **k):
        # Called right after the state assembly parses the split: the
        # callback parses second, still before the phase returns.
        while deferred:
            deferred.pop(0)()

    class _Fut:
        def result(self):
            r = type("R", (), {})()
            r.payload = response
            return [r]

        def add_done_callback(self, cb):
            if callback_after_state:
                deferred.append(lambda: cb(self))
            else:
                cb(self)

    class _Env:
        def run(self, call):
            return _Fut()

    with patch("engine.phases.extraction_llm.set_call_category",
               lambda *a, **k: None), \
         patch("engine.phases.extraction_llm.record_call_counts",
               _run_deferred), \
         patch("engine.phases.extraction_llm.fire_stage_done",
               lambda *a, **k: None):
        out = ph.run_main(_Env()).data
    return persisted, out["items"]


@pytest.mark.parametrize("callback_after_state", [False, True])
def test_a_new_fact_has_one_id_in_the_stream_write_and_the_state(
        callback_after_state):
    """The stream callback (which writes the jsonl) and the state the
    later stages read (embeddings included) get the same id for each new
    fact, whichever of the two parses the response first."""
    persisted, items = _run_fresh_extraction(callback_after_state)
    ids = [i.fact_id for i in items]
    assert len(ids) == 2 and all(ids) and len(set(ids)) == 2
    assert [i.fact_id for i in persisted] == ids
    assert all(i.extracted_at for i in items)

def test_load_facts_by_topic_skips_line_saved_as_no_longer_supported(tmp_path):
    from engine.phases.extraction import _load_facts_by_topic

    facts = tmp_path / "stages" / "03-extraction" / "facts"
    facts.mkdir(parents=True)
    (facts / "work.jsonl").write_text(
        json.dumps(_fact_row([], fact_id="fact-live")) + "\n" +
        json.dumps(_fact_row([], fact_id="fact-dead",
                             invalidated_at="2026-06-01T00:00:00Z")) + "\n",
        encoding="utf-8")
    loaded = _load_facts_by_topic(tmp_path)
    assert [i.fact_id for i in loaded["work"]] == ["fact-live"]


def test_completion_marker_counts_every_fact(tmp_path):
    from kernel.enums import PhaseName

    from engine.models import Mode
    from engine.phases.extraction import extraction_stage_hooks
    from engine.phases.stage_run import StageRunContext

    run_dir = tmp_path / "run"
    facts = run_dir / "stages" / "03-extraction" / "facts"
    facts.mkdir(parents=True)
    (facts / "work.jsonl").write_text(
        json.dumps(_fact_row([], fact_id="fact-a")) + "\n" +
        json.dumps(_fact_row([], fact_id="fact-b")) + "\n",
        encoding="utf-8")

    dumps = {}
    ctx = StageRunContext(
        run_dir=run_dir, mode=Mode.TEE, resume_from="start",
        dump=lambda rel, payload: dumps.update({rel: payload}),
        log_write=lambda *a: None, log_stage=lambda *a: None,
        emit=lambda *a, **k: None,
        reemit_total=lambda *a: None, progress_tracker=None,
        live_hook=None, mark_run_terminal=lambda *a, **k: None,
        env=None,
    )
    hooks = extraction_stage_hooks(ctx, lambda reason: None)
    hooks["on_stage_done"][PhaseName.EXTRACTION_COMPLETION]({})

    marker = dumps["stages/03-extraction/phase_2_marker.json"]
    assert marker["topics"] == {"work": 2}
    assert marker["total_facts"] == 2


class TestOldWindowLargeDocPerf:
    """`_old_window` ran a char-level SequenceMatcher over the WHOLE old doc
    per split — O(needle * doc), which degraded to a hot loop on large docs
    and pegged a core (the earlier code reached for `autojunk` above 50 KB,
    the very heuristic the split-level rewrite rejects). The exact fragment
    index finds the anchor promptly AND without a heuristic — on exactly the
    common-character corpus autojunk misfires on."""

    def test_large_old_doc_finds_anchor_without_hanging(self):
        import time

        marker = "the quick brown fox jumps over the lazy dog twelve times"
        # Large and dominated by common characters — the pathological case
        # for the old char-level longest-match — with the marker embedded.
        filler = "aaa bbb ccc ddd eee fff ggg hhh iii jjj kkk lll mmm nnn "
        old_doc = (filler * 3000) + marker + (filler * 3000)
        assert len(old_doc) > 100_000

        t0 = time.perf_counter()
        win = I._old_window(old_doc, marker)
        elapsed = time.perf_counter() - t0

        assert marker in win          # surviving fragment still anchored
        assert elapsed < 5.0          # not the quadratic hang

    def test_old_window_matches_exact_difflib(self):
        # The index result is EXACT: identical to difflib's autojunk-off
        # longest match, which the old >50 KB path could not guarantee.
        import difflib

        old_doc = "hello world, this is the old document text, kept intact"
        for split in ("the old document", "world, this is", "document text"):
            m = difflib.SequenceMatcher(
                None, split, old_doc, autojunk=False).find_longest_match(
                    0, len(split), 0, len(old_doc))
            got = I.LongestFragmentIndex(old_doc).longest(split)
            assert (got.a, got.b, got.size) == (m.a, m.b, m.size)

    def test_small_old_doc_finds_fragment(self):
        old_doc = "hello world, this is the old document text"
        win = I._old_window(old_doc, "the old document")
        assert "old document" in win


class TestLongestFragmentIndex:
    """The exact longest-surviving-fragment primitive shared by the
    revalidation lanes (`_old_window`, `classify_quote`)."""

    def _difflib(self, needle, hay):
        return difflib.SequenceMatcher(
            None, needle, hay, autojunk=False).find_longest_match(
                0, len(needle), 0, len(hay))

    def test_exact_size_and_decision_vs_difflib(self):
        import random

        rnd = random.Random(4)
        pools = ["abcdefgh ", "мир дом тень ночь день ",
                 "私は今日散歩に川沿いを歩いた雨"]
        for t in range(1500):
            pool = pools[t % len(pools)]
            hay = "".join(rnd.choice(pool) for _ in range(rnd.randint(0, 300)))
            if t % 2 and len(hay) > 20:
                a = rnd.randrange(0, len(hay) - 10)
                needle = hay[a:a + 12] + "QQ" + hay[a + 12:a + 20]
            else:
                needle = "".join(rnd.choice(pool)
                                 for _ in range(rnd.randint(0, 30)))
            d = self._difflib(needle, hay)
            g = I.LongestFragmentIndex(hay).longest(needle)
            if g.size:
                assert needle[g.a:g.a + g.size] == hay[g.b:g.b + g.size]
            if d.size >= I._ANCHOR_K:                 # exact above the anchor
                assert g.size == d.size
            for floor in (8, 12):                     # decision is exact
                assert (g.size >= floor) == (d.size >= floor)

    def test_reused_index_matches_fresh(self):
        hay = "the same long document text repeated and edited here and there "
        idx = I.LongestFragmentIndex(hay)
        for needle in ("long document text", "edited here", "repeated and"):
            a = idx.longest(needle)
            b = I.LongestFragmentIndex(hay).longest(needle)
            assert (a.a, a.b, a.size) == (b.a, b.b, b.size)

    def test_no_numpy_brute_fallback_agrees(self):
        hay = "abcdefghijklmnop qrstuvwxyz abcdefghij"
        idx = I.LongestFragmentIndex(hay)
        idx.sorted_keys = None                        # force the brute path
        for needle in ("cdefghij", "qrstuv", "zzz"):
            got = idx.longest(needle)
            m = self._difflib(needle, hay)
            assert got.size == m.size

    def test_sub_floor_needles_short_circuit_before_search(self):
        # A needle shorter than its acceptance floor can never qualify, so
        # the callers must NOT run the fragment search (its sub-anchor path
        # is O(needle * doc)) on a big document. Guard with a sentinel index
        # whose longest() would blow up if reached.
        class _Boom(I.LongestFragmentIndex):
            def __init__(self):
                pass

            def longest(self, needle):
                raise AssertionError("search must be short-circuited")

        big = "the quick brown fox " * 500_000        # ~10 MB
        boom = _Boom()
        # _old_window floor is max(12, len//20): an 11-char split is below it.
        assert I._old_window(big, "short chunk", boom) == ""
        # classify_quote floor is >= 8: a 7-char non-verbatim quote is below.
        assert I.classify_quote("zzzqqqx", big, boom)[0] == I.QUOTE_DELETED
        # ...but a verbatim short quote is still SAME (found before the floor).
        assert I.classify_quote("the quick", big, boom)[0] == I.QUOTE_SAME


def test_reuse_partition_refines_the_extract_count_to_the_work_list(tmp_path):
    """Acquisition counts every seeded split; the preflight drops clean
    documents and carried splits. Only the dirty split is an extract call,
    in the count and in the time remaining."""
    from engine.models import Mode
    from engine.phases.extraction import extraction_stage_hooks
    from engine.phases.stage_run import StageRunContext
    from engine.progress import ProgressTracker
    from kernel.enums import PhaseName

    t = ProgressTracker()
    t.register_stage("extract", "m", 4)
    ctx = StageRunContext(
        run_dir=tmp_path, mode=Mode.TEE, resume_from="start",
        log_write=lambda *a: None, log_stage=lambda *a: None,
        emit=lambda *a, **k: None,
        reemit_total=lambda *a: None, progress_tracker=t,
        live_hook=None, mark_run_terminal=lambda *a, **k: None,
        env=None, extras={"stage_model_map": {"extract": "m"}},
    )
    splits = [
        _doc("a.md", "alpha", doc_id="a.md::split_00"),
        _doc("a.md", "alpha2", doc_id="a.md::split_01"),
        _doc("b.md", "beta", doc_id="b.md::split_00"),
        _doc("b.md", "beta2", doc_id="b.md::split_01"),
    ]
    hooks = extraction_stage_hooks(ctx, lambda reason: None)
    hooks["on_stage_done"][PhaseName.TIMEPROP]({
        "docs": splits, "all_docs": splits,
        "documents_diff": {"a.md": I.CLEAN, "b.md": I.DIRTY},
        "splits_diff": {"b.md::split_00": I.CLEAN},
    })
    s = t._stages["extract"]
    assert (s.est_calls, s.planned_calls) == (1, 1)
    assert t.compute_pipeline_total_calls() == 1
