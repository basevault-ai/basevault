"""
Tests for the ingestion-full job hooks (tracker lifecycle + default-set
membership) and the shared reuse-key stamping the full/legacy
embeddings stage now applies (a full ingest REPLACES a file's set-db
rows — unkeyed rows would destroy the fast path's reuse index).
"""
from __future__ import annotations

import json

import pytest

from engine.jobs import ingestion_full_job_driver as IF
from engine.phases.embeddings import reuse_key, stamp_reuse_keys
from engine.rag_vector_store import StoredRecord
from engine import job_ledger as J
from engine import vault as S


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("BASEVAULT_APP_CONFIG", str(tmp_path / "config.json"))
    monkeypatch.setenv("BASEVAULT_JOBS_MANIFEST", str(tmp_path / "jobs.json"))
    monkeypatch.setenv("BASEVAULT_VAULT_DIR", str(tmp_path / "vault"))


def test_hooks_track_lifecycle_and_membership(tmp_path):
    IF.before_pipeline(tmp_path / "job-1", ["/in/a.md", "/in/b.md"])
    [e] = J.load_jobs()
    assert (e.kind, e.files, e.state) == (
        "ingestion-full", ("/in/a.md", "/in/b.md"), J.JobState.RUNNING)
    assert S.files_in_set(S.VAULT) == ["/in/a.md", "/in/b.md"]

    IF.after_pipeline(tmp_path / "job-1", ok=True)
    assert J.load_jobs()[0].state == J.JobState.COMPLETED

    # Resume re-opens; failure records failed.
    IF.before_pipeline(tmp_path / "job-1", ["/in/a.md", "/in/b.md"])
    IF.after_pipeline(tmp_path / "job-1", ok=False)
    assert J.load_jobs()[0].state == J.JobState.FAILED
    # Unknown job (crash before before_pipeline) degrades to no-op.
    IF.after_pipeline(tmp_path / "ghost", ok=True)


def _fast_publish(src: str, file_ids: list[str]) -> None:
    """Stand in for a completed fast job: write each file_id's merged
    document + the ingestion marker into the source's vault file dir,
    exactly as the fast job's publish leaves it."""
    fdir = S.file_state_dir(src)
    ing = fdir / "stages" / "00-ingestion"
    (ing / "documents").mkdir(parents=True)
    for fid in file_ids:
        (ing / "documents" / f"{fid}.md").write_text(
            f"## {fid}\n\nbody\n", encoding="utf-8")
    ing.joinpath("phase_1_marker.json").write_text(
        json.dumps({"documents": [
            {"source_path": src, "file_id": fid, "title": fid, "date": "2018-04-12"}
            for fid in file_ids]}),
        encoding="utf-8")


def test_full_publish_carries_fast_ingestion_and_keeps_documents(tmp_path):
    # A full job's run dir has extraction but no 00-ingestion (the full
    # pipeline skips it). publish_states must carry the fast job's
    # documents + marker in, so the file dir ends with BOTH the
    # documents (sections survive) AND the extraction — not one wiping
    # the other. Two file_ids: a journal split by year.
    src = "/in/journal.json"
    fids = ["journal-2018.json", "journal.json"]
    _fast_publish(src, fids)

    run_dir = tmp_path / "full-run"
    facts = run_dir / "stages" / "03-extraction" / "facts"
    facts.mkdir(parents=True)
    (run_dir / "config.json").write_text(
        json.dumps({"inputs": [src]}), encoding="utf-8")
    # A fact per file_id, evidence keyed to that file_id's document.
    facts.joinpath("work.jsonl").write_text(
        "".join(json.dumps({
            "type": "fact", "summary": f"about {fid}",
            "evidence": [{"file_path": fid, "file_offset": 0, "file_length": 4}],
        }) + "\n" for fid in fids),
        encoding="utf-8")

    assert IF.publish_states(run_dir) == 1

    published = S.file_state_dir(src, create=False)
    docs = published / "stages" / "00-ingestion" / "documents"
    # Both year-documents survived the publish (sections intact)...
    assert (docs / "journal-2018.json.md").is_file()
    assert (docs / "journal.json.md").is_file()
    # ...and the extraction facts landed alongside them.
    published_facts = (published / "stages" / "03-extraction"
                       / "facts" / "work.jsonl").read_text()
    assert "about journal-2018.json" in published_facts
    assert "about journal.json" in published_facts


def test_incremental_republish_adds_stages_atomically(tmp_path):
    # Workstream A: publish_states is called after EACH stage while the
    # vault view is open, so it runs repeatedly as the run dir grows.
    # Each republish must (a) reflect the stages present so far — earlier
    # stages survive — and (b) leave NO temp-swap dirs behind (the
    # build-temp-then-rename atomic swap must clean up ``.stages.tmp`` /
    # ``.stages.prev``, or the live reader would trip on them).
    src = "/in/note.md"
    _fast_publish(src, ["note.md"])
    run_dir = tmp_path / "full-run"
    run_dir.mkdir(parents=True)
    (run_dir / "config.json").write_text(
        json.dumps({"inputs": [src]}), encoding="utf-8")

    def _stage(rel: str, body: str) -> None:
        p = run_dir / "stages" / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(body, encoding="utf-8")

    published = S.file_state_dir(src)

    def _no_temp_dirs() -> None:
        assert not (published / ".stages.tmp").exists()
        assert not (published / ".stages.prev").exists()

    # Stage 1 (extraction) done → publish. Vault carries documents + facts.
    _stage("03-extraction/facts/work.jsonl", json.dumps({
        "type": "fact", "summary": "f1",
        "evidence": [{"file_path": "note.md", "file_offset": 0, "file_length": 4}],
    }) + "\n")
    assert IF.publish_states(run_dir) == 1
    assert (published / "stages" / "00-ingestion" / "documents"
            / "note.md.md").is_file()
    assert (published / "stages" / "03-extraction" / "facts"
            / "work.jsonl").is_file()
    _no_temp_dirs()

    # Stage 2 (entities) done → republish. The new synthesis stage lands
    # AND the earlier stages are still there (single-file job → synthesis
    # published).
    _stage("04-entities/entities.json", '{"entities": []}')
    assert IF.publish_states(run_dir) == 1
    assert (published / "stages" / "04-entities" / "entities.json").is_file()
    assert (published / "stages" / "03-extraction" / "facts"
            / "work.jsonl").is_file()
    assert (published / "stages" / "00-ingestion" / "documents"
            / "note.md.md").is_file()
    _no_temp_dirs()


def test_synthesis_off_reingest_prunes_stale_per_file_synthesis(tmp_path):
    # A full-ingest run OWNS the per-file synthesis layer. When it republishes
    # without patterns/insights/actions (per_file_synthesis off), a prior run's
    # synthesis stages must not survive stale beside the freshly-published
    # facts — the publish swaps only produced stages, so without a prune they'd
    # linger.
    src = "/in/note.md"
    _fast_publish(src, ["note.md"])
    published = S.file_state_dir(src)

    def _run(name: str, facts_summary: str, synthesis: bool):
        run_dir = tmp_path / name
        (run_dir / "stages").mkdir(parents=True)
        (run_dir / "config.json").write_text(
            json.dumps({"inputs": [src]}), encoding="utf-8")

        def _stage(rel: str, body: str) -> None:
            p = run_dir / "stages" / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(body, encoding="utf-8")

        _stage("03-extraction/facts/work.jsonl", json.dumps({
            "type": "fact", "summary": facts_summary,
            "evidence": [{"file_path": "note.md",
                          "file_offset": 0, "file_length": 4}]}) + "\n")
        if synthesis:
            for syn in ("05-patterns", "06-insights", "07-actions"):
                _stage(f"{syn}/phase_1_marker.json", "{}")
        IF.publish_states(run_dir)

    _run("full-1", "f1", synthesis=True)
    assert (published / "stages" / "05-patterns").is_dir()

    _run("full-2", "f2", synthesis=False)      # re-ingest, synthesis OFF
    assert (published / "stages" / "03-extraction" / "facts"
            / "work.jsonl").is_file()          # fresh facts published
    for syn in ("05-patterns", "06-insights", "07-actions"):
        assert not (published / "stages" / syn).exists()   # stale pruned


def test_full_reuses_fast_documents_without_vision(tmp_path):
    # The full job feeds extraction the fast job's already-transcribed
    # documents (read from the published vault dir) — no raw re-parse and
    # no `_pending_vision`, so vision never re-runs. Two file_ids (a
    # journal split by year) exercise the per-file_id merge.
    from engine.phases.stage_run import StageRunContext

    src = "/in/journal.json"
    fids = ["journal-2018.json", "journal.json"]
    _fast_publish(src, fids)

    ctx = StageRunContext(run_dir=tmp_path / "full-run", resume_from="start")
    docs = IF.acquire_full_documents(ctx, [src], {})

    assert docs is not None
    assert {d.file_id for d in docs} == set(fids)
    # Content came from the published .md (real text), and NONE is a
    # pending-vision placeholder that would trigger a vision call.
    assert all(d.content.strip() for d in docs)
    assert all(not d.metadata.get("_pending_vision") for d in docs)
    # Provenance from the marker: evidence anchors point at the original
    # source, not the .md snapshot path.
    assert all(d.source_path == src for d in docs)


def test_full_acquire_none_when_no_fast_ingestion(tmp_path):
    # No published fast docs for the inputs → acquisition marks the run
    # terminal and returns None (the driver surfaces extract_empty).
    from engine.phases.stage_run import StageRunContext

    ctx = StageRunContext(run_dir=tmp_path / "full-run", resume_from="start")
    assert IF.acquire_full_documents(ctx, ["/in/missing.md"], {}) is None


def test_stamp_reuse_keys_content_not_enrichment():
    # The key hashes BARE content (display_text): a bare fast chunk and
    # an enriched full chunk of the same content share one key.
    bare = StoredRecord(kind="chunk", record_id="a.md@0",
                        text="chunk text", display_text="chunk text",
                        file_id="a.md")
    enriched = StoredRecord(kind="chunk", record_id="a.md@0",
                            text="[chunk] breadcrumb >> chunk text",
                            display_text="chunk text", file_id="a.md")
    fact = StoredRecord(kind="fact", record_id="f1", text="fact text",
                        file_id="a.md")
    stamp_reuse_keys([bare, enriched, fact], "embed-x")
    assert bare.extra["reuse_key"] == enriched.extra["reuse_key"] \
        == reuse_key("embed-x", "chunk text")
    assert "reuse_key" not in fact.extra


def test_fast_reads_prefer_the_overlay_over_stale_canonical(tmp_path):
    # The fast job publishes ONLY to the stages-new overlay now (the file
    # cycle promotes at FULL completion). A refreshed file therefore has
    # the CURRENT cycle's transcription in stages-new and the PREVIOUS
    # cycle's (stale content) in stages — both the full's input
    # acquisition and the publish-time carry must read the overlay first.
    src = "/in/notes.md"
    fdir = S.file_state_dir(src)
    for root, body in (("stages", "OLD content"), ("stages-new", "NEW content")):
        ing = fdir / root / "00-ingestion"
        (ing / "documents").mkdir(parents=True)
        (ing / "documents" / "notes.md.md").write_text(body, encoding="utf-8")
        ing.joinpath("phase_1_marker.json").write_text(
            json.dumps({"documents": [
                {"source_path": src, "file_id": "notes.md", "title": body}]}),
            encoding="utf-8")

    docs = IF._fast_documents_for_source(src)
    assert [d.content for d in docs] == ["NEW content"]

    run_dir = tmp_path / "full-run"
    (run_dir / "stages").mkdir(parents=True)
    (run_dir / "config.json").write_text(
        json.dumps({"inputs": [src]}), encoding="utf-8")
    IF._carry_fast_ingestion(run_dir)
    carried = (run_dir / "stages" / "00-ingestion" / "documents"
               / "notes.md.md").read_text(encoding="utf-8")
    assert carried == "NEW content"
