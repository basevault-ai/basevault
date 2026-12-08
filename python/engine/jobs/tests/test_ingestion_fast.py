"""
Offline tests for the ingestion-fast composition root: reuse keys,
the startup-sweep work list (config.json inputs — the OG file
registry), and the deletion cascade (set-DB rows + config-sets
membership). The full job flow (vision + real embeddings) is covered
by the live smoke per the standing gate.
"""
from __future__ import annotations

import json
import uuid

import pytest

from engine.jobs import ingestion_fast_job_driver as FI
from engine.phases.embeddings import (
    CHUNKER_VERSION as _CHUNKER_VERSION,
    existing_chunk_vectors as _existing_chunk_vectors,
    reuse_key as _reuse_key,
)
FI._reuse_key = _reuse_key
FI._existing_chunk_vectors = _existing_chunk_vectors
FI.CHUNKER_VERSION = _CHUNKER_VERSION
from engine.rag_vector_store import StoredRecord
from engine import vault as D
from engine import job_ledger as J
from engine import vault as S

DIM = 4


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("BASEVAULT_APP_CONFIG", str(tmp_path / "config.json"))
    monkeypatch.setenv("BASEVAULT_JOBS_MANIFEST", str(tmp_path / "jobs.json"))
    monkeypatch.setenv("BASEVAULT_VAULT_DIR", str(tmp_path / "vault"))


def _write_config(tmp_path, inputs):
    (tmp_path / "config.json").write_text(
        json.dumps({"mode": "tee", "vault_files": inputs}), encoding="utf-8",
    )


# ── Reuse key ────────────────────────────────────────────────────────────────


def test_reuse_key_is_content_and_config_addressed():
    a = FI._reuse_key("embed-x", "same text")
    assert a == FI._reuse_key("embed-x", "same text")      # deterministic
    assert a != FI._reuse_key("embed-y", "same text")      # model swap busts
    assert a != FI._reuse_key("embed-x", "edited text")    # content change busts
    assert f"|{FI.CHUNKER_VERSION}|" in a                  # chunker version in key


def test_existing_chunk_vectors_reads_vault_db_by_key():
    rec = StoredRecord(kind="chunk", record_id="a.md@0", text="chunk text",
                       file_id="a.md",
                       extra={"reuse_key": FI._reuse_key("embed-x", "chunk text")})
    D.propagate_file("a.md", [rec], [[0.5] * DIM], DIM)
    got = FI._existing_chunk_vectors("embed-x", DIM)
    assert got == {FI._reuse_key("embed-x", "chunk text"): [0.5] * DIM}


def test_existing_chunk_vectors_missing_db_is_empty(tmp_path, monkeypatch):
    monkeypatch.setenv("BASEVAULT_VAULT_DIR", str(tmp_path / "nowhere"))
    assert FI._existing_chunk_vectors("embed-x", DIM) == {}


# ── Startup-sweep work list (config inputs, the OG registry) ────────────────


def test_staged_work_list_tracks_jobs(tmp_path, monkeypatch):
    monkeypatch.setenv("BASEVAULT_JOBS_ROOT", str(tmp_path / "jobs"))
    (tmp_path / "jobs" / FI.JOB_TYPE / "job-1").mkdir(parents=True)
    (tmp_path / "jobs" / "full-pipeline" / "job-2").mkdir(parents=True)
    _write_config(tmp_path, ["/in/notes.md", "/in/other.md"])
    # Vault data present for both — this test exercises the job-receipt
    # rules; the vault-missing trigger has its own test below.
    (S.file_state_dir("/in/notes.md", create=True) / "stages").mkdir()
    (S.file_state_dir("/in/other.md", create=True) / "stages").mkdir()
    assert FI.staged_files_needing_ingest() == ["/in/notes.md", "/in/other.md"]

    # A RUNNING job covers the file — never schedule a duplicate (the
    # per-file submit cancels in-flight work); a completed
    # ingestion-fast job clears it durably.
    J.record_job_start("job-1", FI.JOB_TYPE, ["/in/notes.md"])
    assert "/in/notes.md" not in FI.staged_files_needing_ingest()
    J.record_job_finish("job-1")
    assert FI.staged_files_needing_ingest() == ["/in/other.md"]

    # A completed whole-pipeline run does not satisfy the fast-ingest need.
    J.record_job_start("job-2", "full-pipeline", ["/in/other.md"])
    J.record_job_finish("job-2")
    assert FI.staged_files_needing_ingest() == ["/in/other.md"]


def test_an_old_releases_inputs_list_is_never_ingested(tmp_path, monkeypatch):
    """A folder left by a release before the single vault holds its file list
    under "inputs". Launch must not pick it up: nothing is scheduled, so the
    app opens with an empty vault rather than re-ingesting old files."""
    monkeypatch.setenv("BASEVAULT_JOBS_ROOT", str(tmp_path / "jobs"))
    (tmp_path / "config.json").write_text(
        json.dumps({"mode": "tee", "inputs": ["/in/old.md"]}), encoding="utf-8")
    assert FI.staged_files_needing_ingest() == []


def test_staged_work_list_vault_missing_requeues(tmp_path, monkeypatch):
    """Startup rebuild (spec): vault data for the file is MISSING (the
    user deleted the vault) → re-ingest, even though the completed job
    receipt + its run dir are intact."""
    monkeypatch.setenv("BASEVAULT_JOBS_ROOT", str(tmp_path / "jobs"))
    (tmp_path / "jobs" / FI.JOB_TYPE / "job-1").mkdir(parents=True)
    _write_config(tmp_path, ["/in/notes.md"])
    J.record_job_start("job-1", FI.JOB_TYPE, ["/in/notes.md"])
    J.record_job_finish("job-1")
    # Receipts fine, vault data missing → rebuild.
    assert FI.staged_files_needing_ingest() == ["/in/notes.md"]
    # Vault data present → satisfied.
    (S.file_state_dir("/in/notes.md", create=True) / "stages").mkdir()
    assert FI.staged_files_needing_ingest() == []


def test_staged_work_list_a_file_read_as_nothing_stays_done(tmp_path, monkeypatch):
    """A completed fast job whose marker lists no documents (a scan with
    no text, say) has no vault data and never will: launch leaves it be.
    A marker that lists documents, none at all, or one from before reads
    failed loudly (it may hide a failed read) still rebuilds."""
    monkeypatch.setenv("BASEVAULT_JOBS_ROOT", str(tmp_path / "jobs"))
    inputs = ["/in/scan.pdf", "/in/notes.md", "/in/none.md", "/in/old.md", "/in/odd.md"]
    _write_config(tmp_path, inputs)
    for job, src, marker in [
        ("job-1", inputs[0], {"reads_complete": True, "documents": []}),
        ("job-2", inputs[1], {"reads_complete": True, "documents": [{"id": "notes.md"}]}),
        ("job-3", inputs[2], None),
        # Before reads failed loudly, a failed read also left this.
        ("job-4", inputs[3], {"documents": []}),
        ("job-5", inputs[4], []),  # valid JSON, not a marker
    ]:
        stage = tmp_path / "jobs" / FI.JOB_TYPE / job / "stages" / "00-ingestion"
        stage.mkdir(parents=True)
        if marker is not None:
            (stage / "phase_1_marker.json").write_text(json.dumps(marker))
        J.record_job_start(job, FI.JOB_TYPE, [src])
        J.record_job_finish(job)
    assert FI.staged_files_needing_ingest() == inputs[1:]


def test_staged_work_list_live_jobs_guard(tmp_path, monkeypatch):
    """Guard: a RUNNING ingestion job covering the file blocks
    scheduling (no duplicate over live work). A PAUSED prior does NOT
    block — the file is rescheduled and the fresh cycle's
    settle_prior_file_jobs cancels the paused prior (restart clean,
    same rule as add/refresh)."""
    monkeypatch.setenv("BASEVAULT_JOBS_ROOT", str(tmp_path / "jobs"))
    _write_config(tmp_path, ["/in/a.md", "/in/b.md"])
    # Vault data missing for both → both would need ingest...
    J.record_job_start("run-a", "ingestion-full", ["/in/a.md"])  # RUNNING
    J.record_job_start("run-b", FI.JOB_TYPE, ["/in/b.md"])
    J.set_job_state("run-b", J.JobState.PAUSED)                  # PAUSED
    # Running blocks a.md; paused b.md is rescheduled (cancel+restart).
    assert FI.staged_files_needing_ingest() == ["/in/b.md"]
    # A cancelled job no longer covers the file → needs ingest again.
    J.set_job_state("run-a", J.JobState.CANCELLED)
    assert FI.staged_files_needing_ingest() == ["/in/a.md", "/in/b.md"]


def test_fast_ingest_persists_documents_after_vision(tmp_path, monkeypatch):
    """Regression: the driver preprocessed docs BEFORE FastIngestJob ran
    vision, so an image doc's 00-ingestion body was written EMPTY and
    never rewritten (the fast-path IngestionPhase skips its own
    preprocess_dir persist). The persisted document + marker must carry
    the POST-vision transcription, not the empty pre-vision body."""
    from engine import schema
    from engine.models import Mode

    # A pending-vision image doc — empty until FastIngestJob transcribes.
    doc = schema.Document(
        id="pic.PNG", source_path="/in/pic.PNG",
        source_type=schema.SourceType.IMAGE, content="",
        file_id="pic.PNG", metadata={"_pending_vision": True},
    )
    monkeypatch.setattr("engine.phases.ingestion.ingest",
                        lambda p, vision_mode=None, file_id=None: [doc])

    # Fake FastIngestJob: mimics IngestionPhase transcribing the image in
    # place, and returns the minimal embed result the driver consumes.
    transcript = "Screenshot of a conversation\n\nhello there"

    from kernel.abstractions import CancellationManager

    class _FakeJob:
        def __init__(self, fdocs, model_id, prior, mode=None, prior_state=None):
            self._fdocs = fdocs
            self.cancellation_manager = CancellationManager()

        def initial_input(self):
            return None

        def run(self, _inp, _env):
            for d in self._fdocs:
                d.content = transcript
                d.metadata.pop("_pending_vision", None)

            class _R:
                data = {"pairs": [], "fresh_pairs": [], "embed_plan_edges": [],
                        "embed_counts": {}, "reused_pairs": [],
                        "embed_trimmed": [], "embed_not_embedded": []}
            return _R()

    # Imported at the driver's module top, so patch its binding there.
    monkeypatch.setattr(
        "engine.jobs.ingestion_fast_job_driver.FastIngestJob", _FakeJob)

    # Stub the embedding machinery — offline, no real vectors.
    class _Spec:
        model_id = "embed-x"
        embedding_dim = 4

    class _Store:
        def __init__(self, *a, **k): pass
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def add(self, *a, **k): pass
        def add_edges(self, *a, **k): pass

    monkeypatch.setattr(
        "engine.phases.embeddings.embedding_spec_for_run", lambda _mode: _Spec())
    monkeypatch.setattr(
        "engine.phases.embeddings.existing_chunk_vectors", lambda *a, **k: {})
    monkeypatch.setattr("engine.rag_vector_store.VectorStore", _Store)
    monkeypatch.setattr("engine.vault.propagate_file", lambda *a, **k: None)
    monkeypatch.setattr("engine.vault.publish_file_state", lambda *a, **k: None)

    run_dir = tmp_path / "fast-run"
    run_dir.mkdir()
    _write_config(tmp_path, ["/in/pic.PNG"])

    FI.run_fast_ingest_segment(["/in/pic.PNG"], Mode.TEE, run_dir, env=object())

    md = (run_dir / "stages" / "00-ingestion" / "documents" / "pic.PNG.md")
    assert md.read_text(encoding="utf-8").strip() == transcript
    # ...and the marker's content_len reflects the transcription, not 0.
    marker = json.loads((run_dir / "stages" / "00-ingestion"
                         / "phase_1_marker.json").read_text(encoding="utf-8"))
    assert marker["documents"][0]["content_len"] == len(transcript)


def test_fast_ingest_publishes_each_source_live(tmp_path, monkeypatch):
    """Incremental publish: in a multi-file add, each source is published
    to the vault as its file finishes (inside the per-file loop), not only
    once at the end — so the vault fills one file at a time. A source is
    published with ALL its completed file_ids (never an empty set)."""
    from engine import schema
    from engine.models import Mode
    from kernel.abstractions import CancellationManager

    docs = {
        "/in/a.md": schema.Document(
            id="a.md", source_path="/in/a.md", file_id="a.md",
            source_type=schema.SourceType.TXT, content="alpha", metadata={}),
        "/in/b.md": schema.Document(
            id="b.md", source_path="/in/b.md", file_id="b.md",
            source_type=schema.SourceType.TXT, content="beta", metadata={}),
    }
    monkeypatch.setattr("engine.phases.ingestion.ingest",
                        lambda p, vision_mode=None, file_id=None: [docs[p]])

    class _FakeJob:
        def __init__(self, fdocs, model_id, prior, mode=None, prior_state=None):
            self.cancellation_manager = CancellationManager()

        def initial_input(self):
            return None

        def run(self, _inp, _env):
            class _R:
                data = {"pairs": [], "fresh_pairs": [], "embed_plan_edges": [],
                        "embed_counts": {}, "reused_pairs": [],
                        "embed_trimmed": [], "embed_not_embedded": []}
            return _R()

    monkeypatch.setattr(
        "engine.jobs.ingestion_fast_job_driver.FastIngestJob", _FakeJob)

    class _Spec:
        model_id = "embed-x"
        embedding_dim = 4

    class _Store:
        def __init__(self, *a, **k): pass
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def add(self, *a, **k): pass
        def add_edges(self, *a, **k): pass

    monkeypatch.setattr(
        "engine.phases.embeddings.embedding_spec_for_run", lambda _mode: _Spec())
    monkeypatch.setattr(
        "engine.phases.embeddings.existing_chunk_vectors", lambda *a, **k: {})
    monkeypatch.setattr("engine.rag_vector_store.VectorStore", _Store)
    monkeypatch.setattr("engine.vault.propagate_file", lambda *a, **k: None)

    published: list = []
    monkeypatch.setattr(
        "engine.vault.publish_file_state",
        lambda src, run_dir, fids, single_file_job, final=True:
            published.append((src, frozenset(fids), final)))

    run_dir = tmp_path / "fast-run"
    run_dir.mkdir()
    _write_config(tmp_path, ["/in/a.md", "/in/b.md"])
    FI.run_fast_ingest_segment(["/in/a.md", "/in/b.md"], Mode.TEE, run_dir,
                               env=object())

    # Each source published live in the loop AND again in the final pass
    # (≥2 apiece), always with a non-empty file-id set.
    srcs = [s for s, _, _ in published]
    assert srcs.count("/in/a.md") >= 2
    assert srcs.count("/in/b.md") >= 2
    assert all(fids for _, fids, _ in published)
    # EVERY fast publish lands in the stages-new overlay (final=False):
    # the file cycle promotes into the canonical `stages` ONCE, when the
    # FULL pipeline completes — so cancelling the full discards the
    # fast's contribution too (spec).
    assert all(f is False for _, _, f in published)


def test_fast_ingest_reports_one_embeddings_result_for_all_files(tmp_path, monkeypatch):
    """The fast job reports ONE embeddings result per pass, aggregated over
    its files: a clean file never clears another file's miss."""
    from engine import schema
    from engine.models import Mode
    from kernel.abstractions import CancellationManager

    docs = {
        p: schema.Document(id=p[4:], source_path=p, file_id=p[4:],
                           source_type=schema.SourceType.TXT,
                           content="text", metadata={})
        for p in ("/in/a.md", "/in/b.md")
    }
    monkeypatch.setattr("engine.phases.ingestion.ingest",
                        lambda p, vision_mode=None, file_id=None: [docs[p]])
    miss = {"kind": "document", "record_id": "a.md", "chars": 9, "error": "e"}

    class _FakeJob:
        def __init__(self, fdocs, model_id, prior, mode=None, prior_state=None):
            self._fid = fdocs[0].file_id
            self.cancellation_manager = CancellationManager()

        def initial_input(self):
            return None

        def run(self, _inp, _env):
            missing = [miss] if self._fid == "a.md" else []

            class _R:
                data = {"pairs": [], "fresh_pairs": [], "embed_plan_edges": [],
                        "embed_counts": {}, "reused_pairs": [],
                        "embed_trimmed": [], "embed_not_embedded": missing}
            return _R()

    monkeypatch.setattr(
        "engine.jobs.ingestion_fast_job_driver.FastIngestJob", _FakeJob)

    class _Spec:
        model_id = "embed-x"
        embedding_dim = 4

    class _Store:
        def __init__(self, *a, **k): pass
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def add(self, *a, **k): pass
        def add_edges(self, *a, **k): pass

    monkeypatch.setattr(
        "engine.phases.embeddings.embedding_spec_for_run", lambda _mode: _Spec())
    monkeypatch.setattr(
        "engine.phases.embeddings.existing_chunk_vectors", lambda *a, **k: {})
    monkeypatch.setattr("engine.rag_vector_store.VectorStore", _Store)
    monkeypatch.setattr("engine.vault.propagate_file", lambda *a, **k: None)
    monkeypatch.setattr("engine.vault.publish_file_state", lambda *a, **k: None)

    run_dir = tmp_path / "fast-run"
    run_dir.mkdir()
    _write_config(tmp_path, ["/in/a.md", "/in/b.md"])
    results: list = []
    summary = FI.run_fast_ingest_segment(
        ["/in/a.md", "/in/b.md"], Mode.TEE, run_dir, env=object(),
        record_embeddings_result=results.append)

    assert results == [[miss]]
    assert summary["not_embedded"] == 1


def test_staged_work_list_empty_or_corrupt_config():
    assert FI.staged_files_needing_ingest() == []


# ── Deletion cascade ─────────────────────────────────────────────────────────


def test_delete_file_cascades_dbs_and_membership():
    S.auto_assign_on_ingest(["/in/a.md"])  # vault only
    S.add_to_set(["/in/a.md"], S.GOLDEN)   # explicit curation
    key = D.file_key(D.file_state_dir("/in/a.md"))  # allocated by its fast job
    rec = StoredRecord(kind="chunk", record_id="a.md@0", text="t", file_id=key)
    D.propagate_file(key, [rec], [[0.1] * DIM], DIM,
                     set_ids=S.sets_for_file("/in/a.md"))

    out = FI.delete_file("/in/a.md")
    assert out["deleted"] == ["a.md"]
    assert out["vector_rows_removed"] == 2  # vault + golden rows
    assert sorted(out["removed_from_sets"]) == ["golden", "vault"]
    assert S.sets_for_file("/in/a.md") == []
    # The files manifest is deliberately untouched by deletion — it is
    # the legacy pipeline's internal insertion-order log.


def test_delete_file_always_removes_state_dir():
    # A delete must not leave the canonical state dir behind — else a re-add
    # would carry the old published stages and the incremental diff would grind
    # on the old text. remove_file_state runs BEFORE the set-drop loop so a
    # drop/demote hiccup can't orphan it.
    S.auto_assign_on_ingest(["/in/a.md"])
    d = D.file_state_dir("/in/a.md")                 # creates the dir
    (d / "stages" / "00-ingestion").mkdir(parents=True)
    assert d.exists()

    out = FI.delete_file("/in/a.md")
    assert out["file_state_removed"] is True
    assert not d.exists()                            # state dir gone


def test_readded_file_is_fresh_not_carried():
    # The prior-carry gate keys on vault membership: a file NEW to the set (a
    # first import OR a re-add after delete) carries no prior and ingests from
    # scratch; only an existing member (a genuine incremental edit) carries.
    assert "/in/a.md" in S.auto_assign_on_ingest(["/in/a.md"])  # first: new
    S.remove_everywhere("/in/a.md")                             # delete
    assert "/in/a.md" in S.auto_assign_on_ingest(["/in/a.md"])  # re-add: new → fresh
    assert "/in/a.md" not in S.auto_assign_on_ingest(["/in/a.md"])  # member → carry


def test_deleted_job_dir_requeues_file(tmp_path, monkeypatch):
    """A completed tracker entry only vouches for a file while its job
    dir exists — deleting the job in the UI must requeue the file
    (human ask: deleted jobs should restart)."""
    monkeypatch.setenv("BASEVAULT_JOBS_ROOT", str(tmp_path / "jobs"))
    _write_config(tmp_path, ["/in/notes.md"])
    d = S.file_state_dir("/in/notes.md", create=True)
    J.record_job_start("job-1", FI.JOB_TYPE, ["/in/notes.md"])
    J.record_job_finish("job-1")
    (tmp_path / "jobs" / FI.JOB_TYPE / "job-1").mkdir(parents=True)
    # Its dir alone is not vault data: a rebuild that failed reading the
    # file leaves the dir it allocated, and is retried.
    assert FI.staged_files_needing_ingest() == ["/in/notes.md"]
    (d / "stages").mkdir()  # vault data present
    # Dir exists → processed.
    assert FI.staged_files_needing_ingest() == []
    # Dir deleted → requeued.
    (tmp_path / "jobs" / FI.JOB_TYPE / "job-1").rmdir()
    assert FI.staged_files_needing_ingest() == ["/in/notes.md"]


def test_settle_prior_file_jobs_cancels_paused_and_resets_overlay(
        tmp_path, monkeypatch):
    # Spec Note 1: a file change starts a NEW cycle — every prior
    # incomplete ingestion job for the file (paused prior, running
    # orphan) is cancelled and the file's stages-new overlay discarded.
    # Live jobs are stopped by the Rust cancel before submit; this is
    # the ledger-side settle for rows the cooperative cancel can't reach.
    monkeypatch.setenv("BASEVAULT_VAULT_DIR", str(tmp_path / "vault"))
    from engine import vault
    d = vault.file_state_dir("/in/notes.md")
    (d / "stages-new").mkdir(parents=True)
    (d / "stages").mkdir(parents=True)

    J.record_job_start("old-paused-full", "ingestion-full", ["/in/notes.md"])
    J.set_job_state("old-paused-full", J.JobState.PAUSED)
    J.record_job_start("old-orphan-fast", FI.JOB_TYPE, ["/in/notes.md"])
    J.record_job_start("old-done-full", "ingestion-full", ["/in/notes.md"])
    J.set_job_state("old-done-full", J.JobState.COMPLETED)
    J.record_job_start("other-file", "ingestion-full", ["/in/other.md"])

    FI.settle_prior_file_jobs(["/in/notes.md"], "new-fast")

    by = {e.job_id: e.state for e in J.load_jobs()}
    assert by["old-paused-full"] == J.JobState.CANCELLED
    assert by["old-orphan-fast"] == J.JobState.CANCELLED
    assert by["old-done-full"] == J.JobState.COMPLETED   # terminal untouched
    assert by["other-file"] == J.JobState.RUNNING        # other file untouched
    assert not (d / "stages-new").exists()               # overlay reset
    assert (d / "stages").is_dir()                       # last successful kept


# ── Two different files with the same name ───────────────────────────────────


def _ingest_for_real(tmp_path, monkeypatch, paths):
    """Fast-ingest each path in its own job, as the app does, through the
    real ingestion, vault dbs and publish; only the embedding call is
    stubbed (one chunk row per document)."""
    from engine.models import Mode
    from kernel.abstractions import CancellationManager

    class _FakeJob:
        def __init__(self, fdocs, model_id, prior, mode=None, prior_state=None):
            self._fdocs = fdocs
            self.cancellation_manager = CancellationManager()

        def initial_input(self):
            return None

        def run(self, _inp, _env):
            pairs = [(StoredRecord(kind="chunk", record_id=f"{d.file_id}@0",
                                   text=d.content, file_id=d.file_id,
                                   source_ref=d.source_path), [0.5] * DIM)
                     for d in self._fdocs]

            class _R:
                data = {"pairs": pairs, "fresh_pairs": [], "embed_plan_edges": [],
                        "embed_counts": {}, "reused_pairs": [],
                        "embed_trimmed": [], "embed_not_embedded": []}
            return _R()

    class _Spec:
        model_id = "embed-x"
        embedding_dim = DIM

    monkeypatch.setattr(
        "engine.jobs.ingestion_fast_job_driver.FastIngestJob", _FakeJob)
    monkeypatch.setattr(
        "engine.phases.embeddings.embedding_spec_for_run", lambda _mode: _Spec())
    monkeypatch.setattr(
        "engine.phases.embeddings.existing_chunk_vectors", lambda *a, **k: {})
    _write_config(tmp_path, [str(p) for p in paths])
    for p in paths:
        run_dir = tmp_path / "runs" / uuid.uuid4().hex
        run_dir.mkdir(parents=True)
        FI.run_fast_ingest_segment([str(p)], Mode.TEE, run_dir, env=object())


def _vault_sources(tmp_path) -> list[str]:
    import sqlite3
    db = tmp_path / "vault" / "set-vault" / "vectors.db"
    with sqlite3.connect(db) as conn:
        return sorted(r[0] for r in conn.execute(
            "SELECT source_ref FROM records WHERE file_id != ''"))


def test_a_second_file_with_the_same_name_keeps_the_firsts_records(
        tmp_path, monkeypatch):
    """Two different files named alike are two files: adding, reloading or
    removing one never touches the other's records in the vault db."""
    a = tmp_path / "notes" / "ledger.md"
    b = tmp_path / "notes2" / "ledger.md"
    for p, text in ((a, "The starter is fed at dawn."),
                    (b, "The van tire blew out in April.")):
        p.parent.mkdir()
        p.write_text(text, encoding="utf-8")

    _ingest_for_real(tmp_path, monkeypatch, [a, b])
    assert _vault_sources(tmp_path) == sorted([str(a), str(b)])

    _ingest_for_real(tmp_path, monkeypatch, [a])  # reload the first
    assert _vault_sources(tmp_path) == sorted([str(a), str(b)])

    FI.delete_file(str(b))
    assert _vault_sources(tmp_path) == [str(a)]


@pytest.mark.parametrize("last_writer", ["a", "b"])
def test_removing_a_same_name_file_loaded_before_keys_were_per_file(
        tmp_path, monkeypatch, last_writer):
    """Two same-name files loaded before each file had its own key share one
    in their records. Removing one takes the shared rows only when it wrote
    them: never from under the other file reloaded since."""
    monkeypatch.setenv("BASEVAULT_JOBS_ROOT", str(tmp_path / "jobs"))
    a, b = "/in/a/ledger.md", "/in/b/ledger.md"
    S.auto_assign_on_ingest([a, b])
    D.file_state_dir(a)  # file-ledger.md
    legacy = D.vault_dir() / "file-ledger.md (2)"  # the old allocator's form
    legacy.mkdir()
    (legacy / ".source.json").write_text(json.dumps({"source_path": b}))
    J.record_job_start("b-fast", FI.JOB_TYPE, [b])
    J.record_job_finish("b-fast")
    marker = (tmp_path / "jobs" / FI.JOB_TYPE / "b-fast" / "stages"
              / "00-ingestion" / "phase_1_marker.json")
    marker.parent.mkdir(parents=True)
    marker.write_text(json.dumps(
        {"documents": [{"file_id": "ledger.md", "source_path": b}]}))
    writer = a if last_writer == "a" else b
    rec = StoredRecord(kind="chunk", record_id="ledger.md@0", text="t",
                       file_id="ledger.md", source_ref=writer)
    D.propagate_file("ledger.md", [rec], [[0.1] * DIM], DIM, set_ids=["vault"])

    FI.delete_file(b)

    assert D.row_sources("ledger.md") == ({a} if writer == a else set())


def test_removing_a_reloaded_same_name_file_takes_its_old_keys_rows(
        tmp_path, monkeypatch):
    """A same-name file loaded before keys were per file, reloaded since
    under its own key: removing it takes the rows it left under the old
    shared key too, and nothing of the other file's."""
    monkeypatch.setenv("BASEVAULT_JOBS_ROOT", str(tmp_path / "jobs"))
    a, b = "/in/a/ledger.md", "/in/b/ledger.md"
    S.auto_assign_on_ingest([a, b])
    D.file_state_dir(a)
    legacy = D.vault_dir() / "file-ledger.md (2)"
    legacy.mkdir()
    (legacy / ".source.json").write_text(json.dumps({"source_path": b}))
    J.record_job_start("b-reload", FI.JOB_TYPE, [b])
    J.record_job_finish("b-reload")
    marker = (tmp_path / "jobs" / FI.JOB_TYPE / "b-reload" / "stages"
              / "00-ingestion" / "phase_1_marker.json")
    marker.parent.mkdir(parents=True)
    marker.write_text(json.dumps(
        {"documents": [{"file_id": "ledger.md (2)", "source_path": b}]}))
    for key, src in (("ledger.md", b), ("ledger.md (2)", b), ("other.md", a)):
        rec = StoredRecord(kind="chunk", record_id=f"{key}@0", text="t",
                           file_id=key, source_ref=src)
        D.propagate_file(key, [rec], [[0.1] * DIM], DIM, set_ids=["vault"])

    FI.delete_file(b)

    assert D.source_file_ids(b) == set()
    assert D.source_file_ids(a) == {"other.md"}


def test_a_reload_never_writes_over_another_files_records(tmp_path, monkeypatch):
    """Two same-name pairs loaded by an older release, where one file's Day
    One year is the other file's key: reloading the journal is refused,
    naming the file it would replace, before anything is written."""
    import re
    from engine import schema
    from engine.models import Mode
    b = tmp_path / "b" / "journal.json"
    c = tmp_path / "c" / "journal-2024.json"
    for p, dirname in ((b, "file-journal.json (2)"),
                       (c, "file-journal-2024.json (2)")):
        p.parent.mkdir()
        p.write_text("{}", encoding="utf-8")
        d = D.vault_dir() / dirname
        d.mkdir(parents=True)
        (d / ".source.json").write_text(json.dumps({"source_path": str(p)}))
    year = "journal-2024.json (2)"  # the older form's year of journal.json (2)
    monkeypatch.setattr(
        "engine.phases.ingestion.ingest",
        lambda p, vision_mode=None, file_id=None: [schema.Document(
            id=year, source_path=p, source_type=schema.SourceType.TXT,
            content="x", file_id=year, metadata={})])
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    with pytest.raises(ValueError, match=re.escape(str(c))):
        FI.run_fast_ingest_segment([str(b)], Mode.TEE, run_dir, env=object())


def _seed_older_journal_pair(tmp_path):
    """An older release's vault: a Day One journal that published its 2024
    year as ``journal-2024.json`` and owns its rows, beside a file whose own
    name is ``journal-2024.json``."""
    j = tmp_path / "c" / "journal.json"
    y = tmp_path / "d" / "journal-2024.json"
    for p in (j, y):
        p.parent.mkdir()
        p.write_text("{}", encoding="utf-8")
        d = D.vault_dir() / f"file-{p.name}"
        d.mkdir(parents=True)
        (d / ".source.json").write_text(json.dumps({"source_path": str(p)}))
    ing = D.vault_dir() / "file-journal.json" / "stages" / "00-ingestion"
    ing.mkdir(parents=True)
    (ing / "phase_1_marker.json").write_text(json.dumps({"documents": [
        {"file_id": "journal-2024.json", "source_path": str(j)}]}))
    S.auto_assign_on_ingest([str(j), str(y)])
    rec = StoredRecord(kind="chunk", record_id="journal-2024.json@0", text="t",
                       file_id="journal-2024.json", source_ref=str(j))
    D.propagate_file("journal-2024.json", [rec], [[0.1] * DIM], DIM,
                     set_ids=["vault"])
    return j, y


def test_a_reload_never_writes_over_another_files_year(tmp_path, monkeypatch):
    import re
    from engine import schema
    from engine.models import Mode
    j, y = _seed_older_journal_pair(tmp_path)
    monkeypatch.setattr(
        "engine.phases.ingestion.ingest",
        lambda p, vision_mode=None, file_id=None: [schema.Document(
            id=file_id, source_path=p, source_type=schema.SourceType.TXT,
            content="x", file_id=file_id, metadata={})])
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    with pytest.raises(ValueError, match=re.escape(str(j))):
        FI.run_fast_ingest_segment([str(y)], Mode.TEE, run_dir, env=object())
    assert D.row_sources("journal-2024.json") == {str(j)}


def test_removing_a_file_named_like_another_files_year_keeps_its_rows(
        tmp_path, monkeypatch):
    monkeypatch.setenv("BASEVAULT_JOBS_ROOT", str(tmp_path / "jobs"))
    j, y = _seed_older_journal_pair(tmp_path)
    FI.delete_file(str(y))
    assert D.row_sources("journal-2024.json") == {str(j)}


def test_an_older_same_name_pair_still_reloads_onto_its_own_name(
        tmp_path, monkeypatch):
    """The second of two same-name files loaded by an older release
    published the shared name too; the file the name is the key of still
    reloads onto it."""
    a = tmp_path / "a" / "ledger.md"
    b = tmp_path / "b" / "ledger.md"
    for p in (a, b):
        p.parent.mkdir()
        p.write_text(f"Notes kept at {p.parent.name}.", encoding="utf-8")
    D.file_state_dir(str(a))
    legacy = D.vault_dir() / "file-ledger.md (2)"
    (legacy / "stages" / "00-ingestion").mkdir(parents=True)
    (legacy / ".source.json").write_text(json.dumps({"source_path": str(b)}))
    (legacy / "stages" / "00-ingestion" / "phase_1_marker.json").write_text(
        json.dumps({"documents": [{"file_id": "ledger.md",
                                   "source_path": str(b)}]}))
    _ingest_for_real(tmp_path, monkeypatch, [a])
    assert D.row_sources("ledger.md") == {str(a)}
