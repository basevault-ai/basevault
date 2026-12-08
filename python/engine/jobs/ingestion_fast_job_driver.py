"""
Fast-ingestion driver: the composition-root body around
``FastIngestJob`` — per-file job runs, persistence, tracker lifecycle,
startup reconciliation, file deletion. Convention: ``<name>_job.py``
declares the kernel Job; ``<name>_job_driver.py`` drives its runs.
"""
from __future__ import annotations

from engine.models import Mode
from engine.jobs.ingestion_fast_job import JOB_TYPE, FastIngestJob


def _emit(payload: dict) -> None:
    import json
    print(json.dumps(payload), flush=True)


def _write_00_marker(stage_ing, docs) -> None:
    """Write the 00-ingestion phase marker for ``docs`` (source→file_id
    map + per-doc metadata). Written incrementally as files complete
    (for the per-file live publish) and once more at end-of-loop over
    the full set — idempotent."""
    import json
    (stage_ing / "phase_1_marker.json").write_text(json.dumps({
        "job_type": JOB_TYPE,
        # Every read succeeded (one that fails raises): an empty list
        # below means the files hold nothing. Older markers lack this.
        "reads_complete": True,
        "documents": [
            {"id": d.id, "source_path": d.source_path,
             "source_type": str(d.source_type.value),
             "content_len": len(d.content), "title": d.title,
             "date": d.date, "file_id": d.file_id}
            for d in docs
        ],
    }, indent=2), encoding="utf-8")


def settle_prior_file_jobs(paths: list[str], own_job_id: str) -> None:
    """Starting a file's NEW ingestion cycle settles its old one (spec
    Note 1: only 1 active Fast/Full per file). Every prior incomplete
    ingestion job covering one of ``paths`` — a paused prior, or a
    running-orphan whose process is gone — is stamped CANCELLED, and each
    file's stages-new overlay is discarded so the fresh cycle rebuilds it
    from scratch (a lingering overlay would mix the old cycle's partial
    records into the new one's "(new)" view). Genuinely-live jobs were
    already stopped cooperatively by the Rust cancel BEFORE this job was
    submitted (their own wind-down discards the overlay too) — this is
    the ledger-side settle for the rows that cancel couldn't reach."""
    from engine import job_ledger as jobs_tracker
    from engine.job_reconcile import stamp_run_dir_cancelled
    from engine.vault import discard_new_file_state

    member = set(paths)
    for e in jobs_tracker.load_jobs():
        if (e.kind in ("ingestion-fast", "ingestion-full")
                and e.job_id != own_job_id and not e.is_terminal
                and member & set(e.files)):
            jobs_tracker.set_job_state(
                e.job_id, jobs_tracker.JobState.CANCELLED)
            stamp_run_dir_cancelled(e.job_id)  # keep run-status honest
    for p in paths:
        discard_new_file_state(p)


def _dump_stage0_markers(run_dir, out: dict, fdocs: list) -> None:
    """Spec § Fast Ingestion Stage 0: persist the normalization (phase 2)
    and splitter (phase 3) markers — same shapes the full pipeline
    writes — so downstream stages and incremental runs can read the
    fast job's split/chunk metadata. Accumulates across the per-file
    loop (one fast run may cover several files)."""
    import json as _json

    from engine.phases.splitter import report as splitter_report

    stage0 = run_dir / "stages" / "00-ingestion"
    stage0.mkdir(parents=True, exist_ok=True)

    def _merge(path, payload_key, rows):
        f = stage0 / path
        data = {}
        if f.exists():
            try:
                data = _json.loads(f.read_text())
            except ValueError:
                data = {}
        merged = {r["id"]: r for r in data.get(payload_key, [])}
        for r in rows:
            merged[r["id"]] = r
        data[payload_key] = list(merged.values())
        f.write_text(_json.dumps(data, indent=1), encoding="utf-8")

    _merge("phase_2_marker.json", "files",
           [{"id": d.file_id or d.id, "source_path": str(d.source_path),
             "content_len": len(d.content or "")} for d in fdocs])
    splits = out.get("docs") or []
    if not splits:
        return
    rep = splitter_report(fdocs, budget_tokens=out.get("budget_tokens")
                          or 25_000)
    _merge("phase_3_marker.json", "report", rep)
    for key in ("documents_diff", "splits_diff"):
        val = out.get(key)
        if val:
            f2 = stage0 / "phase_3_marker.json"
            data = _json.loads(f2.read_text()) if f2.exists() else {}
            data[key] = {**(data.get(key) or {}), **val}
            f2.write_text(_json.dumps(data, indent=1), encoding="utf-8")
    chunks = out.get("split_chunks") or {}
    if chunks:
        f = stage0 / "phase_3_marker.json"
        data = _json.loads(f.read_text()) if f.exists() else {}
        merged = dict(data.get("chunks") or {})
        merged.update(chunks)
        data["chunks"] = merged
        f.write_text(_json.dumps(data, indent=1), encoding="utf-8")
    from engine.phases.ingestion_splitter import (
        reuse_rollup,
        split_marker_rows,
    )
    _merge("phase_3_marker.json", "splits",
           split_marker_rows(splits, out.get("splits_diff"),
                             out.get("documents_diff")))
    # Incremental-carry rollup, recomputed from the full merged marker so
    # it aggregates across this add-event's per-file jobs.
    f3 = stage0 / "phase_3_marker.json"
    if f3.exists():
        data = _json.loads(f3.read_text())
        data["reuse"] = reuse_rollup(data.get("splits_diff"),
                                     data.get("chunks"))
        f3.write_text(_json.dumps(data, indent=1), encoding="utf-8")


def run_fast_ingest_segment(paths: list[str], mode: Mode, run_dir,
                            log_write=lambda *_: None,
                            env=None,
                            record_embeddings_result=lambda _missing: None) -> dict:
    """The ingestion-fast segment, driven by the runner (which owns the
    shared scaffolding: run dir, run.log, config.json, cycle events,
    llm-stats wind-down). One lightweight FastIngestJob per file;
    persistence here, per the phase/segment split."""
    import json
    from pathlib import Path

    from engine.phases.embeddings import embedding_spec_for_run
    from engine.phases.embeddings import existing_chunk_vectors
    from engine.phases.embeddings import log_embed_adjustments
    from engine.phases.ingestion import ingest, preprocess
    from engine.rag_vector_store import VectorStore
    from engine import job_ledger as jobs_tracker
    from engine import vault as sets_store
    from engine.incremental import prior_state_for_sources
    from engine.vault import propagate_file, publish_file_state

    run_dir = Path(run_dir)
    stage_ing = run_dir / "stages" / "00-ingestion"
    # Spec § Fast Ingestion: Stage 1 lives at 01-embeddings (the
    # full pipeline's enriched store stays at 08-embeddings).
    stage_emb = run_dir / "stages" / "01-embeddings"
    stage_ing.mkdir(parents=True, exist_ok=True)
    stage_emb.mkdir(parents=True, exist_ok=True)

    _emit({"stage": "ingestion", "job_type": JOB_TYPE, "files": len(paths)})
    docs = []
    for p in paths:
        # The file's key, allocated with its vault dir before any record
        # carries it.
        d = sets_store.file_state_dir(p) if Path(p).is_file() else None
        file_docs = ingest(p, vision_mode=mode,
                           file_id=sets_store.file_key(d) if d else None)
        # Files loaded by an older release can hold keys this file's
        # records would take: never write over another file's records.
        others = sets_store.other_keys(d) if d else {}
        taken = sorted({x.file_id for x in file_docs} & others.keys())
        if taken:
            raise ValueError(
                f"{Path(p).name} would replace the records of "
                f"{others[taken[0]]}: remove one of the two files and add "
                f"it again")
        docs.extend(file_docs)
    # Pre-vision pass: stamps each doc's origin_char (the rag_chunker
    # offset base) BEFORE embedding, and writes the .md bodies. Image
    # docs are still _pending_vision here, so their bodies land EMPTY —
    # FastIngestJob transcribes them below, after which the 00-ingestion
    # documents + marker are rewritten (see the post-vision persist).
    # Text / journal docs are already populated, so their write is final.
    preprocess(docs, stage_ing)
    n_vision = sum(1 for d in docs if d.metadata.get("_pending_vision"))
    log_write(f"fast-ingest: {len(docs)} doc(s), {n_vision} vision")

    # Default-set membership, keyed by source path (config.json is the
    # file registry; the files manifest is legacy-pipeline-internal and
    # untouched here).
    src_by_id = {d.file_id: d.source_path for d in docs if d.source_path}
    # Sources NEW to the vault set this ingest — a first import OR a file
    # re-added after deletion (delete removed its membership). These must
    # ingest FROM SCRATCH: they carry no prior, so the incremental diff never
    # runs against a stale old job's state. Only sources that were ALREADY
    # members (a genuine incremental edit) resolve a prior for carry.
    newly_joined = set(
        sets_store.auto_assign_on_ingest(sorted(set(src_by_id.values()))))
    settle_prior_file_jobs(list(paths), run_dir.name)
    jobs_tracker.record_job_start(run_dir.name, JOB_TYPE, list(paths))

    _emit({"stage": "embeddings", "job_type": JOB_TYPE})
    spec = embedding_spec_for_run(mode)
    prior = existing_chunk_vectors(spec.model_id, spec.embedding_dim)
    # THE env (created by the runner, job-agnostic — all phases and
    # specs registered), reused across the per-file jobs of one
    # add-event. Jobs never build envs.
    if env is None:
        raise RuntimeError(
            "env not provided — env creation belongs to the runner "
            "(engine.env.build_env)"
        )
    docs_by_file: dict[str, list] = {}
    for d in docs:
        docs_by_file.setdefault(d.file_id, []).append(d)

    # Cooperative cancel (#1043 follow-up): this driver builds its own
    # per-file jobs, so bind each to the run token directly — a pause
    # aborts the in-flight vision/embed call (the local owner polls the
    # manager) and the loop unwinds at the next per-file boundary. A
    # cancelled fast job is never marked completed, so it simply requeues
    # and re-runs (the embed content-hash reuse dedups partial work).
    # No-op for CLI/eval (no token on the env).
    from engine.job_cancel import bound_to, token_for_env, RunCancelled
    _token = token_for_env(env)

    total_fresh = 0
    total_reused = 0
    not_embedded: list[dict] = []
    total_counts: dict[str, int] = {}
    # Live per-file publish: as each file's vision + embeds finish, persist
    # its docs and publish its SOURCE (with every file_id of that source
    # completed so far — a source can split into several file_ids, and the
    # vault publish rebuilds wholesale, so publishing one file_id at a time
    # would thrash the others). A multi-file add thus fills the vault one
    # file at a time instead of only at the end.
    _single = len(set(src_by_id.values())) == 1
    done_docs: list = []
    pub_fids_by_src: dict[str, set[str]] = {}
    store_path = stage_emb / "vectors.db"
    with VectorStore(store_path, dim=spec.embedding_dim) as store:
        for done, (fid, fdocs) in enumerate(docs_by_file.items(), 1):
            if _token is not None and _token.cancelled:
                raise RunCancelled()
            _srcs = sorted({str(dd.source_path) for dd in fdocs})
            _carry_srcs = carry_sources(_srcs, newly_joined)
            job = FastIngestJob(fdocs, spec.model_id, prior, mode=mode,
                                prior_state=prior_state_for_sources(
                                    _carry_srcs, run_dir=run_dir))
            with bound_to(_token, job.cancellation_manager):
                out = job.run(job.initial_input(), env).data
            _dump_stage0_markers(run_dir, out, fdocs)
            pairs, fresh = out["pairs"], out["fresh_pairs"]
            if pairs:
                store.add([r for r, _ in pairs], [v for _, v in pairs])
                persisted = {(r.kind, r.record_id) for r, _ in pairs}
                store.add_edges([
                    e for e in out["embed_plan_edges"]
                    if (e[0], e[1]) in persisted
                    and (e[2], e[3]) in persisted
                ])
            for r, v in fresh:  # duplicate content across files embeds once
                key = r.extra.get("reuse_key")
                if key:
                    prior.setdefault(key, v)
            file_rows = [(r, v) for r, v in pairs
                         if r.file_id == fid and not r.set_id]
            propagate_file(
                fid,
                [r for r, _ in file_rows],
                [v for _, v in file_rows],
                spec.embedding_dim,
                set_ids=sets_store.sets_for_file(src_by_id.get(fid, "")),
            )
            total_fresh += len(fresh)
            total_reused += len(out["reused_pairs"])
            for k, n in out["embed_counts"].items():
                total_counts[k] = total_counts.get(k, 0) + n
            log_write(f"embedded {fid}: {len(fresh)} fresh, "
                      f"{len(out['reused_pairs'])} reused")
            log_embed_adjustments(out, log_write)
            not_embedded.extend(out["embed_not_embedded"])
            _emit({"stage": "embeddings", "job_type": JOB_TYPE,
                   "completed_files": done,
                   "total_files": len(docs_by_file), "file": fid})
            # Persist this file's now-transcribed docs + refresh the
            # marker, then publish its source live (all its completed
            # file_ids so far).
            done_docs.extend(fdocs)
            preprocess(fdocs, stage_ing)
            _write_00_marker(stage_ing, done_docs)
            _src = src_by_id.get(fid)
            if _src:
                pub_fids_by_src.setdefault(_src, set()).add(fid)
                # Mid-job → the stages-new overlay; the end-of-loop final
                # pass below promotes into the canonical `stages`.
                publish_file_state(_src, run_dir, pub_fids_by_src[_src],
                                   single_file_job=_single, final=False)

    # Post-vision persist: FastIngestJob transcribed the pending-vision
    # docs in place above, so their content is now populated. Rewrite the
    # 00-ingestion documents + marker so the on-disk bodies carry the
    # vision text — the pre-vision write left image docs EMPTY, and the
    # fast-path IngestionPhase skips its own preprocess_dir persist, so
    # this driver owns the snapshot the vault view + full-carry read.
    # Embeddings already consumed the in-memory content; offsets are
    # unchanged (a standalone image is origin_char 0), so this only
    # refreshes disk + the marker's content_len.
    preprocess(docs, stage_ing)
    _write_00_marker(stage_ing, docs)

    # One result for the whole pass: a resumed job re-embeds every file,
    # so a clean file never clears another file's miss.
    record_embeddings_result(not_embedded)
    (stage_emb / "phase_1_marker.json").write_text(json.dumps({
        "job_type": JOB_TYPE,
        "counts": total_counts,
        "reused_chunks": total_reused,
        "embedded_records": total_fresh,
        "not_embedded": not_embedded,
        "model": spec.model_id,
        "dim": spec.embedding_dim,
        "store_path": str(store_path.relative_to(run_dir)),
    }, indent=2), encoding="utf-8")

    jobs_tracker.record_job_finish(run_dir.name)

    # End of stages: the job dir keeps its record; the vault dir gets
    # each file's most recent state. The per-file loop above already
    # published every source live; this is the final idempotent pass
    # over the full marker. STILL the overlay (final=False): the file
    # cycle is fast → full, and stages-new promotes into the canonical
    # `stages` ONCE, when the FULL pipeline completes — so cancelling
    # the full also discards the fast's contribution with the overlay
    # (spec: cancelling the full essentially kills the fast too).
    fids_by_src: dict[str, set[str]] = {}
    for fid, src in src_by_id.items():
        fids_by_src.setdefault(src, set()).add(fid)
    for src, fids in sorted(fids_by_src.items()):
        publish_file_state(src, run_dir, fids,
                           single_file_job=len(fids_by_src) == 1,
                           final=False)
    log_write(f"fast-ingest done: {total_fresh} embedded, "
              f"{total_reused} reused, {len(not_embedded)} not embedded; "
              f"published {len(fids_by_src)} file state(s)")
    return {"job_type": JOB_TYPE, "completed": len(paths),
            "embedded": total_fresh, "reused": total_reused,
            "not_embedded": len(not_embedded),
            "output_dir": str(run_dir), "run_name": run_dir.name}


def staged_files_needing_ingest() -> list[str]:
    """Startup-reconciliation work list: the user's staged files (the
    persisted file list in app config.json — the file registry)
    that need a (re-)ingest at launch. A file needs ingest when

      * it has no completed ingestion-fast job whose run dir still
        exists (tracker = intent, job dir = outcome: deleted jobs
        requeue), OR
      * its per-file VAULT data is missing (the user deleted the vault
        to rebuild it — the job receipts still exist, but the product
        they receipted is gone),

    EXCEPT when a RUNNING ingestion job already covers the file — live
    work is never duplicated. A PAUSED prior does NOT exclude the file:
    a needed re-ingest starts a fresh cycle, and the new fast job's
    ``settle_prior_file_jobs`` cancels the paused prior + discards its
    stale overlay (same "file change starts a NEW cycle" rule as
    add/refresh) — restart clean rather than wait on a resume."""
    import json
    import os
    from pathlib import Path

    from engine import job_ledger as jobs_tracker
    from engine import vault as sets_store

    override = os.environ.get("BASEVAULT_APP_CONFIG")
    cfg_path = Path(override).expanduser() if override \
        else Path.home() / ".basevault" / "config.json"
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, ValueError):
        cfg = {}
    staged = [x for x in (cfg.get(sets_store.FILE_LIST_KEY) or [])
              if isinstance(x, str)]

    from engine.common.store_roots import run_dir_for

    ingestion_kinds = ("ingestion-fast", "ingestion-full", "full-pipeline")

    def _covered_live(x: str) -> bool:
        """A running (RUNNING/PENDING) ingestion job already covers the
        file. Paused priors deliberately don't count — the fresh cycle
        cancels them (``settle_prior_file_jobs``)."""
        return any(
            e.kind in ingestion_kinds and e.is_running
            for e in jobs_tracker.jobs_for_file(x)
        )

    def _needs(x: str) -> bool:
        if _covered_live(x):
            return False
        job = jobs_tracker.current_job_for_file(x, kind=JOB_TYPE)
        if job is None or not run_dir_for(JOB_TYPE, job).exists():
            return True
        if not sets_store.file_published(x):
            # Vault data missing → rebuild, unless the file was read and
            # held nothing: then there never was any (a read that failed
            # fails its job, so it has no completed one and is retried).
            return not _read_nothing(run_dir_for(JOB_TYPE, job))
        return False

    return [x for x in staged if _needs(x)]


def _read_nothing(run_dir) -> bool:
    """A completed fast run read every file and found no documents. A
    marker from before reads could fail loudly may hide a failed read."""
    import json
    marker = run_dir / "stages" / "00-ingestion" / "phase_1_marker.json"
    try:
        m = json.loads(marker.read_text(encoding="utf-8"))
        return m.get("reads_complete") is True and m["documents"] == []
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False


def carry_sources(srcs, newly_joined) -> list[str]:
    """The sources whose previous version the fast job diffs against. A
    freshly added (or re-added-after-delete) source is NEW to the vault
    set: it starts from scratch, no carry. Existing members (an
    incremental edit) resolve a prior, and so does a new file that
    replaces a loaded one: its prior is the state the replace carried."""
    from engine.vault import carried_prior
    return [s for s in srcs if s not in newly_joined or carried_prior(s)]


def delete_file(file_ref: str) -> dict:
    """Per-file deletion cascade: rows out of every live set db (derived
    file_ids resolved via the covering job's ingestion marker) +
    membership out of every config set. The files manifest is
    deliberately untouched; job dirs stay on disk (immutable record)."""
    import json

    from engine import job_ledger as jobs_tracker
    from engine import vault as sets_store
    from engine.common.store_roots import run_dir_for
    from engine.vault import remove_file

    # Never the bare name: another loaded file may share it.
    state = sets_store.file_state_dir(file_ref, create=False)
    file_ids: set[str] = set()
    named = {sets_store.file_key(state)} if state is not None else set()
    job = jobs_tracker.current_job_for_file(file_ref, kind=JOB_TYPE)
    if job is not None:
        marker = (run_dir_for(JOB_TYPE, job) / "stages" / "00-ingestion"
                  / "phase_1_marker.json")
        try:
            docs = json.loads(marker.read_text(encoding="utf-8")) \
                .get("documents", [])
            named |= {d["file_id"] for d in docs
                      if d.get("file_id")
                      and d.get("source_path") == file_ref}
        except (OSError, json.JSONDecodeError, ValueError, KeyError):
            pass
    # And the keys its rows carry: a reload under a new key leaves the old
    # key's rows. A key another loaded file holds (files loaded by an older
    # release can share one) goes only when this file wrote its rows.
    named |= sets_store.source_file_ids(file_ref)
    held = sets_store.held_keys(but=state) if named else set()
    file_ids |= {f for f in named
                 if not sets_store.holds(held, f)
                 or sets_store.row_sources(f) == {file_ref}}
    removed = sum(remove_file(fid) for fid in sorted(file_ids))
    sets_left = sets_store.remove_everywhere(file_ref)
    # Remove the canonical state dir FIRST — a delete must never leave stale
    # published stages behind, or a re-add would carry them and the incremental
    # diff would grind against the old text. Done BEFORE the set-drop loop so a
    # drop/demote hiccup can't orphan the state dir.
    from engine.vault import remove_file_state
    state_removed = remove_file_state(file_ref)
    # Derived state follows the source: a set that just fell below the
    # consolidation gate (0 members) has no set-wide layer anymore, so drop
    # its now-stale set-vault (dir + set db; config entry too when empty). A
    # set still holding a lone file stays — it re-consolidates over the
    # survivor (single-file consolidation); only emptying it leaves nothing.
    from engine.jobs.consolidation_job_driver import GATE_MIN_FILES
    # A set that fell below the consolidation gate has no set-wide layer.
    # Normally its whole set-vault is dropped — but a set holding chat rows
    # (the vault everything-index, #1181) must NOT be destroyed: chats have
    # no per-file source to rebuild from. Demote it instead (drop the
    # set-wide layer + the deleted file's rows, keep remaining per-file rows
    # AND every conversation's chats); the set-vault db sticks around, even
    # at 0 files, so past chats stay queryable.
    dropped_sets: list[str] = []
    demoted_sets: list[str] = []
    for sid in sets_left:
        if len(sets_store.files_in_set(sid)) >= GATE_MIN_FILES:
            continue
        if sets_store.set_has_kind(sid, "chat"):
            if sets_store.demote_set_keep_chats(sid):
                demoted_sets.append(sid)
        elif sets_store.drop_set_state(sid):
            dropped_sets.append(sid)
    # A file that was replacing this one is now an ordinary file.
    from engine.replace import forget_predecessor
    forget_predecessor(file_ref)
    return {"stage": "done", "deleted": sorted(file_ids),
            "vector_rows_removed": removed, "removed_from_sets": sets_left,
            "dropped_sets": dropped_sets, "demoted_sets": demoted_sets,
            "file_state_removed": state_removed}
