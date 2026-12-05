"""
Full-ingestion (``ingestion-full``) job — Job 2 of #618: ALL pipeline
steps for a file batch (extract → entities → patterns → insights →
actions), then embeddings re-done at the end — whose per-file rows
REPLACE the fast-ingestion rows in the live set dbs (the embeddings
segment's propagation is delete-by-file + insert, so replacement is
the built-in semantic).

The stage sequence is the SHARED ``jobs.pipeline_job.run_pipeline_
segments`` — a full ingestion runs the same body as a legacy run, as
``IngestionFullJob`` (the run's one job object; the runner passes it
as ``job_cls``). What makes it this job type beyond the identity: the
trigger shape (per file batch, background, no run-slot exclusivity),
the ``job_type`` stamp, the jobs-tracker lifecycle, and default-set
membership for its files. Those job-specific hooks live here, called
by the runner at its scaffolding seams.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path



from engine.jobs.ingestion_full_job import JOB_TYPE  # noqa: F401  (re-export for the runner dispatch)


def _published_fast_stage(fdir) -> "Path | None":
    """The file's most recent fast-published ``00-ingestion`` stage dir.
    The ``stages-new`` overlay first — the CURRENT cycle's fast output
    (fast no longer promotes; only full completion swaps the canonical
    ``stages``) — then ``stages`` (the previous completed cycle)."""
    for name in ("stages-new", "stages"):
        stage = Path(fdir) / name / "00-ingestion"
        if (stage / "phase_1_marker.json").is_file():
            return stage
    return None


def _stage_marker_documents(stage: Path) -> list[dict]:
    """The `documents` manifest of one ``00-ingestion`` stage dir, or []
    when absent/unreadable. (The shared ingestion helper hardwires the
    ``stages/`` root; this reads the resolved stage dir directly so the
    overlay works too.)"""
    try:
        data = json.loads(
            (stage / "phase_1_marker.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    docs = data.get("documents", [])
    return docs if isinstance(docs, list) else []


def _seed_fast_stage0_marker(paths: list[str], run_dir) -> int | None:
    """Spec § Full Ingestion dataflow: the fast job MINTS the splits;
    copy each source's published Stage-0 splitter marker into the full
    run's own 00-ingestion BEFORE phases run, so the splitter's
    load-from-marker path fires instead of re-splitting. Multi-file
    batches merge split/chunk payloads; absent markers (legacy fast
    runs) simply leave the deterministic re-split fallback. Returns the
    number of splits seeded (one extract call each), None when none."""
    import json

    from engine.vault import file_state_dir

    merged: dict = {}
    for src in paths:
        fdir = file_state_dir(src, create=False)
        if fdir is None:
            continue
        stage = _published_fast_stage(fdir)
        if stage is None:
            continue
        m = stage / "phase_3_marker.json"
        if not m.is_file():
            continue
        try:
            data = json.loads(m.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        for key in ("splits", "report"):
            if data.get(key):
                merged.setdefault(key, []).extend(data[key])
        if isinstance(data.get("chunks"), dict):
            merged.setdefault("chunks", {}).update(data["chunks"])
    if not merged.get("splits"):
        return None
    out = Path(run_dir) / "stages" / "00-ingestion" / "phase_3_marker.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(merged, indent=1), encoding="utf-8")
    return len(merged["splits"])


def _fast_documents_for_source(src: str) -> list:
    """Reconstruct the fast job's already-transcribed Documents for one
    input source from its PUBLISHED ``00-ingestion`` stage (the file's
    ``stages-new`` overlay first, then ``stages`` — see
    ``_published_fast_stage``): one Document per file_id,
    content from ``documents/<file_id>.md`` (the canonical text the fast
    job snapshots AFTER vision transcribes), provenance (source_path /
    source_type / date / title) from the ingestion marker so extraction's
    evidence anchors point at the original source, not the .md snapshot.

    Read-only: this never writes the full run dir. The publish-time carry
    (``_carry_fast_ingestion``) is unchanged and independent. Returns []
    when the file has no published fast ingestion yet."""
    from engine.schema import Document, SourceType
    from engine.vault import file_state_dir

    fdir = file_state_dir(src, create=False)
    if fdir is None:
        return []
    stage = _published_fast_stage(fdir)
    docs_dir = stage / "documents" if stage else None
    if docs_dir is None or not docs_dir.is_dir():
        return []
    # Marker metadata keyed by the destination file_id (first entry wins;
    # a Day One bundle lists many entries per file_id, all sharing the
    # same source_path / source_type).
    meta_by_fid: dict[str, dict] = {}
    for d in _stage_marker_documents(stage):
        fid = d.get("file_id")
        if fid and fid not in meta_by_fid:
            meta_by_fid[fid] = d
    out: list = []
    for md_path in sorted(docs_dir.glob("*.md")):
        fid = md_path.stem
        meta = meta_by_fid.get(fid, {})
        raw_type = meta.get("source_type")
        try:
            source_type = SourceType(raw_type) if raw_type else SourceType.MD_FILE
        except ValueError:
            source_type = SourceType.MD_FILE
        out.append(Document(
            id=fid,
            source_path=meta.get("source_path") or src,
            source_type=source_type,
            content=md_path.read_text(encoding="utf-8"),
            title=meta.get("title") or fid,
            date=meta.get("date") or "",
            file_id=fid,
            origin_char=0,
        ))
    return out


def acquire_full_documents(ctx, paths: list[str], pre_estimate) -> list | None:
    """Root INPUT ACQUISITION for the full pipeline (the ``acquire_start``
    seam of ``run_pipeline_job``): REUSE the fast job's already-transcribed
    documents as the extraction input instead of re-parsing the raw file.
    The full pipeline runs no INGESTION phase, so nothing here re-marks
    images ``_pending_vision`` and vision never re-runs.

    Mirrors ``ingestion.acquire_documents``' pre-scan progress
    registration, but WITHOUT the ``vision`` stage (full does no vision)
    and WITHOUT the ``ingest`` stage banner — so the bar never mislabels
    extraction as "Ingesting inputs". Returns raw all_docs, or None after
    marking the run terminal when no fast-transcribed documents exist for
    the batch."""
    all_docs: list = []
    for p in paths:
        all_docs.extend(_fast_documents_for_source(p))
    n_splits = _seed_fast_stage0_marker(paths, ctx.run_dir)

    if ctx.progress_tracker is not None:
        from engine.progress import PIPELINE_STAGES as _PIPELINE_STAGES
        for _stage_name in _PIPELINE_STAGES:
            if _stage_name == "vision":
                continue  # the fast job owns vision; full runs none
            _est = pre_estimate.get(_stage_name, 1)
            if _stage_name == "extract" and n_splits:
                # The fast job's splits are this job's extract calls;
                # the pre-scan's size-based guess is not.
                _est = n_splits
            if _est <= 0:
                continue
            ctx.progress_tracker.register_stage(
                _stage_name,
                ctx.extras["stage_model_map"].get(_stage_name, "?"),
                _est,
            )
        ctx.emit_total(
            ctx.progress_tracker.snapshot()["total_calls_pipeline"])
    ctx.emit()
    ctx.log_write(
        f"Reusing {len(all_docs)} fast-transcribed document(s); "
        f"full pipeline skips ingestion (fast owns vision)"
    )

    if not all_docs:
        msg = (
            f"No fast-ingested documents found for {len(paths)} input(s) — "
            f"the full pipeline reuses the fast job's transcription and "
            f"cannot proceed without it."
        )
        import json as _json
        print(_json.dumps({"stage": "error", "message": msg}), flush=True)
        ctx.log_write(f"ERROR: {msg}")
        ctx.mark_run_terminal("failed", error=msg)
        return None
    # Announce the timeprop stage on the progress bar. TIMEPROP is the
    # full job's FIRST phase (IngestionFullJob.phase_specs), so there is
    # no preceding phase whose on_stage_done boundary could name it the
    # way extraction is named at TIMEPROP's own boundary. Without this,
    # `RunState.stage` stays at "preflight" through 02-timeprop and the
    # bar lingers on "Verifying inference environment" until the stage
    # finishes and the extraction preflight flips it to "extract". This
    # is the "prior boundary" seam for the first phase; log_stage emits a
    # progress_tick so every tick during timeprop carries stage=timeprop.
    ctx.log_stage("timeprop")
    return all_docs


def before_pipeline(run_dir: Path, paths: list[str]) -> None:
    """Runner hook, after scaffolding / before the stage sequence:
    tracker start (idempotent for resume) + default-set membership
    for the batch's files (idempotent; curation survives)."""
    from engine import job_ledger as jobs_tracker
    from engine import vault as sets_store

    sets_store.auto_assign_on_ingest(sorted(set(paths)))
    jobs_tracker.record_job_start(Path(run_dir).name, JOB_TYPE, list(paths))


def after_pipeline(run_dir: Path, ok: bool) -> None:
    """Runner hook at terminal state: tracker finish, then — on
    success — publish each file's most recent state to the vault dir
    (the job dir keeps its own immutable record). Unknown job_id
    (crash before before_pipeline) degrades to a no-op — the tracker
    records outcomes, it does not adjudicate."""
    from engine import job_ledger as jobs_tracker

    try:
        jobs_tracker.record_job_finish(
            Path(run_dir).name,
            outcome="completed" if ok else "failed",
        )
    except KeyError:
        pass
    if ok:
        publish_states(Path(run_dir))


def _run_inputs(run_dir: Path) -> list[str]:
    """The source paths this job ran over, from its run-dir config.json.
    Entries are strings or ``{"path": ...}`` objects (the OG registry
    shape); both normalize to the path string."""
    cfg = Path(run_dir) / "config.json"
    try:
        data = json.loads(cfg.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    out: list[str] = []
    for e in data.get("inputs", []) or []:
        if isinstance(e, str):
            out.append(e)
        elif isinstance(e, dict) and isinstance(e.get("path"), str):
            out.append(e["path"])
    return out


def _carry_fast_ingestion(run_dir: Path) -> None:
    """Move the fast job's ingestion artifacts into this full job's run
    dir. The full pipeline SKIPS ingestion (the fast job owns it — it
    splits journals into year-documents and embeds them), so a full
    run dir has extraction→actions but no ``00-ingestion``. Without the
    documents + marker here, the per-file publish has no source→file_id
    map and would wipe the fast job's documents (and their sections) off
    the file dir. Copy each input's fast-published ``00-ingestion`` (the
    stable, source-keyed record) in, so this run dir holds the COMPLETE
    stage set and the publish rebuilds documents + extraction together.

    No-op when ``00-ingestion`` is already present (a legacy run that
    ingested itself)."""
    from engine.vault import file_state_dir

    dest = Path(run_dir) / "stages" / "00-ingestion"
    if (dest / "phase_1_marker.json").is_file():
        return
    dest_docs = dest / "documents"
    merged: list[dict] = []
    for src in _run_inputs(run_dir):
        fdir = file_state_dir(src, create=False)
        if fdir is None:
            continue
        # This cycle's fast output lives in the stages-new overlay (only
        # full completion promotes the canonical `stages`).
        src_ing = _published_fast_stage(fdir)
        if src_ing is None:
            continue
        src_docs = src_ing / "documents"
        if src_docs.is_dir():
            dest_docs.mkdir(parents=True, exist_ok=True)
            for f in sorted(src_docs.iterdir()):
                if f.is_file() and not f.name.startswith("."):
                    shutil.copy2(f, dest_docs / f.name)
        merged.extend(_stage_marker_documents(src_ing))
    if merged:
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "phase_1_marker.json").write_text(
            json.dumps({"documents": merged}), encoding="utf-8")


def publish_states(run_dir: Path, final: bool = True) -> int:
    """Publish per-file vault state from this job's stages, driven by
    the ingestion marker (the resume-durable source_path ↔ file_id
    record). The full pipeline skips ingestion, so first carry the fast
    job's ingestion artifacts in (``_carry_fast_ingestion``) — then the
    marker resolves the source→file_id map and the stage copy rebuilds
    documents + extraction together. ``final=False`` (the mid-job
    incremental publish) lands in each file's ``stages-new`` overlay;
    ``final=True`` (job completed) promotes into the canonical
    ``stages``. Returns files published."""
    from engine.phases.ingestion import _ingestion_marker_documents
    from engine.vault import publish_file_state

    _carry_fast_ingestion(Path(run_dir))
    fids_by_src: dict[str, set[str]] = {}
    for d in _ingestion_marker_documents(Path(run_dir)):
        src, fid = d.get("source_path"), d.get("file_id")
        if src and fid:
            fids_by_src.setdefault(src, set()).add(fid)
    for src, fids in sorted(fids_by_src.items()):
        publish_file_state(src, Path(run_dir), fids,
                           single_file_job=len(fids_by_src) == 1,
                           final=final, owns_synthesis=True)
    return len(fids_by_src)
