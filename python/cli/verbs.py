"""Verb layer shared by the one-shot and interactive frontends.

Each verb wraps ``engine.runner`` as a subprocess (load/delete/resume)
or reads/writes the same durable stores the app uses (status/pause/
stop): the vault's per-file states, the jobs ledger, and the per-run
dirs under the logs root. Pause/stop mirror the app shell's process
mechanics — SIGTERM (the runner's handler flushes and leaves the run
resumable), grace, SIGKILL — plus the same on-disk stamps the shell
writes (``paused.flag`` / ``cycle_cancelled``), so the app's runs
list and the CLI agree on every state.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from engine.common.store_roots import all_run_dirs, run_dir_for

_PYTHON_ROOT = Path(__file__).resolve().parents[1]

# Terminal-ish stages in the runner's progress stream that carry a
# summary payload worth echoing to the user.
_FINAL_STAGES = {"done", "error", "paused"}


def _app_config() -> dict:
    override = os.environ.get("BASEVAULT_APP_CONFIG")
    path = Path(override) if override else Path.home() / ".basevault" / "config.json"
    try:
        cfg = json.loads(path.read_text(encoding="utf-8"))
        return cfg if isinstance(cfg, dict) else {}
    except (OSError, ValueError):
        return {}


def default_mode() -> str:
    return str(_app_config().get("mode") or "tee")


def _subject(explicit: str | None) -> str | None:
    """The subject to pass the runner. Resolved from the ACTIVE app
    config (which honors BASEVAULT_APP_CONFIG, so a session's config
    wins) — the runner's own default reads the real ~/.basevault
    config unconditionally and would bypass session scoping."""
    if explicit:
        return explicit
    val = _app_config().get("subject")
    return str(val) if isinstance(val, str) and val.strip() else None


def _runner_argv(*args: str) -> list[str]:
    return [sys.executable, "-m", "engine.runner", *args]


def _stream_runner(argv: list[str],
                   extra_env: dict[str, str] | None = None,
                   procs: list | None = None,
                   ) -> tuple[int, dict | None]:
    """Spawn the runner, render its JSON progress stream compactly
    (stage transitions + plain log lines + the final summary event),
    and return ``(exit_code, final_event)``. ``procs`` (when given)
    collects the spawned Popen so an interactive caller can pause its
    own children on exit — the runner keeps its pid across its
    hash-seed re-exec, so ``proc.pid`` matches the ledger's
    ``cycle_start`` pid."""
    env = None
    if extra_env:
        env = dict(os.environ)
        env.update(extra_env)
    proc = subprocess.Popen(
        argv, cwd=str(_PYTHON_ROOT), env=env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    if procs is not None:
        procs.append(proc)
    last_stage = None
    final: dict | None = None
    assert proc.stdout is not None
    for line in proc.stdout:
        line = line.rstrip("\n")
        if not line:
            continue
        try:
            ev = json.loads(line)
        except ValueError:
            print(f"  {line}", flush=True)
            continue
        stage = ev.get("stage")
        if stage in _FINAL_STAGES:
            final = ev
            continue
        if stage and stage != last_stage and stage != "estimate_updated":
            last_stage = stage
            print(f"  stage: {stage}", flush=True)
    code = proc.wait()
    return code, final


def _summarize_done(ev: dict) -> str:
    counts = [f"{k} {ev[k]}" for k in
              ("facts", "entities", "patterns", "insights", "actions",
               "embedded", "completed")
              if k in ev]
    run = ev.get("run_name", "")
    return f"done ({', '.join(counts)}) run={run}" if counts else f"done run={run}"


def load(paths: list[str], mode: str | None = None,
         subject: str | None = None, procs: list | None = None) -> int:
    """Ingest file(s): fast then full, mirroring the app shell's
    auto-chain (full reuses the fast job's transcription and hard-fails
    without it). Loading an already-loaded path again is the
    incremental re-ingest: the engine diffs against the file's
    canonical vault state and carries clean splits/facts forward."""
    # Resolve inputs to a flat list of files. A DIRECTORY enumerates its
    # ingestable files (the app's folder-walk rule, whitelist-filtered) —
    # each becomes its own job below.
    from engine.folder_walk import walk_folder
    from engine.phases.ingestion import SUPPORTED_EXTS
    resolved: list[str] = []
    seen: set[str] = set()

    def _add(f: Path) -> None:
        s = str(f)
        if s not in seen:
            seen.add(s)
            resolved.append(s)

    for p in paths:
        ap = Path(p).expanduser().resolve()
        if ap.is_dir():
            files, skipped = walk_folder(ap)
            for f in files:
                if f.suffix.lower() in SUPPORTED_EXTS:
                    _add(f)
            reasons: dict[str, int] = {}
            for _p, why in skipped:
                reasons[why] = reasons.get(why, 0) + 1
            for why, n in sorted(reasons.items()):
                print(f"skipped {n}: {why}", flush=True)
        elif ap.is_file():
            _add(ap)
        else:
            print(f"basevault: no such file or directory: {p}", file=sys.stderr)
            return 2
    if not resolved:
        print("basevault: no ingestable files to load", file=sys.stderr)
        return 2
    mode = mode or default_mode()
    subject = _subject(subject)
    # ONE ingestion job PER FILE. A single-file job publishes the file's own
    # per-file synthesis (``single_file_job=True`` gates the synthesis stages in
    # ``publish_file_state``); a batch job over many files does not, so a later
    # reload would find no per-file prior and re-synthesize from scratch. The
    # consolidation at the end merges the set — same shape as loading each file
    # separately.
    for src in resolved:
        for job in ("ingestion-fast", "ingestion-full"):
            print(f"{job} ({mode}): {Path(src).name}", flush=True)
            args = ["--job", job, "--paths", src, "--mode", mode]
            if subject:
                args += ["--subject", subject]
            code, final = _stream_runner(_runner_argv(*args), procs=procs)
            if final is not None:
                stage = final.get("stage")
                if stage == "done":
                    print(f"  {_summarize_done(final)}", flush=True)
                else:
                    print(f"  {stage}: {final.get('message', '')}", flush=True)
            if code != 0:
                return code
            if final is None or final.get("stage") != "done":
                # Exit 0 without a `done` event = the runner was terminated
                # mid-run (a pause SIGTERM exits cleanly). Don't run the
                # next chain link, and don't report success.
                print(f"  {job} interrupted before completion — "
                      "`basevault resume` continues it", flush=True)
                return 3
    return _consolidate_ready(mode, subject, procs=procs)


def _ready_sets() -> list[str]:
    """Sets whose consolidation trigger fires, per the engine's own
    trigger + delay policy (set changed; members idle or 6h elapsed)."""
    proc = subprocess.run(
        _runner_argv("--consolidation-ready"),
        cwd=str(_PYTHON_ROOT), capture_output=True, text=True)
    for line in proc.stdout.splitlines():
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        if ev.get("stage") == "consolidation_ready":
            return [s for s in ev.get("ready") or [] if isinstance(s, str)]
    return []


def _drive_consolidation(set_ids: list[str], mode: str,
                         subject: str | None = None,
                         procs: list | None = None) -> int:
    """Run a consolidation job for each given set, streaming to completion."""
    rc = 0
    subject = _subject(subject)
    for set_id in set_ids:
        print(f"consolidation ({mode}): set {set_id}", flush=True)
        args = ["--job", "consolidation", "--set", set_id, "--mode", mode]
        if subject:
            args += ["--subject", subject]
        code, final = _stream_runner(_runner_argv(*args), procs=procs)
        if final is not None and final.get("stage") == "done":
            print(f"  {_summarize_done(final)}", flush=True)
        elif code == 0:
            print(f"  consolidation of {set_id} interrupted — "
                  "`basevault resume` continues it", flush=True)
            return 3
        rc = rc or code
    return rc


def _consolidate_ready(mode: str, subject: str | None = None,
                       procs: list | None = None) -> int:
    """Post-chain consolidation sweep. The app shell re-evaluates set
    triggers after every job completes; when the CLI is the front-end
    it owns that re-evaluation, or set-level state (entities/patterns/
    insights across the vault) silently stops updating."""
    return _drive_consolidation(_ready_sets(), mode, subject, procs)


def reload_from(file_ref: str, source: str, mode: str | None = None,
                subject: str | None = None, procs: list | None = None) -> int:
    """Replace an already-loaded file's content with ``source``'s bytes and
    re-ingest the SAME registered path. The incremental delta lane keys file
    identity on the source path (its canonical vault state lives under that
    path), so overwriting in place — not loading a NEW path — is what carries
    clean splits/facts forward while re-extracting the changed regions. Lets a
    script represent an edit as a pure CLI step over immutable source files."""
    target = Path(file_ref).expanduser().resolve()
    src = Path(source).expanduser()
    if not src.is_file():
        print(f"basevault: no such file: {source}", file=sys.stderr)
        return 2
    from engine import vault
    if vault.file_state_dir(str(target), create=False) is None:
        print(f"basevault: not a loaded file: {file_ref} — use `load` for a "
              f"new file", file=sys.stderr)
        return 2
    target.write_bytes(src.read_bytes())
    return load([str(target)], mode=mode, subject=subject, procs=procs)


def delete(file_ref: str) -> int:
    """Per-file deletion cascade (set-db rows + membership); the engine
    cancels the file's in-flight jobs first via its own ledger. A delete that
    leaves a set at 0/1 file drops its set-vault in the cascade; one that keeps
    the set at 2+ leaves the set-vault stale, so re-check consolidation
    readiness (the shrink now fires the trigger) — mirrors `load`."""
    code, final = _stream_runner(_runner_argv("--delete", file_ref))
    if final is not None and final.get("stage") == "done":
        deleted = ", ".join(final.get("deleted", [])) or "nothing"
        print(f"  deleted: {deleted} "
              f"(vector rows removed: {final.get('vector_rows_removed', 0)})")
    if code != 0:
        return code
    # Surface a post-delete consolidation failure (a shrink can re-consolidate
    # over the survivors) — don't report the delete as clean if it failed.
    return _consolidate_ready(default_mode(), _subject(None))


def _run_pid(run_dir: Path) -> int | None:
    """The runner pid from the run's latest ``cycle_start`` event —
    the same source the app's orphan-recovery and cancel paths read."""
    jsonl = run_dir / "llm-calls.jsonl"
    pid = None
    try:
        with jsonl.open(encoding="utf-8") as f:
            for line in f:
                if '"cycle_start"' not in line:
                    continue
                try:
                    ev = json.loads(line)
                except ValueError:
                    continue
                if ev.get("event") == "cycle_start" and ev.get("pid"):
                    pid = int(ev["pid"])
    except OSError:
        return None
    return pid


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _inflight_jobs():
    """Ledger entries in a running state whose recorded pid is alive.
    Returns ``[(entry, run_dir, pid)]``; stale rows (dead pid) are
    reported by status but never signalled."""
    from engine import job_ledger
    out = []
    for e in job_ledger.load_jobs():
        if not e.is_running:
            continue
        run_dir = run_dir_for(e.kind, e.job_id)
        pid = _run_pid(run_dir)
        if pid is not None and _pid_alive(pid):
            out.append((e, run_dir, pid))
    return out


def _inflight_kinds() -> list[str]:
    """Kinds of the session's live (running + pid-alive) ledger jobs."""
    return [e.kind for e, _rd, _pid in _inflight_jobs()]


def wait(mode: str | None = None, subject: str | None = None,
         poll_interval: float = 2.0) -> int:
    """Block until the session's derived vault state settles.

    First out-wait every in-flight file ingestion (fast/full). Then resolve
    the Consolidation job — the "vault" job that merges facts across the set:
      * one already running (e.g. a concurrent app started it) → await it;
      * one DUE but not started (set changed, all ingestions ended) → DRIVE
        it to completion. Wait for the vault job to START and finish; don't
        return early because nothing is in flight at call time.
      * none due (single file / nothing new since the last consolidation) →
        return once ingestions are done.

    Loops until the set is quiescent; the consolidation trigger's own
    "nothing new since the last consolidation" guard makes this terminate and
    stay idempotent with `load`'s trailing consolidation."""
    mode = mode or default_mode()
    subject = _subject(subject)
    while True:
        while any(k != "consolidation" for k in _inflight_kinds()):
            time.sleep(poll_interval)
        if "consolidation" in _inflight_kinds():
            while "consolidation" in _inflight_kinds():
                time.sleep(poll_interval)
            continue
        ready = _ready_sets()
        if not ready:
            return 0
        rc = _drive_consolidation(ready, mode, subject)
        if rc:
            return rc


def status() -> int:
    from engine import job_ledger, vault

    # Files in the vault = the canonical per-file state dirs, keyed by
    # their .source.json markers (the substrate's source of truth —
    # the legacy files manifest is a pipeline-internal ordering log,
    # not a vault listing).
    states = []
    root = vault.vault_dir()
    if root.is_dir():
        for d in sorted(root.glob("file-*")):
            if not d.is_dir():
                continue
            try:
                src = json.loads((d / ".source.json").read_text(
                    encoding="utf-8")).get("source_path")
            except (OSError, ValueError):
                src = None
            stages = sorted(p.name for p in (d / "stages").glob("*"))
            states.append((src or d.name, stages))
    print(f"files ({len(states)}):")
    for src, stages in states:
        depth = f"{len(stages)} stage(s)" if stages else "no stages yet"
        print(f"  {src}  ({depth})")

    # Every non-settled job, plus a tail of recent settled ones — a
    # long-lived vault accumulates hundreds of terminal rows and a
    # full dump drowns the in-flight ones the command exists to show.
    jobs = job_ledger.load_jobs()
    settled = [e for e in jobs if not e.is_running
               and e.state != job_ledger.JobState.PAUSED]
    active = [e for e in jobs if e not in settled]
    shown = settled[-15:] + active
    shown.sort(key=lambda e: e.started_at)
    hidden = len(jobs) - len(shown)
    suffix = f", showing last {len(shown)}" if hidden > 0 else ""
    print(f"jobs ({len(jobs)}{suffix}):")
    for e in shown:
        run_dir = run_dir_for(e.kind, e.job_id)
        state = e.state.value
        if e.is_running:
            pid = _run_pid(run_dir)
            if pid is not None and _pid_alive(pid):
                state = f"running (pid {pid})"
            else:
                state = "running (stale — process gone)"
        files_s = ", ".join(Path(f).name for f in e.files) or e.set_id or "-"
        print(f"  {e.job_id}  {e.kind}  {state}  [{files_s}]")
        print(f"    log: {run_dir / 'run.log'}")
    return 0


def _terminate(pid: int, grace_seconds: float = 5.0) -> None:
    """SIGTERM (the runner's handler flushes + exits resumable), then
    SIGKILL after the grace — the shell's terminate_run mechanic."""
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    deadline = time.monotonic() + grace_seconds
    while time.monotonic() < deadline:
        if not _pid_alive(pid):
            return
        time.sleep(0.2)
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def _write_paused_flag(run_dir: Path) -> None:
    tmp = run_dir / "paused.flag.tmp"
    try:
        tmp.write_text("", encoding="utf-8")
        tmp.replace(run_dir / "paused.flag")
    except OSError:
        pass


def pause() -> int:
    from engine import job_ledger
    inflight = _inflight_jobs()
    if not inflight:
        print("nothing in flight — pause is a no-op")
        return 0
    for e, run_dir, pid in inflight:
        _terminate(pid)
        _write_paused_flag(run_dir)
        try:
            job_ledger.set_job_state(e.job_id, job_ledger.JobState.PAUSED)
        except KeyError:
            pass
        print(f"paused {e.job_id} ({e.kind})")
    return 0


def _recent_run_dirs(limit: int = 25) -> list[Path]:
    dirs = all_run_dirs()
    dirs.sort(key=lambda d: d.stat().st_mtime, reverse=True)
    return dirs[:limit]


def pause_pids(pids: set[int]) -> int:
    """Terminate + pause-stamp specific runner children this process
    owns (the REPL-exit path). Deliberately LEDGER-INDEPENDENT: the
    fast driver registers its ledger row only after ingestion/
    preprocess work, so a just-spawned child can be live with no row
    yet — a ledger-scoped pause would no-op and the exit would abandon
    the child's stdout pipe. Here the child is signalled directly (it
    is dead before the interpreter exits), then whatever run dir it
    minted is found by its ``cycle_start`` pid and stamped; a child
    killed before even a run dir exists just dies (no durable work to
    resume). A child whose run already reached DONE is left untouched."""
    from engine import job_ledger
    if not pids:
        return 0
    for pid in sorted(pids):
        _terminate(pid)
    entries = {e.job_id: e for e in job_ledger.load_jobs()}
    for run_dir in _recent_run_dirs():
        if _run_pid(run_dir) not in pids:
            continue
        log = run_dir / "run.log"
        try:
            if log.exists() and "── DONE:" in log.read_text(
                    encoding="utf-8", errors="ignore"):
                continue  # finished as we exited — completed, not paused
        except OSError:
            pass
        e = entries.get(run_dir.name)
        if e is None:
            # Killed inside the driver's startup window, before its own
            # record_job_start. A paused run must be resumable, and
            # resume enumerates ledger rows — mint the row from the
            # run's config.json (written before cycle_start, so it
            # exists whenever the pid does). No readable config →
            # nothing to resume from; leave the dir unstamped rather
            # than advertise a pause the CLI can't recover.
            try:
                cfg = json.loads(
                    (run_dir / "config.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            kind = str(cfg.get("job_type") or "")
            inputs = [p for p in cfg.get("inputs") or []
                      if isinstance(p, str)]
            if not kind:
                continue
            job_ledger.record_job_start(run_dir.name, kind, files=inputs)
        elif not e.is_running:
            continue  # already settled (failed/cancelled) — leave it
        try:
            job_ledger.set_job_state(
                run_dir.name, job_ledger.JobState.PAUSED)
        except KeyError:
            continue
        _write_paused_flag(run_dir)
        print(f"paused {run_dir.name}")
    return 0


def _resume_argv(e, cfg: dict) -> tuple[list[str], dict[str, str]] | None:
    """Job-type-aware resume argv + env, mirroring the app shell's
    resume dispatch: a fast job RE-RUNS in place (run_name re-targets
    its dir; content-hash reuse makes the redo cheap — a marker resume
    would wrongly continue into extraction), a full job marker-resumes
    under its own job type (so the driver's publish hooks re-fire), a
    consolidation re-runs in place over its set. ``None`` = cannot
    resume (consolidation whose set is gone)."""
    mode = str(cfg.get("mode") or default_mode())
    paths = [p for p in cfg.get("inputs") or [] if isinstance(p, str)]
    kind = str(cfg.get("job_type") or e.kind or "full-pipeline")
    base = ["--mode", mode]
    subj = _subject(None)
    if subj:
        base += ["--subject", subj]
    rerun_env = {"BASEVAULT_RUN_NAME": e.job_id}
    if kind == "ingestion-fast":
        return base + ["--job", kind, "--paths", *paths], rerun_env
    if kind == "ingestion-full":
        return (base + ["--job", kind, "--paths", *paths,
                        "--resume-run-id", e.job_id], {})
    if kind == "consolidation":
        set_id = cfg.get("set") or e.set_id
        if not set_id:
            return None
        return base + ["--job", kind, "--set", str(set_id)], rerun_env
    return base + ["--resume-run-id", e.job_id], {}


def resume() -> int:
    from engine import job_ledger
    paused = [e for e in job_ledger.load_jobs()
              if e.state == job_ledger.JobState.PAUSED]
    if not paused:
        print("nothing paused — resume is a no-op")
        return 0
    rc = 0
    for e in paused:
        run_dir = run_dir_for(e.kind, e.job_id)
        cfg: dict = {}
        try:
            cfg = json.loads(
                (run_dir / "config.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
        spec = _resume_argv(e, cfg)
        if spec is None:
            print(f"cannot resume {e.job_id} ({e.kind}): its set no "
                  "longer exists")
            continue
        args, extra_env = spec
        (run_dir / "paused.flag").unlink(missing_ok=True)
        print(f"resuming {e.job_id} ({e.kind})", flush=True)
        code, final = _stream_runner(_runner_argv(*args),
                                     extra_env=extra_env)
        done = final is not None and final.get("stage") == "done"
        if done:
            print(f"  {_summarize_done(final)}", flush=True)
        rc = rc or code
        # A fast job resumed to completion still owes its chain link —
        # the app's auto-chain fires full on fast completion.
        kind = str(cfg.get("job_type") or e.kind)
        if done and code == 0 and kind == "ingestion-fast":
            paths = [p for p in cfg.get("inputs") or []
                     if isinstance(p, str) and Path(p).is_file()]
            if paths:
                rc = rc or _load_full_only(
                    paths, str(cfg.get("mode") or default_mode()))
    return rc


def _load_full_only(paths: list[str], mode: str) -> int:
    """The full half of the load chain (used when a resumed fast job
    completes and owes its follow-on full job)."""
    print(f"ingestion-full ({mode}): "
          f"{', '.join(Path(p).name for p in paths)}", flush=True)
    code, final = _stream_runner(_runner_argv(
        "--job", "ingestion-full", "--paths", *paths, "--mode", mode))
    if final is not None and final.get("stage") == "done":
        print(f"  {_summarize_done(final)}", flush=True)
    return code


def stop() -> int:
    """Cancel all in-flight jobs: terminate, then the same on-disk
    stamps + vault overlay revert the app applies on cancel, so a
    cancelled job's partial writes don't linger as (new) records."""
    from engine import job_ledger, vault
    from engine.job_reconcile import stamp_run_dir_cancelled
    inflight = _inflight_jobs()
    if not inflight:
        print("nothing in flight — stop is a no-op")
        return 0
    for e, run_dir, pid in inflight:
        _terminate(pid)
        stamp_run_dir_cancelled(e.job_id, reason="cancelled by user")
        try:
            job_ledger.set_job_state(e.job_id, job_ledger.JobState.CANCELLED)
        except KeyError:
            pass
        try:
            if e.kind == "consolidation" and e.set_id:
                vault.discard_new_set_state(e.set_id)
            for f in e.files:
                vault.discard_new_file_state(f)
        except Exception:
            pass
        print(f"cancelled {e.job_id} ({e.kind})")
    return 0
