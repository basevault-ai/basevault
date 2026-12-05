"""
Pipeline runner — orchestrates the full pipeline end-to-end and emits
JSON progress lines to stdout so the Tauri shell can track LLM calls.

Each LLM call prints: {"stage": "<name>", "completed": <N>}
Final line:           {"stage": "done", "completed": <N>, "items": <count>}
Errors:               {"stage": "error", "message": "..."}

Output tree (each run under its job type's folder; see
`engine.common.store_roots.PIPELINE_JOB_TYPES`):

    ~/.basevault/jobs/<job-type>/<run-name>/                 # ingestion-fast | ingestion-full |
                                                             #   consolidation | full-pipeline
        run.log
        config.json                                          # static start-of-run snapshot, write-once (#165)
        llm-calls.jsonl                                      # append-only event log; status / progress / cycle
                                                             #   markers all live here. Tauri-side
                                                             #   `derive_run_state` walks this for the runs list.
        paused.flag                                          # Tauri marker — present iff paused (#165)
        llm-stats.txt                                        # human-readable rollup sibling — derived
                                                             #   on demand via materialize_run_stats() (#189)
        stages/
            00-ingestion/
                documents/<DOCUMENT>                         # normalized text per source
                phase_1_marker.json                          # vision: payload per LLM call
                phase_2_marker.json                          # normalization: md files ready to split
                phase_3_marker.json                          # splitter: splits + chunks + diffs + report
            02-timeprop/
                phase_1_marker.json                          # per-split date + evidence, carry_outs
            03-extraction/
                facts/<TOPIC>.jsonl                          # per-topic, append-only during phase 1
                phase_1_marker.json                          # per-call extract metadata
                phase_2_marker.json                          # per-topic counts (post-sort)
            04-entities/
                entities/<ENTITY>.jsonl                      # in-flight mention stream during Stage 1 Phase 2;
                                                             # consolidated canonical record post-Stage-2 Phase 1
                                                             # (single line, evolved across Phase 1 → 2 → 3)
                phase_1_marker.json                          # group metadata (deterministic)
                phase_2_marker.json                          # entity summaries (LLM)
                phase_3_marker.json                          # canonical aggregate + alias list
            05-patterns/
                patterns/<TOPIC>.json                        # per-topic patterns (LLM)
                phase_1_marker.json                          # per-topic counts
            06-insights/
                phase_1_marker.json                          # full insights payload (no separate insights.json)
            07-actions/
                phase_1_marker.json                          # full actions payload (no separate actions.json)
        vault/                                               # experiment --emit-vault only

    (scripts, smoke, tests and the CLI set BASEVAULT_JOBS_ROOT to their own
     folder; the store resolvers fail loud for a non-app process without it.)

    ~/.basevault/evals/sweeps/<sweep-id>/                    # graded eval namespace; sweep harness writes here
        eval.json                                            # sweep manifest (cases, modes, judge_model, model_tags)
        report/judge.md                                      # cross-case judge output
        jobs/full-pipeline/<case>-<mode>/                    # one run per (case, mode) — same shape as above

    ~/Documents/BaseVault/<run-name>/                        # app sessions only, Obsidian-visible, flat
        0-inputs/ 1-facts/ 2-entities/ 3-patterns/ 4-insights.md 5-actions.md

Runs made before this layout (flat `~/.basevault/logs/<run>/`) are not
read: the single-vault app starts from a clean sheet and leaves them on
disk untouched.

Environment contract:
    BASEVAULT_JOBS_ROOT   — explicit override for the jobs root. Tests, the
                            CLI and the sweep harness (which points it at
                            <sweep>/jobs, so the runner needs no knowledge of
                            sweeps). When unset, the root is ~/.basevault/jobs/
                            for the app (BASEVAULT_AGENT=app) only; any other
                            process must set this or it fails loud (see
                            engine.common.store_roots).
    BASEVAULT_VAULT_ROOT  — override for ~/Documents/BaseVault. Tests.
    BASEVAULT_RUN_NAME    — run dir name. Expected shape is
                            '<iso-z>-<4-char-id>' (e.g. '2026-04-24T23-32-06Z-f5pf').
                            The Rust shell always generates this format;
                            CLI users and the sweep harness pass their own.
    BASEVAULT_AGENT       — 'app' (Tauri shell sets it explicitly when
                            spawning runner.py) or 'experiment' (default).
                            Stamped into config.json; drives `list_runs`'s
                            app-vs-experiment filter.

Usage:
    cd engine && python3 runner.py --paths file1.txt --mode local
    cd engine && python3 runner.py --resume-run-dir <abs path>
    cd engine && python3 runner.py --resume-run-id <run_name>
"""
from __future__ import annotations

# ── Reproducibility: pin hash randomization ──────────────────────────────
# The LLM disk cache keys on the exact prompt bytes. Python's per-process
# string-hash randomization makes set/dict iteration order vary run to
# run; if that order leaks into prompt assembly the cache key changes on
# identical inputs, so a cached-input run no longer replays — it silently
# recomputes with a fresh (non-deterministic) LLM call. Prompt builders
# are also seed-independent by construction (total ordering on every
# set→sorted path); this pin is the broad net for any other set/dict
# leak, present or future. Re-exec once with the seed pinned so EVERY
# entrypoint is covered uniformly — the packaged .app sidecar, the dev
# CLI, scripts — rather than relying on each spawner to set the env (the
# .app path would otherwise miss it). os.execv keeps the same PID, so the
# Tauri shell's process tracking and pause/cancel signal delivery are
# unaffected. Guarded to __main__ so `import runner` (tests, sibling
# imports) never re-execs the test runner out from under itself.
if __name__ == "__main__":
    import os as _os_seed
    import sys as _sys_seed
    if _os_seed.environ.get("PYTHONHASHSEED") != "0" and _sys_seed.executable:
        _os_seed.environ["PYTHONHASHSEED"] = "0"
        # Re-exec via sys.orig_argv (NOT sys.argv) so the EXACT launch form is
        # preserved. We're spawned as `python -m engine.runner …`; sys.argv
        # drops the `-m engine.runner` and leaves the bare runner.py path, so
        # re-execing it would run in script mode and lose the `engine` package
        # root from sys.path (ModuleNotFoundError: No module named 'engine').
        # orig_argv keeps the `-m engine.runner` invocation intact.
        _os_seed.execv(_sys_seed.executable, _sys_seed.orig_argv)

# ── DEV TRACING ──────────────────────────────────────────────────────────
# Opt-in timing instrumentation gated by the `dev_tracing` config flag
# (Settings → Development). Rust spawns this process with
# BASEVAULT_DEV_TRACING=1 in the env iff the toggle is ON; user-set
# shell values are scrubbed Rust-side so the config flag is the only
# knob. First call sets the Python-layer t=0; `wall` is unix epoch
# seconds for cross-layer correlation. Output goes to stdout — Tauri's
# BufReader forwards [LAUNCH_TRACE] lines through the Rust info! sink
# so they land in app.log alongside Rust + frontend markers.
import os as _os_dt
import time as _time_dt
_DEV_TRACING = _os_dt.environ.get("BASEVAULT_DEV_TRACING") == "1"
_DEV_TRACING_T0 = _time_dt.monotonic()
import threading

# ── Progress sink (one seam for every progress line) ─────────────────────────
# Default: JSON line on stdout (the Rust spawn path parses these). The
# in-process job host (#1043) points _PROGRESS_SINK at the sidecar event
# channel instead, so hosted jobs never write to the host's stdout
# protocol. One seam; every progress emit below goes through it.
_PROGRESS_SINK = None                      # process-wide fallback sink
_PROGRESS_TLS = threading.local()          # per-job-thread sink (#1043:
                                           # concurrent hosted jobs must
                                           # not cross-attribute events)


def _progress_out(payload: dict) -> None:
    sink = getattr(_PROGRESS_TLS, "sink", None) or _PROGRESS_SINK
    if sink is not None:
        try:
            sink(dict(payload))
            return
        except Exception:
            pass  # a broken sink must never kill a running job
    print(json.dumps(payload), flush=True)


def _ltrace(step: str) -> None:
    if not _DEV_TRACING:
        return
    try:
        t = _time_dt.monotonic() - _DEV_TRACING_T0
        wall = _time_dt.time()
        print(f"[LAUNCH_TRACE] {step} t={t:.3f} wall={wall:.3f}", flush=True)
    except Exception:
        pass
_ltrace("runner_module_loaded")
# ── /DEV TRACING ─────────────────────────────────────────────────────────

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from engine._dotenv import load as _load_dotenv, candidates as _dotenv_candidates
from engine.common.store_roots import PIPELINE_JOB_TYPES, find_run_dir, run_dir_for
_DOTENV_LOADED_FROM = _load_dotenv()
_DOTENV_CANDIDATES = _dotenv_candidates()


# CRITICAL — module aliasing for `python -m engine.runner` invocation.
# Tauri spawns `python -m engine.runner …`, which loads this file as
# `__main__`. Any sibling module that does `from engine.runner import X`
# causes Python to re-import runner.py as a SEPARATE module named
# `engine.runner`, so `__main__.X` and `engine.runner.X` become two
# different objects. A class raised from one and caught (via `except` /
# `isinstance`) against the other would not match — the handler
# falls through to `except Exception`, which silently drops the
# call. Aliasing `__main__` under the name `engine.runner` BEFORE any
# sibling import makes every subsequent `from engine.runner import …`
# return the SAME module object, so all symbols are identity-equal.
import sys as _sys_alias
if __name__ == "__main__":
    _sys_alias.modules.setdefault("engine.runner", _sys_alias.modules[__name__])


# Bump the soft NOFILE limit before any thread/socket/file work starts.
# The pipeline can fan out to ~16 concurrent LLM workers (see
# budgets.max_workers); each holds an httpx connection-pool socket plus
# transient file handles for partial writes. Default macOS soft limit
# is 256, which a Day One JSON of thousands of tiny entries can exhaust
# (one fd per concurrent in-flight request × multiple stages).
# Best-effort: silently keep the default if the OS refuses.
try:
    import resource as _resource
    _soft, _hard = _resource.getrlimit(_resource.RLIMIT_NOFILE)
    _target = min(max(_soft, 8192), _hard if _hard != _resource.RLIM_INFINITY else 65536)
    if _target > _soft:
        _resource.setrlimit(_resource.RLIMIT_NOFILE, (_target, _hard))
except (ImportError, ValueError, OSError):
    pass


# ── Paths ─────────────────────────────────────────────────────────────────────

# Store roots (resolved in engine.common.store_roots, per call, so a test or
# the CLI can re-point BASEVAULT_JOBS_ROOT at any time):
#   ~/.basevault/jobs/<job-type>/ — pipeline runs, one folder per job type.
#   ~/.basevault/evals/          — graded eval output (framework runs + sweeps).
# The Obsidian vault lives under ~/Documents/BaseVault/ — a flat list of run dirs.
_VAULT_ROOT = Path(
    os.environ.get("BASEVAULT_VAULT_ROOT")
    or (Path.home() / "Documents" / "BaseVault")
)

# ── Per-run state (#1043) ────────────────────────────────────────────────
# Everything a single run() invocation mutates lives on a RunState object
# (defined below, after the pure helpers it uses) so multiple runs can
# execute concurrently as threads inside one process — the in-process job
# host runs each job on its own thread. A handful of module globals
# remain as LEGACY MIRRORS for the single-run CLI path (run_stats' legacy
# adapter, phase module-scope narration, tests); they are synced
# best-effort and the concurrent path never depends on them.
_run_name: str | None = None
_run_dir: Path | None = None
_vault_dir: Path | None = None

_log_file = None
_log_lock = threading.Lock()

# The most recent run() invocation in this process (single-run CLI mirror)
# plus a per-thread pointer set at run() entry. The thread-local wins so
# code running ON a run's own thread (main() exception handlers, phase
# module-scope helpers like extraction's tail-repair narration — jobs run
# one-thread-each in the host) resolves ITS run even while other runs are
# live. Note this does NOT cover the kernel scheduler's shared pool
# threads — state that must reach those travels on the per-run hook
# instances riding the ExecutionEnv, never through these pointers.
_MAIN_RUN_STATE = None            # "RunState | None"
_RUN_TLS = threading.local()
_LIVE_RUN_COUNT = 0               # guarded by _LIVE_RUN_LOCK; run() entry/exit
_LIVE_RUN_LOCK = threading.Lock()


def _current_run_state():
    """Resolve the RunState for legacy module-level shims: the calling
    thread's run when set, else the process's most recent run.

    ENFORCED INVARIANT (reviewer follow-up on #1043): the most-recent-run
    fallback is only unambiguous while a single run is live. A resolver
    call from a thread with no TLS pointer while MULTIPLE runs are live
    means some code path is reaching run state from a shared thread
    without the per-run hook vehicle — log it loudly (once per site
    would hide recurrence; every hit is signal) instead of silently
    mis-attributing to the newest run."""
    rs = getattr(_RUN_TLS, "state", None)
    if rs is not None:
        return rs
    if _LIVE_RUN_COUNT > 1 and _MAIN_RUN_STATE is not None:
        import sys as _sys
        print(
            "[runner] WARNING: ambiguous run-state fallback with "
            f"{_LIVE_RUN_COUNT} live runs (caller thread "
            f"{threading.current_thread().name!r}) — attributing to the "
            "most recent run; this code path needs env-hook plumbing",
            file=_sys.stderr, flush=True,
        )
    return _MAIN_RUN_STATE


def _truncate(text: str, n: int = 160) -> str:
    """Shorten a string to at most n chars, collapsing whitespace."""
    text = (text or "").strip().replace("\n", " ")
    return text if len(text) <= n else text[: n - 1] + "…"


def _iso_z() -> str:
    """ISO-8601 UTC with colons replaced by dashes (safe as a dir name)."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%SZ")


def _iso_z_full() -> str:
    """ISO-8601 UTC with colons intact (for timestamp fields inside JSON)."""
    return iso_z_full()


# Short-id helpers (alphabet, validator, parser, minter) all live in
# `common/utils.py` — single source of truth, byte-identical to the
# Rust short_id generator in `src-tauri/src/lib.rs`. The thin
# wrapper here preserves the historical "" (not None) return on no
# match so call sites don't have to learn a new sentinel.
from engine.common.utils import iso_z_full, run_agent  # noqa: E402
from engine.common.utils import short_id_from_name as _short_id_from_name  # noqa: E402


def _short_id_from_run_name(run_name: str | None) -> str:
    return _short_id_from_name(run_name) or ""


def _agent() -> str:
    """See `engine.common.utils.run_agent`."""
    return run_agent()


def _git_sha() -> str | None:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True, text=True,
            cwd=str(Path(__file__).resolve().parents[1]),
            timeout=5,
        )
        if proc.returncode == 0:
            return proc.stdout.strip()[:12]
    except Exception:
        pass
    return None


def _git_branch() -> str | None:
    """Current git branch — populated when running from a source checkout
    (worker tmux, sweep harness, dev `tauri dev`), null in production .app
    where the bundled pipeline has no parent .git."""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            capture_output=True, text=True,
            cwd=str(Path(__file__).resolve().parents[1]),
            timeout=5,
        )
        if proc.returncode == 0:
            return proc.stdout.strip() or None
    except Exception:
        pass
    return None


class RunState:
    """ALL run-scoped mutable state for ONE run() invocation (#1043).

    Created at the top of run(); threaded explicitly through the
    runner-internal helpers (they are methods here) and out to the seam
    (`StageRunContext`) as bound callables. Run-scoped telemetry rides
    the paired ``llm_log.LlmLogState`` (`self.log_state`), which reaches
    the shared kernel scheduler threads on the per-run telemetry hook —
    that hook instance, not a thread-local, attributes a call to its run.
    """

    def __init__(self, log_state=None):
        from engine.llm_log import LlmLogState
        # Paired run-scoped telemetry state (stat records, jsonl paths,
        # usage log, warnings, skip set). One per run.
        self.log_state = log_state if log_state is not None else LlmLogState()
        # Resolved per-run paths — populated by resolve_paths().
        self.run_name: str | None = None
        self.run_dir: Path | None = None
        self.job_type: str = "full-pipeline"
        self.vault_dir: Path | None = None
        # In-memory run.json mirror (see the issue-#165 notes below).
        self.run_state: dict | None = None
        self.run_state_lock = threading.Lock()
        self.run_started_monotonic: float | None = None
        # run.log writer.
        self.log_file = None
        self.log_lock = threading.Lock()
        # Progress tracking.
        self.lock = threading.Lock()
        # Held from a tracker snapshot through its publication, so ticks
        # from concurrent completions reach the UI and the call log in
        # snapshot order (re-entrant: emit() may announce a new total).
        self.emit_lock = threading.RLock()
        self.completed = 0
        self.stage = "init"
        self.announced_total = 0  # most recent total emitted to the UI
        # In-flight call count = begins minus ends. Used by the UI's
        # "X calls in progress" header — CURRENTLY-IN-FLIGHT, not
        # cumulative. Incremented at attempt start, decremented at
        # attempt end (success OR final failure).
        self.in_flight_calls = 0
        # Pipeline-wide ETA tracker. Created in run() so each invocation
        # starts with a fresh historical-coefficient snapshot loaded from
        # prior runs' llm-calls.jsonl files. None outside a run.
        self.progress_tracker = None
        # Resolved real backend model id per stage for the active run.
        self.stage_model_map: dict[str, str] = {}
        # The active Mode — read by budget snapshots.
        self.active_mode = None
        # Per-run once-guards for the end-of-run dump lifecycle
        # (run_stats._write_llm_stats / _emit_cycle_end_once). Module-
        # level guards would let run A's completion suppress run B's
        # rollup when both live in one process.
        self.llm_stats_written = False
        self.cycle_end_emitted = False

    # ── Paths ────────────────────────────────────────────────────────

    def resolve_paths(
        self,
        resume_run_dir: Path | None = None,
        resume_run_id: str | None = None,
        run_name: str | None = None,
        job_type: str = "full-pipeline",
    ) -> None:
        """Populate this run's run/vault paths.

        Layout: `<jobs_root>/<job_type>/<run_name>/`. The sweep harness
        lands its runs inside its own folder by setting
        `BASEVAULT_JOBS_ROOT` before spawning the runner — this file
        stays unaware of sweeps.

        Fresh-run name priority: the explicit `run_name` argument (the
        concurrent-caller seam — the shared env var can't distinguish
        two runs starting together), then `BASEVAULT_RUN_NAME` read once
        at run start, then a minted '<iso-z>-<short_id>'. The env var is
        also WRITTEN back (subprocess compatibility: judge / sweep
        children re-read it), but no in-process read happens after this
        point — concurrent runs each hold their own `run_name` here, so
        the last-writer-wins env value is never load-bearing across
        runs (#1043).

        Resume: `resume_run_id` is found under whichever job type folder
        holds it (`find_run_dir`). The resolved dir is used directly; no
        parent-dir parsing.
        """
        global _run_name, _run_dir, _vault_dir
        self.job_type = job_type

        # Resume by id resolves to a dir; from there we fall through to
        # the resume-by-dir branch so both paths share one code path.
        if resume_run_id is not None and resume_run_dir is None:
            found = find_run_dir(resume_run_id)
            if found is None:
                raise FileNotFoundError(
                    f"No run dir found under any job type folder "
                    f"matching run-id {resume_run_id!r}"
                )
            resume_run_dir = found

        if resume_run_dir is not None:
            resume_run_dir = Path(resume_run_dir).resolve()
            if not resume_run_dir.exists():
                raise FileNotFoundError(
                    f"Resume run dir not found: {resume_run_dir}")
            self.run_dir = resume_run_dir
            self.run_name = self.run_dir.name
            # Reflect the resolved run name into os.environ so any
            # subprocess that re-reads BASEVAULT_RUN_NAME at runtime sees
            # the same value the runner is using. Without this, a stale
            # shell-exported value would silently override the resume's
            # run name for downstream reads.
            os.environ["BASEVAULT_RUN_NAME"] = self.run_name
        else:
            # If caller didn't pre-set the run name, mint one in the
            # canonical '<iso-z>-<short_id>' shape. The Rust shell always
            # passes BASEVAULT_RUN_NAME; this branch covers CLI runs.
            from engine.common.utils import new_id
            self.run_name = (
                run_name
                or os.environ.get("BASEVAULT_RUN_NAME")
                or new_id()[1]
            )
            os.environ["BASEVAULT_RUN_NAME"] = self.run_name

            if job_type not in PIPELINE_JOB_TYPES:
                raise ValueError(f"not a pipeline job type: {job_type!r}")
            self.run_dir = run_dir_for(job_type, self.run_name)

        self.run_dir.mkdir(parents=True, exist_ok=True)
        # Per-stage layout: each stage gets its own subdir under stages/.
        # Sub-dirs are created lazily by individual stage code; we just
        # ensure the parent exists so writes don't race on first-mkdir.
        (self.run_dir / "stages").mkdir(parents=True, exist_ok=True)

        # The runner never auto-creates a vault dir. Vault export is a
        # post-completion action triggered explicitly from File ▸ Export
        # Vault, which renders the markdown JS-side via `renderVaultFiles`
        # and writes through the `export_vault` Tauri command.
        self.vault_dir = None

        # Legacy module mirrors (single-run CLI path only).
        _run_name = self.run_name
        _run_dir = self.run_dir
        _vault_dir = self.vault_dir

    # ── In-memory run state ──────────────────────────────────────────

    def init_run_json(
        self,
        paths: list[str],
        mode_str: str,
        resume: bool,
        run_config: dict | None = None,
    ) -> None:
        """Initialize the in-memory run-state dict. On resume, load the
        prior run's config.json so static fields
        survive across cycles. Despite the historical name, this no
        longer writes to run.json — the disk write of static fields
        happens via `write_run_config_once()` once provider+model are
        picked."""
        self.run_started_monotonic = time.monotonic()

        existing: dict | None = None
        if resume and self.run_dir is not None:
            try:
                existing = json.loads(
                    (self.run_dir / "config.json").read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError, ValueError):
                existing = None

        with self.run_state_lock:
            if existing:
                self.run_state = dict(existing)
                self.run_state["status"] = "running"
                self.run_state["error"] = None
                self.run_state["resumed_at"] = _iso_z_full()
                self.run_state["pid"] = os.getpid()
            else:
                self.run_state = {
                    "run_id": self.run_name,
                    "short_id": _short_id_from_run_name(self.run_name),
                    "job_type": self.job_type,
                    "agent": _agent(),
                    "created_at": _iso_z_full(),
                    "updated_at": _iso_z_full(),
                    "inputs": list(paths),
                    "input_count": len(paths),
                    "mode": mode_str,
                    "status": "running",
                    "progress": {"stage": "init", "completed": 0, "total": 0},
                    "vault_dir": str(self.vault_dir) if self.vault_dir else None,
                    "run_dir": str(self.run_dir) if self.run_dir else None,
                    "duration_ms": None,
                    "error": None,
                    "pid": os.getpid(),
                }
                if run_config is not None:
                    self.run_state["run_config"] = run_config
        # pid lives only on the cycle_start jsonl event (emitted from
        # run() once `set_calls_jsonl_path` has the run dir). Rust's
        # orphan-recovery + stop_inflight_pipeline read it via
        # `derive_run_state.pid`.

    def set_run_subject_resolution(self, record: dict | None) -> None:
        """Record the entities-stage subject resolution. Pre-#165 this
        was stamped onto run.json's run_config; post-#165 it's emitted
        as an `entities_decision` jsonl event so the Tauri-side
        derivation can surface it on running runs. The in-memory dict
        keeps the field too so the legacy rollup writer's per-run
        snapshot still includes it."""
        if self.run_state is not None:
            with self.run_state_lock:
                cfg = self.run_state.setdefault("run_config", {})
                cfg["subject_resolution"] = record
        try:
            from engine.llm_log import emit_cycle_event
            emit_cycle_event("entities_decision", {
                "subject_resolution": record,
            }, state=self.log_state)
        except Exception:
            pass

    def set_run_bundle_mode(self, is_bundle: bool) -> None:
        """Record the entities-stage bundle-mode decision. Same dual
        write as `set_run_subject_resolution`: in-memory +
        `entities_decision` jsonl event."""
        if self.run_state is not None:
            with self.run_state_lock:
                cfg = self.run_state.setdefault("run_config", {})
                cfg["bundle_mode"] = bool(is_bundle)
        try:
            from engine.llm_log import emit_cycle_event
            emit_cycle_event("entities_decision", {
                "bundle_mode": bool(is_bundle),
            }, state=self.log_state)
        except Exception:
            pass

    def record_embeddings_result(self, not_embedded: list) -> None:
        """A completed embeddings pass, as a jsonl event listing the
        records it could not embed (possibly none): the latest one is
        the run's `warnings.not_embedded`."""
        from engine.llm_log import emit_cycle_event
        emit_cycle_event("embeddings_result", {
            "stage": "embeddings", "not_embedded": not_embedded,
        }, state=self.log_state)

    def build_run_config_snapshot_for_disk(self) -> dict:
        """Project `run_state` down to the static `_CONFIG_JSON_FIELDS`.
        Centralized so the field set stays the contract — adding a field
        requires updating the frozenset, not finding every writer."""
        if self.run_state is None:
            return {}
        return {
            k: self.run_state[k]
            for k in _CONFIG_JSON_FIELDS
            if k in self.run_state
        }

    def write_run_config_once(self) -> None:
        """Atomically write `<run_dir>/config.json` with the static
        snapshot.

        Idempotent: if config.json already exists (resume case — the
        file was written on the first cycle), skip. This preserves the
        original time-zero capture even across cycles.

        Atomic via tmp+rename so a SIGKILL mid-write can't leave a torn
        file. `run_state_lock` held to keep the snapshot dict coherent."""
        if self.run_state is None or self.run_dir is None:
            return
        with self.run_state_lock:
            path = self.run_dir / "config.json"
            if path.exists():
                return
            snapshot = self.build_run_config_snapshot_for_disk()
            tmp = self.run_dir / "config.json.tmp"
            tmp.write_text(
                json.dumps(snapshot, indent=2) + "\n", encoding="utf-8")
            tmp.replace(path)

    def update_run_progress(
        self,
        stage: str,
        total: int,
        *,
        in_flight_calls: int | None = None,
        eta_seconds: float | None = None,
        stage_eta_seconds: float | None = None,
        elapsed_in_stage: float | None = None,
    ) -> None:
        """Tick update — called from emit() after each LLM call.

        `total` is the pipeline-cumulative est_calls sum across all
        registered stages. `in_flight_calls` is the currently-in-flight
        count. Issue #209 cleanup: `completed` and `bar_position` are NO
        LONGER written here — the UI's "completed" comes from the rust
        derive's leaf count."""
        if self.run_state is None:
            return
        progress: dict = {
            "stage": stage,
            "total": total,
        }
        if in_flight_calls is not None:
            progress["in_flight_calls"] = in_flight_calls
        if eta_seconds is not None:
            progress["eta_seconds"] = eta_seconds
        if stage_eta_seconds is not None:
            progress["stage_eta_seconds"] = stage_eta_seconds
        if elapsed_in_stage is not None:
            progress["elapsed_in_stage"] = elapsed_in_stage
        with self.run_state_lock:
            self.run_state["progress"] = progress

    def set_run_warnings(self, warnings: dict) -> None:
        """Attach a warnings dict to the in-memory run state. Post-#165
        the rollup writer reads `run_state["warnings"]` and includes it
        in llm-stats so the UI's runs list still surfaces flagged
        calls."""
        if self.run_state is None:
            return
        with self.run_state_lock:
            self.run_state["warnings"] = warnings

    def merge_run_warnings(self, extras: dict) -> None:
        """Merge `extras` into the in-memory warnings dict — preserves
        any fields the live-streaming `set_run_warnings` already wrote.
        Used by the rollup materializer to add outcome-derived fields
        without clobbering the live-stream warnings."""
        if self.run_state is None:
            return
        with self.run_state_lock:
            cur = self.run_state.get("warnings") or {}
            if not isinstance(cur, dict):
                cur = {}
            cur.update(extras)
            self.run_state["warnings"] = cur

    def set_run_cache_stats(self, stats: dict) -> None:
        """Attach the LLM-cache hit/miss totals to the in-memory run
        state. Shape is whatever `llm_cache.get_cache_stats()` returns."""
        if self.run_state is None:
            return
        with self.run_state_lock:
            self.run_state["llm_cache"] = stats

    def _release_live_slot(self) -> None:
        """Idempotently release this run's live-count slot (ambiguity
        guard for the legacy most-recent-run fallback)."""
        global _LIVE_RUN_COUNT
        if getattr(self, "_live_slot_released", False):
            return
        self._live_slot_released = True
        with _LIVE_RUN_LOCK:
            _LIVE_RUN_COUNT = max(0, _LIVE_RUN_COUNT - 1)

    def mark_run_terminal(self, status: str, error: str | None = None) -> None:
        """Record a terminal status. Post-#165 the on-disk record lives
        in llm-calls.jsonl as a cycle event:
          "completed" → cycle_end (already emitted by
                        `_emit_cycle_end_once`; in-memory mirror only).
          "failed"    → cycle_error{message}
          "paused"    → no jsonl event (Rust writes paused.flag).
        The in-memory `run_state` mirror keeps these fields so legacy
        callsites keep working until they're individually retired."""
        self._release_live_slot()
        if self.run_state is not None:
            with self.run_state_lock:
                self.run_state["status"] = status
                self.run_state["error"] = error
                if self.run_started_monotonic is not None:
                    self.run_state["duration_ms"] = int(
                        (time.monotonic() - self.run_started_monotonic) * 1000
                    )
        # Ledger: the universal terminal chokepoint. Map the run status onto
        # the job-state ledger so EVERY pipeline job type — including
        # full-pipeline, whose driver has no before/after hooks — lands a
        # terminal row. Idempotent for the drivers that already recorded
        # (fast/full/consolidation write the same state); a KeyError means an
        # unregistered run (eval / a job that never called record_job_start)
        # → clean no-op. Cancel does NOT reach here (wind_down_cancelled owns
        # the CANCELLED/PAUSED write), so there's no double-write on cancel.
        _ledger_state = {
            "completed": "completed", "failed": "failed", "paused": "paused",
        }.get(status)
        if _ledger_state is not None and self.run_dir is not None:
            try:
                from engine import job_ledger
                job_ledger.set_job_state(
                    self.run_dir.name, job_ledger.JobState(_ledger_state))
            except (KeyError, ValueError):
                pass
        if status == "failed":
            try:
                from engine.llm_log import emit_cycle_event
                emit_cycle_event("cycle_error", {
                    "message": error or "",
                }, state=self.log_state)
            except Exception:
                pass
        # Run-driven shareable diagnostics on every terminal/wind-down
        # outcome the in-process runner reaches — completed, failed, and
        # the no-checkpoint paused. The RUN shareable is latest-wins
        # (overwrite), so a partial paused snapshot is simply replaced by
        # the eventual resume→complete one. GUI-driven pause/cancel and
        # app-close terminate the sidecar from Rust without reaching
        # here; those fire the same emit from the Rust side.
        if status in ("completed", "failed", "paused") and self.run_dir is not None:
            _emit_shareable_run_marker(self.run_dir, run=self)

    def wind_down_cancelled(self) -> None:
        """Close out a cooperatively-cancelled run (RunCancelled). Release
        the live-run slot and close the log, but do NOT mark the run
        terminal: a cancelled run is left RESUMABLE (no completion marker
        on the interrupted phase → resume re-runs it), and Rust's
        terminate_run stamps the stopped status + writes the shareable.
        Idempotent (``_release_live_slot`` is)."""
        self._release_live_slot()
        # Move this job's ledger row out of RUNNING so a cancelled/paused
        # job stops blocking the consolidation gate (which counts RUNNING as
        # in-flight — the drift that left a cancelled consolidation stuck
        # open, e.g. the incident where mr8a/vac2 finished but no
        # consolidation started while sa84/43av sat open). The cancel
        # token's reason picks the state: a user Stop → CANCELLED
        # (terminal), an app-shutdown pause → PAUSED (resumable), matching
        # the run-status side Rust stamps via terminal_override. A job whose
        # driver never registered a row (KeyError — e.g. cancel before
        # record_job_start, or full-pipeline) is a clean no-op.
        if self.run_dir is not None:
            from engine import job_ledger
            _tok = getattr(self.log_state, "cancel_token", None)
            _reason = getattr(_tok, "reason", "paused") if _tok else "paused"
            _entry = next((e for e in job_ledger.load_jobs()
                           if e.job_id == self.run_dir.name), None)
            # Pause is resumable for EVERY kind, consolidation included —
            # per spec, a paused consolidation is only ever cancelled by
            # the NEXT consolidation's start (before_pipeline), not here.
            _cancelled = _reason != "paused"
            try:
                job_ledger.set_job_state(
                    self.run_dir.name,
                    job_ledger.JobState.CANCELLED if _cancelled
                    else job_ledger.JobState.PAUSED,
                )
            except KeyError:
                pass
            # Cancel-revert (spec): a CANCELLED job's in-progress vault
            # overlay (stages-new) is discarded — the last successful
            # `stages` (untouched by mid-job publishes) is the reverted
            # state. A pause keeps the overlay: the job is resumable and
            # its partial records stay viewable.
            #
            # OWNERSHIP GUARD (reviewer): this wind-down is ASYNC — a
            # superseded job unwinds only when its in-flight call aborts,
            # by which time the REPLACEMENT job may already be publishing
            # into the same stages-new. Discard only the overlays this job
            # still owns: skip any file/set that a job registered AFTER
            # this one also covers (the newer job reset the overlay at its
            # own start and owns it now). Best-effort.
            if _cancelled and _entry is not None:
                try:
                    from engine import vault as _vault
                    _all = job_ledger.load_jobs()
                    _idx = next((i for i, e in enumerate(_all)
                                 if e.job_id == _entry.job_id), len(_all))
                    _newer = _all[_idx + 1:]
                    if _entry.kind == "consolidation" and _entry.set_id:
                        if not any(e.kind == "consolidation"
                                   and e.set_id == _entry.set_id
                                   for e in _newer):
                            _vault.discard_new_set_state(_entry.set_id)
                    for _f in _entry.files:
                        if not any(_f in e.files for e in _newer):
                            _vault.discard_new_file_state(_f)
                except Exception:
                    pass
        try:
            self.close_log()
        except Exception:
            pass

    # ── run.log ──────────────────────────────────────────────────────

    def init_log(self, resume: bool = False) -> Path:
        """Open the run log. Append on resume, overwrite otherwise."""
        global _log_file
        path = self.run_dir / "run.log"
        self.log_file = open(path, "a" if resume else "w", encoding="utf-8")
        _log_file = self.log_file  # legacy mirror (single-run CLI path)
        self.log_write(f"Pipeline run started — log: {path}")
        self.log_write(f"Run:     {self.run_name}")
        self.log_write(f"Agent:   {_agent()}")
        _short_id = (self.run_state or {}).get("short_id")
        if _short_id:
            self.log_write(f"ID:      {_short_id}")
        if resume:
            self.log_write(f"Resume mode: run dir {self.run_dir}")
        # Cross-reference into the session's app.log so a reader scanning
        # session events can jump to this run's per-run logs.
        try:
            from engine.common.session import session_log
            session_log(
                f"pipeline run {'resumed' if resume else 'started'}: "
                f"{self.run_name}"
            )
        except Exception:
            pass
        return path

    def log_write(self, msg: str) -> None:
        if self.log_file is None or self.log_file.closed:
            # Closed-file path matters for the atexit-fired stats dump:
            # `run()`'s normal exit closes the log file, but atexit can
            # still fire later. Without this guard, the atexit handler
            # raises ValueError on a write to a closed handle.
            return
        line = _format_log_line(msg)
        with self.log_lock:
            self.log_file.write(line)
            # Flush every write — LLM-call cadence makes fflush
            # essentially free, and buffering makes `tail -f run.log`
            # unusable for diagnosing slow stages.
            self.log_file.flush()

    def close_log(self) -> None:
        if self.log_file:
            self.log_file.close()

    def log_stage(self, stage: str) -> None:
        self.stage = stage
        self.log_write(f"── STAGE: {stage} ──────────────────────────────────")
        # Tag any LLM calls that happen in this stage so tokens.json
        # groups usage by stage. Safe because stages are sequential
        # within a run; the tag lives on THIS run's telemetry state.
        try:
            from engine.llm_log import set_stage
            set_stage(stage, state=self.log_state)
        except ImportError:
            pass  # llm not importable in some test contexts
        # Wall-clock anchor for the ETA tracker.
        self.record_stage_started(stage)
        # Emit on stage transitions so the bar updates between LLM-call
        # boundaries.
        self.emit()

    # ── Progress ─────────────────────────────────────────────────────

    def emit_total(self, total: int) -> None:
        """Emit an `estimate_updated` event so the UI's denominator
        widens when the tracker grows (halve cascades, mid-run
        re-estimates)."""
        with self.emit_lock:
            self._emit_total_locked(total)

    def _emit_total_locked(self, total: int) -> None:
        self.announced_total = total
        payload = {"stage": "estimate_updated", "total": total}
        if self.progress_tracker is not None:
            snap = self.progress_tracker.snapshot()
            payload["eta_seconds"] = snap["eta_seconds"]
        try:
            _progress_out(payload)
        except BrokenPipeError:
            pass

    def emit(self) -> None:
        """Emit a progress event after an LLM call (or at a stage
        boundary). The payload carries stage / completed / total /
        in_flight_calls / eta fields; `completed` and `total` come from
        the same tracker snapshot, and the snapshot is published before
        any later one (`emit_lock`). `bar_position` is not emitted."""
        with self.emit_lock:
            self._emit_locked()

    def _emit_locked(self) -> None:
        if self.progress_tracker is None:
            # Legacy path — keep the stage label moving when the tracker
            # hasn't been wired (test harnesses, direct emit() calls).
            try:
                _progress_out({"stage": self.stage})
            except BrokenPipeError:
                pass
            self.update_run_progress(self.stage, self.announced_total)
            return

        # Numerator and denominator from ONE snapshot: the tracker keeps
        # completed < total while any stage is in flight, and the bar
        # adopts both from this tick, so they cannot drift apart.
        snap = self.progress_tracker.snapshot()
        total = snap["total_calls_pipeline"]
        completed = snap["completed_calls_pipeline"]
        in_flight = self.in_flight_calls
        # Keep announced_total in sync — anything that grew past the
        # last announced total triggers an estimate_updated emission so
        # the frontend's denominator widens with the work.
        if total > self.announced_total:
            self.emit_total(total)
        # snapshot()'s `current` picks the latest in-flight stage, which
        # for entities_dedupe-inside-entities is the SUB-stage, not the
        # user-visible one. `self.stage` is the source of truth for the
        # visible label.
        visible_stage = self.stage
        visible_stage_state = self.progress_tracker._stages.get(visible_stage)
        if visible_stage_state is not None:
            visible_stage_elapsed = visible_stage_state.elapsed()
        else:
            visible_stage_elapsed = 0.0
        visible_stage_eta = (
            self.progress_tracker.estimate_stage_seconds(visible_stage)
            if visible_stage_state is not None else 0.0
        )
        payload = {
            "stage": visible_stage,
            "completed": completed,
            "total": total,
            "in_flight_calls": in_flight,
            "eta_seconds": snap["eta_seconds"],
            "stage_eta_seconds": visible_stage_eta,
            "elapsed_in_stage": visible_stage_elapsed,
        }
        try:
            _progress_out(payload)
        except BrokenPipeError:
            pass
        # Mirror the same payload as a `progress_tick` event in
        # llm-calls.jsonl. Post-#165 derivation only sees the jsonl, so
        # without this event the bar's denominator + ETA freezes between
        # LLM-call boundaries on single-call stages.
        try:
            from engine.llm_log import emit_cycle_event
            emit_cycle_event("progress_tick", payload, state=self.log_state)
        except Exception:
            pass
        # Update in-memory progress mirror.
        self.update_run_progress(
            self.stage, total,
            in_flight_calls=in_flight,
            eta_seconds=snap["eta_seconds"],
            stage_eta_seconds=visible_stage_eta,
            elapsed_in_stage=visible_stage_elapsed,
        )

    def settle_progress(self) -> None:
        """End of a successful run: collapse every registered stage to
        its actuals (a stage registered but never entered drops to 0, a
        started one tightens to its credits) and emit one last tick, so
        the ledger's final total equals the completed calls instead of
        the last in-flight estimate."""
        if self.progress_tracker is None:
            return
        self.progress_tracker.settle()
        self.emit()

    def record_stage_started(self, stage: str) -> None:
        """Tracker-aware: mark prior in-flight stage finished and the
        new one started. Safe when `progress_tracker` is None."""
        if self.progress_tracker is None:
            return
        # Close any other stage that was still open. There's only ever
        # one in-flight stage at a time in the linear pipeline; this
        # loop is a defensive idempotent close.
        for s, st in list(self.progress_tracker._stages.items()):
            if s != stage and st.started_at is not None and st.finished_at is None:
                self.progress_tracker.mark_stage_finished(s)
        self.progress_tracker.mark_stage_started(stage)

    def record_call_duration(
        self,
        stage: str,
        duration_seconds: float,
        completion_tokens: int = 0,
    ) -> None:
        """Legacy hook — feeds live (duration, completion_tokens) to the
        tracker so both sec/call and sec/token coefficients refine."""
        if self.progress_tracker is None:
            return
        self.progress_tracker.record_call(
            stage, duration_seconds, completion_tokens)


# ── Legacy module-level shims ────────────────────────────────────────────
# Same names + call shapes as the pre-#1043 module functions. They
# resolve the calling thread's run (else the process's most recent run)
# and delegate; module-scope callers outside run() — phase tail-repair
# narration, main()'s exception handlers, run_stats' legacy adapter —
# keep working without signature churn. The CONCURRENT path never
# depends on these: everything inside run() goes through the RunState.


def _log_write(msg: str):
    rs = _current_run_state()
    if rs is not None:
        rs.log_write(msg)
        return
    # Legacy fallback: the module-global mirror (tests monkeypatch a
    # fake handle here; conftest resets it between tests).
    if _log_file is None or _log_file.closed:
        return
    line = _format_log_line(msg)
    with _log_lock:
        _log_file.write(line)
        _log_file.flush()


def _format_log_line(msg: str) -> str:
    ts = datetime.now(timezone.utc).strftime("%H:%M:%S.%f")[:-3]
    return f"[{ts}] {msg}\n"


def _mark_run_terminal(status: str, error: str | None = None) -> None:
    rs = _current_run_state()
    if rs is not None:
        rs.mark_run_terminal(status, error)


def _set_run_subject_resolution(record: dict | None) -> None:
    rs = _current_run_state()
    if rs is not None:
        rs.set_run_subject_resolution(record)


def _set_run_bundle_mode(is_bundle: bool) -> None:
    rs = _current_run_state()
    if rs is not None:
        rs.set_run_bundle_mode(is_bundle)


def _merge_run_warnings(extras: dict) -> None:
    rs = _current_run_state()
    if rs is not None:
        rs.merge_run_warnings(extras)


# ── In-memory run state ─────────────────────────────────────────────────────
#
# Issue #165 retired the per-tick `run.json` write. The runner keeps an
# in-memory `_run_state` dict so legacy code paths that read it (warning
# stamps, the rollup materializer's input fields) keep working, but the
# file on disk is split into:
#
#   config.json       — written ONCE at run start by `_write_run_config_once`.
#                       Contains only static fields (mode, models, inputs,
#                       routing, version stamps). Never touched again.
#   llm-calls.jsonl   — append-only event log. cycle_start / cycle_end /
#                       cycle_cancelled / cycle_error events surface
#                       status; begin/end events surface progress.
#                       Tauri-side `derive_run_state` walks this to produce
#                       the live status / progress / duration fields the UI
#                       used to read from run.json.
#                       The cycle_start event payload also carries the
#                       runner pid — orphan recovery + cancel paths read
#                       it via `derive_run_state.pid` (replaces
#                       run.json.pid in the post-#165 layout).
#   paused.flag       — Tauri-written marker for paused state.
#
# Old runs that pre-date the split keep run.json on disk; the Tauri-side
# read path falls back to it for the static fields, and the derivation
# falls back to its status field when the jsonl has no cycle markers.

_run_state: dict | None = None
# (Legacy placeholder for run_stats' legacy adapter — the live dict is
# RunState.run_state; this module global is NOT synced from live runs.)


def _flush_run_json() -> None:
    """No-op since issue #165. Mid-run state lives in llm-calls.jsonl;
    the static config.json is opened ONCE and never re-written.
    Retained as a no-op shim so any straggling caller doesn't crash —
    callsites are progressively removed as they're audited."""
    return


# ── config.json — static snapshot, written once at run start ────────────────
#
# config.json holds every field that is FIXED at run-start time: routing,
# inputs, version stamps, identity. Status / progress / duration / error
# are derivable from llm-calls.jsonl and live there exclusively (consumers
# walk the jsonl + filesystem markers; see Rust-side `derive_run_state`).
# Splitting this from run.json means a partial mid-run write can never
# corrupt the start-of-run record — config.json is opened ONCE and never
# touched again.
#
# Field set is the contract; bumping it is a schema break for old readers.
# Anything dynamic (status, progress, etc.) MUST stay out — that's the
# whole point of the split.
_CONFIG_JSON_FIELDS: frozenset[str] = frozenset({
    "run_id", "short_id", "agent", "job_type",
    "created_at", "inputs", "input_count", "mode",
    "vault_dir", "run_dir", "run_config", "provider", "model",
    # Which set a consolidation targets — static (fixed at submit), and
    # what Rust's resume + supersede-cancel match on. Additive, so old
    # readers are unaffected.
    "set",
})


def _emit_shareable_run_marker(
    run_dir: Path, run: "RunState | None" = None,
) -> None:
    """Best-effort: drop this run's content-free run/corpus diagnostics
    into ``~/.basevault/shareable/run-diagnostics/`` so a completed run
    is captured RUN-driven, independent of whether any chat ever binds
    to it. Goes through the single guarded ``shareable.emit`` — the
    same typed Marker + pre-serialization content-free guard the chat
    path uses, and idempotent for the RUN stream (if a chat session
    bound to this run already wrote the file this is a no-op; whoever
    reaches it first wins). A failure here must never fail an
    otherwise-complete run; nothing is written on a content-free
    violation (the guard crashes before any byte), so a swallowed
    error is safe, not a leak."""
    try:
        from engine import shareable
        from engine import shareable_markers
        from engine.rag_vector_store import open_store

        perma_id = shareable.resolve_perma_id(run_dir)
        if perma_id is None:
            return
        store_path = run_dir / "stages" / "08-embeddings" / "vectors.db"
        store_cm = open_store(store_path) if store_path.is_file() else None
        try:
            store = store_cm.__enter__() if store_cm is not None else None
            marker = shareable_markers.build_run_marker(
                store=store, run_dir=run_dir,
            )
        finally:
            if store_cm is not None:
                store_cm.__exit__(None, None, None)
        shareable.emit(shareable.Stream.RUN, perma_id, marker)
    except Exception as _e:  # noqa: BLE001 — diagnostics never fail a run
        try:
            (run.log_write if run is not None else _log_write)(
                f"  shareable run-marker skipped: {type(_e).__name__}"
            )
        except Exception:
            pass


from engine.run_stats import (  # noqa: E402
    _emit_cycle_end_once,
    _write_llm_stats,
)


class _KernelLiveProgressHook:
    """Bridges the kernel call lifecycle to the progress tracker.

    The KernelTelemetryHook writes per-call ``llm-calls.jsonl`` records, but
    the progress-event stream the runs-list bar reads is fed here. Two things:

    * the run-details LIVE panel + per-call wait timer read ``in_flight_calls``
      off that stream — without a bump the panel sits frozen at 0 while a
      kernel stage runs ("not updating"); and

    * the tracker's per-stage ``completed_calls`` — the count
      ``mark_stage_finished`` snaps each finished stage's ``est_calls`` down to
      so the cumulative denominator equals "real work done so far + estimate
      for what's left". The legacy ``complete()`` wrapper bumped this in real
      time on every success; the kernel path bypasses ``complete()``, so when
      stage execution moved onto the kernel this credit was dropped. Every
      finished stage then snapped to ``completed_calls == 0`` and fell out of
      the denominator, so ``total`` decayed to bare remaining work — the chip
      read "99% (N / N)" and reset each stage (22/22 → 11/11). Restoring the
      credit here keeps the denominator a true cumulative total. The legacy
      wrapper is dead, so there is a single crediting path and no double-count.

    Instantiated per run with that run's ``RunState`` (#1043): the hook
    rides the run's ExecutionEnv onto the SHARED kernel scheduler
    threads, so the instance — not module globals — is what attributes
    an in-flight bump / tracker credit to its run.
    """

    def __init__(self, run: "RunState"):
        self._run = run

    def hook_llm_queued(self, call, execution_env) -> None:
        pass

    def hook_llm_started(self, call, execution_env) -> None:
        run = self._run
        with run.lock:
            run.in_flight_calls += 1
        run.emit()

    def hook_llm_completed(
        self, call, execution_env, response, retry, from_cache, should_cache
    ) -> None:
        run = self._run
        # Credit a successful LEAF to the stage's completed_calls (incl.
        # cache hits — a served leaf is completed work; failures don't
        # count). A success the kernel still retries (an empty reply
        # re-asked with reasoning off or on a fallback model) is not a
        # leaf: its child carries the outcome, exactly as the call log's
        # leaf count reads it. This credit IS the run-row bar's numerator:
        # emit() ships it in the same tick, from the same snapshot, as the
        # total. The failure set is the telemetry hook's, kept as one
        # source; the cache_key is the one the call log carries, so a
        # replayed unit of work credits once.
        if run.progress_tracker is not None:
            from engine.llm_log import (
                _FAILURE_STATUSES,
                call_cache_key,
                stage_label,
            )
            from kernel.enums import RetryType
            if (
                retry == RetryType.NO_RETRY
                and response.exception is None
                and response.status not in _FAILURE_STATUSES
            ):
                run.progress_tracker.record_call(
                    stage_label(execution_env.phase.name()),
                    response.duration or 0.0,
                    response.completion_tokens or 0,
                    cache_key=(
                        call_cache_key(call, execution_env)
                        if call is not None else None
                    ),
                )
        # Cache hits skip the scheduler, so hook_llm_started never fired and
        # in_flight was never bumped — don't decrement the live panel for them.
        # They still emit: the tick carries the credit just recorded.
        if not from_cache:
            with run.lock:
                run.in_flight_calls = max(0, run.in_flight_calls - 1)
        run.emit()


def _pick_run_model_id(
    *,
    mode,
    unique_models: "list[str]",
    spec_model_id: str,
) -> str:
    """Pick the run-row label that honestly describes what will run.

    Priority:
      1. TEE map that collapses to one model → that single model id.
      2. TEE map with multiple distinct models (per-stage routing) →
         the "per-stage" sentinel, rendered as "per-stage models TEE"
         by the UI.
      3. Empty stage map / non-TEE mode → the mode-anchor spec.
    """
    from engine.models import Mode as _Mode
    if mode == _Mode.TEE:
        if len(unique_models) == 1:
            return unique_models[0]
        if len(unique_models) > 1:
            return "per-stage"
    return spec_model_id


def _resolve_stage_model_map_for_run(mode, spec, raw: bool = False) -> dict[str, str]:
    """Per-stage model id for the current run.

    `raw=False` (default) returns the resolved real-backend id (a
    multi-model sentinel collapses to its first constituent) — what the
    tracker/ETA (stage, model) history keys on. `raw=True` returns the
    configured id verbatim (sentinel preserved) for display/record
    snapshots so Run details shows e.g. "kimi+glm", not "kimi-k2-6".
    The verbatim configured map is honored only on TEE (the one mode
    whose per-stage routing is live); LOCAL/TEST snapshots fall
    through to the mode-pinned spec so Run details records the local /
    test model that actually ran, not the stale configured cloud ids.

    Mirrors `budgets._resolve_stage_override` for every pipeline stage so
    the tracker's historical lookup keys on the same (stage, model)
    pairs the wrapper actually records under. Mode-pinned for plain
    runs; per-stage for TEE-mix.

    Returns `{stage: model_id}` for every stage in
    `progress.PIPELINE_STAGES`. Vision is the one stage whose model
    isn't routed through the chat stage map — it has its own per-mode
    table (`vision._VISION_MODEL`) — so we read it directly. Falling back
    to the chat anchor would give the historical-median lookup a key
    the wrapper never writes against (vision records hit the configured
    vision model, e.g. `(vision, kimi-k2-6)`, not the chat anchor).
    """
    from engine.budgets import _resolve_stage_override
    from engine.models import Mode as _Mode
    from engine.models import (
        _read_config,
        resolve_stage_models_from_config,
        stage_model_id as _stage_model_id,
    )
    stage_models_map = resolve_stage_models_from_config(_read_config())
    from engine.phases.ingestion import _VISION_MODEL
    from engine.progress import PIPELINE_STAGES
    out: dict[str, str] = {}
    for stage in PIPELINE_STAGES:
        if stage == "vision":
            # Vision priority: user's per-stage Settings pick (config's
            # stage_models.vision) on TEE, falling back to the mode-
            # pinned ship default. Mirror chat-stage routing's TEE-only
            # gate (`_resolve_stage_override` only honors stage_models
            # on Mode.TEE today). TEST still uses _VISION_MODEL.
            cfg = (stage_models_map or {}).get("vision") or {}
            cfg_model = (cfg.get("model") or "").strip()
            if mode == _Mode.TEE and cfg_model:
                out[stage] = cfg_model
            elif raw and mode == _Mode.LOCAL:
                # Snapshot/record path in local mode: pin vision to the
                # local primary so Run details shows the local backend
                # for EVERY stage. _VISION_MODEL[LOCAL] is a stale, non-
                # local id no local run actually serves; recording it
                # would surface a cloud-looking model on a run that
                # touched only the local backend (a provenance lie).
                # raw=False keeps _VISION_MODEL so the tracker's
                # (stage, model) ETA lookup still keys on the id the
                # wrapper records vision calls under.
                out[stage] = spec.model()
            else:
                out[stage] = _VISION_MODEL.get(mode, spec.model())
            continue
        if stage == "embeddings":
            # Embeddings never route through the chat stage map — the
            # embed model is mode-pinned (models.embedding_spec_for_mode).
            # Stamping the primary model here (the old fallthrough)
            # recorded a model the stage never called.
            from engine.models import LOCAL_EMBED_MODEL_ID
            out[stage] = (
                LOCAL_EMBED_MODEL_ID if mode == _Mode.LOCAL else "nomic-embed-text"
            )
            continue
        if raw and mode == _Mode.TEE:
            # Display/record snapshot: keep the configured model id
            # verbatim, preserving a multi-model sentinel (e.g.
            # "kimi+glm") so Run details + run.log + config.json reflect
            # the parallel-dispatch config instead of collapsing to the
            # first constituent. Falls through to the resolved id when a
            # stage isn't explicitly configured. TEE-only gate: the
            # configured stage_models map is honored solely on TEE
            # (mirrors `_resolve_stage_override`), so LOCAL/TEST fall
            # through to the mode-pinned spec below — otherwise a local
            # run would record the configured cloud per-stage ids it
            # never dispatched.
            raw_id = _stage_model_id(stage)
            if raw_id:
                out[stage] = raw_id
                continue
        try:
            _eff_spec, override = _resolve_stage_override(mode, stage)
            out[stage] = override or _eff_spec.model()
        except Exception:
            out[stage] = spec.model()
    return out


def _resolve_stage_reasoning_map_for_run(mode) -> dict[str, bool]:
    """Per-stage reasoning state for the current run, computed from the
    same gates `llm.complete()` applies at call time:
    the reasoning whitelist ∧ the user's per-stage toggle.

    Snapshotting at run start lets config.json record what the run will
    actually do without scraping kwargs out of every call.
    """
    from engine.budgets import _reasoning_enabled_for, _resolve_stage_override
    from engine.progress import PIPELINE_STAGES
    out: dict[str, bool] = {}
    for stage in PIPELINE_STAGES:
        try:
            spec, _override = _resolve_stage_override(mode, stage)
            out[stage] = bool(_reasoning_enabled_for(spec, stage))
        except Exception:
            out[stage] = False
    return out


def _file_metadata(paths: list[str]) -> list[dict]:
    """Compact per-input descriptor for run_config.inputs.

    Each entry: {path, size_bytes, sha256}. Hashing is done once at run
    start; for typical inputs (<10 MB) this adds <100ms total. Failures
    (file missing, unreadable) yield a partial entry with the failure
    note instead of raising — the snapshot is best-effort metadata,
    not a gating check.
    """
    import hashlib
    out: list[dict] = []
    for raw in paths:
        entry: dict = {"path": raw}
        try:
            p = Path(raw)
            stat = p.stat()
            entry["size_bytes"] = int(stat.st_size)
            h = hashlib.sha256()
            with open(p, "rb") as f:
                for chunk in iter(lambda: f.read(1024 * 1024), b""):
                    h.update(chunk)
            entry["sha256"] = h.hexdigest()
        except OSError as e:
            entry["error"] = f"{type(e).__name__}: {e}"
        out.append(entry)
    return out


def _build_run_config_snapshot(
    *,
    mode,
    spec,
    paths: list[str],
    sentiment: str,
) -> dict:
    """Build the full config snapshot persisted to config.json at run start.

    Captures every user-controllable knob that materially shapes the
    run's outputs so post-hoc analysis can answer "what was set when
    this fired" without consulting Settings (which may have changed)
    or the user's memory.
    """
    from engine.config import _read_app_config
    from engine.models import _read_config, resolve_stage_models_from_config
    from engine.phases.extraction import _topics_for_run
    stage_models = _resolve_stage_model_map_for_run(mode, spec, raw=True)
    stage_reasoning = _resolve_stage_reasoning_map_for_run(mode)
    cfg = _read_app_config()
    llm_cache_enabled = cfg.get("llm_cache_enabled")
    if llm_cache_enabled is None:
        llm_cache_enabled = True
    llm_cache_bypass_env = bool(os.environ.get("BASEVAULT_LLM_CACHE_BYPASS"))
    from engine.models import provider_token
    snapshot = {
        "mode": mode.value if hasattr(mode, "value") else str(mode),
        "provider": provider_token(spec),
        "primary_model": spec.model(),
        "stage_models": stage_models,
        "stage_reasoning": stage_reasoning,
        # Pipeline always runs at temperature=0 today. Recorded as a
        # single value (not per-stage) since there is no per-stage knob
        # — but kept under a name that won't surprise a future-where
        # one is added.
        "temperature": 0.0,
        "sentiment": sentiment,
        "llm_cache_enabled": bool(llm_cache_enabled) and not llm_cache_bypass_env,
        "stage_models_source": (
            "stage_models" if isinstance(cfg.get("stage_models"), dict)
            else ("tee_model" if cfg.get("tee_model") else "default")
        ),
        "tee_model_setting": cfg.get("tee_model"),
        "inputs": _file_metadata(paths),
        "pipeline_git_sha": _git_sha(),
        "branch": _git_branch(),
        "app_version": os.environ.get("BASEVAULT_APP_VERSION") or None,
        # Topic taxonomy as of run start. The snapshot itself is
        # frozen here so historical runs stay interpretable, but the
        # runtime read in content_extractor (`_topics_for_run`) is
        # live — edits to Settings → Categories mid-run will affect
        # extracts that fire after the edit. Same shape as every
        # other config field consumed live by the pipeline; edits-
        # during-run are rare. If a future use case needs strict
        # per-run pinning, stash the snapshot list in `_run_state`
        # and have `_topics_for_run` prefer it during an active run.
        "categories": list(_topics_for_run()),
    }
    # Surface any bare `_STAGE_MODEL_MAP` reasoning toggles too — useful
    # when a user has reasoning=True on a non-whitelisted (model, stage)
    # tuple. The effective `stage_reasoning` masks that off, but
    # surfacing the user's intent helps explain why the toggle did not
    # take effect.
    user_toggles: dict[str, bool] = {}
    for stage, entry in resolve_stage_models_from_config(_read_config()).items():
        if isinstance(entry, dict) and "reasoning" in entry:
            user_toggles[stage] = bool(entry["reasoning"])
    if user_toggles:
        snapshot["stage_reasoning_user_toggle"] = user_toggles
    return snapshot


# ── Per-call wrapper ─────────────────────────────────────────────────────
#
# Single-attempt + bookkeeping. Classification, retry policy, and
# scheduler-mediated dispatch all live OUTSIDE this wrapper — in
# `retry._classify_failure` (the load / sizing / other classifier)
# and the scheduler-thunk helpers `scheduler.run_sample_cascade` /
# `scheduler.build_call_thunk`. The wrapper here owns only the bits
# that need access to runner-internal globals: begin/finalize stat
# record, in-flight counter, progress tracker, payload log on
# failure, post-stream-failure stat stamping. Everything else is
# the caller's thunk.


def _budget_snapshot_for(stage: str | None) -> dict:
    """Capture stage-cap / max-output / scaffolding / has_llm_calls for
    the active mode + stage. Used as the static `budget` field on every
    stat record so a debug bundle reader can sanity-check 'why was
    this prompt over-cap' without poking the live config.

    Schema (stage_cap, max_output, scaffolding) is unchanged from
    pre-#205 records; downstream consumers (llm-stats rollup, runs-list
    UI) keep working. `has_llm_calls` is additive — False for parent
    stages (ingest) where the numeric fields are 0 sentinels rather
    than real budgets."""
    fallback = {
        "stage_cap": None, "max_output": None, "scaffolding": None,
        "has_llm_calls": None,
    }
    try:
        from engine.budgets import compute_budget
    except Exception:
        return fallback
    mode = _resolve_active_mode()
    if mode is None:
        return fallback
    try:
        b = compute_budget(mode, stage)
        return {
            "stage_cap": b.max_input,
            "max_output": b.max_output,
            "scaffolding": b.scaffolding,
            "has_llm_calls": b.has_llm_calls,
        }
    except Exception:
        return fallback


def _resolve_active_mode():
    """Best-effort lookup of the active Mode: the calling thread's run
    (else the most recent run) wins; the legacy module mirror covers
    stragglers. Returns None if the runner hasn't been initialized
    (tests, scripts) — budget then defaults to all-None."""
    rs = _current_run_state()
    if rs is not None and rs.active_mode is not None:
        return rs.active_mode
    return _active_mode


# Legacy mirror set by run(); read by _resolve_active_mode as fallback.
_active_mode = None




def _job_tracker_stages(job_type: str) -> frozenset[str]:
    """The tracker stages the pipeline job for `job_type` does LLM work
    in, from its own composition (so the per-file synthesis switch and
    vision ownership are read where they are decided). Preflight, fresh
    acquisition, resume and every mid-run re-estimate register through
    a tracker restricted to these, so no path can announce work the job
    will never do."""
    from engine.progress import tracker_stages_for
    if job_type == "ingestion-full":
        from engine.jobs.ingestion_full_job import IngestionFullJob as _cls
    else:
        from engine.jobs.pipeline_job import PipelineJob as _cls
    return tracker_stages_for(pn for pn, _ in _cls({}).phase_specs())


def _wire_call_log(rs) -> int:
    """Point this run's telemetry at its run dir's call log and payload
    stream, and advance the call-id counter past the ids already there.
    Shared by every job type (it runs before the fast / consolidation /
    pipeline dispatch): a resumed run appends to the same file, and an
    id reused across cycles lets a reader pair one cycle's end with
    another's begin, or take a new call for an old retry parent. The
    payload stream (dev-tab prompt + response logger) is wired here for
    the same reason: the fast and consolidation dispatches return before
    the pipeline path. Returns the id floor, for the resume log line."""
    from engine.llm_log import (
        bootstrap_call_id_counter_from_jsonl,
        set_calls_jsonl_path,
        set_payloads_jsonl_path,
    )
    set_calls_jsonl_path(rs.run_dir / "llm-calls.jsonl", state=rs.log_state)
    set_payloads_jsonl_path(rs.run_dir / "llm-payloads.jsonl", state=rs.log_state)
    return bootstrap_call_id_counter_from_jsonl(state=rs.log_state)


def _start_consolidation_progress(rs, mode, spec, is_local: bool) -> None:
    """Progress wiring for a consolidation run: its tracker, stage-model
    map, and — since a paused consolidation is resubmitted under the same
    run id — the same resume ledger policy as the pipeline path, so its
    first tick carries the prior cycles' credited work."""
    from engine.progress import (
        PARALLELISM_LOCAL_OVERRIDE,
        PARALLELISM_PER_STAGE,
        ProgressTracker,
        load_historical_durations,
    )
    parallelism = (
        {s: PARALLELISM_LOCAL_OVERRIDE for s in PARALLELISM_PER_STAGE}
        if is_local else dict(PARALLELISM_PER_STAGE)
    )
    rs.progress_tracker = ProgressTracker(
        historical_durations=load_historical_durations(
            skip_path=rs.run_dir / "llm-calls.jsonl"),
        parallelism_per_stage=parallelism,
    )
    rs.stage_model_map = _resolve_stage_model_map_for_run(mode, spec)
    _seed_tracker_from_prior_cycles(rs, rs.run_dir, spec.model())


def _seed_tracker_from_prior_cycles(rs, run_dir: "Path", fallback_model: str) -> None:
    """Resume ledger policy, shared by every job type that reuses a run
    dir: the prior cycles' credited leaves (`_credited_leaf_ends`) become
    finished stages at exactly their counts, and their cache keys are
    seeded so a replay this cycle does not credit them again. The first
    tick of the resumed cycle therefore carries the cumulative count, the
    same number the call log's leaf count reads. A no-op on a fresh run.

    Prior work in a stage this cycle's job no longer runs is kept: it is
    work the run did, and the call log counts it."""
    jsonl = run_dir / "llm-calls.jsonl"
    seed = _bootstrap_per_stage_from_jsonl(jsonl)
    if not seed:
        return
    rs.log_write(
        f"Progress: seeding tracker from prior-session per-stage "
        f"state: { {k: v['count'] for k, v in seed.items()} }"
    )
    for stage, st in seed.items():
        model = rs.stage_model_map.get(stage) or st.get("model") or fallback_model
        rs.progress_tracker.seed_finished_stage(
            stage, model, st["count"], st["samples"])
    rs.progress_tracker.seed_credited_cache_keys(
        _bootstrap_cache_keys_from_jsonl(jsonl))


def _credited_leaf_ends(jsonl_path: "Path") -> list[dict]:
    """The prior cycles' credited work units, read the way the run row's
    numerator credits them: successful LEAF ends (no later begin names the
    call in `retry_of_call_id`, so a success the kernel still retried
    defers to its child), each distinct `cache_key` once (a cache replay
    on a later cycle is the same unit). Classification is final-pass over
    the whole file, so a late retry demotes an earlier end. Mirrors the
    leaf count in run_state.rs.

    Call ids are scoped to the cycle they appear in (`cycle_start`
    bounds): a retry chain lives inside one process session, and logs
    written before every job bootstrapped its id counter can reuse
    `0001` across cycles, which would otherwise pair one cycle's end
    with another's begin or demote a new call as an old retry parent.

    Returns `[{"stage", "model", "dur_ms", "ct", "cache_key"}]` in file
    order; empty for a fresh run."""
    if not jsonl_path.exists():
        return []
    try:
        text = jsonl_path.read_text(encoding="utf-8")
    except OSError:
        return []
    begins: dict[tuple[int, str], dict] = {}
    parents: set[tuple[int, str]] = set()
    ends: list[tuple[tuple[int, str], dict]] = []
    cycle = 0
    for raw in text.splitlines():
        raw = raw.strip()
        if not raw:
            continue
        try:
            ev = json.loads(raw)
        except Exception:
            continue
        evt = ev.get("event")
        if evt == "cycle_start":
            cycle += 1
            continue
        cid = ev.get("call_id")
        if not isinstance(cid, str):
            continue
        if evt == "begin":
            begins[(cycle, cid)] = ev
            parent = ev.get("retry_of_call_id")
            if isinstance(parent, str) and parent:
                parents.add((cycle, parent))
        elif evt == "end":
            ends.append(((cycle, cid), ev))
    from engine.progress import tracker_stage
    out: list[dict] = []
    seen_keys: set[str] = set()
    for cid, ev in ends:
        if cid in parents or not ev.get("success"):
            continue
        b = begins.get(cid)
        if b is None or not b.get("stage"):
            continue
        key = ev.get("cache_key")
        if isinstance(key, str) and key:
            if key in seen_keys:
                continue
            seen_keys.add(key)
        else:
            key = None
        ct = ev.get("completion_tokens") or 0
        if not isinstance(ct, (int, float)) or ct < 0:
            ct = 0
        out.append({
            "stage": tracker_stage(b["stage"]),
            "model": b.get("model"),
            "dur_ms": ev.get("duration_ms"),
            "ct": int(ct),
            "cache_key": key,
        })
    return out


def _bootstrap_per_stage_from_jsonl(
    jsonl_path: "Path",
) -> dict[str, dict]:
    """Per-stage seed for the ProgressTracker on resume.

    Returns `{stage: {"count": int, "samples": list[(dur_s, tokens)],
    "model": str | None}}` over `_credited_leaf_ends`, the same units
    the live hook credits, so a resumed run's seed matches what a fresh
    run would have counted. Samples carry both duration and
    completion_tokens so the resumed tracker has the prior session's
    sec/call + sec/token data. Empty dict for a fresh run.
    """
    out: dict[str, dict] = {}
    for leaf in _credited_leaf_ends(jsonl_path):
        slot = out.setdefault(
            leaf["stage"], {"count": 0, "samples": [], "model": leaf["model"]})
        slot["count"] += 1
        dur_ms = leaf["dur_ms"]
        if isinstance(dur_ms, (int, float)) and dur_ms > 0:
            slot["samples"].append((dur_ms / 1000.0, leaf["ct"]))
        if leaf["model"] and not slot.get("model"):
            slot["model"] = leaf["model"]
    return out


def _bootstrap_cache_keys_from_jsonl(jsonl_path: "Path") -> set[str]:
    """cache_keys of the prior cycles' credited leaves (the units in the
    per-stage seed). Seeded into the resumed tracker so their cache
    replays this cycle don't credit the work a second time."""
    return {
        leaf["cache_key"] for leaf in _credited_leaf_ends(jsonl_path)
        if leaf["cache_key"]
    }


def _bootstrap_completed_from_jsonl(jsonl_path: "Path") -> int:
    """Count successful end events on disk from prior session(s).

    On resume, the wrapper's `_completed` counter (incremented on each
    successful LLM call) starts at 0 in the new Python process. The
    progress bar's total estimate, however, accounts for the entire
    pipeline. Without this seed, a resumed run renders the bar from
    0/total even though work is already on disk — visually undershoots
    until the bar catches up via remaining-work ticks.

    Reading the same llm-calls.jsonl that survives across sessions and
    counting `event:"end" success:true` events gives a stable seed:
    every retry that ultimately succeeded counts once, every aborted
    or failed attempt counts zero, exactly matching the wrapper's
    increment rule on a fresh run. Returns 0 when the file is missing
    or empty (non-resume runs)."""
    if not jsonl_path.exists():
        return 0
    n = 0
    try:
        text = jsonl_path.read_text(encoding="utf-8")
    except OSError:
        return 0
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            ev = json.loads(line)
        except Exception:
            continue
        if ev.get("event") == "end" and ev.get("success") is True:
            n += 1
    return n




class NoResumableCheckpoint(ValueError):
    """Raised by _detect_resume_point when a resume was attempted on a run
    dir that contains no intermediate artifacts at all (SIGKILL hit before
    even the first per-split partial was written).

    main() catches this specifically and reverts the run to `paused`
    rather than marking it terminally `failed`. Subclassing ValueError
    keeps backward compatibility with any caller that did
    `except ValueError`. The Rust shell's resume_run accepts both
    paused and failed, but `paused` carries the right intent — "no
    progress yet, restarting will redo this stage from scratch" — so
    the UI's pause/resume affordance makes sense to the user.
    """


# Constant message surfaced as the cycle_error event's message field
# (post-#165) so the UI can render a friendly explanation. Kept as a
# module-level string so tests can pin against it without duplicating
# the wording.
_NO_CHECKPOINT_USER_MSG = (
    "No resumable progress yet — restart will redo this stage from scratch."
)


def _store_chunk_count(db_path: Path) -> int:
    """Number of chunk-kind records in a `vectors.db`, or 0 if the
    store / its `records` table is absent. Plain sqlite COUNT — keeps
    the resume-detection path off the sqlite-vec extension load that
    `VectorStore.open` does (resume detection is a read-only existence
    probe and runs before the embedding deps are needed)."""
    if not db_path.exists():
        return 0
    import sqlite3
    try:
        conn = sqlite3.connect(str(db_path))
        try:
            row = conn.execute(
                "SELECT COUNT(*) FROM records WHERE kind = 'chunk'"
            ).fetchone()
        finally:
            conn.close()
        return int(row[0]) if row else 0
    except sqlite3.Error:
        return 0




def _detect_resume_point(run_dir: Path) -> str:
    from engine.phases.embeddings import _chunks_expected
    """Inspect an existing run dir and return the first stage that needs to run.

    Resume granularity is the stage boundary. Returns one of: "start",
    "entities", "patterns", "insights", "actions", "embeddings", "done".

    "start" means restart the pipeline from ingestion. The LLM cache
    accelerates re-execution for any prior call whose inputs are
    deterministic. We don't try to skip mid-extract — if extract didn't
    finish, we re-run ingest+split (fast) + extract (cache-hot).

    The embeddings marker's presence alone does NOT prove a complete
    store: an embeddings pass over an empty document set (the shape a
    resume produced before docs were reloaded on the resume path)
    writes the marker with zero chunk records. So when ingestion
    persisted source documents (chunks are expected) but the store has
    no chunk records, treat embeddings as unfinished and re-run it —
    this also self-heals run dirs already poisoned that way.

    Raises NoResumableCheckpoint when the run dir has no phase markers
    at all — preventing accidental "resume" of an empty dir.
    """
    stages = run_dir / "stages"

    if not stages.exists():
        raise NoResumableCheckpoint(
            f"No stages dir in {run_dir}; nothing to resume from."
        )

    embeddings = stages / "08-embeddings"
    actions = stages / "07-actions"
    insights = stages / "06-insights"
    patterns = stages / "05-patterns"
    entities = stages / "04-entities"
    extract = stages / "03-extraction"

    if (embeddings / "phase_1_marker.json").exists():
        # Chunk-coverage gate. `_chunks_expected` keys off the
        # resume-DURABLE ingestion marker (∪ the legacy documents/*.md
        # signal), not the fresh-run-only snapshot alone. The prior
        # snapshot-only predicate whitelisted exactly the legacy /
        # snapshotless / split-multi-source dirs that embed 0 chunks:
        # no snapshot ⇒ "expected" went False ⇒ a chunkless store was
        # accepted as "done" forever. The union predicate catches them
        # and forces an embeddings re-run, which now reconstructs chunk
        # source from the durable artifact (see `_load_documents`).
        if _chunks_expected(run_dir) and _store_chunk_count(embeddings / "vectors.db") == 0:
            return "embeddings"
        return "done"
    if (actions / "phase_1_marker.json").exists():
        return "embeddings"
    if (insights / "phase_1_marker.json").exists():
        return "actions"
    if (patterns / "phase_1_marker.json").exists():
        return "insights"
    if (entities / "phase_3_marker.json").exists():
        return "patterns"
    # Extraction completion is phase_2 post-spec-renumber (the splitter
    # moved to ingestion phase_3, extraction became LLM=1/completion=2).
    # Old run dirs use the pre-#1118 numbering where phase_2 is the LLM
    # marker and phase_3 is completion — an old dir paused mid-completion
    # must NOT skip to entities on its LLM marker. The layouts are
    # disambiguated by the splitter marker's home: new dirs have it under
    # 00-ingestion, old dirs under 03-extraction (as phase_1).
    _new_layout = (stages / "00-ingestion" / "phase_3_marker.json").exists()
    _completion = extract / (
        "phase_2_marker.json" if _new_layout else "phase_3_marker.json")
    if _completion.exists():
        return "entities"

    # Nothing past extract: restart from ingest + cache makes it fast.
    if any(stages.glob("*/phase_*_marker.json")):
        return "start"

    raise NoResumableCheckpoint(
        f"No resumable checkpoint in {run_dir}. "
        f"No phase markers under stages/."
    )


# Per-topic JSONL writes are append-only and concurrent (one writer
# thread per parent in the extract pool). Each topic's lock serializes
# appends; we hold one master lock just to vivify the per-topic lock on
# first encounter. POSIX small writes are atomic but JSON lines for
# fat items can exceed PIPE_BUF, so don't trust naked O_APPEND.




# ── Phase-boundary normalization (issue #339) ──────────────────────────────
#
# Every cross-phase data shape goes through a normalizer before being
# consumed. The fresh in-memory build path and the resume-from-disk
# load path produce structurally equivalent payloads with slightly
# different default orderings (insertion order vs alphabetical glob
# order vs marker-write order). Without a single canonical ordering at
# each boundary, downstream prompt construction (which iterates these
# shapes verbatim) emits prompts whose bytes drift across a
# pause-and-resume even though the facts on disk are unchanged — and
# the prompt-hash cache misses.
#
# Each helper is idempotent: passing already-normalized input returns
# the same shape. They produce NEW containers rather than mutating in
# place, so callers can hold references to the un-normalized form
# without surprise. Sort keys are picked for stability + readability
# (canonical_id where present, otherwise canonical_name); ties broken
# by additional fields so the order is fully total.




# ── Pipeline orchestration ────────────────────────────────────────────────────

_VALID_SENTIMENTS = (
    "brutally-honest", "critical", "neutral", "uplifting", "bubbly",
)
_DEFAULT_SENTIMENT = "neutral"


def run(
    paths: list[str],
    mode_str: str,
    subject: str,
    resume_run_dir: Path | None = None,
    resume_run_id: str | None = None,
    sentiment: str = _DEFAULT_SENTIMENT,
    job_type: str = "full-pipeline",
    set_id: str | None = None,
    run_name: str | None = None,
    cancel_token=None,
):
    """Run the pipeline. `subject` is required — pass the name of the
    narrator / author of the corpus so subject-discipline prompts can
    anchor on a concrete identity. Callers that don't know the subject
    must pass "the author" (or similar) explicitly; there is no
    implicit default.

    `sentiment` ∈ _VALID_SENTIMENTS controls insight + action
    framing tone. Default is `neutral`. Patterns are descriptive and
    are NOT tone-tunable — sentiment touches insights and actions
    only.

    `run_name` names the fresh run dir explicitly. Concurrent callers
    (the in-process job host, tests) MUST pass it: the fallback is the
    shared `BASEVAULT_RUN_NAME` env var, which cannot distinguish two
    runs starting together (#1043). Ignored on resume (the resumed
    dir's name wins)."""
    _ltrace("run_entry")
    # Eval-only extension specs/modes are registered by the eval subprocess
    # entry point (``testing.eval._eval_runner``) BEFORE this runs, on the
    # testing side. The engine deliberately performs no dynamic import here:
    # production runs use the core registries populated by ``llm.py`` at
    # module load.
    if subject is None or not str(subject).strip():
        raise ValueError("run() requires a non-empty `subject` string")
    if sentiment not in _VALID_SENTIMENTS:
        # Fall back to neutral on unknown values rather than raising —
        # keeps older config.json files (no sentiment_bias field) and
        # any typos working without breaking the pipeline.
        sentiment = _DEFAULT_SENTIMENT
    _run_started_at_iso_local = _iso_z_full()

    # ── Per-run state (#1043) ────────────────────────────────────────
    # EVERYTHING this invocation mutates lives on `rs` (including the
    # paired llm_log state carried by this run's telemetry hooks), so
    # concurrent run() calls on separate threads — the in-process job
    # host — never stomp each other. `_MAIN_RUN_STATE` + the thread-
    # local are legacy mirrors for module-level shims only.
    global _MAIN_RUN_STATE, _active_mode, _LIVE_RUN_COUNT
    rs = RunState()
    _MAIN_RUN_STATE = rs
    _RUN_TLS.state = rs
    with _LIVE_RUN_LOCK:
        _LIVE_RUN_COUNT += 1

    rs.resolve_paths(
        resume_run_dir=resume_run_dir,
        resume_run_id=resume_run_id,
        run_name=run_name,
        job_type=job_type,
    )
    # Hosted-job identity + cooperative cancel (#1043 follow-up). job_id
    # (== the resolved run name) rides live_tokens heartbeats so the shared
    # sidecar sink can attribute them to this concurrent run; cancel_token
    # is reachable from every driver via token_for_env(env) — the env's
    # telemetry hook carries this same log_state. None for CLI/eval.
    rs.log_state.job_id = rs.run_name
    rs.log_state.cancel_token = cancel_token

    is_resume = resume_run_dir is not None or resume_run_id is not None
    # On resume, recover the original inputs list from the start-of-run
    # snapshot (config.json) if the caller didn't pass --paths. The
    # extract stage needs the paths if we're still mid-extract; later
    # stages rebuild from disk without them.
    if is_resume and not paths:
        try:
            prior = json.loads(
                (rs.run_dir / "config.json").read_text(encoding="utf-8"))
            paths = list(prior.get("inputs") or [])
        except (OSError, json.JSONDecodeError, ValueError):
            pass

    # Build the run_config snapshot, stamp _run_state, and materialize
    # config.json BEFORE the diagnostic banner / heavy stage imports.
    # The runs-list query (Rust `list_runs`)
    # filters by `agent: "app"` from config.json, so until config.json
    # exists on disk every refreshRuns triggered by stdout activity
    # silently skips this run dir. Writing config.json here — instead
    # of after `_pick_run_model_id` ~140 lines below — lets the
    # preflight emit ALSO act as a row-appearance trigger, instead of
    # firing into the void and waiting for the first wrapper-routed
    # LLM call (which on a fully-cached extract is many seconds away).
    #
    # Single write, no partial state: the snapshot is final the moment
    # we have spec + model, and the model pick (single model vs per-
    # stage) only needs module-level llm symbols already loaded by the
    # import below. Provider + model are stamped into _run_state before
    # `_write_run_config_once` so the snapshot's `primary_model` field
    # reflects the honest run-row label rather than the bare spec.
    from engine.models import unique_models_in_stage_map
    from engine.llm_log import (
        emit_cycle_event,
        count_cycle_starts_in_jsonl,
    )
    from engine.models import Mode as _Mode_for_cfg
    from engine.models import (
        provider_token as _provider_token_for_cfg,
        spec_for_mode as _get_spec_for_cfg,
    )
    _ltrace("first_llm_import_done")
    _mode_for_cfg = {
        "local": _Mode_for_cfg.LOCAL,
        "tee":   _Mode_for_cfg.TEE,
    }.get(mode_str, _Mode_for_cfg.LOCAL)
    _spec_for_cfg = _get_spec_for_cfg(_mode_for_cfg)
    _run_model_id = _pick_run_model_id(
        mode=_mode_for_cfg,
        unique_models=unique_models_in_stage_map(),
        spec_model_id=_spec_for_cfg.model(),
    )
    _run_config_snapshot = _build_run_config_snapshot(
        mode=_mode_for_cfg,
        spec=_spec_for_cfg,
        paths=paths,
        sentiment=sentiment,
    )
    # Override primary_model with the pick — `_build_run_config_snapshot`
    # writes the bare anchor's model id, but the run row should
    # show the single-model id / "per-stage" label as appropriate.
    _run_config_snapshot["primary_model"] = _run_model_id
    _ltrace("snapshot_built")

    rs.init_run_json(
        paths=paths,
        mode_str=mode_str,
        resume=is_resume,
        run_config=_run_config_snapshot,
    )
    if rs.run_state is not None:
        with rs.run_state_lock:
            rs.run_state["provider"] = _provider_token_for_cfg(_spec_for_cfg)
            rs.run_state["model"] = _run_model_id
            rs.run_state["job_type"] = job_type
            if set_id:
                # Which set a consolidation targets — Rust's supersede
                # cancel (cancel_active_consolidation_for_set) matches
                # active runs on job_type + set from this sidecar state.
                rs.run_state["set"] = set_id
        rs.write_run_config_once()
    _ltrace("config_json_written")

    # ── Early cycle_start + preflight tick ──────────────────────────
    # Wire the jsonl writer and emit `cycle_start` + a preflight-stage
    # `progress_tick` BEFORE the heavy import block, attestation
    # prewarm, and progress-tracker init below.
    #
    # Reason: derive_run_state surfaces `status: "running"` only after
    # `cycle_start` lands in `llm-calls.jsonl` (see lib.rs §
    # `derive_run_state_uncached`); RunRow gates the entire
    # `.run-progress` block on that status. Until cycle_start exists
    # the row shows a literal "unknown" badge with no bar / stage
    # label / counts.
    #
    # Historically cycle_start was emitted ~350 lines down, after the
    # heavyweight `from llm/ingestor/splitter/content_extractor
    # import` block (~250–500ms) and the run-head TEE setup. That gap
    # was the "row but no bar" window (LOCAL ~700ms, TEE cold several
    # seconds while the first Tinfoil client constructs + verifies).
    #
    # Emitting cycle_start here collapses that window to <200ms in
    # all modes — the bar renders with stage="preflight" → the user-
    # visible label "Verifying inference environment" while the rest
    # of the pre-LLM-call setup runs underneath.
    _bootstrap_max_id = _wire_call_log(rs)
    _cycle_seq = count_cycle_starts_in_jsonl(state=rs.log_state) + 1
    emit_cycle_event("cycle_start", {
        "run_id": rs.run_dir.name,
        "is_resume": bool(is_resume),
        "cycle_seq": _cycle_seq,
        # pid lands in cycle_start so orphan-recovery + cancel paths
        # read it from the jsonl walk (derive_run_state.pid).
        "pid": os.getpid(),
    }, state=rs.log_state)
    rs.stage = "preflight"

    if job_type == "ingestion-fast":
        # Fast-ingestion dispatch. Shared scaffolding above (run dir,
        # run.log header, config.json, cycle_start) and the shared
        # wind-down (cycle_end + llm-stats) are the runner's; the
        # job-specific work is the segment beside the job. Everything
        # pipeline-specific below (estimates, prewarm, stages) is
        # skipped — a fast job has its own two-stage shape.
        from engine.jobs.ingestion_fast_job_driver import run_fast_ingest_segment
        if rs.log_file is None:
            rs.init_log(is_resume)
        import atexit as _fi_atexit
        _fi_atexit.register(_emit_cycle_end_once, "atexit", rs)
        _fi_atexit.register(
            _write_llm_stats, rs.run_dir, mode_str,
            primary_model=_run_model_id,
            run_started_at_iso=_run_started_at_iso_local,
            run=rs,
        )
        from engine.env import build_env as _fi_build_env
        from engine.job_cancel import RunCancelled as _FiRunCancelled
        try:
            summary = run_fast_ingest_segment(
                paths=paths, mode=_mode_for_cfg, run_dir=rs.run_dir,
                log_write=rs.log_write,
                env=_fi_build_env(_mode_for_cfg, log_state=rs.log_state,
                                  run_dir=rs.run_dir, resumed=is_resume),
                record_embeddings_result=rs.record_embeddings_result,
            )
        except _FiRunCancelled:
            rs.wind_down_cancelled()
            raise
        _emit_cycle_end_once("completed", rs)
        rs.mark_run_terminal("completed")
        _progress_out({**summary, "stage": "done"})
        rs.close_log()
        return

    if job_type == "consolidation":
        # Set-wide consolidation dispatch (#618 Job 3): same shared
        # scaffolding/wind-down as the other job types; the segment
        # lives beside the job (jobs/consolidation.py).
        from engine.jobs.consolidation_job_driver import (
            after_pipeline as _c_after,
            before_pipeline as _c_before,
            run_consolidation_segment,
        )
        if rs.log_file is None:
            rs.init_log(is_resume)
        import atexit as _c_atexit
        _c_atexit.register(_emit_cycle_end_once, "atexit", rs)
        _c_atexit.register(
            _write_llm_stats, rs.run_dir, mode_str,
            primary_model=_run_model_id,
            run_started_at_iso=_run_started_at_iso_local,
            run=rs,
        )
        assert set_id, "--job consolidation requires --set"
        _c_before(rs.run_dir, set_id)
        # Live progress: consolidation runs the same synthesis phases as
        # the full job (entities → … → embeddings), so it needs the SAME
        # progress wiring the full-job dispatch sets up further down —
        # otherwise the per-call live hook short-circuits on
        # `progress_tracker is None` and the bar sits at 0% "Initializing
        # pipeline" until the run is done. Mirror that setup here.
        _start_consolidation_progress(
            rs, _mode_for_cfg, _spec_for_cfg,
            is_local=(_mode_for_cfg == _Mode_for_cfg.LOCAL))
        _c_live_hook = _KernelLiveProgressHook(rs)

        def _c_reemit_total(remaining: int) -> None:
            # Same shape as the full-job seam's _reemit_total: refine the
            # in-flight stage's estimate, then re-announce the pipeline
            # total so the denominator tracks the real work.
            if rs.progress_tracker is None:
                return
            cur_stage = rs.stage
            cur_model = rs.stage_model_map.get(cur_stage, "?")
            with rs.progress_tracker._lock:
                existing = rs.progress_tracker._stages.get(cur_stage)
                completed_in_stage = (
                    existing.completed_calls if existing else 0)
            rs.progress_tracker.register_stage(
                cur_stage, cur_model,
                completed_in_stage + max(0, remaining))
            rs.emit_total(
                rs.progress_tracker.compute_pipeline_total_calls())

        from engine.phases.stage_run import StageRunContext as _CStageRunContext
        from engine.job_cancel import RunCancelled as _CRunCancelled
        try:
            from engine.env import build_env as _c_build_env
            _c_seam = _CStageRunContext(
                run_dir=rs.run_dir, mode=_mode_for_cfg, resume_from="start",
                log_write=rs.log_write, log_stage=rs.log_stage,
                emit=rs.emit, emit_total=rs.emit_total,
                reemit_total=_c_reemit_total,
                progress_tracker=rs.progress_tracker, live_hook=_c_live_hook,
                mark_run_terminal=rs.mark_run_terminal,
                record_embeddings_result=rs.record_embeddings_result,
                env=_c_build_env(_mode_for_cfg, extra_hooks=[_c_live_hook],
                                 log_state=rs.log_state, run_dir=rs.run_dir,
                                 resumed=is_resume),
            )
            _c_seam.extras["stage_model_map"] = rs.stage_model_map
            _c_seam.extras["mode_str"] = mode_str
            _c_seam.extras["progress_out"] = _progress_out
            summary = run_consolidation_segment(
                set_id, subject, sentiment, seam=_c_seam,
            )
        except _CRunCancelled:
            # A cancel is not a consolidation failure — leave it resumable.
            rs.wind_down_cancelled()
            raise
        except Exception:
            _c_after(rs.run_dir, ok=False)
            raise
        rs.settle_progress()
        _c_after(rs.run_dir, ok=True)
        _emit_cycle_end_once("completed", rs)
        rs.mark_run_terminal("completed")
        _progress_out({**summary, "stage": "done"})
        rs.close_log()
        return

    # ── ONE pre-ingest estimate ──────────────────────────────────────
    # Cheap pre-scan of input files (stat + zip namelist; no parse) →
    # ONE call to `estimate_pipeline`, used at the preflight tick and
    # again at the ingest tracker registration (same `calls_per_stage`
    # dict, no recomputation). Post-ingest, `_estimate_per_stage` re-
    # estimates with REAL parsed Documents and supersedes the pre-scan
    # via `register_stage`'s `max(new_est, completed_calls)`. Once the
    # tracker has live samples, `_emit()` takes over with the
    # historical-median-blended ETA.
    #
    # `historical_durations` + `stage_model_map` are loaded HERE
    # (before the preflight emit) so `estimate_pipeline` can use the
    # same token-aware per-call computation the live tracker applies
    # moments later. Without this, preflight uses FALLBACK constants
    # (token-blind) and the tracker uses historical-blended (token-
    # aware); for models whose historicals diverge from the FALLBACK
    # assumption, the two produce wildly different eta values (issue
    # #394 — TEE-mix kimi-k2-6 run showed 173s preflight → 1225s
    # ingest, 7× jump with the call-count denominator stable). The
    # tracker init block below reuses both values so the historicals
    # don't get walked twice.
    from engine.phases.ingestion import pipeline_stats_from_paths
    from engine.progress import (
        estimate_pipeline,
        load_historical_durations as _load_hist_pre,
    )
    _pre_hist_durations = _load_hist_pre(
        skip_path=rs.run_dir / "llm-calls.jsonl")
    _pre_stage_model_map = _resolve_stage_model_map_for_run(
        _mode_for_cfg, _spec_for_cfg)
    _pre_stats = pipeline_stats_from_paths(paths)
    _pre = estimate_pipeline(
        _pre_stats,
        is_local=(mode_str == "local"),
        historical_durations=_pre_hist_durations,
        stage_model_map=_pre_stage_model_map,
    )
    _tracker_stages = _job_tracker_stages(job_type)
    _pre_estimate = {
        k: v for k, v in _pre.calls_per_stage.items() if k in _tracker_stages}
    _preflight_total_est = sum(_pre_estimate.values())
    _preflight_eta = sum(
        v for k, v in _pre.seconds_per_stage.items() if k in _tracker_stages)
    # Companion `progress_tick` for the preflight stage. Without this,
    # derive_run_state's `latest_stage_from_begin` is None and the
    # bar falls back to `cycle_start_stage = "init"` → label
    # "Initializing pipeline". With it, the bar reads the more honest
    # "Verifying inference environment" while attestation + imports
    # run. Total + ETA come straight off `_pre` so the chip's
    # denominator AND its remaining-time label are both grounded in
    # the same single estimate from the moment the run row appears.
    emit_cycle_event("progress_tick", {
        "stage": rs.stage,
        "total": _preflight_total_est,
        "in_flight_calls": 0,
        "eta_seconds": _preflight_eta,
        "stage_eta_seconds": 0.0,
        "elapsed_in_stage": 0.0,
    }, state=rs.log_state)

    # Preflight emit — config.json is on disk now, so this print is
    # what surfaces the run row in the UI. Fires for every mode (the
    # old LOCAL carve-out predated the issue-#165 split and assumed
    # config.json was already on disk via run.json; post-split, the
    # row appearance depends on the emit + sidecar pair landing
    # together). Cost: a single visible "preflight" frame in the UI
    # before extract starts, regardless of mode.
    _ltrace("first_emit_called")
    rs.emit()

    resume_from = "start"
    if is_resume:
        resume_from = _detect_resume_point(rs.run_dir)

    log_path = rs.init_log(resume=(resume_run_dir is not None))
    rs.log_write(f"Paths: {paths}")
    rs.log_write(f"Mode: {mode_str}")
    if resume_run_dir is not None:
        rs.log_write(f"Resuming from stage: {resume_from}")

    # ── Diagnostic banner ────────────────────────────────────────────────
    # Surface enough state at startup that "0 items extracted" failures can
    # be diagnosed from the run.log alone (which interpreter, which deps
    # missing, which env vars set, where .env loaded from).
    rs.log_write("── Runtime diagnostics ──")
    rs.log_write(f"  python:     {sys.executable}")
    rs.log_write(f"  version:    {sys.version.split(chr(10))[0]}")
    rs.log_write(f"  sys.path[0]: {sys.path[0] if sys.path else '<empty>'}")
    rs.log_write(f"  cwd:        {os.getcwd()}")
    rs.log_write(f"  .env from:  {_DOTENV_LOADED_FROM or 'NONE — checked: ' + ', '.join(str(p) for p in _DOTENV_CANDIDATES)}")
    rs.log_write(f"  env: TINFOIL_API_KEY={'set' if os.environ.get('TINFOIL_API_KEY') else 'UNSET'}, "
                 f"PIPELINE_PYTHON={os.environ.get('PIPELINE_PYTHON') or 'UNSET'}")
    rs.log_write("─────────────────────────")

    from engine.budgets import (
        _MAX_RATIO_BY_STAGE, _TYPICAL_RATIO_BY_STAGE,
        _mode_ctx,
        chunk_cap_for_stage,
    )
    from engine.models import Mode
    from engine.models import (
        extension_mode_tokens as _extension_mode_tokens,
        is_extension_mode as _is_extension_mode,
        provider_token as _provider_token,
        spec_for_mode as _spec_for_mode,
    )

    # Per-call token log + cap-hit list + stat records start empty by
    # construction — they live on this run's fresh `rs.log_state`
    # (pre-#1043 this was a trio of module-global resets).
    # Clear LLM-cache hit/miss counters before this run so the totals
    # in llm-stats.json reflect just this run, not accumulation since
    # the process started (which would matter for sweep harnesses
    # sharing one Python process). NOTE: these counters remain
    # process-global — concurrent runs share them (see llm_cache).
    from engine.llm_cache import reset_cache_stats as _reset_cache_stats
    _reset_cache_stats()
    # Honor the Settings checkbox `cfg.llm_cache_enabled` (default
    # true). When the user disables caching, translate that into the
    # env-var bypass so llm_cache.lookup/store no-op for the run.
    # Explicit BASEVAULT_LLM_CACHE_BYPASS overrides config — lets a
    # power user toggle for one run without flipping Settings.
    if "BASEVAULT_LLM_CACHE_BYPASS" not in os.environ:
        try:
            _cfg_path = Path.home() / ".basevault" / "config.json"
            if _cfg_path.exists():
                _cfg = json.loads(_cfg_path.read_text(encoding="utf-8"))
                if isinstance(_cfg, dict) and _cfg.get("llm_cache_enabled") is False:
                    os.environ["BASEVAULT_LLM_CACHE_BYPASS"] = "1"
                    rs.log_write("LLM cache disabled by Settings (cfg.llm_cache_enabled=false)")
        except (json.JSONDecodeError, ValueError, OSError):
            pass  # config unreadable → leave cache on (default behavior)

    _core_modes = {
        "local": Mode.LOCAL,
        "tee":   Mode.TEE,
    }
    mode = _core_modes.get(mode_str)
    if mode is None:
        # Extension mode: an anchor registered into the model-spec
        # registry by the eval subprocess entry point
        # (``testing.eval._eval_runner``) before run(). Pass the bare
        # string through; spec resolution handles Mode | str. An
        # unknown string raises — silent-fallback to Mode.LOCAL would
        # mask typo + config drift bugs (a run that meant TEE but typed
        # `--mode tea` should fail loud, not silently re-route data
        # through LOCAL).
        if _is_extension_mode(mode_str):
            mode = mode_str
        else:
            valid = sorted(_core_modes) + [
                k for k in _extension_mode_tokens() if k not in _core_modes
            ]
            raise ValueError(
                f"unknown --mode {mode_str!r}; valid: {valid}"
            )
    # Publish the active mode so _budget_snapshot_for() can resolve
    # stage caps / max_output / scaffolding when the wrapper opens
    # each stat record. The module global is the legacy mirror.
    rs.active_mode = mode
    _active_mode = mode

    # Per-stage input/output budgets derived from each stage's measured
    # max ratio (see budgets._MAX_RATIO_BY_STAGE) against the mode's
    # context window. Splitter targets the extract row; other stages
    # enforce their own caps at call time. _TYPICAL_RATIO_BY_STAGE is
    # used elsewhere for estimates (progress bar, expected output).
    _ctx_tokens = _mode_ctx(mode)
    _chunk_budget = chunk_cap_for_stage(mode, "extract")
    _spec = _spec_for_mode(mode)
    # `mode` is `Mode | str` here: extension modes registered by the
    # eval tree (the str-keyed "test" path) arrive as bare strings
    # rather than the production enum, so route through the stringify
    # helper instead of a raw `.value` access.
    from engine.models import _mode_str
    # _run_model_id, provider/model stamping, and config.json write all
    # happen up at the snapshot-build site so the row appears at the
    # preflight emit instead of waiting on this block. The values land
    # in scope here via the early `_run_model_id` local.
    rs.log_write("── Budget ──")
    rs.log_write(f"  mode:             {_mode_str(mode)}")
    rs.log_write(f"  provider:         {_provider_token(_spec)}")
    rs.log_write(f"  model:            {_run_model_id}")
    rs.log_write(f"  context window:   {_ctx_tokens:,} tokens")
    # Unified per-stage routing block — model + reasoning + temperature
    # inline so a debug-bundle reader can answer "what was set for which
    # stage" without cross-referencing run.json. Source of truth is the
    # run_config snapshot; we read it here so the log header and
    # run.json never disagree.
    _stage_models_snap = _run_config_snapshot.get("stage_models", {})
    _stage_reasoning_snap = _run_config_snapshot.get("stage_reasoning", {})
    _temp_snap = _run_config_snapshot.get("temperature", 0.0)
    if _stage_models_snap:
        rs.log_write("  per-stage routing (model · reasoning · temperature):")
        from engine.progress import PIPELINE_STAGES as _PIPELINE_STAGES_FOR_LOG
        for _stage_name in _PIPELINE_STAGES_FOR_LOG:
            _model = _stage_models_snap.get(_stage_name, "?")
            _reason = bool(_stage_reasoning_snap.get(_stage_name, False))
            _reason_tag = "ON " if _reason else "off"
            _annot = "  ← reasoning ON" if _reason else ""
            rs.log_write(
                f"    {_stage_name:<17} {_model:<22} reasoning={_reason_tag}  "
                f"temp={_temp_snap}{_annot}"
            )
    # Reasoning + any other per-call kwargs are logged at each LLM call
    # below; they're computed dynamically from _REASONING_WHITELIST + the
    # model's branch in _reasoning_kwargs in llm.py.
    rs.log_write("  per-stage limits  (max:1 / typical → scaffolding → chunk input cap → max output):")
    # Stage table includes ingest + vision so the user-visible
    # accounting matches the LLM-stats / progress tracker (#115).
    # vision is a first-class LLM stage (post-#205): it has ratio
    # entries and renders through the same path as the chat stages.
    # ingest is a parent stage that does NOT issue LLM calls at this
    # level; compute_budget reports has_llm_calls=False and the row
    # holds dashes.
    from engine.budgets import compute_budget as _compute_budget
    _DASH_T = "       —"  # right-aligned 8-wide for the token columns
    _DASH_RATIO = " — "
    for _stage_name in ("ingest", "vision",
                        "extract", "entities", "entities_dedupe",
                        "patterns", "insights", "actions"):
        _budget = _compute_budget(mode, _stage_name)
        if not _budget.has_llm_calls:
            _r_str = _DASH_RATIO
            _tr_str = _DASH_RATIO
            _sc_str = _DASH_T
            _ci_str = _DASH_T
            _mo_str = _DASH_T
            _tag = ""
        else:
            _r = _MAX_RATIO_BY_STAGE.get(_stage_name)
            _tr = _TYPICAL_RATIO_BY_STAGE.get(_stage_name)
            _r_str = f"{_r:>3.1f}" if _r is not None else " — "
            _tr_str = f"{_tr:>3.1f}" if _tr is not None else " — "
            _sc_str = f"{_budget.scaffolding:>5,}t"
            _ci_str = f"{_budget.max_input:>7,}t"
            _mo_str = f"{_budget.max_output:>7,}t"
            _tag = " ← splitter budget" if _stage_name == "extract" else ""
        rs.log_write(
            f"    {_stage_name:15s}  max {_r_str} / typ {_tr_str}   "
            f"scaf={_sc_str}   {_ci_str}   {_mo_str}{_tag}"
        )
    rs.log_write("────────────")

    # Pre-flight: required API key for cloud modes.
    # API key check: derive from the actual provider pinned to this
    # mode. Mode.LOCAL has no API key; Mode.TEE → Tinfoil.
    _provider_tag = _provider_token(_spec)
    _provider_to_env_key = {
        "tinfoil": "TINFOIL_API_KEY",
        "ollama":  None,
        "mlx":     None,
    }
    _required_key = _provider_to_env_key.get(_provider_tag)
    if _required_key and not os.environ.get(_required_key):
        msg = (
            f"FATAL: {_required_key} is not set in the environment, "
            f"but mode={mode_str} (provider={_provider_tag}) requires it.\n"
            f"  .env loaded from: {_DOTENV_LOADED_FROM or 'NONE — checked ' + ', '.join(str(p) for p in _DOTENV_CANDIDATES)}\n"
            f"  Fix: open the app, pick Settings… from the BaseVault menu,\n"
            f"  and set your {_provider_tag} key (or add {_required_key} manually to\n"
            f"  ~/Library/Application Support/BaseVault/.env)."
        )
        print(msg, file=sys.stderr, flush=True)
        rs.log_write(msg)
        rs.mark_run_terminal("failed", error=msg)
        sys.exit(2)


    # No attestation pre-warm here by design. Per-request Tinfoil
    # attestation is intrinsic to the SDK client (the kernel
    # `TinfoilProvider`: the `TinfoilAI()` ctor crypto-verifies the
    # enclave and fails the
    # first call closed if it cannot, then TLS-pins every request). The
    # cold-cache parallel-TUF race a sequential pre-warm used to guard
    # against cannot occur — nothing attests at inference time. The
    # supplementary cross-check + audit log run only from the three
    # sanctioned app-side call sites (startup verify, Settings
    # re-check, hourly timer), never per pipeline run.

    out_dir = rs.run_dir  # dump paths are relative to run_dir
    vault_dir = rs.vault_dir

    # ── Observability: streaming + atexit dump-on-failure ────────────────
    #
    # llm-calls.jsonl is the append-only event log; one line per
    # begin/end/counts event. Wrapper streams begin at begin_stat_record
    # and end at finalize; this survives SIGKILL / segfault / any kill
    # the kernel doesn't route through Python.
    #
    # llm-stats.txt (the human-readable rollup summary) is written
    # at end-of-run AND from an atexit handler. The rollup dict
    # itself is no longer cached on disk (issue #189) — consumers
    # derive it via `materialize_run_stats(jsonl, config)`. Atexit
    # fires on:
    #   - normal sys.exit() of any code,
    #   - unhandled exception that propagates to the process top,
    #   - SIGTERM, but ONLY because we install a Python-level handler
    #     below that converts SIGTERM → sys.exit. Default Python on
    #     SIGTERM is C-level termination (atexit skipped).
    # The Tauri Cancel button sends SIGTERM (with a 3s grace before
    # SIGKILL). On SIGKILL or os._exit() atexit is skipped — the
    # event log is the contingency for those paths.
    #
    # Both `_write_llm_stats` and `set_calls_jsonl_path` are
    # idempotent — calling them from multiple exit paths is safe.
    # `set_calls_jsonl_path`, `set_payloads_jsonl_path` and the call-id
    # counter bootstrap already ran in the shared early block above
    # (before the per-job-type dispatch), so a resumed session's ids
    # never collide with the prior session's in the same append-only
    # file. What remains here is pipeline-only:
    #   `_completed` (the runner's progress-bar counter) — the
    #      wrapper increments it on every successful LLM call, so a
    #      resume that bootstraps it from prior-session successes lets
    #      the progress bar render cumulative completion across both
    #      sessions instead of resetting to 0/total.
    # No-op for non-resume runs (file doesn't exist or is empty).
    rs.completed = _bootstrap_completed_from_jsonl(out_dir / "llm-calls.jsonl")
    rs.announced_total = 0
    if is_resume and (_bootstrap_max_id > 0 or rs.completed > 0):
        rs.log_write(
            f"Resume bootstrap: call_id counter advanced past "
            f"{_bootstrap_max_id} (next call lands at "
            f"{_bootstrap_max_id + 1:04d}); completed seeded from "
            f"{rs.completed} successful prior-session call(s)."
        )

    # ── Pipeline-wide ETA tracker ────────────────────────────────────
    # Reuse the historicals + stage_model_map already loaded above for
    # the preflight estimate. Same files, same window — loading twice
    # would just walk the jsonl tree again with the same skip_path.
    # Falls back to a fresh load if preflight took the except path and
    # left them as None.
    from engine.progress import (
        ProgressTracker, load_historical_durations,
        PARALLELISM_PER_STAGE, PARALLELISM_LOCAL_OVERRIDE,
    )
    if _pre_hist_durations is not None:
        _hist_durations = _pre_hist_durations
    else:
        _hist_durations = load_historical_durations(
            skip_path=out_dir / "llm-calls.jsonl",
        )
    # LOCAL mode runs Ollama with a single GPU — fan-out is 1 across
    # the board. Cloud modes use the cloud-side defaults
    # (PARALLELISM_PER_STAGE).
    _stage_parallelism = (
        {s: PARALLELISM_LOCAL_OVERRIDE for s in PARALLELISM_PER_STAGE}
        if mode == Mode.LOCAL else dict(PARALLELISM_PER_STAGE)
    )
    rs.progress_tracker = ProgressTracker(
        historical_durations=_hist_durations,
        parallelism_per_stage=_stage_parallelism,
    )
    rs.progress_tracker.restrict_to(_tracker_stages)
    rs.stage_model_map = (
        _pre_stage_model_map
        if _pre_stage_model_map is not None
        else _resolve_stage_model_map_for_run(mode, _spec)
    )
    rs.log_write(
        f"Progress: loaded historical durations for "
        f"{len(_hist_durations)} (stage, model) keys; "
        f"per-stage models: {rs.stage_model_map}"
    )
    # On resume, seed per-stage state from the prior session's jsonl
    # so the tracker's completed-call counts and live-duration arrays
    # pick up where session 1 left off. Without this, a resumed run
    # would compute ETA assuming zero work done in earlier stages
    # even though their outputs are on disk and `_completed` is
    # already non-zero.
    _seed_tracker_from_prior_cycles(rs, out_dir, _spec.model())

    # Cycle marker — issue #52. cycle_start is now emitted up at the
    # early-cycle-start block, right after config.json lands, so the
    # run row's status flips to "running" within ~200ms instead of
    # waiting for prewarm + the heavy import block down here. The
    # matching `cycle_end` fires from `_emit_cycle_end_once`
    # (idempotent — tracks via `_cycle_end_emitted` to dedupe normal-
    # completion + atexit + SIGTERM paths).

    _atexit_kwargs = {
        "primary_model": _spec.model(),
        "run_started_at_iso": _run_started_at_iso_local,
    }
    import atexit
    # Register cycle_end BEFORE _write_llm_stats so atexit fires it
    # FIRST (atexit is LIFO). That way the rollup that runs after
    # observes the cycle_end record on disk and can include it in any
    # future per-cycle materialization. Both handlers carry this run's
    # RunState so their once-guards + telemetry are per-run (#1043).
    atexit.register(_emit_cycle_end_once, "atexit", rs)
    atexit.register(_write_llm_stats, out_dir, mode, run=rs, **_atexit_kwargs)

    # Issue #333: marker-dir poller for per-call user-skip. Tauri's
    # `skip_call` command writes `<run_dir>/skipped_calls/<call_id>`
    # atomically (tmp + rename, mirroring `paused.flag`). The poller
    # scans the dir every 500ms and registers any new ids into
    # `llm_log._skipped_call_ids`; the stream consumer then short-
    # circuits the matching call on its next chunk via the
    # `_SkippedByUser` exception path.
    #
    # Polling cadence: 500ms. Faster would shave latency on the rare
    # skip event but cost more inode stats in steady state; slower
    # makes the ✕ feel sluggish. The user-visible latency upper bound
    # is poll-interval + next-chunk-arrival, which already dominates
    # at TTFT-hang time (the proposal accepted that trade-off — no
    # watcher-thread force-close of the stream).
    from engine.llm_log import clear_skipped, register_skip
    from engine.llm_log import skip_kernel_call as _skip_kernel_call
    clear_skipped(state=rs.log_state)
    _skip_marker_dir = out_dir / "skipped_calls"

    def _skip_marker_poller() -> None:
        """Scan the marker dir at a fixed cadence and register any new
        call_ids. Idempotent — `register_skip` adds to a set and shuts
        down any registered live stream's socket, both of which tolerate
        repeat calls. Errors during scan (dir doesn't exist yet,
        permission issues) silently retry next tick; the polling thread
        must not crash the run.

        Cadence is tight (100ms) because `register_skip` is the single
        bottleneck for how fast a skip click takes effect: the click
        writes the marker via Tauri instantly, `register_skip` shuts
        down the in-flight socket, and the consumer's exception wrapper
        finalizes the call. Anything slower here adds directly to the
        observed 'skip → call still running' window. Scan cost is a
        small `iterdir()` over the per-run marker directory — the `seen`
        set memoizes already-registered ids, so steady-state scanning is
        essentially free."""
        import time as _time
        seen: set[str] = set()
        while True:
            try:
                if _skip_marker_dir.is_dir():
                    for entry in _skip_marker_dir.iterdir():
                        try:
                            if entry.is_file() and entry.name not in seen:
                                seen.add(entry.name)
                                # Scoped to THIS run's telemetry state:
                                # call_ids are per-run, so fanning skips
                                # across states would abort the wrong
                                # run's call (#1043).
                                register_skip(
                                    entry.name, state=rs.log_state)  # legacy
                                _skip_kernel_call(
                                    entry.name, state=rs.log_state)  # kernel
                        except OSError:
                            continue
            except OSError:
                # Dir was rmtree'd / unreadable. Try again next tick.
                pass
            _time.sleep(0.1)

    _poll_thread = threading.Thread(
        target=_skip_marker_poller,
        name="skip-marker-poller",
        daemon=True,
    )
    _poll_thread.start()

    # Install a Python-level SIGTERM handler so the Cancel button
    # (Tauri sidecar sends SIGTERM) flushes the rollup before the
    # process exits.
    #
    # Round 4 — p63u investigation: previously this handler did
    # `sys.exit(0)`. That raises SystemExit, which propagates up
    # through the main thread. If the main thread is inside a
    # `with ThreadPoolExecutor(...)` block (which it is, mid-run),
    # the `__exit__` calls `executor.shutdown(wait=True)` which
    # blocks waiting for in-flight LLM calls to complete. When
    # those calls are 429-stuck or attestation-stuck, shutdown can
    # take 30-60s — well past the Tauri-side 3-5s SIGTERM grace,
    # so SIGKILL fires before atexit runs and the rollup is lost.
    #
    # Fix: write the rollup INLINE in the handler (before any
    # executor.shutdown can block), then os._exit(0). os._exit
    # bypasses the rest of atexit but the rollup is already on
    # disk so we don't lose it. The threadpool's pending futures
    # die with the process — they were going to die in 0-2s anyway
    # at the Rust SIGKILL fallback.
    #
    # Both `_write_llm_stats` and `set_calls_jsonl_path` remain
    # idempotent — atexit + signal-handler-inline call is safe.
    import signal
    def _sigterm_flush_and_exit(_signum, _frame):
        try:
            rs.log_write(
                "Received SIGTERM — flushing rollup inline before exit "
                "(executor.shutdown(wait=True) would otherwise block "
                "atexit past the Tauri SIGKILL fallback)."
            )
        except Exception:
            pass
        # Cycle-end marker before the rollup so the rollup observes
        # the marker on disk (matters when consumers materialize
        # per-cycle slices later from the jsonl).
        _emit_cycle_end_once("sigterm", rs)
        try:
            _write_llm_stats(out_dir, mode, run=rs, **_atexit_kwargs)
        except BaseException as e:
            # Never let an exception in the rollup write block exit.
            # The body of _write_llm_stats has its own try/except
            # that records errors to atexit-error.txt; this is a
            # belt-and-suspenders.
            try:
                rs.log_write(
                    f"SIGTERM rollup write raised "
                    f"{type(e).__name__}: {e}"
                )
            except Exception:
                pass
        # os._exit bypasses the rest of atexit and any stuck
        # threadpool shutdown. The rollup is already on disk.
        os._exit(0)
    try:
        signal.signal(signal.SIGTERM, _sigterm_flush_and_exit)
    except (ValueError, OSError):
        # signal.signal raises ValueError outside the main thread
        # and OSError on some platforms. Best-effort — without the
        # handler, SIGTERM-cancelled runs lose the rollup but keep
        # the .jsonl, which is the whole point of the sidecar.
        pass

    def _dump(filename: str, obj):
        """Write a JSON-serializable object under the run dir.

        Atomic: serialize into a sibling .tmp then rename. SIGTERM /
        SIGKILL mid-write would otherwise leave a truncated JSON on
        disk; the per-parent loader (08_items.json)
        wraps its reads in try/except and recovers, but the
        stage-boundary loaders (`_load_facts_by_topic`,
        `_load_entities`, `_load_insights`, `_load_patterns`) do raw
        `json.load` and would crash a resume on a corrupted half-write
        because `_detect_resume_point` checks file existence only.
        Atomic-rename closes that window."""
        p = out_dir / filename
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, ensure_ascii=False, default=str)
        tmp.replace(p)
        rs.log_write(f"  >> wrote {p}")

    def _dump_jsonl_record(filename: str, obj):
        """Write a single JSON record to a `.jsonl` path on one line,
        with a trailing newline so subsequent reads via `splitlines()`
        treat it as one well-formed line. Atomic via .tmp + rename like
        `_dump`. Used for the per-entity canonical files at
        `04-entities/entities/<canonical_id>.jsonl`, where
        `_dump`'s `indent=2` would emit multi-line JSON and break
        line-oriented readers (Rust `read_run_entity` parses the LAST
        non-empty line; an indented dump's last line is just `}`)."""
        p = out_dir / filename
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(json.dumps(obj, ensure_ascii=False, default=str))
            f.write("\n")
        tmp.replace(p)
        rs.log_write(f"  >> wrote {p}")

    # Early exit for already-complete resume
    if resume_from == "done":
        rs.log_write("Already complete — nothing to resume")
        _emit_cycle_end_once("completed", rs)  # close this cycle's anchor
        rs.mark_run_terminal("completed")
        _progress_out({
            "stage": "done",
            "completed": 0,
            "facts": 0,
            "entities": 0,
            "relations": 0,
            "patterns": 0,
            "insights": 0,
            "actions": 0,
            "output_dir": str(out_dir),
        })
        rs.close_log()
        return

    # Placeholder populated by the resume branch; the fresh path fills
    # it inside the job's stage sequence (jobs/pipeline_job.py).
    all_docs = []

    def _reemit_total(remaining: int):
        """Refine the CURRENT stage's call count: `remaining` is
        what's left from now until end of this stage. Update the
        tracker's stage est_calls = completed_in_stage + remaining,
        then re-emit the pipeline-cumulative total.

        Pre-PR semantic: `_completed + remaining` was emitted as the
        "total" — but `remaining` was per-stage, so the bar denominator
        only ever reached end-of-current-stage and shrank back when
        the next stage updated its estimate. The exact bug surfaced
        as 66/68 (97%) at "Resolving entities" while patterns +
        insights + actions still needed to run.

        Now: tracker accumulates est_calls across all stages, and the
        emitted total is the sum.
        """
        if rs.progress_tracker is None:
            revised = rs.completed + remaining
            rs.emit_total(revised)
            rs.log_write(
                f"Revised estimate: {revised} ({rs.completed} done + "
                f"{remaining} remaining)")
            return
        cur_stage = rs.stage
        cur_model = rs.stage_model_map.get(cur_stage, "?")
        with rs.progress_tracker._lock:
            existing = rs.progress_tracker._stages.get(cur_stage)
            completed_in_stage = existing.completed_calls if existing else 0
        rs.progress_tracker.register_stage(
            cur_stage, cur_model, completed_in_stage + max(0, remaining))
        new_total = rs.progress_tracker.compute_pipeline_total_calls()
        rs.emit_total(new_total)
        rs.log_write(
            f"Revised estimate (stage={cur_stage}): pipeline total "
            f"{new_total}; stage='{cur_stage}' est now "
            f"{completed_in_stage + remaining} "
            f"(completed_in_stage={completed_in_stage}, "
            f"remaining={remaining})")

    from engine.phases.stage_run import StageRunContext

    from engine.env import build_env as _build_env
    # Per-run live-progress hook: rides this run's env onto the shared
    # scheduler threads carrying the RunState (#1043).
    _live_hook = _KernelLiveProgressHook(rs)
    _seam_ctx = StageRunContext(
        run_dir=rs.run_dir, mode=mode, resume_from=resume_from,
        dump=_dump, log_write=rs.log_write, log_stage=rs.log_stage,
        reemit_total=_reemit_total, emit=rs.emit, live_hook=_live_hook,
        emit_total=rs.emit_total, progress_tracker=rs.progress_tracker,
        mark_run_terminal=rs.mark_run_terminal,
        record_embeddings_result=rs.record_embeddings_result,
        # THE env, created by the runner without knowing the job: every
        # known phase and spec registered (build_env is job-agnostic).
        # Carries this run's telemetry state on the KernelTelemetryHook.
        env=_build_env(mode, extra_hooks=[_live_hook],
                       log_state=rs.log_state, run_dir=rs.run_dir,
                       resumed=is_resume),
    )
    _seam_ctx.extras["mode_str"] = mode_str
    _seam_ctx.extras["stage_model_map"] = rs.stage_model_map
    _seam_ctx.extras.update(
        dump_jsonl_record=_dump_jsonl_record,
        set_run_subject_resolution=rs.set_run_subject_resolution,
        set_run_bundle_mode=rs.set_run_bundle_mode,
    )

    if job_type == "ingestion-full":
        # Job-specific hooks live in the job file; the stage sequence
        # below is shared with full-pipeline.
        from engine.jobs.ingestion_full_job_driver import before_pipeline
        before_pipeline(rs.run_dir, paths)

    # The stage sequence is the job's, not the runner's — it lives
    # beside the job (jobs/pipeline_job.py), the same split
    # jobs/ingestion_fast.py has. The runner keeps scaffolding +
    # wind-down.
    from engine.jobs.pipeline_job_driver import PipelineArtifacts, run_pipeline_job
    _on_stage_published = None
    _acquire_start = None
    if job_type == "ingestion-full":
        from engine.jobs.ingestion_full_job import IngestionFullJob
        from engine.jobs.ingestion_full_job_driver import acquire_full_documents
        _job_cls = IngestionFullJob
        # Incremental publish: mirror each completed stage into the vault
        # dir so an open file fills in live (facts → entities → …) rather
        # than only at end-of-run. publish_states carries fast's ingestion
        # marker + republishes the stages-so-far, file-scoped and atomic;
        # idempotent, so safe to call after every stage.
        from engine.jobs.ingestion_full_job_driver import (
            publish_states as _pub_states,
        )

        def _on_stage_published():
            # Mid-job → the stages-new overlay; after_pipeline's
            # completion publish promotes into the canonical `stages`.
            _pub_states(rs.run_dir, final=False)

        # Full reuses the fast job's transcribed docs (no raw re-parse,
        # no vision re-run) — its own input acquisition, not the raw
        # ingest path.
        _acquire_start = lambda: acquire_full_documents(
            _seam_ctx, paths, _pre_estimate)
    else:
        _job_cls = None  # full-pipeline → PipelineJob
        # full-pipeline has no driver hooks, but the consolidation gate counts
        # it as member ingestion work (_INGESTION_KINDS / _FACTS_KINDS), so
        # it needs a ledger row like the others: register at start (RUNNING);
        # mark_run_terminal closes it out (completed/failed/paused).
        from engine import job_ledger as _legacy_ledger
        _legacy_ledger.record_job_start(
            rs.run_dir.name, "full-pipeline", list(paths))
    from engine.job_cancel import RunCancelled
    try:
        _seg = run_pipeline_job(
            _seam_ctx, paths, all_docs, subject, sentiment,
            _pre_estimate, rs.completed, job_cls=_job_cls,
            on_stage_published=_on_stage_published,
            acquire_start=_acquire_start,
        )
    except RunCancelled:
        # Cooperative pause/cancel: the driver aborted the live phase and
        # left the run resumable. Release the slot + close the log, then
        # re-raise so the job host reports a cancelled (not failed) done.
        rs.wind_down_cancelled()
        raise
    if _seg == "extract_empty":
        if job_type == "ingestion-full":
            from engine.jobs.ingestion_full_job_driver import after_pipeline
            after_pipeline(rs.run_dir, ok=True)
        # Close the jsonl cycle NOW: hosted runs share the sidecar
        # process, so the atexit fallback only fires at sidecar death —
        # an open cycle would keep the runs panel's elapsed timer
        # ticking long after this completion.
        _emit_cycle_end_once("completed", rs)
        rs.close_log()
        return
    if _seg == "embed_terminal":
        return
    assert isinstance(_seg, PipelineArtifacts)
    all_docs = _seg.all_docs
    facts_by_topic = _seg.facts_by_topic
    entities_output = _seg.entities_output
    patterns_by_topic = _seg.patterns_by_topic
    insight_output = _seg.insight_output
    action_list = _seg.action_list
    _embed_result = _seg.embed_result
    if _embed_result.calls > 0:
        rs.completed += _embed_result.calls

    total_facts = sum(len(items) for items in facts_by_topic.values())
    total_patterns = sum(len(p) for p in patterns_by_topic.values())
    # insight_output is None when the synthesis tail is off (per-file synthesis
    # disabled — set consolidation owns that layer); mirror the entities_output
    # guard below. patterns_by_topic / action_list already default to {} / [].
    total_insights = ((len(insight_output.cross_domain)
                       + len(insight_output.critical))
                      if insight_output else 0)
    total_actions = len(action_list)

    # No vault writes here — vault export is post-completion, on demand
    # from File ▸ Export Vault (JS `renderVaultFiles` + `export_vault`).

    # Dump per-call token usage, aggregated per stage + overall. Cost
    # (Tinfoil $/1M token rates) is derived downstream.
    from engine.llm_log import get_usage_log, get_call_warnings
    _usage = get_usage_log(state=rs.log_state)
    _warnings_list = get_call_warnings(state=rs.log_state)
    if _warnings_list:
        _cap_count = sum(1 for w in _warnings_list if w["kind"] == "max_tokens")
        _empty_count = sum(1 for w in _warnings_list if w["kind"] == "empty")
        _overflow_count = sum(1 for w in _warnings_list if w["kind"] == "input_overflow")
        _summary = []
        if _cap_count: _summary.append(f"{_cap_count} hit output cap")
        if _empty_count: _summary.append(f"{_empty_count} returned empty")
        if _overflow_count: _summary.append(f"{_overflow_count} input overflowed")
        rs.log_write(
            f"⚠ WARNING: {len(_warnings_list)} LLM call(s) flagged "
            f"({', '.join(_summary)}) — results may be incomplete."
        )
        for w in _warnings_list:
            rs.log_write(
                f"    [{w['stage']}] {w['kind']} — {w['model']} — "
                f"prompt={w['prompt_tokens']}t, completion={w['completion_tokens']}t "
                f"(cap={w['max_tokens']}t){' — ' + w['note'] if w.get('note') else ''}"
            )
        try:
            _progress_out({
                "stage": "warnings",
                "cap_hits": _cap_count,
                "empty_responses": _empty_count,
                "input_overflows": _overflow_count,
            })
        except BrokenPipeError:
            pass
        rs.set_run_warnings({
            "cap_hits": _cap_count,
            "empty_responses": _empty_count,
            "input_overflows": _overflow_count,
        })
    # LLM-cache observability. Counters live in llm_cache; we surface
    # them in run.json so the UI / debug bundles can answer "how much
    # of this run actually hit the prompt cache". Bypass mode is
    # included so runs that explicitly disabled caching are
    # distinguishable from runs that just had no hits.
    from engine.llm_cache import get_cache_stats as _get_cache_stats
    _cache_stats = _get_cache_stats()
    rs.set_run_cache_stats(_cache_stats)
    rs.log_write(
        f"  LLM cache: {_cache_stats['hits']} hit / "
        f"{_cache_stats['misses']} miss "
        f"(stored {_cache_stats['stores']}"
        + (", bypass=on" if _cache_stats.get('bypass') else "")
        + ")"
    )

    # End-of-run rollup side-effects: write llm-stats.txt summary,
    # mirror leaf-aware warnings to in-memory state. The rollup dict
    # itself is no longer cached on disk (issue #189) — consumers
    # derive it on demand via materialize_run_stats(jsonl, config).
    _write_llm_stats(
        out_dir, mode, primary_model=_spec.model(),
        run_started_at_iso=_run_started_at_iso_local,
        run=rs,
    )

    _n_ent = len(entities_output.entities) if entities_output else 0
    _n_rel = len(entities_output.relations) if entities_output else 0
    rs.log_write(f"── DONE: {rs.completed} LLM calls, {total_facts} facts, "
                 f"{_n_ent} entities ({_n_rel} relations), "
                 f"{total_patterns} patterns, {total_insights} insights, "
                 f"{total_actions} actions ──")
    rs.log_write(f"Log: {log_path}")
    if vault_dir is not None:
        rs.log_write(f"Vault: {vault_dir}")

    # End-of-run close: tighten EVERY unfinished stage to its actual
    # completed count, including stages registered but never entered
    # (an early-exit run, or a stage whose work dropped to zero items),
    # whose pre-estimate would otherwise stay in the denominator. Prior
    # stages were closed at every transition (`record_stage_started`),
    # so mid-run behavior is unchanged.
    rs.settle_progress()

    # Close the jsonl cycle at completion, like the fast + consolidation
    # dispatches do. Hosted runs share the sidecar process, so the atexit
    # fallback only fires at sidecar death — possibly hours later; until
    # then the open cycle kept the runs panel's elapsed timer ticking on
    # a completed run (the 4e8x/z57m field finding).
    _emit_cycle_end_once("completed", rs)
    rs.mark_run_terminal("completed")
    if job_type == "ingestion-full":
        from engine.jobs.ingestion_full_job_driver import after_pipeline
        after_pipeline(rs.run_dir, ok=True)

    rs.close_log()

    # Done event. `completed` here is the python wrapper-attempt count
    # — kept for backward compat with shell readers that grep this
    # line, but the UI's `completed` is already at parity with the
    # leaf count via rust derive when status flips to "completed". No
    # `bar_position` in the payload — JSX hard-clamps pct to 100 on
    # status==completed (issue #209).
    _progress_out({
        "stage": "done",
        "completed": rs.completed,
        "facts": total_facts,
        "entities": _n_ent,
        "relations": _n_rel,
        "patterns": total_patterns,
        "insights": total_insights,
        "actions": total_actions,
        "output_dir": str(out_dir),
        "run_name": rs.run_name,
        "eta_seconds": 0.0,
    })


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    # One-shot diagnostic emit: drop the run-diagnostics shareable for an
    # already-terminal run dir, then exit. The Rust cancel-settle path
    # invokes this AFTER the canceled run's sidecar is gone — off the
    # SIGKILL-grace window an in-process emit would race — so a canceled
    # run gets the same content-free debug artifact a completed run does
    # (a cancel is high-signal; the diagnostic is exactly what you want to
    # keep). Handled before the run argparse so the pipeline-only required
    # flags (--subject) don't reject it. Best-effort: the emit helper
    # swallows its own errors and the cancel already succeeded regardless.
    if "--emit-run-diagnostic" in sys.argv:
        idx = sys.argv.index("--emit-run-diagnostic")
        try:
            _emit_shareable_run_marker(Path(sys.argv[idx + 1]))
        except Exception:
            pass
        return

    # One-shot chat-deletion cascade (#1181): drop a deleted conversation's
    # rows (file_id=chat:<cid>) from every set db, then exit. Invoked by the
    # app's convo-delete command AFTER it removes the transcript dir, so a
    # deleted chat leaves no orphan vectors. Handled before the pipeline
    # argparse (whose --subject etc. don't apply). Best-effort + fail-loud
    # count on stdout for the caller's log.
    if "--delete-chat" in sys.argv:
        idx = sys.argv.index("--delete-chat")
        cid = sys.argv[idx + 1] if idx + 1 < len(sys.argv) else ""
        from engine.chat_vault import delete_convo
        removed = delete_convo(cid)
        print(json.dumps({"deleted_chat": cid, "rows_removed": removed}))
        return

    parser = argparse.ArgumentParser()
    parser.add_argument("--paths", nargs="*", default=[])
    # Mode choices are open-ended: core "local" / "tee" plus any
    # extension mode the eval entry point (``testing.eval._eval_runner``)
    # has registered into the mode registry by argparse
    # time. The run() entry validates the resolved Mode against that
    # registry and raises on an unknown string.
    parser.add_argument("--mode", default="local")
    parser.add_argument("--job", default="full-pipeline",
                        choices=list(PIPELINE_JOB_TYPES))
    parser.add_argument("--set", default=None, metavar="SET_ID",
                        help="consolidation target set")
    parser.add_argument("--consolidation-ready", action="store_true",
                        help="print the sets whose consolidation trigger "
                             "fires (JSON), then exit")
    parser.add_argument("--staged-files", action="store_true",
                        help="print the staged files that still need a fast "
                             "ingest as JSON ({\"staged_files\": [...]}), "
                             "then exit (the app fires one run_fast_ingest "
                             "per file for the startup backfill)")
    parser.add_argument("--delete", default=None, metavar="FILE_REF",
                        help="per-file deletion cascade (set-db rows + "
                             "config-sets membership); no run dir")
    parser.add_argument("--replace-prepare", nargs=2, default=None,
                        metavar=("OLD", "NEW"),
                        help="carry the loaded file OLD's last completed "
                             "state into NEW's vault dir as NEW's previous "
                             "version (JSON outcome); the caller then loads "
                             "NEW")
    parser.add_argument("--replacements", action="store_true",
                        help="print the replacements under way (JSON), "
                             "then exit")
    parser.add_argument("--replace-finish", nargs=2, default=None,
                        metavar=("OLD", "NEW"),
                        help="NEW's full job has completed: NEW joins OLD's "
                             "sets and OLD is deleted (JSON outcome). The "
                             "caller cancels OLD's jobs first")
    parser.add_argument("--open-jobs", default=None, metavar="FILE_REF",
                        help="print the ids of a file's in-flight jobs "
                             "(JSON), then exit — the delete flow cancels "
                             "these before the cascade")
    parser.add_argument("--resume-run-dir", default=None,
                        help="Absolute path to an existing run dir to resume "
                             "from its last checkpoint.")
    parser.add_argument("--resume-run-id", default=None,
                        help="Run id (leaf dir name, e.g. "
                             "'2026-04-22T20-48-02Z-f5pf') to resume from. "
                             "Locates the run dir under the job type folders of "
                             "$BASEVAULT_JOBS_ROOT (or ~/.basevault/jobs). Used by the app shell "
                             "for its pause/resume flow. Alternative to "
                             "--resume-run-dir.")
    # Subject + sentiment resolution: CLI flag overrides; otherwise
    # read ~/.basevault/config.json (where the wizard / Settings UI
    # writes them). No env var path — pipeline reads from the two
    # canonical files (dotenv = secrets, config.json = everything
    # else).
    _default_subject = None
    _default_sentiment = _DEFAULT_SENTIMENT
    try:
        import json as _json
        _cfg_path = Path.home() / ".basevault" / "config.json"
        if _cfg_path.exists():
            _cfg = _json.loads(_cfg_path.read_text())
            if isinstance(_cfg, dict):
                _candidate = _cfg.get("subject")
                if isinstance(_candidate, str) and _candidate.strip():
                    _default_subject = _candidate.strip()
                _sent_candidate = _cfg.get("sentiment_bias")
                if (
                    isinstance(_sent_candidate, str)
                    and _sent_candidate.strip() in _VALID_SENTIMENTS
                ):
                    _default_sentiment = _sent_candidate.strip()
    except Exception:
        pass  # config.json unreadable → fall through to argparse required-flag error
    parser.add_argument("--subject", default=_default_subject,
                        required=(_default_subject is None),
                        help="Name of the subject of interest. Required — "
                             "pass the narrator / author's name explicitly so "
                             "subject-discipline prompts anchor on a concrete "
                             "identity. Reads from ~/.basevault/config.json "
                             "`subject` field by default (set via the wizard); "
                             "pass --subject to override.")
    parser.add_argument("--sentiment", default=_default_sentiment,
                        choices=_VALID_SENTIMENTS,
                        help="Tone bias for insights + actions. Default "
                             "neutral. Reads from ~/.basevault/config.json "
                             "`sentiment_bias` field if set. Sentiment "
                             "shifts emphasis and word choice; it never "
                             "overrides source fidelity, the dual "
                             "optimization target (actions), or the kind "
                             "taxonomies.")
    args = parser.parse_args()

    if args.consolidation_ready:
        from engine.jobs.consolidation_job_driver import sets_ready_for_consolidation
        _progress_out({"stage": "consolidation_ready",
                       "ready": sets_ready_for_consolidation()})
        return

    if args.open_jobs:
        from engine import job_ledger as jobs_tracker
        _progress_out({"stage": "open_jobs",
                       "jobs": jobs_tracker.open_jobs_for_file(args.open_jobs)})
        return

    if args.replace_prepare or args.replace_finish:
        from engine import replace as _replace
        try:
            _progress_out(_replace.prepare(*args.replace_prepare)
                          if args.replace_prepare
                          else _replace.finish(*args.replace_finish))
        except _replace.Refused as e:
            _progress_out({"stage": "refused", "reason": str(e), "code": e.code})
        return

    if args.replacements:
        from engine.replace import pending as _pending
        _progress_out({"stage": "done", "replacements": _pending()})
        return

    if args.delete:
        from engine.jobs.ingestion_fast_job_driver import delete_file
        _progress_out(delete_file(args.delete))
        return

    paths = args.paths
    job_type = args.job
    if args.staged_files:
        import json as _json
        import os as _os
        from engine.jobs.ingestion_fast_job_driver import (
            staged_files_needing_ingest,
        )
        # Pure query for the app's startup backfill: print the backlog and
        # exit. The app then fires one run_fast_ingest per file, so there is
        # no batch reconciliation job. Filter to files whose source still
        # exists on disk — a deleted source must not be scheduled for
        # backfill (the batch sweep applied this same existence guard
        # before scheduling).
        pending = [p for p in staged_files_needing_ingest()
                   if _os.path.exists(p)]
        print(_json.dumps({"staged_files": pending}))
        return

    if job_type == "consolidation" and not args.set:
        parser.error("--job consolidation requires --set")
    if (not paths and job_type != "consolidation"
            and not args.resume_run_dir and not args.resume_run_id):
        parser.error("--paths is required unless --resume-run-dir or --resume-run-id is given")

    try:
        run(
            paths, args.mode,
            resume_run_dir=Path(args.resume_run_dir) if args.resume_run_dir else None,
            resume_run_id=args.resume_run_id,
            subject=args.subject,
            sentiment=args.sentiment,
            job_type=job_type,
            set_id=args.set,
        )
    except NoResumableCheckpoint as e:
        # Resume was attempted on a run dir with zero intermediate
        # artifacts. Don't mark the run terminally failed — the user
        # should still be able to click Resume (which will restart the
        # stage from scratch in the same dir). Revert to `paused` with
        # a friendly message so the UI explains what happened.
        # `_current_run_state()` resolves the RunState run() left on
        # this thread's TLS pointer before it raised.
        rs = _current_run_state()
        _log_write(f"No resumable progress: {e}")
        _log_write(_NO_CHECKPOINT_USER_MSG)
        if rs is not None:
            rs.close_log()
        try:
            _mark_run_terminal("paused", error=_NO_CHECKPOINT_USER_MSG)
        except Exception:
            pass
        # Emit a normal stage-progress message rather than 'error' so
        # the Rust shell doesn't surface a red banner. The UI reads
        # run.json.status separately for the paused/failed distinction.
        _progress_out({
            "stage": "paused",
            "message": _NO_CHECKPOINT_USER_MSG,
        })
        sys.exit(0)
    except Exception as e:
        rs = _current_run_state()
        _log_write(f"FATAL: {e}")
        if rs is not None and rs.log_file and not rs.log_file.closed:
            import traceback
            rs.log_file.write(traceback.format_exc())
            rs.close_log()
        try:
            _mark_run_terminal("failed", error=str(e))
        except Exception:
            pass
        if (job_type == "ingestion-full"
                and rs is not None and rs.run_dir is not None):
            from engine.jobs.ingestion_full_job_driver import after_pipeline
            after_pipeline(rs.run_dir, ok=False)
        _progress_out({"stage": "error", "message": str(e)})
        sys.exit(1)


if __name__ == "__main__":
    main()
