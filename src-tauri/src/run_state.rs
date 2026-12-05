use crate::*;

/// Every pipeline run dir under the job type folders of `jobs_root()`
/// (see `PIPELINE_JOB_TYPES`) that has a `config.json`. Returns that
/// file's path (not the dir) so callers that read it directly keep
/// working — `parent()` recovers the run dir when needed.
pub(crate) fn walk_run_configs() -> Vec<PathBuf> {
    all_run_dirs()
        .iter()
        .filter_map(|d| run_state_sidecar(d))
        .collect()
}

/// A run dir's start-of-run snapshot, `config.json`, or `None` when the
/// dir has none (a run killed before it was written is not a run yet).
pub(crate) fn run_state_sidecar(run_dir: &Path) -> Option<PathBuf> {
    let cfg = run_dir.join("config.json");
    cfg.exists().then_some(cfg)
}

/// Find the `config.json` of a given run_id in whichever job type folder
/// holds it.
pub(crate) fn find_run_config(run_id: &str) -> Option<PathBuf> {
    PIPELINE_JOB_TYPES
        .iter()
        .find_map(|t| run_dir_for(t, run_id).and_then(|d| run_state_sidecar(&d)))
}

/// Find the run DIR for a given run_id: the dir holding its `config.json`.
pub(crate) fn find_run_dir(run_id: &str) -> Option<PathBuf> {
    find_run_config(run_id).and_then(|p| p.parent().map(Path::to_path_buf))
}

/// Load the start-of-run snapshot (`config.json`) for a run dir. The
/// returned value carries every field it holds; callers that only want static fields should
/// project down themselves — the read path stays simple.
pub(crate) fn read_run_state(run_dir: &Path) -> Option<serde_json::Value> {
    let sidecar = run_state_sidecar(run_dir)?;
    let text = std::fs::read_to_string(&sidecar).ok()?;
    serde_json::from_str(&text).ok()
}


// ── Run state derivation from llm-calls.jsonl ──────────────────────────────
//
// Status / progress / duration / error all derive from the append-only event log + filesystem
// markers:
//   - cycle_error event → "failed"
//   - cycle_cancelled event → "cancelled"
//   - last-stage marker (`stages/08-embeddings/phase_1_marker.json`) → "completed".
//     Per `vault/os/dev/technical.md` § "Pipeline Stages", this file is the
//     ONLY signal that the entire pipeline finished. cycle_end alone is
//     not sufficient — a SIGTERM-paused run flushes cycle_end via the
//     runner's signal handler, but its filesystem state stops at whatever
//     phase was in flight (issue #206).
//   - paused.flag file in run dir → "paused" (Rust-written runtime marker
//     — pause is a runtime control signal that fires WITHOUT the runner
//     present to emit an event)
//   - cycle_start present, marker missing, runner pid alive → "running"
//   - cycle_start present, marker missing, runner pid not alive → "paused"
//     (covers SIGTERM-paused runs whose paused.flag write may have been
//     blocked by the prior cycle_end-as-completed bug, plus orphans from
//     prior app sessions; both are resumable from the latest phase
//     marker per the spec)
//
// Progress (completed / in_flight / eta_seconds / bar_position):
//   - completed: the latest progress_tick's `completed`. The runner
//     builds each tick's `completed` and `total` from ONE tracker
//     snapshot, so the bar's numerator and denominator are the same
//     ledger at the same instant (the tracker keeps completed < total
//     while a stage is in flight). Fallback when the latest tick has no
//     `completed` (older runs, the preflight tick): the count of
//     successful LEAF `end` events. A leaf is a call_id that no other
//     begin's `retry_of_call_id` points back at — i.e. the terminal
//     attempt of a retry chain — deduped by cache_key. Failed leaves
//     go into `progress.failed`, not `progress.completed` — a chain
//     that exhausted retries is done but didn't produce useful output.
//   - retries: count of intermediate ends — total ends minus leaf ends.
//     Surfaces retry storms (`+N retries` in the UI) without polluting
//     the headline. A 100-end / 42-leaf run reads `42/42 (+58 retries)`
//     instead of hiding the storm or lying with `100/42`.
//   - in_flight_calls: count of PENDING unmatched begins only — a
//     begin without a matching end whose cycle is the latest AND that
//     cycle has not wound down. Begins from a superseded earlier cycle
//     (resume) or any begin once the latest cycle ended (paused /
//     cancelled / errored / completed) are ABORTED, not in flight, and
//     are excluded — counting them showed phantom "N calls in progress"
//     on paused/wound-down runs (issue #581). Mirrors the per-call
//     pending/aborted split in `materialize_calls_*`.
//   - eta_seconds + total + bar_position: read from the latest
//     progress_tick event the runner emits. Drives the elapsed /
//     remaining line in the UI; on single-call stages (insights /
//     actions) where the next event is the call's `end`, the JSX
//     interpolates bar_position via `bar_position_at` so the bar
//     doesn't freeze for the 30-60s the call takes.
//
// Cache: derivation result keyed on jsonl mtime. `list_runs` may be
// called repeatedly across renders; re-walking the jsonl every time
// would scale linearly with the number of runs × calls.

#[derive(Clone, Debug, Default, Serialize)]
pub(crate) struct DerivedProgress {
    pub(crate) stage: Option<String>,
    /// Successful leaves (terminal calls that succeeded). The bar's
    /// numerator. A chain 0001 (timeout) → 0002 (retry, success)
    /// counts as 1. A chain 0001 (timeout) → 0002 (timeout) — both
    /// failed, no retry left — counts as 0 here, +1 in `failed`.
    pub(crate) completed: u64,
    /// Failed terminal leaves (retries exhausted, gave up). These
    /// should NOT count toward the bar's "X / Y completed" because
    /// they didn't produce useful output. Surfaced separately so
    /// the UI can show e.g. "5 done, 2 failed".
    pub(crate) failed: u64,
    /// Non-leaf attempts that were superseded by a retry. Used for
    /// the "+N retries" indicator without conflating them with
    /// productive completion.
    pub(crate) retries: u64,
    pub(crate) in_flight_calls: u64,
    pub(crate) total: Option<u64>,
    pub(crate) eta_seconds: Option<f64>,
    pub(crate) bar_position: Option<f64>,
    /// Wall-clock timestamp of the latest `progress_tick` event (ISO-Z).
    /// Surfaced to the JSX so it can interpolate `bar_position` over
    /// elapsed time between ticks — important on single-call stages
    /// (insights / actions) where the next event is the call's `end`,
    /// which can be 30-60s away. Without interpolation the bar would
    /// freeze at the last tick's value for the duration of the call.
    pub(crate) bar_position_at: Option<String>,
    pub(crate) stage_eta_seconds: Option<f64>,
    pub(crate) elapsed_in_stage: Option<f64>,
}

#[derive(Clone, Debug, Default, Serialize)]
pub(crate) struct DerivedRunState {
    /// One of: running / completed / cancelled / failed / paused / unknown.
    /// "unknown" only when no cycle_start was ever emitted and no
    /// markers landed — usually means the runner started, crashed
    /// before emitting cycle_start, and no marker landed. Caller may
    /// decide to treat as "failed" or hide.
    pub(crate) status: String,
    pub(crate) progress: DerivedProgress,
    /// Wall-clock duration in milliseconds. For terminal runs
    /// (completed/cancelled/failed): cycle_start.ts → terminator.ts.
    /// For running runs as returned by `derive_run_state`: closed-
    /// cycle accumulator extended by `(now - open_cycle_start_ts)`.
    ///
    /// The extension is applied OUTSIDE the cache so the displayed
    /// elapsed ticks between jsonl writes — the cache stores only
    /// the event-derived closed accumulator (mtime-keyed correctly),
    /// and `derive_run_state` re-anchors to `now` on every call.
    /// Cached entries from `derive_run_state_uncached` hold the
    /// closed-only value; the wrapper does the extension.
    pub(crate) duration_ms: Option<u64>,
    /// ISO-Z timestamp of the most-recent cycle_start whose
    /// terminator hasn't landed yet. None on terminal runs. Used by
    /// `derive_run_state` to extend `duration_ms` by `(now - this)`
    /// at call time, outside the mtime-keyed cache. Internal-only —
    /// skipped from the run payload (the frontend reads the
    /// already-extended `duration_ms`).
    #[serde(skip_serializing)]
    pub(crate) open_cycle_start_ts: Option<String>,
    /// jsonl mtime in ISO-8601 — surfaces "when was the last event".
    pub(crate) updated_at: Option<String>,
    /// First non-empty error message from a cycle_error event.
    pub(crate) error: Option<String>,
    /// pid recorded in the latest cycle_start event (if present). Used
    /// by orphan-recovery + delete_run for the kill path.
    pub(crate) pid: Option<u32>,
    /// True when this run's non-running status was caused by the APP
    /// dying (close / crash / host EOF) rather than by the user or by
    /// the pipeline itself. The startup auto-resume pass keys on this:
    /// an involuntary stop re-runs on its own, a user pause / cancel
    /// stays put, and a genuine pipeline failure is never retried.
    ///
    /// For `failed`, derived from an explicit `reason` on the
    /// `cycle_error` payload — never inferred from prose; an absent
    /// reason reads false, so a genuine failure is never retried.
    /// For `paused`, the rule is inverted: every voluntary pause writes
    /// a `paused.flag`, so a flagless paused run (the shape a hard app
    /// crash leaves) reads true, and only a flag that says `user` reads
    /// false. See the assignment in `derive_run_state_uncached`.
    /// Internal-only; the run payload the frontend reads is unchanged.
    #[serde(skip_serializing)]
    pub(crate) involuntary: bool,
    /// Subject-resolution + bundle-mode payloads emitted by the
    /// entities stage as `entities_decision` events. None until the
    /// entities stage finishes. Surfaced into run.run_config by the
    /// list_runs merge so the modal's RunDetails section can render
    /// them on completed AND running runs.
    pub(crate) subject_resolution: Option<serde_json::Value>,
    pub(crate) bundle_mode: Option<bool>,
}

/// Walk a run's `llm-calls.jsonl` + check filesystem markers, producing
/// the derived state record. Pure function — no caching here so
/// callers can decide their own cache key.
pub(crate) fn derive_run_state_uncached(run_dir: &Path) -> DerivedRunState {
    let jsonl = run_dir.join("llm-calls.jsonl");
    let mut state = DerivedRunState::default();

    // jsonl mtime → updated_at. Cheap stat call.
    if let Ok(meta) = std::fs::metadata(&jsonl) {
        if let Ok(modified) = meta.modified() {
            if let Ok(dur) = modified.duration_since(std::time::UNIX_EPOCH) {
                state.updated_at = Some(iso_z_full_at(dur.as_secs()));
            }
        }
    }

    // Parse jsonl. Track begins by call_id so we can compute in_flight,
    // and collect cycle markers.
    let mut cycle_start_ts: Option<String> = None;
    let mut cycle_start_pid: Option<u32> = None;
    // Active-runtime accumulator (#617). Walks (cycle_start, terminator)
    // pairs and sums each pair's duration. `open_cycle_start_ts` is the
    // timestamp of the most-recent cycle_start whose terminator hasn't
    // landed yet; the terminator closes it by adding (ts - open_start)
    // to `accumulated_ms`. While the run is in-flight running, we
    // extend by (now - latest open_start). Pause windows lie OUTSIDE
    // any open cycle, so they're excluded by construction. Orphan
    // cycles (cycle_start without matching terminator, then another
    // cycle_start) drop their runtime — the new cycle_start overwrites
    // open_cycle_start_ts.
    let mut accumulated_ms: i64 = 0;
    let mut open_cycle_start_ts: Option<String> = None;
    let mut cycle_start_stage: Option<String> = None;
    let mut latest_stage_from_begin: Option<String> = None;
    // `completed` of the LATEST progress_tick (None when that tick
    // carries no `completed`) — see the `completed` note above.
    let mut latest_tick_completed: Option<u64> = None;
    let mut cycle_cancelled_ts: Option<String> = None;
    let mut cycle_completed = false;
    let mut cycle_error_ts: Option<String> = None;
    let mut cycle_error_msg: Option<String> = None;
    let mut cycle_error_involuntary = false;
    // call_id → the cycle_seq the begin fired in. Used to split
    // unmatched begins into PENDING (latest cycle, still alive) vs
    // ABORTED (superseded earlier cycle, or latest cycle wound down)
    // for the in_flight count — same discriminant as the per-call
    // materializer (issue #581).
    let mut begins: std::collections::HashMap<String, u64> =
        std::collections::HashMap::new();
    // Running cycle counter. Mirrors `materialize_*`: prefer the
    // cycle_start event's `cycle_seq`; pre-cycle_seq runs / fixtures
    // fall back to a monotonic bump so resume ordering still holds.
    let mut current_cycle_seq: u64 = 0;
    // Set of call_ids that are retry-parents (some other begin's
    // retry_of_call_id pointed to them). The leaf computation at the
    // end of derive_run_state subtracts these from ended_call_ids so
    // a chain like 0001 (failed) → 0002 (retry, success) counts as
    // ONE completed call (the leaf 0002) — not two.
    let mut parents: std::collections::HashSet<String> =
        std::collections::HashSet::new();
    // Every (call_id, is_success, cache_key) tuple with a matching
    // `end` event. Used together with `parents` to compute leaves.
    // Bar's `completed` counts only SUCCESSFUL leaves so a failed
    // terminal timeout doesn't bump the numerator (the user sees
    // X / Y read as "X work units done", not "X attempts ended").
    // `cache_key` is captured so the leaf count can dedupe cross-
    // cycle redos: when cycle 2 redoes cycle 1's already-successful
    // work (same prompt → same cache_key, cached=true), both ends
    // land in the jsonl but they represent ONE unit of pipeline
    // work, not two. Counting both would inflate `completed` past
    // `total` every restart by the size of the prior cycle's
    // successful set.
    let mut ended_call_ids: Vec<(String, bool, Option<String>)> = Vec::new();

    if let Ok(text) = std::fs::read_to_string(&jsonl) {
        for line in text.lines() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let Ok(ev) = serde_json::from_str::<serde_json::Value>(line) else { continue };
            let event = ev.get("event").and_then(|v| v.as_str()).unwrap_or("");
            match event {
                "cycle_start" => {
                    // Latest cycle_start wins (resume = new cycle); track
                    // the freshest pid + ts so orphan recovery targets
                    // the live process, not a defunct one.
                    let ts = ev.get("ts").and_then(|v| v.as_str()).map(String::from);
                    cycle_start_ts = ts.clone();
                    // Open a new accumulator slot. If a previous open_start
                    // was still set (orphan cycle — Python died via SIGKILL
                    // without flushing cycle_end), it's silently dropped:
                    // we have no terminator timestamp so we can't account
                    // for the orphan's runtime.
                    open_cycle_start_ts = ts;
                    if let Some(p) = ev.get("pid").and_then(|v| v.as_u64()) {
                        cycle_start_pid = u32::try_from(p).ok();
                    }
                    cycle_start_stage = Some("init".to_string());
                    if let Some(seq) = ev.get("cycle_seq").and_then(|v| v.as_u64()) {
                        current_cycle_seq = seq;
                    } else {
                        current_cycle_seq = current_cycle_seq.saturating_add(1);
                    }
                    // A new cycle resets terminators — we're in flight again.
                    cycle_completed = false;
                    cycle_cancelled_ts = None;
                    cycle_error_ts = None;
                    cycle_error_msg = None;
                    cycle_error_involuntary = false;
                }
                "cycle_end" => {
                    // A reasoned completion is a first-class terminal
                    // signal: the runner emits reason="completed" at
                    // pipeline-completion exits (post-#206 the ambiguous
                    // atexit-only cycle_end is history for new runs).
                    // Layout-independent, uniform across job types.
                    if ev.get("reason").and_then(|v| v.as_str())
                        == Some("completed")
                    {
                        cycle_completed = true;
                    }
                    let ts = ev.get("ts").and_then(|v| v.as_str()).map(String::from);
                    if let (Some(start), Some(end)) =
                        (open_cycle_start_ts.as_deref(), ts.as_deref())
                    {
                        if let Some(d) = iso_delta_ms(start, end) {
                            accumulated_ms = accumulated_ms.saturating_add(d.max(0));
                        }
                        open_cycle_start_ts = None;
                    }
                }
                "cycle_cancelled" => {
                    let ts = ev.get("ts").and_then(|v| v.as_str()).map(String::from);
                    cycle_cancelled_ts = ts.clone();
                    if let (Some(start), Some(end)) =
                        (open_cycle_start_ts.as_deref(), ts.as_deref())
                    {
                        if let Some(d) = iso_delta_ms(start, end) {
                            accumulated_ms = accumulated_ms.saturating_add(d.max(0));
                        }
                        open_cycle_start_ts = None;
                    }
                }
                "cycle_error" => {
                    let ts = ev.get("ts").and_then(|v| v.as_str()).map(String::from);
                    cycle_error_ts = ts.clone();
                    cycle_error_msg = ev
                        .get("message")
                        .and_then(|v| v.as_str())
                        .map(String::from);
                    // `reason` is written ONLY by the two paths that
                    // settle a run because the app died under it (the
                    // host-EOF orphan sweep, the startup dead-pid
                    // sweep). A pipeline failure carries no reason, so
                    // it can never be mistaken for an interruption.
                    cycle_error_involuntary = ev
                        .get("reason")
                        .and_then(|v| v.as_str())
                        == Some(INVOLUNTARY_REASON);
                    if let (Some(start), Some(end)) =
                        (open_cycle_start_ts.as_deref(), ts.as_deref())
                    {
                        if let Some(d) = iso_delta_ms(start, end) {
                            accumulated_ms = accumulated_ms.saturating_add(d.max(0));
                        }
                        open_cycle_start_ts = None;
                    }
                }
                "entities_decision" => {
                    if let Some(sr) = ev.get("subject_resolution") {
                        if !sr.is_null() {
                            state.subject_resolution = Some(sr.clone());
                        }
                    }
                    if let Some(bm) = ev.get("bundle_mode").and_then(|v| v.as_bool()) {
                        state.bundle_mode = Some(bm);
                    }
                }
                "begin" => {
                    if let Some(cid) = ev.get("call_id").and_then(|v| v.as_str()) {
                        begins.insert(cid.to_string(), current_cycle_seq);
                    }
                    // Track retry parents so the leaf computation
                    // below can subtract them from completed. A
                    // chain like 0001 (timeout) → 0002 (retry of
                    // 0001, succeeds) ends with TWO end events —
                    // but only ONE represents user-visible work
                    // completed (the leaf, 0002). Without this,
                    // failed retries inflate the progress bar's
                    // numerator.
                    if let Some(rof) = ev.get("retry_of_call_id").and_then(|v| v.as_str()) {
                        parents.insert(rof.to_string());
                    }
                    // Begin events carry `stage` for the per-call
                    // by_stage rollup (vision rows bucket under
                    // "vision", chat rows bucket under "extract" /
                    // "patterns" / etc.). They DO NOT drive the
                    // UI's progress-bar stage label — that comes
                    // from progress_tick events only, which emit
                    // runner._stage. Without this carve-out, vision
                    // calls during ingest would flip the UI label
                    // between "Ingesting inputs" and "Transcribing
                    // images" (vision is a sub-component of ingest,
                    // not its own user-visible stage).
                }
                "end" => {
                    if let Some(cid) = ev.get("call_id").and_then(|v| v.as_str()) {
                        begins.remove(cid);
                        let is_success = ev
                            .get("success")
                            .and_then(|v| v.as_bool())
                            .unwrap_or(false);
                        let cache_key = ev
                            .get("cache_key")
                            .and_then(|v| v.as_str())
                            .map(String::from);
                        ended_call_ids.push((cid.to_string(), is_success, cache_key));
                    }
                }
                "progress_tick" => {
                    // Runner emits one per `_emit()` call (LLM-call
                    // boundaries + stage transitions). Latest tick wins;
                    // we surface its progress fields on the derived
                    // record so the runs-list bar advances even on
                    // single-call stages where no begin/end events
                    // arrive between the start and the call's end.
                    if let Some(s) = ev.get("stage").and_then(|v| v.as_str()) {
                        latest_stage_from_begin = Some(s.to_string());
                    }
                    if let Some(t) = ev.get("total").and_then(|v| v.as_u64()) {
                        state.progress.total = Some(t);
                    }
                    latest_tick_completed = ev.get("completed").and_then(|v| v.as_u64());
                    if let Some(b) = ev.get("bar_position").and_then(|v| v.as_f64()) {
                        state.progress.bar_position = Some(b);
                    }
                    if let Some(eta) = ev.get("eta_seconds").and_then(|v| v.as_f64()) {
                        state.progress.eta_seconds = Some(eta);
                    }
                    if let Some(seta) = ev.get("stage_eta_seconds").and_then(|v| v.as_f64()) {
                        state.progress.stage_eta_seconds = Some(seta);
                    }
                    if let Some(eis) = ev.get("elapsed_in_stage").and_then(|v| v.as_f64()) {
                        state.progress.elapsed_in_stage = Some(eis);
                    }
                    if let Some(ts) = ev.get("ts").and_then(|v| v.as_str()) {
                        state.progress.bar_position_at = Some(ts.to_string());
                    }
                }
                _ => {} // counts, future events — ignore
            }
        }
    }

    // Leaves = ended call_ids that aren't retry-parents (terminal
    // attempts in their chain). `completed` counts only SUCCESSFUL
    // leaves — a failed terminal timeout shouldn't bump the bar's
    // numerator. `failed_leaves` counts terminal failures (work the
    // pipeline gave up on, not retried). `retries` counts non-leaf
    // ends (failed attempts that WERE retried).
    //
    // Successful leaves are ALSO deduped by `cache_key`: when cycle 2
    // resumes mid-stage it re-emits begin/end pairs for cycle 1's
    // already-successful calls (the rerun short-circuits via the LLM
    // cache; cached=true on the second end). Two ends with the same
    // cache_key represent ONE pipeline work unit; counting both
    // inflates `completed` past `total` every restart by the size of
    // the prior cycle's successful set, which clamps the bar. Each
    // distinct cache_key counts at most once. Leaves without a
    // cache_key (e.g. older runs that pre-date the field on `end`
    // events) count individually — back-compat.
    let leaves: Vec<&(String, bool, Option<String>)> = ended_call_ids
        .iter()
        .filter(|(cid, _, _)| !parents.contains(cid))
        .collect();
    let mut seen_success_cache_keys: std::collections::HashSet<String> =
        std::collections::HashSet::new();
    let mut successful_leaves: u64 = 0;
    let mut failed_leaves: u64 = 0;
    for (_cid, ok, ck) in leaves.iter() {
        if *ok {
            match ck {
                Some(k) if !k.is_empty() => {
                    if seen_success_cache_keys.insert(k.clone()) {
                        successful_leaves += 1;
                    }
                }
                _ => {
                    successful_leaves += 1;
                }
            }
        } else {
            failed_leaves += 1;
        }
    }
    state.progress.completed = latest_tick_completed.unwrap_or(successful_leaves);
    state.progress.failed = failed_leaves;
    state.progress.retries = (ended_call_ids.len() as u64)
        .saturating_sub(leaves.len() as u64);
    // in_flight_calls is assigned AFTER the status block below — a
    // begin without an end only counts as "in progress" when the run
    // is actually running its latest cycle. On a paused / cancelled /
    // failed / completed run, or for begins stranded by a resume's
    // superseding cycle, the call is ABORTED, not in flight. Counting
    // those produced phantom "N calls in progress" (issue #581).
    state.progress.stage = latest_stage_from_begin.or(cycle_start_stage);
    state.pid = cycle_start_pid;

    // Filesystem marker for paused. Pause is a Rust-driven runtime
    // signal that fires WITHOUT the runner present to emit a jsonl
    // event, so the only place to record it is the filesystem.
    let paused_flag = run_dir.join("paused.flag");

    // Pipeline-complete signal: the last stage's terminal phase marker
    // (per `vault/os/dev/technical.md` § "Pipeline Stages"). Existence
    // of this file is the canonical "the entire pipeline finished" bit.
    // cycle_end ≠ completed: the runner's SIGTERM handler emits cycle_end
    // when a pause flushes the rollup, even though the pipeline didn't
    // reach the terminal stage (issue #206).
    let last_stage_marker =
        embeddings_artifact(run_dir, "phase_1_marker.json");
    let pipeline_complete = cycle_completed || last_stage_marker.exists();

    // Status precedence:
    //   1. cycle_error      → failed     (explicit terminal)
    //   2. cycle_cancelled  → cancelled  (explicit terminal — note this
    //      is the RUN-level status, distinct from the per-call
    //      `aborted` outcome bucket: the run was explicitly
    //      cancelled by the user, while a single call can be
    //      `aborted` in any run that wound down. Don't conflate.)
    //   3. cycle_end reason=completed OR last-stage marker → completed
    //      (harness-emitted terminal signal preferred; marker is the
    //      layout-fallback for runs predating reasoned cycle_end)
    //   4. paused.flag      → paused     (Rust-written runtime control)
    //   5. cycle_start with live runner pid → running
    //   6. cycle_start with dead runner pid → paused
    //      (resume restarts from the latest phase marker)
    //   7. nothing → unknown
    state.status = if cycle_error_ts.is_some() {
        "failed".into()
    } else if cycle_cancelled_ts.is_some() {
        "cancelled".into()
    } else if pipeline_complete {
        "completed".into()
    } else if paused_flag.exists() {
        "paused".into()
    } else if open_cycle_start_ts.is_some() {
        // A cycle is genuinely OPEN — a cycle_start with no matching
        // cycle_end / cancel / error terminator. Only here is a runner
        // actually mid-flight. pid aliveness disambiguates a live runner
        // from one SIGKILLed mid-cycle without flushing a terminator.
        // Missing pid (very old runs that didn't stamp it on cycle_start)
        // defaults to running — the pre-#206 fallback.
        let alive = cycle_start_pid.map(is_pid_alive).unwrap_or(true);
        if alive { "running".into() } else { "paused".into() }
    } else if cycle_start_ts.is_some() {
        // The latest cycle CLOSED (a cycle_end / cancel / error landed)
        // but the run reached neither the completion marker nor a
        // paused.flag. cycle_end fires on clean wind-down AND on pause-
        // SIGTERM, and a still-running pipeline would have opened a NEW
        // cycle — so a closed cycle is provably NOT in flight and must
        // never read "running".
        //
        // The old ladder gated "running" on `cycle_start_ts.is_some()`
        // (which stays Some forever after the first cycle) plus
        // `is_pid_alive(cycle_start_pid)`. That pid probe was defeated by
        // runs driven IN-PROCESS by the long-lived chatbot sidecar: they
        // stamp the sidecar's pid on cycle_start, and the sidecar never
        // exits, so a finished run read "running" indefinitely. Phantom
        // "running" runs kept the UI's `hasActive` live-refresh loop
        // polling at idle, driving the WebKit native-memory climb behind
        // the post-lock greyout (#1115) — and made startup orphan cleanup
        // SIGKILL the still-alive sidecar pid. A wound-down cycle is
        // resumable from the latest phase marker, same as the dead-pid
        // branch above, so treat it as paused.
        "paused".into()
    } else {
        "unknown".into()
    };
    state.error = cycle_error_msg;

    // Was this run stopped BY the app dying? Only the two statuses an
    // interruption can produce can answer yes.
    //
    // "failed" needs an explicit reason from one of the sweeps — a
    // pipeline failure is a real failure and must never be retried.
    //
    // "paused" is the other way round, because pausing is something
    // only a person does: EVERY voluntary pause writes a paused.flag
    // (pause_run → set_run_status → write_paused_flag). So a run that
    // derives paused with NO flag on disk is one nobody asked to stop —
    // the ladder's dead-pid and closed-cycle branches, which is exactly
    // the shape a hard app crash leaves behind (the host pid dies with
    // the app, and no sweep gets to record why). Reading those as
    // "unknown provenance, stay manual" would strand the commonest
    // crash of all. A flag that says "user" is the only paused case
    // that stays put.
    state.involuntary = match state.status.as_str() {
        "failed" => cycle_error_involuntary,
        "paused" => {
            !run_dir.join("paused.flag").exists() || paused_flag_is_involuntary(run_dir)
        }
        _ => false,
    };

    // Pending-only in_flight (issue #581). A non-running run has, by
    // definition, no LLM call executing — every dangling begin is an
    // aborted artifact of the wind-down, so the count is 0. While
    // running, a begin is in flight only if it fired in the latest
    // cycle; begins from an earlier, superseded cycle (resume redid
    // the work) are aborted. This is the same pending-vs-aborted
    // discriminant the per-call materializer applies.
    state.progress.in_flight_calls = if state.status == "running" {
        begins
            .values()
            .filter(|&&seq| seq == current_cycle_seq)
            .count() as u64
    } else {
        0
    };

    // duration_ms: closed-cycle accumulator only. The accumulator
    // holds the sum of all closed (cycle_start, terminator) pairs we
    // walked — purely event-derived and cache-stable. The wallclock
    // extension `(now - open_cycle_start_ts)` lives outside the cache:
    // `derive_run_state` adds it after the mtime-keyed lookup so the
    // displayed elapsed ticks between jsonl writes. Pause windows are
    // not counted — the gap between a terminator and the next
    // cycle_start sits outside any open slot.
    if cycle_start_ts.is_some() {
        state.duration_ms = Some(accumulated_ms.max(0) as u64);
        state.open_cycle_start_ts = open_cycle_start_ts;
    }

    state
}

/// Best-effort ISO-Z delta in milliseconds. Returns None when either
/// stamp is unparseable. Mirrors the Python-side _iso_delta_ms — keeps
/// the formats compatible across the boundary.
pub(crate) fn iso_delta_ms(start: &str, end: &str) -> Option<i64> {
    Some(iso_to_ms(end)? - iso_to_ms(start)?)
}

/// Unix milliseconds for an ISO-Z stamp in either on-disk shape (colons
/// or the filename-safe dashes form). None when unparseable.
pub(crate) fn iso_to_ms(s: &str) -> Option<i64> {
    // Accept "YYYY-MM-DDTHH:MM:SSZ" or with millisecond precision
    // ("YYYY-MM-DDTHH:MM:SS.sssZ"). Also accept the filename-safe
    // dashes form "YYYY-MM-DDTHH-MM-SSZ" that runner.py's `_iso_z()`
    // stamps onto cycle_start / cycle_end / cycle_cancelled /
    // cycle_error events — the same convention as the run-dir name.
    // Both formats coexist on disk; without the dashes branch
    // duration_ms goes missing for every post-#169 run.
    let trimmed = s.trim_end_matches('Z');
    let (date_part, time_part) = trimmed.split_once('T')?;
    let mut date_iter = date_part.split('-');
    let y: i64 = date_iter.next()?.parse().ok()?;
    let mo: i64 = date_iter.next()?.parse().ok()?;
    let d: i64 = date_iter.next()?.parse().ok()?;
    let (hms, frac_ms) = match time_part.split_once('.') {
        Some((h, f)) => {
            // Accept any sub-second precision; pad / truncate to 3 digits.
            let mut s = String::from(f);
            while s.len() < 3 { s.push('0'); }
            let ms: i64 = s[..3].parse().ok()?;
            (h, ms)
        }
        None => (time_part, 0),
    };
    let hms_normalized = hms.replace('-', ":");
    let mut t_iter = hms_normalized.split(':');
    let h: i64 = t_iter.next()?.parse().ok()?;
    let mi: i64 = t_iter.next()?.parse().ok()?;
    let se: i64 = t_iter.next()?.parse().ok()?;
    // Convert to days since epoch via a lazy civil-from-Gregorian
    // calc (Howard Hinnant's chrono algorithm — public domain).
    let yy = if mo <= 2 { y - 1 } else { y };
    let era = if yy >= 0 { yy / 400 } else { (yy - 399) / 400 };
    let yoe = yy - era * 400;
    let doy = (153 * (mo + (if mo > 2 { -3 } else { 9 })) + 2) / 5
        + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146097 + doe - 719468;
    let secs = days * 86_400 + h * 3600 + mi * 60 + se;
    Some(secs * 1000 + frac_ms)
}

// Cache for derive_run_state — keyed on (run_dir, jsonl_mtime). Avoids
// re-walking the jsonl on every list_runs call. The cache is small
// (one entry per known run); runs are evicted when their dir disappears
// is left to natural process churn — a stale entry just yields the
// last-snapshot derived state until eviction.
//
// Cache key carries the jsonl mtime, the paused.flag mtime, AND the
// last-stage marker mtime (each Option, since any of the three may be
// absent). Any write to any of them — runner appending an event, Rust
// writing/clearing paused.flag, runner materializing the stage-5 marker
// on completion — bumps a key component and the next call re-walks.
// Without the paused.flag mtime in the key, a `set_run_status "paused"`
// would be invisible until the next jsonl event landed (which on a
// paused-ergo-dead runner is "never"). Without the marker mtime in the
// key, a stage-5 completion that lands silently (no concurrent jsonl
// write) would not flip the cached "running" → "completed".
pub(crate) type DeriveCacheKey = (
    Option<std::time::SystemTime>,
    Option<std::time::SystemTime>,
    Option<std::time::SystemTime>,
);
pub(crate) static DERIVE_CACHE: std::sync::OnceLock<
    Mutex<std::collections::HashMap<PathBuf, (DeriveCacheKey, DerivedRunState)>>,
> = std::sync::OnceLock::new();

pub(crate) fn derive_cache() -> &'static Mutex<
    std::collections::HashMap<PathBuf, (DeriveCacheKey, DerivedRunState)>,
> {
    DERIVE_CACHE.get_or_init(|| Mutex::new(std::collections::HashMap::new()))
}

/// Cached derivation: walks jsonl + markers only when one of the
/// inputs has changed since the last computation. The cache key is
/// (jsonl mtime, paused.flag mtime, last-stage marker mtime) — any
/// write to any of them re-walks; if none changed, the cached value
/// returns in O(1).
///
/// The cached payload holds the CLOSED-cycle accumulator (event-
/// derived, mtime-stable). After the lookup, the wallclock extension
/// `(now - open_cycle_start_ts)` is added in-place for running runs
/// so the displayed elapsed ticks between jsonl writes. A terminal
/// run has no open anchor and the extension is a no-op.
pub(crate) fn derive_run_state(run_dir: &Path) -> DerivedRunState {
    let jsonl = run_dir.join("llm-calls.jsonl");
    let paused = run_dir.join("paused.flag");
    let last_stage_marker =
        embeddings_artifact(run_dir, "phase_1_marker.json");
    let key: DeriveCacheKey = (
        std::fs::metadata(&jsonl).and_then(|m| m.modified()).ok(),
        std::fs::metadata(&paused).and_then(|m| m.modified()).ok(),
        std::fs::metadata(&last_stage_marker).and_then(|m| m.modified()).ok(),
    );
    let cached_hit = {
        let cache = derive_cache().lock().unwrap();
        cache
            .get(run_dir)
            .filter(|(cached_key, _)| cached_key == &key)
            .map(|(_, cached)| cached.clone())
    };
    let mut state = match cached_hit {
        Some(s) => s,
        None => {
            let fresh = derive_run_state_uncached(run_dir);
            let mut cache = derive_cache().lock().unwrap();
            cache.insert(run_dir.to_path_buf(), (key, fresh.clone()));
            fresh
        }
    };
    extend_open_cycle_to_now(&mut state);
    state
}

/// Add the wallclock extension `(now - open_cycle_start_ts)` to a
/// state pulled from the derive cache. The cache stores only the
/// event-derived closed accumulator (mtime-keyed correctly); the
/// extension lives here so a cache HIT still produces a now-anchored
/// duration on every call. No-op on unparseable timestamps and on any
/// non-running status: a completed run can still carry an open anchor
/// (a hosted run whose cycle_end fallback only fires at sidecar exit),
/// and extending it kept the runs panel's elapsed timer ticking on
/// completed runs.
pub(crate) fn extend_open_cycle_to_now(state: &mut DerivedRunState) {
    if state.status != "running" {
        return;
    }
    if let Some(open_start) = state.open_cycle_start_ts.as_deref() {
        let now_ts = iso_z_full();
        if let Some(d) = iso_delta_ms(open_start, &now_ts) {
            let base = state.duration_ms.unwrap_or(0);
            state.duration_ms = Some(base.saturating_add(d.max(0) as u64));
        }
    }
}

#[cfg(test)]
pub(crate) fn clear_derive_cache_for_tests() {
    let mut cache = derive_cache().lock().unwrap();
    cache.clear();
}

/// In-flight materializer (issue #165): walk `llm-calls.jsonl` and
/// produce a rollup payload close enough in shape to llm-stats.json
/// that the JSX Run Details modal renders meaningfully on a running
/// run. The post-run Python rollup is richer (per-stage statistics
/// distribution, outcome heuristics for blanked/timeout/etc.); the
/// modal refetches as pipeline-progress events fire and eventually
/// picks up the full rollup at end-of-run, so the in-flight version
/// only needs the columns the modal actually displays.
///
/// Returns `Value::Null` when the jsonl is absent or empty.
// reason: the failure-classification chains enumerate one branch per error
// class (mirroring Python `_failure_class_for_label`); same-category branches
// are kept separate on purpose so each class stays individually documented and
// the two sides stay parallel — merging them would obscure that mapping.
#[allow(clippy::if_same_then_else)]
pub(crate) fn materialize_llm_stats_from_jsonl(run_dir: &Path) -> serde_json::Value {
    use serde_json::{json, Value};
    let jsonl = run_dir.join("llm-calls.jsonl");
    let Ok(text) = std::fs::read_to_string(&jsonl) else { return Value::Null };
    if text.trim().is_empty() {
        return Value::Null;
    }

    // ── Per-call collection ────────────────────────────────────────────
    use std::collections::BTreeMap;
    // BTreeMap to preserve first-seen order via separate vec; the map
    // is just for O(1) lookup.
    let mut by_id: BTreeMap<String, serde_json::Map<String, Value>> = BTreeMap::new();
    let mut order: Vec<String> = Vec::new();
    let mut ended_at_iso: Option<String> = None;
    // Walking-state cycle bookkeeping. Each begin stamps the
    // `current_cycle_seq` it fired in onto the call record, so the
    // post-walk classifier can distinguish three states for unmatched
    // begins:
    //   - begin.cycle_seq < latest cycle  → INCOMPLETE
    //     (the call's cycle was superseded by a later cycle_start;
    //     pause-and-resume case — work was redone in the new cycle)
    //   - begin.cycle_seq == latest cycle, latest cycle ended →
    //     INCOMPLETE (run wound down with this call mid-flight)
    //   - begin.cycle_seq == latest cycle, latest cycle alive →
    //     PENDING (the call is still streaming; end is coming)
    // Without per-call cycle_seq, the resume case mis-tagged cycle-1
    // orphans as "pending" once cycle 2 reset ended_at_iso (s9e3).
    let mut current_cycle_seq: u64 = 0;
    // Records missing from the index per the LATEST `embeddings_result`
    // (one per completed embeddings pass; a resume that skips embeddings
    // emits none). Record-level, so it is counted apart from call leaves.
    let mut not_embedded = 0u64;

    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let Ok(ev) = serde_json::from_str::<Value>(line) else { continue };
        let event = ev.get("event").and_then(|v| v.as_str()).unwrap_or("");
        // Cycle markers: track current cycle's seq for begin stamping
        // and the freshest terminator ts for duration anchoring. A
        // new cycle_start RESETS ended_at_iso so cycle 2's in-flight
        // begins don't see cycle 1's terminator and get mis-tagged
        // (mirrors derive_run_state's cycle_start handling).
        match event {
            "cycle_start" => {
                ended_at_iso = None;
                if let Some(seq) = ev.get("cycle_seq").and_then(|v| v.as_u64()) {
                    current_cycle_seq = seq;
                } else {
                    // Pre-cycle_seq runs (or fixtures without it):
                    // increment monotonically so ordering still works.
                    current_cycle_seq = current_cycle_seq.saturating_add(1);
                }
            }
            "cycle_end" | "cycle_cancelled" | "cycle_error" => {
                if let Some(ts) = ev.get("ts").and_then(|v| v.as_str()) {
                    ended_at_iso = Some(ts.to_string());
                }
            }
            "embeddings_result" => {
                not_embedded = ev
                    .get("not_embedded")
                    .and_then(|v| v.as_array())
                    .map_or(0, |a| a.len() as u64);
            }
            _ => {}
        }
        let cid = match ev.get("call_id").and_then(|v| v.as_str()) {
            Some(s) => s.to_string(),
            None => continue,
        };
        match event {
            "begin" => {
                if by_id.contains_key(&cid) {
                    continue; // ignore duplicate begin
                }
                let mut rec = serde_json::Map::new();
                rec.insert("call_id".into(), Value::String(cid.clone()));
                for f in ["stage", "category", "model", "started_at_iso",
                          "template_hash"] {
                    if let Some(v) = ev.get(f) {
                        rec.insert(f.into(), v.clone());
                    } else {
                        rec.insert(f.into(), Value::Null);
                    }
                }
                if let Some(b) = ev.get("budget") {
                    rec.insert("budget".into(), b.clone());
                }
                if let Some(extras) = ev.get("request_extras") {
                    rec.insert("request_extras".into(), extras.clone());
                }
                if let Some(a) = ev.get("attempt") {
                    rec.insert("attempt".into(), a.clone());
                }
                if let Some(r) = ev.get("retry_of_call_id") {
                    rec.insert("retry_of_call_id".into(), r.clone());
                }
                if let Some(d) = ev.get("retry_delay_ms") {
                    rec.insert("retry_delay_ms".into(), d.clone());
                }
                // Defaults that the post-run materializer also writes;
                // keeps the JSX shape uniform between the two paths.
                // `mode` is legacy (filled by Python's _record_usage on
                // wire-success only; null on cache-hit / failure paths).
                // `provider` is the post-fold-in finer-grained backend
                // tag stamped at begin time, so cache-hit + failure
                // paths carry it too.
                rec.insert("mode".into(), Value::Null);
                rec.insert(
                    "provider".into(),
                    ev.get("provider").cloned().unwrap_or(Value::Null),
                );
                rec.insert("duration_ms".into(), Value::Null);
                rec.insert("success".into(), Value::Null);
                rec.insert("error".into(), Value::Null);
                // Issue #225: seed prompt_tokens from the begin-event
                // pre-flight estimate so the live in-flight pane shows
                // a real number for pending requests (not "—") and so
                // wire-cut completions whose end event reports 0 still
                // surface the estimate. Mirrors the Python materializer
                // at runner.py::_materialize_calls_from_jsonl. Pre-this-
                // PR begin events without `prompt_tokens_est` read as
                // Null — same as before.
                if let Some(est) = ev.get("prompt_tokens_est") {
                    rec.insert("prompt_tokens".into(), est.clone());
                } else {
                    rec.insert("prompt_tokens".into(), Value::Null);
                }
                // Set from the end event: whether the provider's count
                // replaced the estimate. Null on logs that predate it.
                rec.insert("prompt_tokens_estimated".into(), Value::Null);
                rec.insert("completion_tokens".into(), Value::Null);
                rec.insert("reasoning_tokens".into(), Value::Null);
                rec.insert("reasoning_tokens_source".into(), Value::Null);
                rec.insert("content_tokens".into(), Value::Null);
                rec.insert("finish_reason".into(), Value::Null);
                rec.insert("ttft_ms".into(), Value::Null);
                rec.insert("ttfr_ms".into(), Value::Null);
                rec.insert("last_token_ms".into(), Value::Null);
                // Pre-call max_tokens reservation: the runner wrapper
                // pre-computes it and stamps the begin event so the
                // in-flight pane shows what the call reserved without
                // waiting for end-of-call. Mirrors the prompt_tokens_est
                // pattern above. Pre-this-PR begin events without
                // `max_tokens_reserved` read as Null — same default as
                // before, end event still fills it in.
                if let Some(mtr) = ev.get("max_tokens_reserved") {
                    rec.insert("max_tokens_reserved".into(), mtr.clone());
                } else {
                    rec.insert("max_tokens_reserved".into(), Value::Null);
                }
                rec.insert("input".into(), Value::Null);
                rec.insert("output".into(), Value::Null);
                rec.insert("aborted".into(), Value::Bool(false));
                // Issue #333: per-call user-skip. Marker-dir scan
                // below stamps `true` for matching call_ids; the
                // outcome classifier then produces "skipped" with
                // priority over both pending and aborted.
                rec.insert("skipped".into(), Value::Bool(false));
                rec.insert("cached".into(), Value::Bool(false));
                // Cycle the begin fired in. Used post-walk to
                // distinguish abandoned cycle-1 begins from live
                // cycle-2 begins after a resume.
                rec.insert(
                    "cycle_seq".into(),
                    Value::Number(current_cycle_seq.into()),
                );
                rec.insert("cache_key".into(), Value::Null);
                rec.insert("parse_error".into(), Value::Bool(false));
                rec.insert("empty_response".into(), Value::Bool(false));
                rec.insert("interrupted".into(), Value::Bool(false));
                by_id.insert(cid.clone(), rec);
                order.push(cid);
            }
            "end" => {
                let Some(rec) = by_id.get_mut(&cid) else { continue };
                // Issue #225: end's prompt_tokens overwrites the begin-
                // time estimate ONLY when truthy. A 0 (wire-cut, usage
                // chunk never arrived) leaves the estimate intact so
                // the per-call detail UI never shows `0 in` for a call
                // that genuinely sent thousands of input tokens.
                // Handled separately from the bulk loop below because
                // its predicate is "not null AND not zero," not just
                // "not null."
                if let Some(v) = ev.get("prompt_tokens") {
                    let truthy = match v {
                        Value::Null => false,
                        Value::Number(n) => n.as_i64().map(|i| i != 0)
                            .or_else(|| n.as_f64().map(|f| f != 0.0))
                            .unwrap_or(false),
                        _ => true,
                    };
                    if truthy {
                        rec.insert("prompt_tokens".into(), v.clone());
                    }
                }
                for f in [
                    "duration_ms", "success", "error",
                    "prompt_tokens_estimated",
                    "completion_tokens",
                    "reasoning_tokens", "reasoning_tokens_source",
                    "content_tokens", "finish_reason",
                    "ttft_ms", "ttfr_ms", "last_token_ms",
                    "max_tokens_reserved",
                    // #963: the kernel's categorized outcome, carried on
                    // the end event. The failure classifier below reads it
                    // as the authoritative load/sizing/other bucket; without
                    // copying it onto the rec a no-exception LOAD collapses
                    // to `failed (other)`.
                    "llm_status",
                ] {
                    if let Some(v) = ev.get(f) {
                        if !v.is_null() {
                            rec.insert(f.into(), v.clone());
                        }
                    }
                }
                if let Some(m) = ev.get("model") {
                    if !m.is_null() {
                        rec.insert("model".into(), m.clone());
                    }
                }
                if let Some(m) = ev.get("mode") {
                    if !m.is_null() {
                        rec.insert("mode".into(), m.clone());
                    }
                }
                if let Some(p) = ev.get("provider") {
                    if !p.is_null() {
                        rec.insert("provider".into(), p.clone());
                    }
                }
                if let Some(c) = ev.get("cached") {
                    if c.as_bool() == Some(true) {
                        rec.insert("cached".into(), Value::Bool(true));
                    }
                }
                if let Some(k) = ev.get("cache_key") {
                    if !k.is_null() {
                        rec.insert("cache_key".into(), k.clone());
                    }
                }
            }
            "counts" => {
                let Some(rec) = by_id.get_mut(&cid) else { continue };
                if let Some(i) = ev.get("input") {
                    if !i.is_null() {
                        rec.insert("input".into(), i.clone());
                    }
                }
                if let Some(o) = ev.get("output") {
                    if !o.is_null() {
                        rec.insert("output".into(), o.clone());
                    }
                }
                if ev.get("parse_error").and_then(|v| v.as_bool()) == Some(true) {
                    rec.insert("parse_error".into(), Value::Bool(true));
                }
                // Issue #225: empty-on-wire flag from counts event.
                if ev.get("empty_response").and_then(|v| v.as_bool()) == Some(true) {
                    rec.insert("empty_response".into(), Value::Bool(true));
                }
                // Issue #232: interrupted-on-wire flag from counts event.
                if ev.get("interrupted").and_then(|v| v.as_bool()) == Some(true) {
                    rec.insert("interrupted".into(), Value::Bool(true));
                }
            }
            "stream_progress" => {
                // One-shot event from `_consume_chat_stream` at the
                // first-token-received moment, carrying TTFT (and TTFR
                // for reasoning models). The `end` event overwrites
                // later (post-finalize ground truth); ordering in the
                // jsonl is begin → stream_progress → end → counts, so
                // the post-end overwrite happens naturally inside the
                // existing `end` branch above.
                //
                // Defensive: every field is `if let Some` — historical
                // logs carried per-chunk token counts on this event,
                // current logs do not, and pre-#237 logs have no
                // stream_progress events at all. All three cases
                // tolerated.
                let Some(rec) = by_id.get_mut(&cid) else { continue };
                if let Some(v) = ev.get("completion_tokens") {
                    if !v.is_null() {
                        rec.insert("completion_tokens".into(), v.clone());
                    }
                }
                if let Some(v) = ev.get("reasoning_tokens") {
                    if !v.is_null() {
                        rec.insert("reasoning_tokens".into(), v.clone());
                    }
                }
                if let Some(v) = ev.get("content_tokens") {
                    if !v.is_null() {
                        rec.insert("content_tokens".into(), v.clone());
                    }
                }
                for f in ["ttft_ms", "ttfr_ms", "last_token_ms"] {
                    if let Some(v) = ev.get(f) {
                        if !v.is_null() {
                            rec.insert(f.into(), v.clone());
                        }
                    }
                }
            }
            "full_io" => {
                // Legacy fallback (issue #195): pre-split runs stored
                // full_io inline in llm-calls.jsonl. Newer runs put
                // them in the sibling llm-payloads.jsonl read below.
                let Some(rec) = by_id.get_mut(&cid) else { continue };
                if let Some(p) = ev.get("full_prompt") {
                    rec.insert("full_prompt".into(), p.clone());
                }
                if let Some(r) = ev.get("full_response") {
                    rec.insert("full_response".into(), r.clone());
                }
            }
            _ => {} // unknown event — skip
        }
    }

    // ── Sibling payload stream (issue #195) ───────────────────────────
    // llm-payloads.jsonl carries the dev-tab full prompt + response
    // records, split out from llm-calls.jsonl so the metadata file
    // stays small. Off-by-default toggle: missing file is the common
    // case. Each record keys on call_id; threads onto the matching
    // already-built record so the Run Details modal sees the prompt
    // + response in expandable sub-sections.
    let payloads = run_dir.join("llm-payloads.jsonl");
    if let Ok(ptext) = std::fs::read_to_string(&payloads) {
        for line in ptext.lines() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let Ok(ev) = serde_json::from_str::<Value>(line) else { continue };
            let cid = match ev.get("call_id").and_then(|v| v.as_str()) {
                Some(s) => s.to_string(),
                None => continue,
            };
            let Some(rec) = by_id.get_mut(&cid) else { continue };
            if let Some(p) = ev.get("full_prompt") {
                rec.insert("full_prompt".into(), p.clone());
            }
            if let Some(r) = ev.get("full_response") {
                rec.insert("full_response".into(), r.clone());
            }
        }
    }

    // Decide how to interpret unmatched begins (begin events without a
    // matching end). Three states, discriminated per-call:
    //
    //   - PENDING: the call's cycle is still alive. begin.cycle_seq ==
    //     latest_cycle_seq AND the latest cycle has no terminator yet.
    //     The end event is coming; render neutral.
    //   - INCOMPLETE (superseded): begin.cycle_seq < latest_cycle_seq.
    //     A later cycle_start fired, so this call's cycle was paused
    //     and the work was redone (or is being redone) in the new
    //     cycle. The call's record is just an aborted artifact of
    //     the previous cycle.
    //   - INCOMPLETE (terminated): begin.cycle_seq == latest_cycle_seq
    //     AND the latest cycle has a terminator (cycle_end /
    //     cycle_cancelled / cycle_error) OR paused.flag is on disk.
    //     The run wound down with this call mid-flight; nothing will
    //     finish it.
    //
    // The reason the run wound down (paused / cancelled / errored)
    // lives on the run-level status, not on the call. From the call's
    // POV "aborted" covers all three of those.
    //
    // s9e3 traced both bugs at this site: pre-#206 the synthetic
    // Cancelled error rendered as "failed"; the cycle_start-resets-
    // ended_at_iso fix then over-corrected to mark cycle-1 orphans as
    // pending until the run completed. Per-call cycle_seq tracking
    // gives both states their own classification.
    let latest_cycle_seq = current_cycle_seq;
    let latest_cycle_ended = ended_at_iso.is_some()
        || run_dir.join("paused.flag").exists();
    let now_iso = iso_z_full();
    let end_anchor = ended_at_iso.as_deref().unwrap_or(&now_iso);

    // Issue #333: per-call user-skip marker scan. Tauri's `skip_call`
    // writes `<run_dir>/skipped_calls/<call_id>` atomically; this
    // pass stamps `skipped=true` on every matching rec and nulls the
    // error payload so the classifier branch below produces "skipped"
    // distinct from any failure bucket. Mirrors Python's same-pass
    // logic in `_materialize_calls_from_jsonl`. Done BEFORE the
    // pending/aborted assignment loop so a skip wins over both
    // (the user signal takes priority over the run-wind-down side
    // effect).
    let skipped_dir = run_dir.join("skipped_calls");
    if let Ok(entries) = std::fs::read_dir(&skipped_dir) {
        for entry in entries.flatten() {
            let cid = entry.file_name().to_string_lossy().to_string();
            if let Some(rec) = by_id.get_mut(&cid) {
                rec.insert("skipped".into(), Value::Bool(true));
                rec.insert("error".into(), Value::Null);
                // If the wrapper finalized the call before the skip
                // landed (rare race), success may be False — leave it
                // so the rec stays internally consistent, but the
                // outcome classifier reads `skipped` and produces
                // "skipped" regardless.
            }
        }
    }
    for cid in &order {
        let Some(rec) = by_id.get_mut(cid) else { continue };
        if rec.get("success").map(|v| v.is_null()).unwrap_or(true) {
            // Always stamp duration_ms from the begin's started_at to
            // the anchor (terminator ts or now) — the modal's per-call
            // table reads this so the user can see how long the call
            // has been waiting / had been waiting before its cycle
            // wound down.
            let started = rec
                .get("started_at_iso")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let dur = iso_delta_ms(started, end_anchor).unwrap_or(0).max(0) as u64;
            rec.insert("duration_ms".into(), Value::Number(dur.into()));
            // Issue #333: if the marker-dir scan already stamped this
            // rec as skipped, the user-skip signal beats the wind-down
            // side effect — skip the aborted/pending assignment.
            let already_skipped = rec
                .get("skipped")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            if !already_skipped {
                let begin_cycle_seq = rec
                    .get("cycle_seq")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(latest_cycle_seq);
                let superseded = begin_cycle_seq < latest_cycle_seq;
                if superseded || latest_cycle_ended {
                    // INCOMPLETE: leave success=null and error=null so
                    // the JSX renders a neutral pill. The call itself
                    // didn't fail — synthesizing an error would lie
                    // about its outcome.
                    rec.insert("aborted".into(), Value::Bool(true));
                } else {
                    // PENDING: call is in the latest cycle and that
                    // cycle is still alive. End event is on its way.
                    rec.insert("pending".into(), Value::Bool(true));
                }
            }
        }
        // Outcome classification — mirrors Python's
        // `runner.py::_classify_outcome` + `_failure_class_for_label`
        // exactly. Live view MUST match the post-rollup label so the
        // user sees the same bucket in the in-flight pane and the
        // end-of-run rollup. Vocabulary follows the retry-policy
        // taxonomy: failure outcomes carry a parenthetical class tag
        // (`(load)` / `(sizing)` / `(other)`); specific names
        // (cap_hit / timeout / parse_error / empty_response /
        // interrupted) replace `failed` but keep the parenthetical.
        //
        // Two Rust-only outcomes (Python's post-run materializer
        // doesn't produce them — by the time it runs every call has
        // finalized):
        //   pending  → live in-flight call.
        //   aborted  → begin landed but end never did and the run
        //              wound down (paused / cancelled / errored /
        //              superseded by resume). Distinct from any
        //              failure bucket — the call itself didn't error.
        let pending = rec.get("pending").and_then(|v| v.as_bool()).unwrap_or(false);
        let aborted = rec
            .get("aborted")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        // Issue #333: skipped flag stamped above by the marker-dir
        // scan. Takes priority over pending AND aborted — a user
        // skip is an explicit human signal, not a wind-down side
        // effect.
        let skipped = rec
            .get("skipped")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let success = rec.get("success").and_then(|v| v.as_bool()).unwrap_or(false);
        let parse_error = rec
            .get("parse_error")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let empty_response = rec
            .get("empty_response")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let interrupted = rec
            .get("interrupted")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let finish_reason = rec
            .get("finish_reason")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let ttft_set = rec
            .get("ttft_ms")
            .map(|v| !v.is_null())
            .unwrap_or(false);

        // Substring-based shape detectors on the error dict — mirror
        // Python's `_is_timeout_error` and the midstream-class set
        // in `_failure_class_for_label`.
        let err_obj = rec.get("error").and_then(|v| v.as_object());
        let err_cls = err_obj
            .and_then(|e| e.get("class"))
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let err_msg = err_obj
            .and_then(|e| e.get("message"))
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let err_cls_lc = err_cls.to_lowercase();
        let err_msg_lc = err_msg.to_lowercase();
        let is_timeout_err = !err_cls.is_empty() && (
            err_cls_lc.contains("timeout")
            || err_msg_lc.contains("timeout")
            || err_msg_lc.contains("timed out")
        );
        // Issue #360: HTTP transport stream-cuts always route to Load,
        // never through the TTFT discriminator. Substring-match on the
        // class name so the qualified `httpx.RemoteProtocolError` shape
        // works. `ConnectTimeout` is included here despite its
        // "timeout" substring overlap because it's a connect-side
        // failure (no tokens ever flowed), not a stream-with-tokens
        // timeout. `ReadTimeout` is NOT in this set — it keeps the
        // TTFT discriminator per the spec's surviving "timeout with
        // tokens" carve-out.
        let is_stream_cut_err = !err_cls.is_empty() && (
            err_cls.contains("RemoteProtocolError")
            || err_cls.contains("ReadError")
            || err_cls.contains("ConnectError")
            || err_cls.contains("ConnectTimeout")
        );

        // TTFT-fraction rule: no tokens → load; tokens with
        // TTFT < 50% of duration → sizing; tokens with TTFT ≥ 50% of
        // duration → load. Missing / nonsensical duration falls back
        // to sizing-when-tokens-flowed. Mirrors Python's
        // `_ttft_fraction_class_for_rec` in runner.py.
        let duration_ms_i = rec
            .get("duration_ms")
            .and_then(|v| v.as_i64())
            .unwrap_or(0);
        let ttft_ms_i = rec.get("ttft_ms").and_then(|v| v.as_i64());
        let ttft_fraction_class: &str = if !ttft_set
            || ttft_ms_i.map(|t| t < 0).unwrap_or(true)
        {
            "load"
        } else if duration_ms_i <= 0 {
            "sizing"
        } else {
            let ttft = ttft_ms_i.unwrap_or(0) as f64;
            let dur = duration_ms_i as f64;
            if dur < ttft {
                "sizing"  // broken measurement; defensive
            } else if ttft < dur * 0.5 {
                "sizing"
            } else {
                "load"
            }
        };

        // failure_class_for_label — single source of truth for the
        // parenthetical strategy tag on failure outcomes. Mirrors
        // Python's `_failure_class_for_label` (load / sizing /
        // other). Sizing-vs-load on tokens-flowed failures uses the
        // TTFT-fraction rule above.
        // The kernel stamps each record with its OWN categorized outcome
        // (`llm_status` == LlmStatus.name), persisted onto the end event
        // (#963). When present it is authoritative: read the load/sizing/
        // other bucket straight off it — mirroring Python
        // `_failure_class_for_label` — instead of re-deriving from the
        // exception class. This is the path that lets a no-exception
        // failure (kernel `from_status`: success=false, error=None — e.g.
        // an injected or real LOAD that never raised) bucket as `load`
        // rather than collapsing to the `other` catch-all at the bottom of
        // the heuristic chain. Pre-kernel archived runs carry no
        // `llm_status` and fall through to the error-shape heuristics below.
        let kernel_status = rec
            .get("llm_status")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let failure_class: &str = if !kernel_status.is_empty() {
            // Mirrors Python `_KERNEL_BUCKET.get(status, "other")`.
            match kernel_status {
                "LOAD" => "load",
                "CAP_HIT" => "sizing",
                "PARSE_ERROR" => "sizing",
                "TIMEOUT_WITH_TOKENS" => "sizing",
                _ => "other",
            }
        } else if err_cls.ends_with("_CapHitResponse") {
            "sizing"
        } else if err_cls.ends_with("_ParseError") {
            "sizing"
        } else if err_cls.ends_with("_EmptyResponse") {
            "load"
        } else if err_cls.ends_with("_InterruptedResponse") {
            // Interrupted is application-level "stream cut with
            // tokens" — same spec category as transport-level
            // RemoteProtocolError; routes to Load unconditionally,
            // no TTFT discriminator.
            "load"
        } else if err_cls.ends_with("_SuccessEmpty") {
            // Parsed-empty: stream completed cleanly, JSON parsed, but
            // the structured output had zero entries. #616 routes
            // through Other for one retry (reasoning forced off if
            // the parent had it on).
            "other"
        } else if err_cls.ends_with("_ErraticResponse") {
            // Compat shim for runs archived before the umbrella
            // exception was split into the three classes above.
            // The kind is recovered from the rec flag / message.
            if parse_error || err_msg.contains("parse_error") {
                "sizing"
            } else if empty_response || err_msg.contains("empty_response") {
                "load"
            } else if interrupted || err_msg.contains("interrupted") {
                "load"
            } else {
                "sizing"  // defensive default
            }
        } else if err_cls.ends_with("_WorkloadNeeded") {
            // Compat shim for runs archived before the sizing-failure
            // synthesis folded into `_CapHitResponse`. Always sizing.
            "sizing"
        } else if is_stream_cut_err {
            // HTTP transport stream-cuts always Load. Listed before
            // the timeout branch because `ConnectTimeout` matches
            // both this set AND `is_timeout_err` via the lowercase-
            // "timeout" substring; ordering first ensures it routes
            // to Load via the stream-cut path instead of the TTFT
            // discriminator.
            "load"
        } else if is_timeout_err {
            ttft_fraction_class
        } else if err_cls.contains("RateLimitError")
            || err_cls.contains("InternalServerError")
            || err_cls.contains("APIConnectionError")
            || err_cls.contains("AttestationFlake")
            || err_cls.contains("TinfoilRouterUnavailable")
            // Bare `builtins.*` network errors are retriable→load in Python's
            // `retry._RETRIABLE_EXC_NAMES`; mirror them here so the live label
            // matches the retry classification instead of falling through to
            // "other". (`builtins.TimeoutError` already routes via the
            // "timeout" substring in `is_timeout_err` above.)
            || err_cls.contains("ConnectionError")
            || err_cls.contains("ConnectionResetError")
            || err_cls.contains("ConnectionAbortedError")
        {
            // Retriable HTTP shapes: 429 / 5xx / network / attestation
            // flake. Plus Tinfoil's ATC-discovery-empty wrap. All
            // load — provider is overloaded.
            "load"
        } else if err_cls.contains("APIStatusError") {
            // Status code isn't on the rec error dict; default to
            // other (non-5xx is the common bubble-up case).
            "other"
        } else {
            "other"
        };

        // Zero-size check (success-path bucketing). Mirrors Python
        // `llm._output_is_zero_size`: the producing stage records its
        // primary entry count as the FIRST integer leaf in `output`;
        // subsequent integers (capacity limits like `total_cap` /
        // `max_actions_cap`, kind tallies) are auxiliary. Summing every
        // integer would inflate the count past zero on stages whose
        // output carries cap fields beside the entry count (insights,
        // actions) and misroute a clean empty result through `success`
        // instead of `success_empty`. Booleans are skipped — serde_json
        // surfaces them via `as_i64()` as None already, but a JSON
        // `true`/`false` is never a primary count. Relies on the
        // `preserve_order` serde_json feature so the first-seen key
        // survives the jsonl round-trip.
        let output_is_zero_size: bool = {
            let out = rec.get("output").and_then(|v| v.as_object());
            let mut zero = false;
            if let Some(o) = out {
                for v in o.values() {
                    if v.is_boolean() {
                        continue;
                    }
                    if let Some(n) = v.as_i64() {
                        zero = n == 0;
                        break;
                    }
                }
            }
            zero
        };
        let has_err = err_obj.is_some();

        let outcome_owned: String = if skipped {
            // Issue #333: explicit user-skip. Priority over pending
            // and aborted — the user signal beats the run-wind-down
            // side effect. The marker-dir scan above also nulled the
            // error payload, so there's nothing to classify here.
            "skipped".to_string()
        } else if pending {
            "pending".to_string()
        } else if aborted {
            // Begin without end on a wound-down run — the call itself
            // didn't error (no error class to classify). Distinct
            // bucket so it doesn't pollute the failure tallies.
            "aborted".to_string()
        } else if kernel_status == "SKIPPED" {
            // A ✕-skipped / cooperatively-cancelled call writes a PROPER
            // end record (success=false, error=none) carrying the kernel's
            // terminal llm_status — distinct from the `skipped`/`aborted`
            // FIELDS above (marker-scan / begin-without-end). Map to the
            // neutral bucket so a pause renders grey, not `failed (other)`.
            // Mirrors Python `_classify_outcome`.
            "skipped".to_string()
        } else if kernel_status == "ABORTED" {
            "aborted".to_string()
        } else if has_err || !success {
            // Specific names take priority over the generic
            // `failed (X)`. Order matches Python:
            //   1. cap_hit (finish_reason=length OR _CapHitResponse)
            //   2. parse_error (rec flag OR err.message marker)
            //   3. empty_response (rec flag OR err.message marker)
            //   4. interrupted (rec flag OR err.message marker)
            //   5. timeout (sizing | load via TTFT-fraction rule)
            //   6. failed (load | sizing | other)
            if err_cls.ends_with("_CapHitResponse")
                || finish_reason == "length"
            {
                "cap_hit (sizing)".to_string()
            } else if parse_error || err_msg.contains("parse_error") {
                "parse_error (sizing)".to_string()
            } else if empty_response
                || err_msg.contains("empty_response")
            {
                "empty_response (load)".to_string()
            } else if interrupted
                || err_msg.contains("interrupted")
            {
                if failure_class == "sizing" {
                    "interrupted (sizing)".to_string()
                } else {
                    "interrupted (load)".to_string()
                }
            } else if err_cls.ends_with("_SuccessEmpty")
                || err_msg.contains("success_empty")
            {
                // Parsed-empty failure shape (#616). Surfaces as the
                // dedicated `success_empty` bucket — never the generic
                // `failed (other)`. Matches Python `_classify_outcome`
                // order: success_empty check sits between interrupted
                // and timeout so the routing reads top-down.
                "success_empty".to_string()
            } else if is_timeout_err {
                if failure_class == "sizing" {
                    "timeout (sizing)".to_string()
                } else {
                    "timeout (load)".to_string()
                }
            } else {
                format!("failed ({})", failure_class)
            }
        } else if finish_reason == "length" {
            // Defensive: cap-hit-on-success can't occur post-refactor
            // (wrapper raises _CapHitResponse), but mirror Python's
            // belt-and-braces.
            "cap_hit (sizing)".to_string()
        } else if parse_error {
            "parse_error (sizing)".to_string()
        } else if empty_response {
            "empty_response (load)".to_string()
        } else if output_is_zero_size || kernel_status == "SUCCESS_EMPTY" {
            // Clean valid empty (`[]` or equivalent). Two ways to reach it:
            //   - `output_is_zero_size`: a non-empty output dict whose
            //     primary (first-integer-leaf) count is 0.
            //   - `kernel_status == "SUCCESS_EMPTY"`: the producing stage
            //     already classified the call as an empty-but-valid result.
            //     Authoritative — some empty shapes (e.g. entities_dedupe's
            //     no-merges `{"merges": []}`) carry no zero integer leaf, so
            //     `output_is_zero_size` alone misses them and they wrongly
            //     rendered as plain `success`.
            // The zero-content-token failure shapes (empty_response /
            // interrupted / parse_error) have their own labels; a parsed
            // empty payload is a legitimate answer regardless of
            // reasoning_tokens spent arriving at it.
            "success_empty".to_string()
        } else {
            "success".to_string()
        };
        rec.insert("outcome".into(), Value::String(outcome_owned));
    }

    // ── Per-stage roll-up ──────────────────────────────────────────────
    // Match the post-run rollup's per_stage shape: the JSX reads
    // calls_total, calls_failed, calls_aborted, calls_cached,
    // outcomes, models_used, duration_ms.median, ttft_ms.median,
    // reasoning_tokens.total.
    let mut per_stage: BTreeMap<String, serde_json::Map<String, Value>> = BTreeMap::new();
    let mut stage_dur: BTreeMap<String, Vec<i64>> = BTreeMap::new();
    let mut stage_ttft: BTreeMap<String, Vec<i64>> = BTreeMap::new();
    let mut stage_rt_sum: BTreeMap<String, i64> = BTreeMap::new();
    let mut stage_models: BTreeMap<String, Vec<String>> = BTreeMap::new();

    // Outcome buckets the per-stage rollup pre-initializes to 0.
    // Mirrors Python's `_outcome_keys` in runner.py exactly so the
    // live in-flight view's per-stage column counts match the
    // end-of-run rollup. `pending` is Rust-only (Python's post-run
    // materializer doesn't produce it). `success_sampled` and
    // `success_reasoning_off` come from the chain-aware re-bucket
    // walk below. Vocabulary follows the retry-policy taxonomy
    // (load / sizing / other parenthetical on every failure outcome).
    let outcome_keys = [
        "success", "pending", "aborted", "skipped", "success_empty",
        "cap_hit (sizing)",
        "timeout (sizing)", "timeout (load)",
        "parse_error (sizing)", "empty_response (load)",
        "interrupted (sizing)", "interrupted (load)",
        "failed (load)", "failed (sizing)", "failed (other)",
        "success_sampled", "success_reasoning_off",
    ];

    // ── Chain-aware re-bucket: success leaves whose chain has any
    // /sample-N call → "sampled". Mirrors Python's
    // _apply_chain_aware_outcomes. Walked AFTER per-record outcome
    // classification (already in `rec.outcome` from the loop above)
    // and BEFORE the per-stage tally below — same order as the
    // Python rollup. A leaf is a record whose call_id isn't in any
    // other record's retry_of_call_id.
    let mut child_of: std::collections::HashSet<String> =
        std::collections::HashSet::new();
    for cid in &order {
        if let Some(rec) = by_id.get(cid) {
            if let Some(rof) = rec
                .get("retry_of_call_id")
                .and_then(|v| v.as_str())
            {
                child_of.insert(rof.to_string());
            }
        }
    }
    // Walk each leaf's chain via retry_of_call_id back to the root.
    // If any record on the path (including the leaf itself) has a
    // category containing "/sample-", re-bucket the leaf's outcome
    // from "success" to "sampled". Defensive seen-set guards
    // against pathological cycles.
    let leaf_ids: Vec<String> = order
        .iter()
        .filter(|cid| !child_of.contains(*cid))
        .cloned()
        .collect();
    for leaf_id in &leaf_ids {
        // Snapshot leaf outcome.
        let cur_outcome = by_id
            .get(leaf_id)
            .and_then(|r| r.get("outcome"))
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        if cur_outcome != "success" {
            continue;
        }
        // Walk ancestors collecting categories. Mirrors Python's
        // `_apply_chain_aware_outcomes`: three sizing-chain paths
        // get re-bucketed when the chain went through one:
        //   • `/sample-N - retry/sizing`     → success_sampled
        //   • `/reasoning-off - retry/sizing` → success_reasoning_off
        //   • `/half-N - retry/sizing` only   → stays clean success
        // sample-N outranks reasoning-off (the bigger caveat —
        // input was reduced, not just compute path).
        let mut had_sample = false;
        let mut had_reasoning_off = false;
        let mut seen: std::collections::HashSet<String> =
            std::collections::HashSet::new();
        let mut cur_id = leaf_id.clone();
        for _ in 0..64 {  // depth cap (defensive)
            if !seen.insert(cur_id.clone()) {
                break;
            }
            if let Some(rec) = by_id.get(&cur_id) {
                if let Some(cat) = rec
                    .get("category")
                    .and_then(|v| v.as_str())
                {
                    if cat.contains("/sample-") {
                        had_sample = true;
                    } else if cat.contains("/reasoning-off") {
                        had_reasoning_off = true;
                    }
                }
                let next = rec
                    .get("retry_of_call_id")
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string());
                match next {
                    Some(p) => cur_id = p,
                    None => break,
                }
            } else {
                break;
            }
        }
        let new_outcome = if had_sample {
            Some("success_sampled")
        } else if had_reasoning_off {
            Some("success_reasoning_off")
        } else {
            None
        };
        if let Some(label) = new_outcome {
            if let Some(rec) = by_id.get_mut(leaf_id) {
                rec.insert(
                    "outcome".into(),
                    Value::String(label.into()),
                );
            }
        }
    }

    let total_calls = order.len();
    let mut total_cached = 0u64;
    let mut total_failed = 0u64;
    let mut total_aborted = 0u64;
    let mut total_pending = 0u64;
    // Issue #333: per-call user-skip counter, surfaced as
    // `totals.skipped` alongside `aborted` / `pending` / `failed`.
    let mut total_skipped = 0u64;

    for cid in &order {
        let Some(rec) = by_id.get(cid) else { continue };
        let stage = rec
            .get("stage")
            .and_then(|v| v.as_str())
            .unwrap_or("unknown")
            .to_string();
        let bucket = per_stage.entry(stage.clone()).or_insert_with(|| {
            let mut m = serde_json::Map::new();
            m.insert("name".into(), Value::String(stage.clone()));
            m.insert("calls_total".into(), Value::Number(0u64.into()));
            m.insert("calls_failed".into(), Value::Number(0u64.into()));
            m.insert("calls_aborted".into(), Value::Number(0u64.into()));
            m.insert("calls_skipped".into(), Value::Number(0u64.into()));
            m.insert("calls_pending".into(), Value::Number(0u64.into()));
            m.insert("calls_cached".into(), Value::Number(0u64.into()));
            let outcomes = serde_json::Map::from_iter(
                outcome_keys.iter().map(|k| {
                    (k.to_string(), Value::Number(0u64.into()))
                }),
            );
            m.insert("outcomes".into(), Value::Object(outcomes));
            m
        });
        let inc = |bucket: &mut serde_json::Map<String, Value>, key: &str| {
            let cur = bucket
                .get(key)
                .and_then(|v| v.as_u64())
                .unwrap_or(0);
            bucket.insert(key.into(), Value::Number((cur + 1).into()));
        };
        inc(bucket, "calls_total");
        let pending = rec.get("pending").and_then(|v| v.as_bool()).unwrap_or(false);
        let aborted = rec
            .get("aborted")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let skipped = rec
            .get("skipped")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let success = rec.get("success").and_then(|v| v.as_bool()).unwrap_or(false);
        let cached = rec.get("cached").and_then(|v| v.as_bool()).unwrap_or(false);
        if skipped {
            // Issue #333: skip wins over every other bucket — the
            // user's explicit ✕ click is the truth about this row.
            inc(bucket, "calls_skipped");
            total_skipped += 1;
        } else if pending {
            inc(bucket, "calls_pending");
            total_pending += 1;
        } else if aborted {
            inc(bucket, "calls_aborted");
            total_aborted += 1;
        } else if !success {
            inc(bucket, "calls_failed");
            total_failed += 1;
        }
        if cached {
            inc(bucket, "calls_cached");
            total_cached += 1;
        }
        // Outcome bucketing — per-stage. Defensive fallback uses the
        // post-#190 generic-other label (same as Python's classifier
        // when the failure-shape discriminator can't pin a more
        // specific bucket). Pre-#190 string was "other_failure" but
        // the new vocabulary is `failed (other)`.
        let outcome = rec
            .get("outcome")
            .and_then(|v| v.as_str())
            .unwrap_or("failed (other)");
        if let Some(ob) = bucket.get_mut("outcomes").and_then(|v| v.as_object_mut()) {
            let cur = ob.get(outcome).and_then(|v| v.as_u64()).unwrap_or(0);
            ob.insert(outcome.into(), Value::Number((cur + 1).into()));
        }
        // Distribution accumulators (medians computed below).
        if let Some(d) = rec.get("duration_ms").and_then(|v| v.as_i64()) {
            stage_dur.entry(stage.clone()).or_default().push(d);
        }
        if let Some(t) = rec.get("ttft_ms").and_then(|v| v.as_i64()) {
            stage_ttft.entry(stage.clone()).or_default().push(t);
        }
        if let Some(r) = rec.get("reasoning_tokens").and_then(|v| v.as_i64()) {
            *stage_rt_sum.entry(stage.clone()).or_insert(0) += r;
        }
        if let Some(m) = rec.get("model").and_then(|v| v.as_str()) {
            let v = stage_models.entry(stage.clone()).or_default();
            if !v.iter().any(|x| x == m) {
                v.push(m.to_string());
            }
        }
    }

    fn median_i64(mut xs: Vec<i64>) -> Option<i64> {
        if xs.is_empty() {
            return None;
        }
        xs.sort_unstable();
        let n = xs.len();
        Some(if n % 2 == 1 {
            xs[n / 2]
        } else {
            (xs[n / 2 - 1] + xs[n / 2]) / 2
        })
    }

    for (stage, bucket) in per_stage.iter_mut() {
        let dur_med = median_i64(stage_dur.remove(stage).unwrap_or_default());
        let ttft_med = median_i64(stage_ttft.remove(stage).unwrap_or_default());
        let rt_total = stage_rt_sum.remove(stage).unwrap_or(0);
        let mut dur_obj = serde_json::Map::new();
        dur_obj.insert(
            "median".into(),
            dur_med.map(|n| Value::Number(n.into())).unwrap_or(Value::Null),
        );
        bucket.insert("duration_ms".into(), Value::Object(dur_obj));
        let mut ttft_obj = serde_json::Map::new();
        ttft_obj.insert(
            "median".into(),
            ttft_med.map(|n| Value::Number(n.into())).unwrap_or(Value::Null),
        );
        bucket.insert("ttft_ms".into(), Value::Object(ttft_obj));
        let mut rt_obj = serde_json::Map::new();
        rt_obj.insert(
            "total".into(),
            if rt_total > 0 {
                Value::Number(rt_total.into())
            } else {
                Value::Null
            },
        );
        bucket.insert("reasoning_tokens".into(), Value::Object(rt_obj));
        let models = stage_models.remove(stage).unwrap_or_default();
        bucket.insert(
            "models_used".into(),
            Value::Array(models.into_iter().map(Value::String).collect()),
        );
    }

    // Issue #105 v3 follow-up: leaf-only warnings rollup, mirrors
    // Python's _merge_run_warnings. The user sees one number on the
    // run-row banner ("X calls flagged"); it MUST be leaf-only or
    // recovered chains inflate the count. Pre-fix the live view
    // showed all-attempts counts during the run and leaf-only after
    // the rollup — exactly the inconsistency the user was angry
    // about. Now both paths produce the same numbers.
    // Vocabulary follows the retry-policy taxonomy — match by
    // prefix so e.g. both `timeout (sizing)` and `timeout (load)`
    // count toward `timeouts`. Mirrors Python's
    // `_leaf_aware_warnings` (`_sum_prefix`).
    let mut leaf_timeouts = 0u64;
    let mut leaf_success_empty = 0u64;
    let mut leaf_parse_errors = 0u64;
    let mut leaf_empty_responses = 0u64;
    let mut leaf_interrupted = 0u64;
    let mut leaf_sampled = 0u64;
    let mut leaf_reasoning_off = 0u64;
    let mut leaf_cap_hits = 0u64;
    let mut leaf_failed = 0u64;
    for leaf_id in &leaf_ids {
        let Some(rec) = by_id.get(leaf_id) else { continue };
        let oc = rec
            .get("outcome")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        if oc.starts_with("timeout") {
            leaf_timeouts += 1;
        } else if oc.starts_with("cap_hit") {
            leaf_cap_hits += 1;
        } else if oc.starts_with("parse_error") {
            leaf_parse_errors += 1;
        } else if oc.starts_with("empty_response") {
            leaf_empty_responses += 1;
        } else if oc.starts_with("interrupted") {
            leaf_interrupted += 1;
        } else if oc.starts_with("failed") {
            leaf_failed += 1;
        } else if oc == "success_empty" {
            leaf_success_empty += 1;
        } else if oc == "success_sampled" {
            leaf_sampled += 1;
        } else if oc == "success_reasoning_off" {
            leaf_reasoning_off += 1;
        }
    }

    let calls_arr: Vec<Value> = order
        .into_iter()
        .map(|cid| Value::Object(by_id.remove(&cid).unwrap()))
        .collect();
    let per_stage_obj: serde_json::Map<String, Value> = per_stage
        .into_iter()
        .map(|(k, v)| (k, Value::Object(v)))
        .collect();

    let mut payload = serde_json::Map::new();
    payload.insert(
        "schema".into(),
        Value::String("llm-stats/v1-inflight".into()),
    );
    payload.insert(
        "in_flight".into(),
        Value::Bool(true),
    );
    payload.insert(
        "totals".into(),
        json!({
            "calls": total_calls,
            // `successful` excludes pending, aborted, AND skipped —
            // none of those resolved cleanly to a success bucket.
            "successful": total_calls.saturating_sub(
                (total_failed + total_aborted + total_pending
                 + total_skipped) as usize),
            "failed": total_failed,
            "aborted": total_aborted,
            "skipped": total_skipped,
            "pending": total_pending,
        }),
    );
    payload.insert("per_stage".into(), Value::Object(per_stage_obj));
    payload.insert("calls".into(), Value::Array(calls_arr));
    payload.insert("totals_cached".into(), Value::Number(total_cached.into()));
    // Warnings block — mirrors the Python rollup's `warnings` field
    // 1:1 (issue #189). All buckets count LEAVES ONLY so chains that
    // recovered via halving don't inflate the badge. The banner UI
    // sums all keys and renders one "X calls flagged" total.
    //
    // input_overflows stays at 0: it's an in-memory `_call_warnings`
    // counter in Python (not persisted to jsonl). The Rust
    // materializer can't recover it; the Python rollup at end-of-run
    // can only because it runs in the same process. Post-#189 even
    // the Python on-demand readers (eval/judge) emit 0 — accepted
    // limitation, see issue #189 for context.
    //
    // empty_responses + interrupted both count from the per-call
    // outcome buckets now, no _call_warnings dependency.
    payload.insert(
        "warnings".into(),
        json!({
            "cap_hits": leaf_cap_hits,
            "empty_responses": leaf_empty_responses,
            "interrupted": leaf_interrupted,
            "input_overflows": 0,
            "timeouts": leaf_timeouts,
            "success_empty": leaf_success_empty,
            "parse_errors": leaf_parse_errors,
            "sampled": leaf_sampled,
            "reasoning_off": leaf_reasoning_off,
            "failed": leaf_failed,
            "not_embedded": not_embedded,
        }),
    );

    Value::Object(payload)
}

// Cache for the on-demand materializer — keyed on jsonl mtime. Reads
// on an unchanged jsonl return the cached payload in O(1); a write
// invalidates by bumping the mtime. Issue #189 — llm-stats.json no
// longer exists on disk, so list_runs / read_run_llm_stats /
// overlay_rollup_warnings_and_cache all funnel through here on every
// call. Without the cache, a 1k-call jsonl gets re-parsed for every
// 500ms list_runs poll.
pub(crate) type MaterializeCacheKey = Option<std::time::SystemTime>;
// Entries are shared (`Arc`): the payload holds every call record of the
// run, and `list_runs` reads only its two rollup summaries for every run
// on every refresh. Handing out a deep copy per run per call made the jobs
// list the dominant cost on a large log history; a hit is now a refcount
// bump, taken and released under the lock with no IO inside it.
pub(crate) type MaterializeCacheMap =
    std::collections::HashMap<PathBuf, (MaterializeCacheKey, std::sync::Arc<serde_json::Value>)>;
pub(crate) static MATERIALIZE_CACHE: std::sync::OnceLock<Mutex<MaterializeCacheMap>> =
    std::sync::OnceLock::new();

pub(crate) fn materialize_cache() -> &'static Mutex<MaterializeCacheMap> {
    MATERIALIZE_CACHE.get_or_init(|| Mutex::new(std::collections::HashMap::new()))
}

/// mtime-cached `materialize_llm_stats_from_jsonl`, shared rather than
/// copied. Invalidates when the jsonl is rewritten or appended to. The
/// jsonl walk on a miss runs outside the lock.
pub(crate) fn materialize_llm_stats_shared(run_dir: &Path) -> std::sync::Arc<serde_json::Value> {
    let jsonl = run_dir.join("llm-calls.jsonl");
    let key: MaterializeCacheKey = std::fs::metadata(&jsonl)
        .and_then(|m| m.modified()).ok();
    {
        let cache = materialize_cache().lock().unwrap();
        if let Some((cached_key, cached)) = cache.get(run_dir) {
            if &key == cached_key {
                return cached.clone();
            }
        }
    }
    let val = std::sync::Arc::new(materialize_llm_stats_from_jsonl(run_dir));
    let replaced = {
        let mut cache = materialize_cache().lock().unwrap();
        cache.insert(run_dir.to_path_buf(), (key, val.clone()))
    };
    // Free a replaced payload (every call record of a run) outside the lock.
    drop(replaced);
    val
}

/// An owned copy of the cached payload, for callers that overlay live
/// state onto it (the per-run stats modal).
pub(crate) fn materialize_llm_stats_cached(run_dir: &Path) -> serde_json::Value {
    (*materialize_llm_stats_shared(run_dir)).clone()
}

/// Drop one run's cached stats (tests). Per path, never the whole cache:
/// tests run in parallel and other tests' entries must stay put.
#[cfg(test)]
pub(crate) fn forget_materialize_cache_for_tests(run_dir: &Path) {
    let mut cache = materialize_cache().lock().unwrap();
    cache.remove(run_dir);
}

// ── Live token overlay ──────────────────────────────────────────────────────
//
// Streaming LLM calls write a one-shot `stream_progress` JSONL event at
// first-token (TTFT marker, durable) and additionally print a
// rate-limited `live_tokens` heartbeat to STDOUT every ~1s per call.
// The heartbeat carries running chars/3 estimates of completion_tokens
// / reasoning_tokens / content_tokens / last_token_ms.
//
// jsonl deliberately doesn't get these heartbeats — they're ephemeral
// "this call is still streaming, here's its current count" signal, not
// part of the durable record. spawn_python_job's stdout reader catches
// each heartbeat into this in-memory map. read_run_llm_stats overlays
// the live state on top of the (jsonl-materialized) in-flight call rec
// so the per-call detail UI shows moving counts between begin and end
// without paying a jsonl write per second per call.
//
// Eviction: per-call eviction does NOT happen on the stdout-event path.
// Python's `finalize_stat_record` writes the `end` event to
// `llm-calls.jsonl` only — there's no corresponding stdout print, so
// the stdout reader never sees an end signal carrying a call_id. The
// correctness guarantee instead comes from `overlay_live_token_state`
// skipping any rec whose `success` is non-null (the materializer sets
// it from the jsonl `end` event), so stale live state for a
// now-terminated call is harmlessly ignored. `clear_live_state_for_run`
// drops the run's whole entry when `spawn_python_job` exits. Net memory
// is O(total LLM calls per run), cleared on run exit — bounded and
// trivial for the call counts the pipeline actually produces.
//
// Cross-session reads (Tauri restart, completed runs viewed days
// later, sweep runs not spawned by this Tauri instance) miss the live
// overlay entirely — the materializer's jsonl walk is the
// authoritative read path for those.
#[derive(Clone, Debug, Default)]
pub(crate) struct LiveTokenState {
    pub(crate) completion_tokens: Option<i64>,
    pub(crate) reasoning_tokens: Option<i64>,
    pub(crate) content_tokens: Option<i64>,
    pub(crate) last_token_ms: Option<i64>,
}

pub(crate) static LIVE_TOKEN_STATE: std::sync::OnceLock<
    Mutex<std::collections::HashMap<String, std::collections::HashMap<String, LiveTokenState>>>,
> = std::sync::OnceLock::new();

pub(crate) fn live_token_state() -> &'static Mutex<
    std::collections::HashMap<String, std::collections::HashMap<String, LiveTokenState>>,
> {
    LIVE_TOKEN_STATE.get_or_init(|| Mutex::new(std::collections::HashMap::new()))
}

/// Apply one stdout event line to the in-memory live state for `run_id`.
/// No-ops on anything that isn't a `live_tokens` heartbeat (the only
/// stdout event carrying a `call_id` today; `progress_tick` lines are
/// stage-scoped, jsonl-only events like `end` / `counts` are not
/// printed to stdout). Returns silently on parse failure; the caller
/// (`spawn_python_job`'s stdout loop) only invokes this after the line
/// has already parsed as a JSON object, so a re-parse failure here is
/// not expected — the guard just keeps the helper independently safe.
/// Non-object / non-JSON stdout never reaches this path: it is skipped
/// before both the overlay update and the pipeline-progress emit.
pub(crate) fn apply_stdout_event_to_live_state(run_id: &str, line: &str) {
    let Ok(ev) = serde_json::from_str::<serde_json::Value>(line) else { return };
    let event = ev.get("event").and_then(|v| v.as_str()).unwrap_or("");
    if event != "live_tokens" {
        return;
    }
    let Some(call_id) = ev.get("call_id").and_then(|v| v.as_str()) else { return };
    let mut map = live_token_state().lock().unwrap();
    let per_run = map.entry(run_id.to_string()).or_default();
    let entry = per_run.entry(call_id.to_string()).or_default();
    if let Some(v) = ev.get("completion_tokens").and_then(|v| v.as_i64()) {
        entry.completion_tokens = Some(v);
    }
    if let Some(v) = ev.get("reasoning_tokens").and_then(|v| v.as_i64()) {
        entry.reasoning_tokens = Some(v);
    }
    if let Some(v) = ev.get("content_tokens").and_then(|v| v.as_i64()) {
        entry.content_tokens = Some(v);
    }
    if let Some(v) = ev.get("last_token_ms").and_then(|v| v.as_i64()) {
        entry.last_token_ms = Some(v);
    }
}

/// Clear all live overlay state for a run. Called when spawn_python_job
/// exits (normal completion / crash / cancel) — the runner is no
/// longer writing, so anything still in the map is by definition
/// stale.
pub(crate) fn clear_live_state_for_run(run_id: &str) {
    let mut map = live_token_state().lock().unwrap();
    map.remove(run_id);
}

/// Mutate `calls` in `materialized` to overlay live state onto
/// in-flight records. A record is "in-flight" when its `success` is
/// null — the materializer's `end` branch sets `success` to the bool
/// from the end event, so null means no end event has landed yet.
///
/// Two overlays:
/// 1. **Token counts** from the in-memory live map (fed by stdout
///    heartbeats during streaming). Visible as moving completion /
///    reasoning / content_tokens in the per-call detail UI.
/// 2. **duration_ms** computed at read-time as
///    `now_iso - started_at_iso`. Server-clock based; no Python
///    needs to send it on heartbeats. Each modal refetch re-derives
///    against the current wall clock, so the per-call elapsed
///    ticks at refetch cadence (which the heartbeat drives at ~1Hz).
///
/// Once the end event lands the materializer writes the canonical
/// duration_ms from the wrapper's `time.time() - started_at`
/// measurement; `success` flips to non-null and this overlay
/// stops touching the rec. Idempotent and cheap.
pub(crate) fn overlay_live_token_state(materialized: &mut serde_json::Value, run_id: &str) {
    let now_iso = iso_z_full();
    let map = live_token_state().lock().unwrap();
    let per_run = map.get(run_id);
    let has_live_tokens = per_run.is_some_and(|r| !r.is_empty());
    let Some(calls) = materialized.get_mut("calls").and_then(|v| v.as_array_mut()) else {
        return;
    };
    for c in calls.iter_mut() {
        // Only overlay in-flight records. Once `success` is set
        // (true/false from end event), the jsonl-derived counts are
        // ground truth and the live overlay is stale.
        let in_flight = c.get("success").is_none_or(|v| v.is_null());
        if !in_flight {
            continue;
        }
        // duration_ms = now - started_at_iso for any in-flight rec
        // with a parseable start timestamp. Runs unconditionally
        // (not gated on the live-token map) so calls in the pre-
        // first-token TTFT phase still tick their elapsed.
        let started = c
            .get("started_at_iso")
            .and_then(|v| v.as_str())
            .map(String::from);
        if let Some(start) = started {
            if let Some(ms) = iso_delta_ms(&start, &now_iso) {
                if ms >= 0 {
                    if let Some(obj) = c.as_object_mut() {
                        obj.insert(
                            "duration_ms".into(),
                            serde_json::Value::from(ms as u64),
                        );
                    }
                }
            }
        }
        // Token-count overlay from the in-memory heartbeat map.
        // Skipped when the run has no live state (cross-session
        // reads, sweep runs, runs Tauri didn't spawn) — the rec
        // keeps the materializer's null fields, which the JSX
        // renders as "—".
        if !has_live_tokens {
            continue;
        }
        let Some(cid) = c.get("call_id").and_then(|v| v.as_str()).map(String::from) else {
            continue;
        };
        let Some(live) = per_run.and_then(|r| r.get(&cid)) else { continue };
        let Some(obj) = c.as_object_mut() else { continue };
        if let Some(v) = live.completion_tokens {
            obj.insert("completion_tokens".into(), serde_json::Value::from(v));
        }
        if let Some(v) = live.reasoning_tokens {
            obj.insert("reasoning_tokens".into(), serde_json::Value::from(v));
        }
        if let Some(v) = live.content_tokens {
            obj.insert("content_tokens".into(), serde_json::Value::from(v));
        }
        if let Some(v) = live.last_token_ms {
            obj.insert("last_token_ms".into(), serde_json::Value::from(v));
        }
    }
}


/// Append one cycle event to a run's `llm-calls.jsonl`. Mirrors the
/// Python emitter shape (`{"event": ..., "ts": ..., "schema": "llm-calls/v1", ...}`)
/// so consumers don't need to fork on origin. Used by Rust-side
/// terminate flows (cancel / delete) — pause writes a marker file
/// instead since the runner is already dead.
///
/// Best-effort: a write failure is logged but doesn't propagate. The
/// derivation still works as a no-op for runs whose jsonl has the
/// natural cycle_end (completed) or whose pid is dead (orphan
/// cleanup).
pub(crate) fn append_cycle_event_to_jsonl(
    run_dir: &Path,
    event: &str,
    extras: serde_json::Map<String, serde_json::Value>,
) {
    let jsonl = run_dir.join("llm-calls.jsonl");
    // Don't create the jsonl if the runner never wrote one: a run with
    // no calls log has no cycle for the event to close.
    if !jsonl.exists() {
        return;
    }
    let mut payload = serde_json::Map::new();
    payload.insert("event".into(), serde_json::Value::String(event.to_string()));
    payload.insert("ts".into(), serde_json::Value::String(iso_z_full()));
    for (k, v) in extras {
        payload.insert(k, v);
    }
    payload.insert(
        "schema".into(),
        serde_json::Value::String("llm-calls/v1".into()),
    );
    let line = serde_json::to_string(&serde_json::Value::Object(payload))
        .unwrap_or_else(|_| "{}".into());
    use std::io::Write;
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .create(false)
        .append(true)
        .open(&jsonl)
    {
        if let Err(e) = writeln!(f, "{}", line) {
            warn!(
                "append_cycle_event_to_jsonl: write failed for {}: {}",
                jsonl.display(),
                e
            );
        }
    } else {
        warn!(
            "append_cycle_event_to_jsonl: could not open {} for append",
            jsonl.display()
        );
    }
}

/// Terminal statuses are sticky — once set they can't be demoted to a
/// non-terminal one. Protects against the race:
///   pipeline naturally finishes → writes "completed"
///   user clicks pause 10ms later → would flip to "paused"
///   user clicks resume → runner detects everything done, flips to
///       "completed" again. User perceives this as "paused then
///       unpaused on its own."
pub(crate) fn is_terminal_status(s: &str) -> bool {
    matches!(s, "completed" | "failed" | "cancelled")
}

/// Record a Rust-driven status change for a run, with two complementary
/// mechanisms:
///
///   - "paused": writes `paused.flag` in the run dir (a runtime control
///     marker — pause fires WITHOUT the runner present to emit a jsonl
///     event, so a marker file is the only place to record it).
///   - "cancelled": appends a `cycle_cancelled` event to llm-calls.jsonl.
///   - "failed":    appends a `cycle_error` event to llm-calls.jsonl
///     (with the optional error message in the event payload).
///   - "running" / other: noop (only the runner emits cycle_start, and
///     resume re-runs the runner which handles it).
///
/// Sticky-terminal rule still applies: a request to demote a derived
/// terminal status (completed / failed / cancelled) is silently
/// ignored. Implementation reads the derived status first.
///
/// This is the VOLUNTARY entry point — the status is the user's doing
/// or the pipeline's own. Paths that settle a run because the app died
/// under it call `set_run_status_involuntary` instead, which stamps the
/// marker the startup auto-resume pass keys on.
pub(crate) fn set_run_status(
    run_id: &str,
    status: &str,
    error: Option<String>,
) -> Result<(), String> {
    set_run_status_inner(run_id, status, error, false)
}

/// `set_run_status` for the paths that settle a run because the APP
/// died under it — the app-exit sweep, the host-EOF orphan sweep, the
/// startup dead-pid sweep. Identical except that the written marker
/// carries `reason: "interrupted"`, which is what makes the run
/// eligible for startup auto-resume.
pub(crate) fn set_run_status_involuntary(
    run_id: &str,
    status: &str,
    error: Option<String>,
) -> Result<(), String> {
    set_run_status_inner(run_id, status, error, true)
}

fn set_run_status_inner(
    run_id: &str,
    status: &str,
    error: Option<String>,
    involuntary: bool,
) -> Result<(), String> {
    let run_dir = find_run_dir(run_id)
        .ok_or_else(|| format!("run dir not found for run_id {}", run_id))?;

    // Sticky-terminal: read derived status; refuse to demote.
    let derived = derive_run_state(&run_dir);
    if is_terminal_status(&derived.status) && !is_terminal_status(status) {
        info!(
            "set_run_status: run={} keeping terminal {} (ignoring incoming {})",
            run_id, derived.status, status
        );
        return Ok(());
    }
    info!(
        "set_run_status: run={} {} → {}",
        run_id, derived.status, status
    );

    match status {
        "paused" => write_paused_flag(&run_dir, involuntary, error.as_deref()),
        "cancelled" => {
            // Clear any stale paused.flag — a cancel after pause is a
            // newer terminal that supersedes the marker.
            let _ = std::fs::remove_file(run_dir.join("paused.flag"));
            let mut extras = serde_json::Map::new();
            extras.insert("reason".into(), serde_json::Value::String("user".into()));
            if let Some(e) = error {
                extras.insert("message".into(), serde_json::Value::String(e));
            }
            append_cycle_event_to_jsonl(&run_dir, "cycle_cancelled", extras);
            Ok(())
        }
        "failed" => {
            let _ = std::fs::remove_file(run_dir.join("paused.flag"));
            let mut extras = serde_json::Map::new();
            if let Some(e) = error {
                extras.insert("message".into(), serde_json::Value::String(e));
            }
            if involuntary {
                extras.insert(
                    "reason".into(),
                    serde_json::Value::String(INVOLUNTARY_REASON.into()),
                );
            }
            append_cycle_event_to_jsonl(&run_dir, "cycle_error", extras);
            Ok(())
        }
        "completed" => {
            // A natural completion comes from the runner emitting
            // cycle_end; Rust shouldn't synthesize one. Treat as no-op.
            Ok(())
        }
        "running" => {
            // Only the runner emits cycle_start. Clearing paused.flag
            // here lets resume_run flip the derived status without
            // racing the runner's first jsonl write.
            let _ = std::fs::remove_file(run_dir.join("paused.flag"));
            Ok(())
        }
        other => {
            warn!("set_run_status: unknown status {:?} for run {} — ignoring", other, run_id);
            Ok(())
        }
    }
}

/// The `reason` value both involuntary writers stamp — on the
/// `paused.flag` body (app-close) and on the `cycle_error` payload
/// (crash / host EOF). Its PRESENCE is the whole signal; the prose
/// alongside it is for humans reading a run dir, never for code.
pub(crate) const INVOLUNTARY_REASON: &str = "interrupted";

/// Did this run's `paused.flag` record an INVOLUNTARY pause (the app
/// closed under it) rather than a user pause?
///
/// Body format is `{"reason": "...", "message": "..."}`. Legacy bodies
/// are plain prose, so they're matched against the exact sentences the
/// two app-close writers used before this was structured — that keeps
/// runs already paused on disk resumable instead of stranding them.
/// Anything else (including `pause_run`'s bare "paused") reads false.
pub(crate) fn paused_flag_is_involuntary(run_dir: &Path) -> bool {
    let Ok(body) = std::fs::read_to_string(run_dir.join("paused.flag")) else {
        return false;
    };
    if let Ok(v) = serde_json::from_str::<serde_json::Value>(&body) {
        return v.get("reason").and_then(|r| r.as_str()) == Some(INVOLUNTARY_REASON);
    }
    // Legacy prose. Both pre-structure app-close writers led with the
    // same clause; `pause_run` wrote a bare "paused".
    body.contains("because the app was closed")
}

/// Write `paused.flag` in the run dir to record a paused state. Atomic
/// via tmp+rename so a SIGKILL mid-write can't leave a torn file.
///
/// `involuntary` distinguishes the app dying under a run (auto-resumable
/// on the next launch) from the user pausing it (stays put until they
/// say otherwise) — the two are indistinguishable at the call site
/// otherwise, since both settle to the same "paused" status. The
/// optional message is human-facing post-mortem prose only.
pub(crate) fn write_paused_flag(
    run_dir: &Path,
    involuntary: bool,
    message: Option<&str>,
) -> Result<(), String> {
    let p = run_dir.join("paused.flag");
    let tmp = run_dir.join("paused.flag.tmp");
    let body = serde_json::json!({
        "reason": if involuntary { INVOLUNTARY_REASON } else { "user" },
        "message": message.unwrap_or("paused"),
    })
    .to_string()
        + "\n";
    std::fs::write(&tmp, body)
        .map_err(|e| format!("write tmp paused.flag: {}", e))?;
    std::fs::rename(&tmp, &p)
        .map_err(|e| format!("rename paused.flag: {}", e))?;
    // Touching the jsonl bumps its mtime so the derive-cache invalidates
    // — without this, list_runs would keep reporting the prior derived
    // status until the next jsonl event lands. Best-effort: a stat
    // failure means the run never had a jsonl; the derived status will
    // still pick up paused via the marker check.
    let jsonl = run_dir.join("llm-calls.jsonl");
    if jsonl.exists() {
        // Open + close with append flag bumps mtime atomically without
        // changing content. Alternatively `filetime::set_file_mtime`
        // would be cleaner but adds a dep.
        if let Ok(f) = std::fs::OpenOptions::new().append(true).open(&jsonl) {
            // Write zero bytes — touches the inode but not the file body.
            let _ = f.sync_data();
        }
    }
    Ok(())
}

/// kill(pid, 0) — no-op signal that tests whether the process exists and
/// we have permission to signal it. Returns 0 if alive, -1 otherwise.
/// Not 100% race-free (PID reuse after a process dies can report alive
/// for an unrelated process), but good enough for "is our former child
/// still around" checks at startup.
pub(crate) fn is_pid_alive(pid: u32) -> bool {
    // SAFETY: kill with signal 0 is a pure probe — doesn't modify any
    // process state, just returns an errno.
    let rc = unsafe { libc::kill(pid as libc::pid_t, 0) };
    rc == 0
}

/// On startup, any run still in "running" status from a prior app
/// session needs attention. Status is derived from llm-calls.jsonl
/// (cycle_start without a terminator) — pid comes from the cycle_start
/// event payload.
///
/// - If that pid is STILL ALIVE (the app crashed/quit without killing
///   its children, and launchd reparented them), SIGKILL it and mark
///   the run "paused" (filesystem marker). Survivors were the cause
///   of multiple simultaneous Private-Cloud runs after app restart.
/// - If the pid is dead (or wasn't recorded), mark "failed". No resume possible; the
///   checkpoint on disk is what it is.
///
/// Runs with already-terminal status (completed / failed / cancelled /
/// paused) are left alone. "paused" specifically is fine to persist
/// across restarts — that's the whole point of pause.
///
/// `app` is `Some` in production so each recovered orphan drops a run-
/// diagnostics shareable (a crash is a wind-down worth a diagnostic);
/// unit tests pass `None` to skip the spawn.
///
/// `launched_at` is when this app process started. The sweep runs on a
/// background thread so the window doesn't wait for a walk over every
/// past run, which means this launch's own processes (the engine host,
/// jobs it starts) can already be live while the sweep walks. So it
/// only considers the app's own runs, skips any whose open cycle began
/// at or after the launch, and signals a live recorded pid only when
/// [`process_origin`] affirmatively proves it is the run's orphaned
/// runner; a pid
/// provably reused since the cycle began is settled without a signal,
/// and anything unproven is left untouched.
/// Returns how many runs it settled.
pub(crate) fn cleanup_orphaned_runs(
    app: Option<&tauri::AppHandle>,
    launched_at: std::time::SystemTime,
) -> usize {
    let launch_ms = launched_at
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0);
    let mut settled = 0;
    for sidecar in walk_run_configs() {
        let Some(run_dir) = sidecar.parent() else { continue };
        // Status comes from the derived state walk (jsonl + markers),
        // the single source of truth.
        let derived = derive_run_state(run_dir);
        if derived.status != "running" {
            continue;
        }
        // Only the app's own runs: eval and CLI runs belong to other
        // processes that may still be working.
        let is_app_run = read_run_state(run_dir)
            .and_then(|v| v.get("agent").and_then(|a| a.as_str()).map(|a| a == "app"))
            .unwrap_or(false);
        if !is_app_run {
            continue;
        }
        // A cycle that began at or after this launch is this launch's.
        let started_this_launch = derived
            .open_cycle_start_ts
            .as_deref()
            .and_then(iso_to_ms)
            .is_some_and(|ms| ms >= launch_ms);
        if started_this_launch {
            continue;
        }
        // pid: from the cycle_start event payload.
        let pid = derived.pid;

        const PAUSED_BY_CLOSE: &str =
            "paused because the app was closed while this run was active — resume to continue";
        let (new_status, new_error) = match pid {
            // The recorded pid is alive. Liveness alone doesn't prove it
            // is this run's runner: the sweep runs while this launch's own
            // processes (the engine host) start, and pids get reused.
            Some(pid) if is_pid_alive(pid) => match process_origin(
                pid,
                launched_at,
                derived.open_cycle_start_ts.as_deref().and_then(iso_to_ms),
            ) {
                ProcessOrigin::OrphanedRunner => {
                    // Surviving orphan. Kill it so it can't keep chewing
                    // through LLM credits or collide with a fresh run in
                    // the same mode.
                    unsafe { libc::kill(pid as libc::pid_t, libc::SIGKILL) };
                    info!(
                        "cleanup_orphaned_runs: SIGKILL pid={} orphan for {}",
                        pid,
                        run_dir.display()
                    );
                    ("paused", PAUSED_BY_CLOSE)
                }
                ProcessOrigin::Reused => {
                    // The pid belongs to a process that started after
                    // this run's cycle began: not its runner, which is
                    // gone. Settle the run, never signal the process.
                    info!(
                        "cleanup_orphaned_runs: pid={} is not this run's runner; pausing {} without signalling",
                        pid,
                        run_dir.display()
                    );
                    ("paused", PAUSED_BY_CLOSE)
                }
                ProcessOrigin::Unproven => {
                    // Possibly live and someone's: this launch's own
                    // processes, the runner still attached to a running
                    // app, or anything unreadable. Leave the run alone.
                    continue;
                }
            },
            _ => {
                info!(
                    "cleanup_orphaned_runs: marking {} failed (process not alive)",
                    run_dir.display()
                );
                ("failed", "app restarted while run was active")
            }
        };

        settled += 1;

        // Derivation reads cycle terminators from the jsonl. Surface the
        // orphan-recovery decision the way derivation will see it on the
        // next walk:
        //   "paused"  → write paused.flag (runtime control marker)
        //   "failed"  → append cycle_error to jsonl
        match new_status {
            // Both arms are involuntary by construction — this sweep only
            // ever fires for runs whose app died under them, so each
            // marker carries the reason that makes the run eligible for
            // startup auto-resume.
            "paused" => {
                let _ = write_paused_flag(run_dir, true, Some(new_error));
            }
            "failed" => {
                let mut extras = serde_json::Map::new();
                extras.insert(
                    "message".into(),
                    serde_json::Value::String(new_error.to_string()),
                );
                extras.insert(
                    "reason".into(),
                    serde_json::Value::String(INVOLUNTARY_REASON.into()),
                );
                append_cycle_event_to_jsonl(run_dir, "cycle_error", extras);
            }
            _ => {}
        }
        // Bust the derive-cache for this run so the next list_runs
        // walk picks up the freshly-appended event without having to
        // wait for an mtime tick (jsonl append IS a write so mtime
        // bumps, but a paused.flag write — which doesn't touch the
        // jsonl — would otherwise rely on the marker-mtime entry in
        // the cache key. Belt-and-braces invalidation is cheap.)
        derive_cache().lock().unwrap().remove(run_dir);

        // Orphan recovery is a wind-down (the run ended when the app
        // died) — drop the run-diagnostics shareable so a crashed run is
        // still debuggable. Skipped in unit tests, which pass `None`.
        if let Some(app) = app {
            if let Some(rid) = run_dir.file_name().and_then(|n| n.to_str()) {
                spawn_run_diagnostic_emit(app, rid);
            }
        }
    }
    settled
}

/// What a live pid recorded by an open run is.
#[derive(Debug, PartialEq)]
pub(crate) enum ProcessOrigin {
    /// Affirmatively the run's orphaned runner: it is an engine process,
    /// it provably started before the run's cycle began, and it has been
    /// reparented to init/launchd (pid 1) because its app is gone.
    OrphanedRunner,
    /// Provably not the run's runner: it started after the run's cycle
    /// began (a reused pid). The runner itself is gone.
    Reused,
    /// Anything not affirmatively one of the above — a live parent of any
    /// kind, unreadable process info, start times too close to call, a
    /// run with no cycle stamp. Never signalled.
    Unproven,
}

/// Classify a live pid recorded by an open run, from affirmative evidence
/// only. Process ages come from `ps` elapsed time in whole seconds and
/// cycle stamps have whole-second precision, so both start-time verdicts
/// need a full second of margin; anything closer is `Unproven`. Orphaning
/// is proven only by the parent being pid 1 (where a dead parent's
/// children go on macOS, and on Linux without a subreaper); any other
/// parent, recognised or not, is treated as possibly a live app.
pub(crate) fn process_origin(
    pid: u32,
    launched_at: std::time::SystemTime,
    cycle_start_ms: Option<i64>,
) -> ProcessOrigin {
    let ms = |t: std::time::SystemTime| {
        t.duration_since(std::time::UNIX_EPOCH).map(|d| d.as_millis() as i64).unwrap_or(0)
    };
    let (Some(cycle_ms), Some((age, ppid, command))) = (cycle_start_ms, ps_age_ppid_command(pid))
    else {
        return ProcessOrigin::Unproven;
    };
    classify_process(age, ppid, &command, ms(std::time::SystemTime::now()), ms(launched_at), cycle_ms)
}

/// The decision itself, on already-read process facts (all times in Unix
/// milliseconds; `age_s` is `ps` elapsed time in whole seconds).
pub(crate) fn classify_process(
    age_s: u64,
    ppid: u32,
    command: &str,
    now_ms: i64,
    launch_ms: i64,
    cycle_ms: i64,
) -> ProcessOrigin {
    // The process started in (now - age - 1 s, now - age]; the cycle
    // began in [cycle_ms, cycle_ms + 1 s).
    let latest_start = now_ms - age_s as i64 * 1000;
    let earliest_start = latest_start - 1000;
    if earliest_start >= cycle_ms + 1000 {
        return ProcessOrigin::Reused;
    }
    let before_cycle = latest_start + 1000 <= cycle_ms;
    let before_launch = latest_start + 1000 <= launch_ms;
    let engine = ["engine.host", "engine.runner", "engine/runner.py", "engine/host.py"]
        .iter()
        .any(|m| command.contains(m));
    if before_cycle && before_launch && engine && ppid == 1 {
        ProcessOrigin::OrphanedRunner
    } else {
        ProcessOrigin::Unproven
    }
}

/// `ps` elapsed seconds, parent pid and command line of a live pid.
fn ps_age_ppid_command(pid: u32) -> Option<(u64, u32, String)> {
    let out = std::process::Command::new("ps")
        .args(["-o", "etime=,ppid=,command=", "-p", &pid.to_string()])
        .output()
        .ok()?;
    let text = String::from_utf8_lossy(&out.stdout);
    // Columns are padded with runs of spaces: split off one field at a time.
    let (etime, rest) = text.trim().split_once(char::is_whitespace)?;
    let rest = rest.trim_start();
    let (ppid, command) = rest.split_once(char::is_whitespace).unwrap_or((rest, ""));
    Some((parse_ps_etime(etime)?, ppid.parse().ok()?, command.trim().to_string()))
}

/// `ps` elapsed time, `[[dd-]hh:]mm:ss`, in seconds.
fn parse_ps_etime(s: &str) -> Option<u64> {
    let (days, rest) = match s.split_once('-') {
        Some((d, r)) => (d.parse::<u64>().ok()?, r),
        None => (0, s),
    };
    let mut secs = 0u64;
    for part in rest.split(':') {
        secs = secs * 60 + part.parse::<u64>().ok()?;
    }
    Some(days * 86_400 + secs)
}

/// Guards the exit cleanup body: a single real quit can fire both
/// `ExitRequested` and `Exit`, so we run the SIGKILL + mark-paused +
/// diagnostic-emit loop at most once per process (a second pass would
/// double-spawn the emit and race the latest-wins overwrite).
pub(crate) static EXIT_CLEANUP_DONE: AtomicBool = AtomicBool::new(false);

/// Called when the app is about to exit (Cmd+Q, red button on last
/// window, System-triggered quit). Iterates active_runs and for each:
/// SIGKILL the Python subprocess, mark "paused" via paused.flag so the
/// user sees "resume" the next time they launch, and drop the run-
/// diagnostics shareable (app-close is a wind-down worth a diagnostic).
/// This is the graceful path; cleanup_orphaned_runs is the safety net
/// for crashes where this hook didn't run.
pub(crate) fn cleanup_active_runs_on_exit(app: &tauri::AppHandle, state: &AppState) {
    if EXIT_CLEANUP_DONE.swap(true, Ordering::SeqCst) {
        return;
    }
    let entries: Vec<String> = {
        let mut guard = state.active_runs.lock().unwrap();
        let snapshot: Vec<String> =
            guard.values().map(|a| a.run_id.clone()).collect();
        // Flag each with a terminal override so the host reader's EOF
        // sweep doesn't race us to "failed", and mark the wind-down
        // INVOLUNTARY so whichever path settles the run last records it
        // as app-closed (auto-resumable) rather than user-paused.
        for a in guard.values_mut() {
            a.terminal_override = Some("paused".to_string());
            a.involuntary = true;
        }
        snapshot
    };

    for run_id in entries {
        // Every live job is hosted (#1177): no per-job process to kill.
        // The engine host winds down with the app (its stdin hits EOF
        // when this process exits; its shutdown cooperatively cancels
        // in-flight jobs to resumable state). Only the paused-marking
        // below applies.
        info!(
            "cleanup_active_runs_on_exit: hosted job {} winds down with the engine host",
            run_id
        );
        let _ = set_run_status_involuntary(
            &run_id,
            "paused",
            Some(
                "paused because the app was closed mid-run — resume to continue".into(),
            ),
        );
        // App-close is a wind-down — capture the diagnostic. The child is
        // spawned synchronously and outlives this exiting process, so it
        // completes even as the app dies.
        spawn_run_diagnostic_emit(app, &run_id);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::test_support::*;

    #[test]
    fn is_terminal_status_recognizes_terminal_set() {
        assert!(is_terminal_status("completed"));
        assert!(is_terminal_status("failed"));
        assert!(is_terminal_status("cancelled"));
        // Pause is intentionally NOT terminal — it can transition back to running.
        assert!(!is_terminal_status("paused"));
        assert!(!is_terminal_status("running"));
        assert!(!is_terminal_status(""));
    }

    #[test]
    fn is_pid_alive_recognizes_self_and_rejects_unlikely_pid() {
        // Our own pid is unambiguously alive — kill(self, 0) returns 0.
        assert!(is_pid_alive(std::process::id()));
        // A very high pid that's overwhelmingly unlikely to be in use:
        // kill returns -1 (ESRCH or EPERM); is_pid_alive returns false.
        // Note: kill(1, 0) is NOT a reliable test on macOS — non-root
        // users get EPERM probing launchd, which trips the same -1 path.
        assert!(!is_pid_alive(999_999_999));
    }

    #[test]
    fn find_run_config_locates_a_run_in_its_type_folder() {
        with_home_dir(|home| {
            let jobs = home.join(".basevault").join("jobs");
            let written = write_config_json(
                &jobs,
                "run-abcd",
                serde_json::json!({"agent": "app"}),
            );
            let found = find_run_config("run-abcd").expect("should find run");
            assert_eq!(found, written);
        });
    }

    #[test]
    fn walk_finds_runs_in_every_type_folder_and_nothing_else() {
        // One run per pipeline job type is found. A run a release before
        // the single vault left in the flat logs/ folder (or its nested
        // session/eval shape) is not, and neither is a job record folder.
        with_home_dir(|home| {
            let jobs = home.join(".basevault").join("jobs");
            let mut want = Vec::new();
            for (i, t) in PIPELINE_JOB_TYPES.iter().enumerate() {
                want.push(write_config_json(
                    &jobs,
                    &format!("2026-05-08T10-00-0{i}Z-run{i}"),
                    serde_json::json!({"agent": "app", "job_type": t}),
                ));
            }
            let old = home.join(".basevault/logs");
            for dir in [old.join("flat-run"), old.join("sess").join("eval-1").join("nested-run")] {
                std::fs::create_dir_all(&dir).unwrap();
                std::fs::write(dir.join("config.json"), r#"{"agent": "app"}"#).unwrap();
            }
            std::fs::create_dir_all(jobs.join("attestation")).unwrap();
            std::fs::write(jobs.join("attestation").join("x.json"), "{}").unwrap();
            let mut got = walk_run_configs();
            got.sort();
            want.sort();
            assert_eq!(got, want);
            assert!(find_run_config("flat-run").is_none());
            assert!(find_run_config("nested-run").is_none());
        });
    }

    #[test]
    fn a_path_shaped_run_id_never_reaches_outside_the_jobs_folder() {
        // `delete_run` removes the parent of whatever `find_run_config`
        // returns, so an id that is a path must find nothing — even when a
        // run-shaped folder sits right there to be found.
        with_home_dir(|home| {
            let bv = home.join(".basevault");
            let outside = bv.join("precious");
            std::fs::create_dir_all(&outside).unwrap();
            std::fs::write(outside.join("config.json"), r#"{"agent": "app"}"#).unwrap();
            std::fs::create_dir_all(bv.join("jobs").join("ingestion-fast")).unwrap();
            let abs = outside.to_string_lossy().into_owned();
            for id in ["../../precious", "../precious", abs.as_str(), "..", "."] {
                assert_eq!(find_run_config(id), None, "{id:?}");
                assert_eq!(find_run_dir(id), None, "{id:?}");
            }
            assert_eq!(crate::record_job_path_for_id("../../precious/config"), None);
            assert!(outside.join("config.json").exists());
        });
    }

    #[test]
    fn walk_does_not_descend_into_run_internals() {
        // A run dir contains stages/<n>/, which themselves contain
        // documents/ and per-topic dirs. None of those carry a sidecar,
        // but the walk MUST NOT descend into them — partly perf, mostly
        // because if a future change drops a config.json into a stage
        // dir for some reason, we'd misclassify it as a run.
        with_home_dir(|home| {
            let jobs = home.join(".basevault").join("jobs");
            let cfg = write_config_json(
                &jobs,
                "2026-05-08T12-00-00Z-int",
                serde_json::json!({"agent": "app"}),
            );
            // Stage subdirs nested several levels deep, no sidecars.
            let stage_dir = cfg
                .parent()
                .unwrap()
                .join("stages")
                .join(stage_layout::EXTRACTION)
                .join("facts");
            std::fs::create_dir_all(&stage_dir).unwrap();
            std::fs::write(stage_dir.join("topic.jsonl"), "{}\n").unwrap();
            // Walk should still return exactly the run's sidecar.
            let sidecars = walk_run_configs();
            assert_eq!(sidecars.len(), 1);
            assert_eq!(sidecars[0], cfg);
        });
    }

    #[test]
    fn find_run_config_locates_a_run_by_its_id() {
        // The find walk must accept flat layout the same way the bulk
        // walk does — used by stop_inflight_pipeline, set_run_status,
        // open_run_dir, and the resume path.
        with_home_dir(|home| {
            let jobs = home.join(".basevault").join("jobs");
            let cfg = write_config_json(
                &jobs,
                "2026-05-08T13-00-00Z-find",
                serde_json::json!({"agent": "app"}),
            );
            let found = find_run_config("2026-05-08T13-00-00Z-find")
                .expect("flat lookup");
            assert_eq!(found, cfg);
        });
    }

    #[test]
    fn find_run_config_returns_none_when_missing() {
        with_home_dir(|_home| {
            assert!(find_run_config("nonexistent-run").is_none());
        });
    }

    #[test]
    fn derive_status_completed_from_reasoned_cycle_end_without_marker() {
        // The harness-emitted terminal signal (cycle_end with
        // reason="completed") derives as completed even when no
        // last-stage marker exists — completion must not be coupled
        // to the pipeline's internal stage layout.
        clear_derive_cache_for_tests();
        let tmp = tempfile::tempdir().unwrap();
        let dir = write_run_jsonl(
            tmp.path(),
            "full-pipeline",
            "run-ce",
            &[
                serde_json::json!({"event": "cycle_start", "ts": "2026-05-09T22-40-00Z"}),
                serde_json::json!({"event": "cycle_end", "ts": "2026-05-09T22-42-00Z", "reason": "completed"}),
            ],
        );
        let s = derive_run_state_uncached(&dir);
        assert_eq!(s.status, "completed");
    }

    #[test]
    fn derive_status_not_completed_from_atexit_cycle_end() {
        // A pause/atexit cycle_end (no reason="completed", no marker)
        // must NOT read as completed — the #206 ambiguity stays fixed.
        clear_derive_cache_for_tests();
        let tmp = tempfile::tempdir().unwrap();
        let dir = write_run_jsonl(
            tmp.path(),
            "full-pipeline",
            "run-ax",
            &[
                serde_json::json!({"event": "cycle_start", "ts": "2026-05-09T22-40-00Z"}),
                serde_json::json!({"event": "cycle_end", "ts": "2026-05-09T22-42-00Z", "reason": "atexit"}),
            ],
        );
        let s = derive_run_state_uncached(&dir);
        assert_ne!(s.status, "completed");
    }

    #[test]
    fn derive_status_running_when_cycle_start_only() {
        clear_derive_cache_for_tests();
        let tmp = tempfile::tempdir().unwrap();
        // Use the test process's own pid — guaranteed alive while the
        // test runs, so the running/paused disambiguation in derive
        // returns "running" for this fixture.
        let alive_pid = std::process::id();
        let dir = write_run_jsonl(
            tmp.path(),
            "full-pipeline",
            "run-x",
            &[serde_json::json!({
                "event": "cycle_start",
                "ts": "2026-05-07T12:00:00Z",
                "pid": alive_pid,
            })],
        );
        let s = derive_run_state_uncached(&dir);
        assert_eq!(s.status, "running");
        assert_eq!(s.pid, Some(alive_pid));
    }

    #[test]
    fn derive_status_completed_when_last_stage_marker_present() {
        clear_derive_cache_for_tests();
        let tmp = tempfile::tempdir().unwrap();
        // Production runner.py emits cycle_* `ts` fields via `_iso_z()`
        // (filename-safe dashes form `HH-MM-SS`), not the colon form.
        // The test must exercise the on-disk bytes the parser actually
        // sees — earlier colon-format fixtures masked a parser bug that
        // dropped duration_ms for every post-#169 run on disk.
        let dir = write_run_jsonl(
            tmp.path(),
            "full-pipeline",
            "run-x",
            &[
                serde_json::json!({"event": "cycle_start", "ts": "2026-05-07T12-00-00Z"}),
                serde_json::json!({"event": "cycle_end", "ts": "2026-05-07T12-01-00Z"}),
            ],
        );
        // The marker is what makes a run "completed" — cycle_end alone
        // is also emitted on SIGTERM-pause (issue #206).
        write_last_stage_marker(&dir);
        let s = derive_run_state_uncached(&dir);
        assert_eq!(s.status, "completed");
        // 60_000 ms = 1 minute between cycle_start and cycle_end.
        assert_eq!(s.duration_ms, Some(60_000));
    }

    #[test]
    fn derive_status_paused_when_cycle_end_present_but_marker_missing() {
        // Issue #206 repro: SIGTERM-paused run emits cycle_end via the
        // signal handler's rollup-flush, but no stage-5 marker. The
        // pre-fix derivation classified this as "completed" and the
        // resume button never surfaced. Post-fix: marker is the only
        // signal for "completed"; the dead runner pid + missing marker
        // resolves to "paused".
        clear_derive_cache_for_tests();
        let tmp = tempfile::tempdir().unwrap();
        let dir = write_run_jsonl(
            tmp.path(),
            "full-pipeline",
            "run-x",
            &[
                serde_json::json!({
                    "event": "cycle_start",
                    "ts": "2026-05-09T18-32-03Z",
                    "pid": 999_999_999u64,
                }),
                serde_json::json!({
                    "event": "cycle_end",
                    "ts": "2026-05-09T18-32-37Z",
                    "reason": "sigterm",
                }),
            ],
        );
        let s = derive_run_state_uncached(&dir);
        assert_eq!(s.status, "paused");
    }

    #[test]
    fn derive_status_paused_when_cycle_end_and_pid_still_alive() {
        // Phantom-"running" regression guard (#1115). A run driven
        // IN-PROCESS by the long-lived chatbot sidecar stamps the
        // sidecar's pid on cycle_start; the sidecar never exits, so that
        // pid stays alive long after the run's own cycle_end. The old
        // ladder gated "running" on `cycle_start_ts.is_some()` +
        // `is_pid_alive(cycle_start_pid)`, so such a finished run read
        // "running" indefinitely — keeping the UI's `hasActive` idle
        // refresh loop polling, which drove the WebKit native-memory
        // climb behind the post-lock greyout. A CLOSED cycle (cycle_end
        // landed, no newer cycle_start) must derive "paused" regardless
        // of pid liveness. The sibling test above proves the dead-pid
        // path; this one proves the alive-pid path the old code missed.
        clear_derive_cache_for_tests();
        let tmp = tempfile::tempdir().unwrap();
        let dir = write_run_jsonl(
            tmp.path(),
            "full-pipeline",
            "run-x",
            &[
                serde_json::json!({
                    "event": "cycle_start",
                    "ts": "2026-05-09T18-32-03Z",
                    "pid": std::process::id(),
                }),
                serde_json::json!({
                    "event": "cycle_end",
                    "ts": "2026-05-09T18-32-37Z",
                    "reason": "complete",
                }),
            ],
        );
        let s = derive_run_state_uncached(&dir);
        assert_eq!(
            s.status, "paused",
            "closed cycle + alive pid must NOT read running (phantom-running #1115)"
        );
    }

    #[test]
    fn derive_status_paused_when_pid_dead_and_marker_missing() {
        // Bare "runner died, no terminator emitted" case: cycle_start
        // landed, no cycle_end / cycle_error / cycle_cancelled, no
        // marker, no paused.flag. The dead pid is what flips this from
        // "running" → "paused" so the user can resume from the latest
        // phase marker (which the runner picks up on resume).
        clear_derive_cache_for_tests();
        let tmp = tempfile::tempdir().unwrap();
        let dir = write_run_jsonl(
            tmp.path(),
            "full-pipeline",
            "run-x",
            &[serde_json::json!({
                "event": "cycle_start",
                "ts": "2026-05-09T18-32-03Z",
                "pid": 999_999_999u64,
            })],
        );
        let s = derive_run_state_uncached(&dir);
        assert_eq!(s.status, "paused");
    }

    #[test]
    fn iso_delta_ms_accepts_dashes_and_colons() {
        // Cross-format pairing: cycle_start / cycle_end use dashes
        // (runner.py `_iso_z()`), while begin/end + progress_tick stamps
        // for in-flight runs use colons (Rust `iso_z_full()` and Python
        // `_iso_z_full()`). Both must parse, and a mixed pair must
        // resolve too — the runs-list duration is derived from the
        // dashes pair, but other code paths feed in colon stamps.
        assert_eq!(
            iso_delta_ms("2026-05-07T12-00-00Z", "2026-05-07T12-01-00Z"),
            Some(60_000)
        );
        assert_eq!(
            iso_delta_ms("2026-05-07T12:00:00Z", "2026-05-07T12:01:00Z"),
            Some(60_000)
        );
        assert_eq!(
            iso_delta_ms("2026-05-07T12-00-00Z", "2026-05-07T12:01:00Z"),
            Some(60_000)
        );
    }

    #[test]
    fn derive_status_cancelled_after_cycle_cancelled_event() {
        clear_derive_cache_for_tests();
        let tmp = tempfile::tempdir().unwrap();
        let dir = write_run_jsonl(
            tmp.path(),
            "full-pipeline",
            "run-x",
            &[
                serde_json::json!({"event": "cycle_start", "ts": "2026-05-07T12:00:00Z"}),
                serde_json::json!({"event": "cycle_cancelled", "ts": "2026-05-07T12:00:30Z"}),
            ],
        );
        let s = derive_run_state_uncached(&dir);
        assert_eq!(s.status, "cancelled");
    }

    #[test]
    fn derive_status_failed_after_cycle_error_event() {
        clear_derive_cache_for_tests();
        let tmp = tempfile::tempdir().unwrap();
        let dir = write_run_jsonl(
            tmp.path(),
            "full-pipeline",
            "run-x",
            &[
                serde_json::json!({"event": "cycle_start", "ts": "2026-05-07T12:00:00Z"}),
                serde_json::json!({
                    "event": "cycle_error",
                    "ts": "2026-05-07T12:00:30Z",
                    "message": "subprocess crashed",
                }),
            ],
        );
        let s = derive_run_state_uncached(&dir);
        assert_eq!(s.status, "failed");
        assert_eq!(s.error.as_deref(), Some("subprocess crashed"));
    }

    #[test]
    fn derive_status_paused_when_marker_present() {
        clear_derive_cache_for_tests();
        let tmp = tempfile::tempdir().unwrap();
        let dir = write_run_jsonl(
            tmp.path(),
            "full-pipeline",
            "run-x",
            &[serde_json::json!({"event": "cycle_start", "ts": "2026-05-07T12:00:00Z"})],
        );
        // paused.flag is the runtime control marker (Rust writes it on
        // pause_run since the runner is dead and can't emit a jsonl).
        std::fs::write(dir.join("paused.flag"), "user paused").unwrap();
        let s = derive_run_state_uncached(&dir);
        assert_eq!(s.status, "paused");
    }

    #[test]
    fn derive_terminator_precedence_error_beats_end() {
        // Sticky terminal: a cycle_error after cycle_end takes precedence
        // — captures crash-on-shutdown paths where both events landed.
        clear_derive_cache_for_tests();
        let tmp = tempfile::tempdir().unwrap();
        let dir = write_run_jsonl(
            tmp.path(),
            "full-pipeline",
            "run-x",
            &[
                serde_json::json!({"event": "cycle_start", "ts": "2026-05-07T12:00:00Z"}),
                serde_json::json!({"event": "cycle_end", "ts": "2026-05-07T12:00:30Z"}),
                serde_json::json!({
                    "event": "cycle_error",
                    "ts": "2026-05-07T12:00:31Z",
                    "message": "boom",
                }),
            ],
        );
        let s = derive_run_state_uncached(&dir);
        assert_eq!(s.status, "failed");
    }

    #[test]
    fn derive_duration_ms_single_cycle_completed_sums_one_pair() {
        // cycle_start → cycle_end. Single closed pair, no in-flight
        // extension. duration_ms = (cycle_end − cycle_start) = 30s.
        clear_derive_cache_for_tests();
        let tmp = tempfile::tempdir().unwrap();
        let dir = write_run_jsonl(
            tmp.path(),
            "full-pipeline",
            "run-x",
            &[
                serde_json::json!({"event": "cycle_start", "ts": "2026-05-07T12:00:00Z"}),
                serde_json::json!({"event": "cycle_end", "ts": "2026-05-07T12:00:30Z"}),
            ],
        );
        let s = derive_run_state_uncached(&dir);
        assert_eq!(s.duration_ms, Some(30_000));
    }

    #[test]
    fn derive_duration_ms_single_cycle_cancelled_freezes_at_cycle_cancelled() {
        // cycle_start → cycle_cancelled. Closes the slot like cycle_end.
        clear_derive_cache_for_tests();
        let tmp = tempfile::tempdir().unwrap();
        let dir = write_run_jsonl(
            tmp.path(),
            "full-pipeline",
            "run-x",
            &[
                serde_json::json!({"event": "cycle_start", "ts": "2026-05-07T12:00:00Z"}),
                serde_json::json!({"event": "cycle_cancelled", "ts": "2026-05-07T12:00:42Z"}),
            ],
        );
        let s = derive_run_state_uncached(&dir);
        assert_eq!(s.status, "cancelled");
        assert_eq!(s.duration_ms, Some(42_000));
    }

    #[test]
    fn derive_duration_ms_single_cycle_failed_freezes_at_cycle_error() {
        // cycle_start → cycle_error. Closes the slot like cycle_end.
        clear_derive_cache_for_tests();
        let tmp = tempfile::tempdir().unwrap();
        let dir = write_run_jsonl(
            tmp.path(),
            "full-pipeline",
            "run-x",
            &[
                serde_json::json!({"event": "cycle_start", "ts": "2026-05-07T12:00:00Z"}),
                serde_json::json!({
                    "event": "cycle_error",
                    "ts": "2026-05-07T12:00:15Z",
                    "message": "boom",
                }),
            ],
        );
        let s = derive_run_state_uncached(&dir);
        assert_eq!(s.status, "failed");
        assert_eq!(s.duration_ms, Some(15_000));
    }

    #[test]
    fn derive_duration_ms_multi_cycle_pause_window_excluded() {
        // Two cycles separated by a pause window. duration_ms is the
        // sum of (cycle_start, cycle_end) pairs only — the pause gap
        // between cycle 1's cycle_end and cycle 2's cycle_start is
        // NOT counted. 5m + 30s = 5m30s.
        clear_derive_cache_for_tests();
        let tmp = tempfile::tempdir().unwrap();
        let dir = write_run_jsonl(
            tmp.path(),
            "full-pipeline",
            "run-x",
            &[
                // Cycle 1: 12:00:00 → 12:05:00 (5m).
                serde_json::json!({"event": "cycle_start", "ts": "2026-05-07T12:00:00Z"}),
                serde_json::json!({"event": "cycle_end", "ts": "2026-05-07T12:05:00Z", "reason": "sigterm"}),
                // 5m pause window (12:05:00 → 12:10:00) — excluded.
                // Cycle 2: 12:10:00 → 12:10:30 (30s).
                serde_json::json!({"event": "cycle_start", "ts": "2026-05-07T12:10:00Z", "is_resume": true}),
                serde_json::json!({"event": "cycle_end", "ts": "2026-05-07T12:10:30Z", "reason": "sigterm"}),
            ],
        );
        let s = derive_run_state_uncached(&dir);
        assert_eq!(s.duration_ms, Some(5 * 60_000 + 30_000));
    }

    #[test]
    fn derive_duration_ms_pause_resume_cancel_sums_all_closed_cycles() {
        // pause → resume → cancel: duration_ms = (cycle_1 closed) +
        // (cycle_2 closed by cycle_cancelled). Pause window excluded.
        clear_derive_cache_for_tests();
        let tmp = tempfile::tempdir().unwrap();
        let dir = write_run_jsonl(
            tmp.path(),
            "full-pipeline",
            "run-x",
            &[
                serde_json::json!({"event": "cycle_start", "ts": "2026-05-07T12:00:00Z"}),
                serde_json::json!({"event": "cycle_end", "ts": "2026-05-07T12:00:10Z", "reason": "sigterm"}),
                serde_json::json!({"event": "cycle_start", "ts": "2026-05-07T12:05:00Z", "is_resume": true}),
                serde_json::json!({"event": "cycle_cancelled", "ts": "2026-05-07T12:05:05Z"}),
            ],
        );
        let s = derive_run_state_uncached(&dir);
        assert_eq!(s.status, "cancelled");
        // 10s + 5s = 15s. Pause window 12:00:10 → 12:05:00 (~5min) excluded.
        assert_eq!(s.duration_ms, Some(15_000));
    }

    #[test]
    fn derive_duration_ms_duplicate_cycle_end_does_not_double_count() {
        // Python's SIGTERM handler can emit a cycle_end after another
        // upstream caller already wrote one. The accumulator closes
        // the slot on the FIRST terminator and skips subsequent
        // terminators that see no open slot. Without this guarantee
        // duration_ms would be double-counted (or worse, negative).
        clear_derive_cache_for_tests();
        let tmp = tempfile::tempdir().unwrap();
        let dir = write_run_jsonl(
            tmp.path(),
            "full-pipeline",
            "run-x",
            &[
                serde_json::json!({"event": "cycle_start", "ts": "2026-05-07T12:00:00Z"}),
                serde_json::json!({"event": "cycle_end", "ts": "2026-05-07T12:00:30Z", "reason": "first"}),
                serde_json::json!({"event": "cycle_end", "ts": "2026-05-07T12:00:31Z", "reason": "sigterm"}),
            ],
        );
        let s = derive_run_state_uncached(&dir);
        // First cycle_end closes at +30s. Second cycle_end has no
        // open slot to close — duration stays at 30s.
        assert_eq!(s.duration_ms, Some(30_000));
    }

    #[test]
    fn derive_duration_ms_orphan_cycle_dropped_by_next_cycle_start() {
        // A cycle_start with no matching terminator, followed by
        // ANOTHER cycle_start (e.g. cleanup_orphaned_runs SIGKILL'd
        // the previous Python without giving its signal handler a
        // chance to emit cycle_end). The latest cycle_start
        // overwrites open_cycle_start_ts — the orphan's runtime is
        // silently dropped. The new (currently in-flight) cycle is
        // the only contribution.
        clear_derive_cache_for_tests();
        let tmp = tempfile::tempdir().unwrap();
        // Use the test process's own pid so derive's pid-alive check
        // returns true → status = "running".
        let alive_pid = std::process::id();
        let dir = write_run_jsonl(
            tmp.path(),
            "full-pipeline",
            "run-x",
            &[
                // Orphan cycle: cycle_start without cycle_end.
                serde_json::json!({"event": "cycle_start", "ts": "2026-05-07T12:00:00Z", "pid": alive_pid}),
                // New cycle_start fires (resume after orphan recovery).
                serde_json::json!({"event": "cycle_start", "ts": "2026-05-07T12:01:00Z", "is_resume": true, "pid": alive_pid}),
                // Latest cycle closes at +30s.
                serde_json::json!({"event": "cycle_end", "ts": "2026-05-07T12:01:30Z"}),
            ],
        );
        let s = derive_run_state_uncached(&dir);
        // The orphan's 60s is dropped; only the closed second cycle
        // contributes its 30s.
        assert_eq!(s.duration_ms, Some(30_000));
    }

    #[test]
    fn derive_duration_ms_running_extends_open_slot_to_now() {
        // While running (no terminator after the latest cycle_start),
        // the accumulator extends by (now - latest_open_start). The
        // extension lives in `derive_run_state`, not the uncached
        // walker — uncached returns only the closed accumulator
        // plus the open-cycle anchor. Use 1970-01-01 as cycle_start
        // to guarantee `now - start` is huge regardless of when the
        // test runs.
        clear_derive_cache_for_tests();
        let tmp = tempfile::tempdir().unwrap();
        let alive_pid = std::process::id();
        let dir = write_run_jsonl(
            tmp.path(),
            "full-pipeline",
            "run-x",
            &[serde_json::json!({
                "event": "cycle_start",
                "ts": "1970-01-01T00:00:00Z",
                "pid": alive_pid,
            })],
        );
        let s = derive_run_state(&dir);
        assert_eq!(s.status, "running");
        // duration_ms should be ~now-since-epoch, i.e. tens of years
        // of ms. Floor at 30 years to verify the extension fires.
        let thirty_years_ms: u64 = 30 * 365 * 24 * 3600 * 1000;
        assert!(
            s.duration_ms.unwrap_or(0) > thirty_years_ms,
            "running duration should extend to now; got {:?}",
            s.duration_ms
        );
    }

    #[test]
    fn derive_run_state_running_duration_ticks_between_walks_when_jsonl_unchanged() {
        // The derive cache is keyed on jsonl / paused.flag /
        // last-stage-marker mtimes — all event-derived. If the
        // wallclock extension `(now - open_start)` were baked into
        // the cached duration_ms, a cache HIT would return a frozen
        // value between jsonl writes — and the displayed run-row
        // elapsed would only tick on LLM-call events. Two calls to
        // `derive_run_state` (the cached entry point) at different
        // wallclock instants must produce a strictly greater
        // duration on a running run even though the jsonl mtime is
        // identical across both calls.
        clear_derive_cache_for_tests();
        let tmp = tempfile::tempdir().unwrap();
        let dir = write_run_jsonl(
            tmp.path(),
            "full-pipeline",
            "run-x",
            &[serde_json::json!({"event": "cycle_start", "ts": "1970-01-01T00:00:00Z"})],
        );
        let first = derive_run_state(&dir);
        std::thread::sleep(std::time::Duration::from_millis(1100));
        let second = derive_run_state(&dir);
        assert_eq!(first.status, "running");
        assert_eq!(second.status, "running");
        let d1 = first.duration_ms.unwrap_or(0);
        let d2 = second.duration_ms.unwrap_or(0);
        assert!(
            d2 >= d1 + 1000,
            "running duration must advance with wallclock between cache hits; \
             d1={} d2={} delta={}",
            d1,
            d2,
            d2.saturating_sub(d1),
        );
    }

    #[test]
    fn derive_duration_ms_completed_cycle_does_not_change_after_walk() {
        // Repeatability: a completed cycle_start/cycle_end pair always
        // produces the same duration_ms. The accumulator must not be
        // affected by `iso_z_full()`'s now-value across re-derivations.
        clear_derive_cache_for_tests();
        let tmp = tempfile::tempdir().unwrap();
        let dir = write_run_jsonl(
            tmp.path(),
            "full-pipeline",
            "run-x",
            &[
                serde_json::json!({"event": "cycle_start", "ts": "2026-05-07T12:00:00Z"}),
                serde_json::json!({"event": "cycle_end", "ts": "2026-05-07T12:00:30Z"}),
            ],
        );
        let first = derive_run_state_uncached(&dir);
        std::thread::sleep(std::time::Duration::from_millis(50));
        let second = derive_run_state_uncached(&dir);
        assert_eq!(first.duration_ms, second.duration_ms);
        assert_eq!(first.duration_ms, Some(30_000));
    }

    #[test]
    fn derive_status_unknown_when_jsonl_empty() {
        clear_derive_cache_for_tests();
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().join("sess").join("eval-1").join("run-x");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("llm-calls.jsonl"), "").unwrap();
        let s = derive_run_state_uncached(&dir);
        assert_eq!(s.status, "unknown");
    }

    #[test]
    fn derive_progress_completed_counts_leaves_no_retries() {
        // Baseline: 3 calls, 2 ended, 0 retries → completed = 2
        // (each end is a leaf since no retry_of_call_id chains).
        // The stage label comes from progress_tick events, not begin
        // events (begin events drive by_stage rollup but NOT the
        // UI label — see the carve-out in the begin handler).
        clear_derive_cache_for_tests();
        let tmp = tempfile::tempdir().unwrap();
        let dir = write_run_jsonl(
            tmp.path(),
            "full-pipeline",
            "run-x",
            &[
                serde_json::json!({"event": "cycle_start", "ts": "2026-05-07T12:00:00Z"}),
                serde_json::json!({"event": "progress_tick",
                                   "ts": "2026-05-07T12:00:01Z",
                                   "stage": "extract", "total": 3}),
                serde_json::json!({"event": "begin", "call_id": "0001", "stage": "extract"}),
                serde_json::json!({"event": "end", "call_id": "0001", "success": true}),
                serde_json::json!({"event": "begin", "call_id": "0002", "stage": "extract"}),
                serde_json::json!({"event": "end", "call_id": "0002", "success": true}),
                serde_json::json!({"event": "begin", "call_id": "0003", "stage": "extract"}),
            ],
        );
        let s = derive_run_state_uncached(&dir);
        assert_eq!(s.progress.completed, 2);
        assert_eq!(s.progress.retries, 0);
        assert_eq!(s.progress.in_flight_calls, 1);
        assert_eq!(s.progress.stage.as_deref(), Some("extract"));
    }

    #[test]
    fn derive_progress_completed_excludes_failed_retries() {
        // The retry case the user reported: a call times out, gets
        // retried, and the retry succeeds. Pre-fix, both ends were
        // counted → completed = 2. Post-fix, only the leaf (the
        // retry that succeeded) counts → completed = 1, retries = 1.
        // Without this distinction, a flaky run with 5 calls each
        // retried once would show "10 / N calls" instead of "5 / N".
        clear_derive_cache_for_tests();
        let tmp = tempfile::tempdir().unwrap();
        let dir = write_run_jsonl(
            tmp.path(),
            "full-pipeline",
            "run-x",
            &[
                serde_json::json!({"event": "cycle_start", "ts": "2026-05-07T12:00:00Z"}),
                serde_json::json!({"event": "begin", "call_id": "0001", "stage": "vision"}),
                serde_json::json!({"event": "end", "call_id": "0001", "success": false,
                                   "error": {"class": "openai.APITimeoutError"}}),
                serde_json::json!({"event": "begin", "call_id": "0002", "stage": "vision",
                                   "retry_of_call_id": "0001", "attempt": 2}),
                serde_json::json!({"event": "end", "call_id": "0002", "success": true}),
            ],
        );
        let s = derive_run_state_uncached(&dir);
        // Leaf-only count: 0001 is a parent (0002 retries it), only
        // 0002 is a leaf.
        assert_eq!(s.progress.completed, 1);
        assert_eq!(s.progress.retries, 1);
        assert_eq!(s.progress.in_flight_calls, 0);
    }

    #[test]
    fn derive_progress_completed_handles_halve_fanout_chain() {
        // Halving cascade: 0001 fails → fan out to 0002 (half-1)
        // and 0003 (half-2). Each half succeeds. Bar should show 2
        // (the leaves) — NOT 3 (which would conflate the parent's
        // failed end with the children's successes).
        clear_derive_cache_for_tests();
        let tmp = tempfile::tempdir().unwrap();
        let dir = write_run_jsonl(
            tmp.path(),
            "full-pipeline",
            "run-x",
            &[
                serde_json::json!({"event": "cycle_start", "ts": "2026-05-07T12:00:00Z"}),
                serde_json::json!({"event": "begin", "call_id": "0001", "stage": "extract"}),
                serde_json::json!({"event": "end", "call_id": "0001", "success": false}),
                serde_json::json!({"event": "begin", "call_id": "0002", "stage": "extract",
                                   "retry_of_call_id": "0001"}),
                serde_json::json!({"event": "end", "call_id": "0002", "success": true}),
                serde_json::json!({"event": "begin", "call_id": "0003", "stage": "extract",
                                   "retry_of_call_id": "0001"}),
                serde_json::json!({"event": "end", "call_id": "0003", "success": true}),
            ],
        );
        let s = derive_run_state_uncached(&dir);
        assert_eq!(s.progress.completed, 2);  // leaves: 0002, 0003
        assert_eq!(s.progress.retries, 1);    // parent: 0001
    }

    #[test]
    fn derive_progress_failed_terminal_leaf_does_not_count_as_completed() {
        // The user-reported bug: a chain that exhausts retries
        // ends with a FAILED terminal leaf. Pre-fix, leaf-counting
        // counted it as 1 completed (the bar inflated). Post-fix,
        // failed leaves go into `progress.failed`, not `completed`.
        clear_derive_cache_for_tests();
        let tmp = tempfile::tempdir().unwrap();
        let dir = write_run_jsonl(
            tmp.path(),
            "full-pipeline",
            "run-x",
            &[
                serde_json::json!({"event": "cycle_start", "ts": "2026-05-07T12:00:00Z"}),
                // Successful leaf — counts as completed=1.
                serde_json::json!({"event": "begin", "call_id": "0001", "stage": "extract"}),
                serde_json::json!({"event": "end", "call_id": "0001", "success": true}),
                // Chain that exhausts retries: 0002 (timeout) →
                // 0003 (timeout, retry of 0002) → 0004 (timeout,
                // retry of 0003) → no more retries. Terminal leaf
                // is 0004 (failed). Should NOT bump completed.
                serde_json::json!({"event": "begin", "call_id": "0002", "stage": "extract"}),
                serde_json::json!({"event": "end", "call_id": "0002", "success": false,
                                   "error": {"class": "openai.APITimeoutError"}}),
                serde_json::json!({"event": "begin", "call_id": "0003", "stage": "extract",
                                   "retry_of_call_id": "0002"}),
                serde_json::json!({"event": "end", "call_id": "0003", "success": false,
                                   "error": {"class": "openai.APITimeoutError"}}),
                serde_json::json!({"event": "begin", "call_id": "0004", "stage": "extract",
                                   "retry_of_call_id": "0003"}),
                serde_json::json!({"event": "end", "call_id": "0004", "success": false,
                                   "error": {"class": "openai.APITimeoutError"}}),
            ],
        );
        let s = derive_run_state_uncached(&dir);
        assert_eq!(s.progress.completed, 1, "only 0001 succeeded");
        assert_eq!(s.progress.failed, 1, "0004 is the terminal failure");
        assert_eq!(s.progress.retries, 2, "0002, 0003 are retried-past parents");
    }

    #[test]
    fn derive_progress_leaf_count_for_sample_loop_succeeds_terminal_only() {
        // Patterns sample loop: each iteration retries the same logical
        // productive call with reduced facts. Iter 1 succeeds with cap-
        // hit → iter 2 (retry_of=iter1) succeeds clean. Both attempts
        // succeed but only iter 2 is the leaf — the productive work is
        // ONE pattern call, not two, regardless of how many iterations
        // ran. The tracker credits one leaf for it too; leaf-count must
        // mirror that or the bar lies.
        clear_derive_cache_for_tests();
        let tmp = tempfile::tempdir().unwrap();
        let dir = write_run_jsonl(
            tmp.path(),
            "full-pipeline",
            "run-x",
            &[
                serde_json::json!({"event": "cycle_start", "ts": "2026-05-07T12:00:00Z"}),
                serde_json::json!({"event": "begin", "call_id": "S0",
                                   "stage": "patterns"}),
                serde_json::json!({"event": "end", "call_id": "S0",
                                   "success": true}),
                serde_json::json!({"event": "begin", "call_id": "S1",
                                   "stage": "patterns",
                                   "retry_of_call_id": "S0"}),
                serde_json::json!({"event": "end", "call_id": "S1",
                                   "success": true}),
            ],
        );
        let s = derive_run_state_uncached(&dir);
        assert_eq!(s.progress.completed, 1, "only S1 is the chain leaf");
        assert_eq!(s.progress.retries, 1);
    }

    #[test]
    fn derive_progress_late_retry_demotes_earlier_leaf() {
        // Race: `end` for call A lands on disk, then later a retry B
        // fires (retry_of=A). At the time A's end was written, no one
        // had retried it yet — A LOOKED like a leaf. Final-pass leaf
        // classification (after the whole jsonl is read) demotes A to
        // a parent because B's begin retroactively links back. Without
        // the deferred classification we'd transiently overcount.
        clear_derive_cache_for_tests();
        let tmp = tempfile::tempdir().unwrap();
        let dir = write_run_jsonl(
            tmp.path(),
            "full-pipeline",
            "run-x",
            &[
                serde_json::json!({"event": "cycle_start", "ts": "2026-05-07T12:00:00Z"}),
                serde_json::json!({"event": "begin", "call_id": "A",
                                   "stage": "extract"}),
                serde_json::json!({"event": "end", "call_id": "A",
                                   "success": false}),
                // ... time passes, other events ...
                serde_json::json!({"event": "begin", "call_id": "X",
                                   "stage": "extract"}),
                serde_json::json!({"event": "end", "call_id": "X",
                                   "success": true}),
                // ... more time passes, retry of A finally fires ...
                serde_json::json!({"event": "begin", "call_id": "B",
                                   "stage": "extract",
                                   "retry_of_call_id": "A"}),
                serde_json::json!({"event": "end", "call_id": "B",
                                   "success": true}),
            ],
        );
        let s = derive_run_state_uncached(&dir);
        // Leaves at end of run: X, B (A was retried by B → not a leaf).
        assert_eq!(s.progress.completed, 2);
        assert_eq!(s.progress.retries, 1);
    }

    #[test]
    fn derive_outcome_timeout_carries_kind_suffix() {
        // The user-reported color bug: outcome strings without a
        // (sizing)/(load) suffix don't match the CSS classes
        // (.outcome-timeout_sizing / .outcome-timeout_load), so the
        // UI renders timeout pills as default grey instead of
        // orange/red. Live derivation must produce the suffixed
        // form, matching Python's runner.py OUTCOME_TIMEOUT_*
        // constants.
        clear_derive_cache_for_tests();
        let tmp = tempfile::tempdir().unwrap();
        let dir = write_run_jsonl(
            tmp.path(),
            "full-pipeline",
            "run-x",
            &[
                serde_json::json!({"event": "cycle_start", "ts": "2026-05-07T12:00:00Z"}),
                // Load timeout: TTFT null (provider never emitted).
                serde_json::json!({"event": "begin", "call_id": "0001", "stage": "extract"}),
                serde_json::json!({"event": "end", "call_id": "0001", "success": false,
                                   "ttft_ms": null,
                                   "error": {"class": "openai.APITimeoutError",
                                             "message": "timed out"}}),
                // Sizing timeout: TTFT set (mid-stream cut).
                serde_json::json!({"event": "begin", "call_id": "0002", "stage": "extract"}),
                serde_json::json!({"event": "end", "call_id": "0002", "success": false,
                                   "ttft_ms": 1234,
                                   "error": {"class": "openai.APITimeoutError",
                                             "message": "read timed out"}}),
            ],
        );
        let val = materialize_llm_stats_from_jsonl(&dir);
        let calls = val.get("calls").and_then(|v| v.as_array()).unwrap();
        assert_eq!(calls[0]["outcome"], "timeout (load)");
        assert_eq!(calls[1]["outcome"], "timeout (sizing)");
    }

    #[test]
    fn derive_progress_in_flight_handles_unmatched_begins() {
        // A SIGKILL leaves begins with no matching end — these are the
        // "in flight" slots the modal renders as cancelled.
        clear_derive_cache_for_tests();
        let tmp = tempfile::tempdir().unwrap();
        let dir = write_run_jsonl(
            tmp.path(),
            "full-pipeline",
            "run-x",
            &[
                serde_json::json!({"event": "cycle_start", "ts": "2026-05-07T12:00:00Z"}),
                serde_json::json!({"event": "begin", "call_id": "0001", "stage": "extract"}),
                serde_json::json!({"event": "begin", "call_id": "0002", "stage": "extract"}),
                serde_json::json!({"event": "begin", "call_id": "0003", "stage": "extract"}),
                serde_json::json!({"event": "end", "call_id": "0001", "success": true}),
            ],
        );
        let s = derive_run_state_uncached(&dir);
        assert_eq!(s.progress.completed, 1);
        assert_eq!(s.progress.in_flight_calls, 2);
    }

    #[test]
    fn derive_picks_up_entities_decision_subject_and_bundle() {
        clear_derive_cache_for_tests();
        let tmp = tempfile::tempdir().unwrap();
        let dir = write_run_jsonl(
            tmp.path(),
            "full-pipeline",
            "run-x",
            &[
                serde_json::json!({"event": "cycle_start", "ts": "2026-05-07T12:00:00Z"}),
                serde_json::json!({
                    "event": "entities_decision",
                    "ts": "2026-05-07T12:00:30Z",
                    "subject_resolution": {
                        "canonical_id": "alice",
                        "display": "Alice",
                        "source": "alias_match",
                    },
                    "bundle_mode": true,
                }),
            ],
        );
        let s = derive_run_state_uncached(&dir);
        assert_eq!(s.subject_resolution.unwrap()["canonical_id"], "alice");
        assert_eq!(s.bundle_mode, Some(true));
    }

    #[test]
    fn derive_resume_resets_terminator_on_new_cycle_start() {
        // Resume = new cycle_start AFTER a previous cycle_end. The new
        // cycle_start should re-set the run as "running" (the prior
        // cycle's end is no longer the active terminator).
        clear_derive_cache_for_tests();
        let tmp = tempfile::tempdir().unwrap();
        let dir = write_run_jsonl(
            tmp.path(),
            "full-pipeline",
            "run-x",
            &[
                serde_json::json!({"event": "cycle_start", "ts": "2026-05-07T12:00:00Z"}),
                serde_json::json!({"event": "cycle_end", "ts": "2026-05-07T12:01:00Z", "reason": "complete"}),
                serde_json::json!({"event": "cycle_start", "ts": "2026-05-07T12:02:00Z", "is_resume": true}),
            ],
        );
        let s = derive_run_state_uncached(&dir);
        assert_eq!(s.status, "running");
    }

    #[test]
    fn derive_picks_up_progress_tick_fields() {
        // The runner emits progress_tick events on every LLM-call
        // boundary. Derivation reads the LATEST and surfaces
        // bar_position / eta_seconds / total / stage to the runs-list,
        // so single-call stages (insights / actions) don't show 0%
        // while waiting for the call to return.
        clear_derive_cache_for_tests();
        let tmp = tempfile::tempdir().unwrap();
        let dir = write_run_jsonl(
            tmp.path(),
            "full-pipeline",
            "run-x",
            &[
                serde_json::json!({"event": "cycle_start", "ts": "2026-05-07T12:00:00Z"}),
                // First tick — early in the pipeline.
                serde_json::json!({
                    "event": "progress_tick",
                    "ts": "2026-05-07T12:00:10Z",
                    "stage": "extract",
                    "completed": 5, "total": 50,
                    "bar_position": 0.10,
                    "eta_seconds": 90.0,
                    "stage_eta_seconds": 30.0,
                    "elapsed_in_stage": 10.0,
                }),
                // Later tick — derivation should pick THIS up, not the first.
                serde_json::json!({
                    "event": "progress_tick",
                    "ts": "2026-05-07T12:01:00Z",
                    "stage": "insights",
                    "completed": 49, "total": 50,
                    "bar_position": 0.85,
                    "eta_seconds": 12.0,
                    "stage_eta_seconds": 12.0,
                    "elapsed_in_stage": 0.0,
                }),
            ],
        );
        let s = derive_run_state_uncached(&dir);
        assert_eq!(s.progress.stage.as_deref(), Some("insights"));
        assert_eq!(s.progress.total, Some(50));
        assert!((s.progress.bar_position.unwrap_or(0.0) - 0.85).abs() < 1e-6);
        assert!((s.progress.eta_seconds.unwrap_or(0.0) - 12.0).abs() < 1e-6);
        assert!((s.progress.stage_eta_seconds.unwrap_or(0.0) - 12.0).abs() < 1e-6);
        assert_eq!(
            s.progress.bar_position_at.as_deref(),
            Some("2026-05-07T12:01:00Z"),
        );
    }

    fn leaf_pair(cid: &str, ck: &str) -> [serde_json::Value; 2] {
        [
            serde_json::json!({"event": "begin", "call_id": cid, "stage": "extract"}),
            serde_json::json!({"event": "end", "call_id": cid, "success": true, "cache_key": ck}),
        ]
    }

    #[test]
    fn derive_adopts_tick_completed_as_numerator() {
        // The bar's numerator and denominator come from ONE tracker
        // snapshot: when the latest tick carries `completed`, it wins
        // over the raw leaf count (which counts wire calls the
        // estimate never saw — e.g. 34 embedding batches vs a 1-unit
        // estimate drove leaves 82 past a total of 57).
        clear_derive_cache_for_tests();
        let tmp = tempfile::tempdir().unwrap();
        let mut events = vec![serde_json::json!({"event": "cycle_start", "ts": "2026-05-07T12:00:00Z"})];
        for i in 0..5 {
            events.extend(leaf_pair(&format!("000{}", i), &format!("k{}", i)));
        }
        events.push(serde_json::json!({
            "event": "progress_tick", "ts": "2026-05-07T12:00:10Z",
            "stage": "embeddings", "completed": 3, "total": 4,
        }));
        let dir = write_run_jsonl(tmp.path(), "full-pipeline", "run-tick-completed", &events);
        let s = derive_run_state_uncached(&dir);
        assert_eq!(s.progress.completed, 3);
        assert_eq!(s.progress.total, Some(4));
    }

    #[test]
    fn derive_falls_back_to_leaf_count_when_latest_tick_lacks_completed() {
        // Older runs (and the preflight tick) carry no `completed`:
        // the leaf count stays the numerator.
        clear_derive_cache_for_tests();
        let tmp = tempfile::tempdir().unwrap();
        let mut events = vec![
            serde_json::json!({"event": "cycle_start", "ts": "2026-05-07T12:00:00Z"}),
            serde_json::json!({
                "event": "progress_tick", "ts": "2026-05-07T12:00:01Z",
                "stage": "extract", "completed": 1, "total": 9,
            }),
        ];
        for i in 0..5 {
            events.extend(leaf_pair(&format!("000{}", i), &format!("k{}", i)));
        }
        events.push(serde_json::json!({
            "event": "progress_tick", "ts": "2026-05-07T12:00:10Z",
            "stage": "preflight", "total": 9,
        }));
        let dir = write_run_jsonl(tmp.path(), "full-pipeline", "run-tick-legacy", &events);
        let s = derive_run_state_uncached(&dir);
        assert_eq!(s.progress.completed, 5);
        assert_eq!(s.progress.total, Some(9));
    }

    #[test]
    fn derive_progress_tick_overrides_begin_event_stage() {
        // Begin events also carry the `stage` field; the latest
        // progress_tick wins (it's emitted at stage transitions
        // BETWEEN call begins on stages with no calls yet — e.g. the
        // moment insights starts but its single LLM call is still
        // pending its begin event).
        clear_derive_cache_for_tests();
        let tmp = tempfile::tempdir().unwrap();
        let dir = write_run_jsonl(
            tmp.path(),
            "full-pipeline",
            "run-x",
            &[
                serde_json::json!({"event": "cycle_start", "ts": "2026-05-07T12:00:00Z"}),
                serde_json::json!({
                    "event": "begin", "call_id": "0001", "stage": "extract",
                }),
                serde_json::json!({"event": "end", "call_id": "0001", "success": true}),
                serde_json::json!({
                    "event": "progress_tick",
                    "ts": "2026-05-07T12:00:30Z",
                    "stage": "insights",
                    "bar_position": 0.85,
                }),
            ],
        );
        let s = derive_run_state_uncached(&dir);
        assert_eq!(s.progress.stage.as_deref(), Some("insights"));
        assert!((s.progress.bar_position.unwrap_or(0.0) - 0.85).abs() < 1e-6);
    }

    #[test]
    fn derive_cache_pause_resume_progresses_through_stages() {
        // Pre-warm the cache at the pause snapshot, then incrementally
        // append cycle 2 events (resume → entities → patterns →
        // insights). Each derive_run_state call must reflect the
        // freshest appended content — the cache must invalidate on
        // each jsonl mtime bump and the re-walk must override the
        // pre-pause stage.
        clear_derive_cache_for_tests();
        let tmp = tempfile::tempdir().unwrap();
        let dir = write_run_jsonl(
            tmp.path(),
            "full-pipeline",
            "run-x",
            &[
                serde_json::json!({"event": "cycle_start", "ts": "2026-05-07T12:00:00Z", "cycle_seq": 1, "pid": std::process::id()}),
                serde_json::json!({"event": "begin", "call_id": "0001", "stage": "entities"}),
                serde_json::json!({"event": "end", "call_id": "0001", "success": true}),
                serde_json::json!({"event": "progress_tick", "ts": "2026-05-07T12:00:10Z", "stage": "entities", "total": 24}),
                serde_json::json!({"event": "cycle_end", "ts": "2026-05-07T12:01:00Z", "reason": "sigterm"}),
            ],
        );
        // Simulate pause → paused.flag marker.
        let paused_flag = dir.join("paused.flag");
        std::fs::write(&paused_flag, "paused").unwrap();
        let paused_state = derive_run_state(&dir);
        assert_eq!(paused_state.status, "paused");
        assert_eq!(paused_state.progress.stage.as_deref(), Some("entities"));
        assert_eq!(paused_state.progress.total, Some(24));

        // Resume — drop paused.flag, sleep past fs mtime resolution,
        // then append cycle 2 events one stage at a time. derive_run_state
        // must observe the fresh stage on each call.
        std::thread::sleep(std::time::Duration::from_millis(20));
        std::fs::remove_file(&paused_flag).unwrap();
        let resume_pretick = derive_run_state(&dir);
        // paused.flag is gone, but cycle 1's cycle_end is still the
        // newest lifecycle event — no cycle is OPEN yet, so the run is
        // not actually running until cycle 2's cycle_start lands. This
        // used to read "running" off the alive pid alone; that is the
        // phantom-"running" bug (#1115): a run driven in-process by the
        // immortal chatbot sidecar keeps an alive pid forever, so a
        // wound-down cycle read "running" indefinitely and kept the UI's
        // idle refresh loop polling (the post-lock greyout driver). A
        // closed cycle is "paused" until a new cycle_start reopens it.
        assert_eq!(resume_pretick.status, "paused",
                   "flag removed but cycle still closed → paused until cycle 2 cycle_start");

        let jsonl = dir.join("llm-calls.jsonl");
        let append = |events: &[serde_json::Value]| {
            use std::io::Write;
            let body: String = events.iter()
                .map(|e| serde_json::to_string(e).unwrap() + "\n")
                .collect();
            let mut f = std::fs::OpenOptions::new()
                .append(true)
                .open(&jsonl)
                .unwrap();
            f.write_all(body.as_bytes()).unwrap();
        };

        // Cycle 2 cycle_start.
        std::thread::sleep(std::time::Duration::from_millis(20));
        append(&[serde_json::json!({"event": "cycle_start", "ts": "2026-05-07T12:02:00Z", "cycle_seq": 2, "is_resume": true, "pid": std::process::id()})]);
        let s = derive_run_state(&dir);
        assert_eq!(s.status, "running");
        // No cycle 2 progress_tick yet → latest_stage_from_begin still
        // resolves to cycle 1's last entities tick.
        assert_eq!(s.progress.stage.as_deref(), Some("entities"));

        // Cycle 2: entities tick.
        std::thread::sleep(std::time::Duration::from_millis(20));
        append(&[serde_json::json!({"event": "progress_tick", "ts": "2026-05-07T12:02:01Z", "stage": "entities", "total": 24})]);
        let s = derive_run_state(&dir);
        assert_eq!(s.progress.stage.as_deref(), Some("entities"));
        assert_eq!(s.progress.total, Some(24));

        // Cycle 2: patterns tick.
        std::thread::sleep(std::time::Duration::from_millis(20));
        append(&[serde_json::json!({"event": "progress_tick", "ts": "2026-05-07T12:02:10Z", "stage": "patterns", "total": 36})]);
        let s = derive_run_state(&dir);
        assert_eq!(s.progress.stage.as_deref(), Some("patterns"),
                   "cycle 2's patterns tick must override the cached entities snapshot");
        assert_eq!(s.progress.total, Some(36));

        // Cycle 2: insights tick.
        std::thread::sleep(std::time::Duration::from_millis(20));
        append(&[serde_json::json!({"event": "progress_tick", "ts": "2026-05-07T12:02:20Z", "stage": "insights", "total": 37, "in_flight_calls": 1})]);
        let s = derive_run_state(&dir);
        assert_eq!(s.progress.stage.as_deref(), Some("insights"),
                   "cycle 2's insights tick must advance the bar past the cached entities snapshot; got {:?}", s.progress.stage);
        assert_eq!(s.progress.total, Some(37));
    }

    #[test]
    fn derive_completed_dedupes_cross_cycle_redo_by_cache_key() {
        // When cycle 2 resumes mid-stage, the rerun re-emits begin/end
        // pairs for cycle 1's already-successful calls (rerun short-
        // circuits via the LLM cache — second end has the same
        // cache_key, cached=true). Both ends land in the jsonl but
        // they represent ONE pipeline work unit, not two. `completed`
        // must dedupe by cache_key; otherwise it inflates past `total`
        // every restart by the size of the prior cycle's successful
        // set, which clamps the bar at 'N/N' until the run ends.
        clear_derive_cache_for_tests();
        let tmp = tempfile::tempdir().unwrap();
        let dir = write_run_jsonl(
            tmp.path(),
            "full-pipeline", "run-x",
            &[
                // Cycle 1: 2 successful calls with distinct cache_keys.
                serde_json::json!({"event": "cycle_start", "ts": "2026-05-07T12:00:00Z", "cycle_seq": 1, "pid": std::process::id()}),
                serde_json::json!({"event": "begin", "call_id": "0001", "stage": "extract"}),
                serde_json::json!({"event": "end",   "call_id": "0001", "success": true, "cache_key": "KEY-A"}),
                serde_json::json!({"event": "begin", "call_id": "0002", "stage": "extract"}),
                serde_json::json!({"event": "end",   "call_id": "0002", "success": true, "cache_key": "KEY-B"}),
                serde_json::json!({"event": "cycle_end", "ts": "2026-05-07T12:01:00Z", "reason": "sigterm"}),
                // Cycle 2: redoes the 2 calls (same cache_keys, cache
                // hits) + makes 1 fresh call (new cache_key).
                serde_json::json!({"event": "cycle_start", "ts": "2026-05-07T12:02:00Z", "cycle_seq": 2, "is_resume": true, "pid": std::process::id()}),
                serde_json::json!({"event": "begin", "call_id": "0003", "stage": "extract"}),
                serde_json::json!({"event": "end",   "call_id": "0003", "success": true, "cache_key": "KEY-A", "cached": true}),
                serde_json::json!({"event": "begin", "call_id": "0004", "stage": "extract"}),
                serde_json::json!({"event": "end",   "call_id": "0004", "success": true, "cache_key": "KEY-B", "cached": true}),
                serde_json::json!({"event": "begin", "call_id": "0005", "stage": "entities"}),
                serde_json::json!({"event": "end",   "call_id": "0005", "success": true, "cache_key": "KEY-C"}),
            ],
        );
        let s = derive_run_state_uncached(&dir);
        // 4 successful ends total in the jsonl; 3 distinct cache_keys
        // (A, B, C) representing 3 unique work units. `completed` must
        // count 3, not 4.
        assert_eq!(s.progress.completed, 3,
                   "completed should dedupe cross-cycle redo by cache_key (3 distinct keys A/B/C); got {}",
                   s.progress.completed);
    }

    #[test]
    fn derive_completed_no_cache_key_counts_individually() {
        // Older runs (or future event shapes) may omit `cache_key`
        // from the end event. Treat each such leaf as unique so the
        // count stays correct on the back-compat path.
        clear_derive_cache_for_tests();
        let tmp = tempfile::tempdir().unwrap();
        let dir = write_run_jsonl(
            tmp.path(),
            "full-pipeline", "run-x",
            &[
                serde_json::json!({"event": "cycle_start", "ts": "2026-05-07T12:00:00Z", "cycle_seq": 1, "pid": std::process::id()}),
                serde_json::json!({"event": "begin", "call_id": "0001", "stage": "extract"}),
                serde_json::json!({"event": "end",   "call_id": "0001", "success": true}),
                serde_json::json!({"event": "begin", "call_id": "0002", "stage": "extract"}),
                serde_json::json!({"event": "end",   "call_id": "0002", "success": true}),
            ],
        );
        let s = derive_run_state_uncached(&dir);
        assert_eq!(s.progress.completed, 2,
                   "no-cache_key leaves count individually; got {}", s.progress.completed);
    }

    #[test]
    fn derive_pause_resume_picks_up_post_resume_stage() {
        // Pause-then-resume sequence: cycle 1 reaches entities and is
        // paused (SIGTERM cycle_end); cycle 2 (cycle_seq=2, is_resume)
        // replays entities then advances through patterns / insights.
        // The latest progress_tick across BOTH cycles must drive
        // `state.progress` — i.e. cycle 2's stage label / total must
        // override cycle 1's pre-pause snapshot.
        clear_derive_cache_for_tests();
        let tmp = tempfile::tempdir().unwrap();
        let dir = write_run_jsonl(
            tmp.path(),
            "full-pipeline",
            "run-x",
            &[
                // Cycle 1 — entities, pause.
                serde_json::json!({"event": "cycle_start", "ts": "2026-05-07T12:00:00Z", "cycle_seq": 1, "pid": std::process::id()}),
                serde_json::json!({"event": "begin", "call_id": "0001", "stage": "entities"}),
                serde_json::json!({"event": "end", "call_id": "0001", "success": true}),
                serde_json::json!({"event": "progress_tick", "ts": "2026-05-07T12:00:10Z", "stage": "entities", "total": 24}),
                serde_json::json!({"event": "cycle_end", "ts": "2026-05-07T12:01:00Z", "reason": "sigterm"}),
                // Cycle 2 (resume) — entities → patterns → insights.
                serde_json::json!({"event": "cycle_start", "ts": "2026-05-07T12:02:00Z", "cycle_seq": 2, "is_resume": true, "pid": std::process::id()}),
                serde_json::json!({"event": "progress_tick", "ts": "2026-05-07T12:02:01Z", "stage": "entities", "total": 24}),
                serde_json::json!({"event": "begin", "call_id": "0023", "stage": "entities"}),
                serde_json::json!({"event": "end", "call_id": "0023", "success": true}),
                serde_json::json!({"event": "progress_tick", "ts": "2026-05-07T12:02:10Z", "stage": "patterns", "total": 36}),
                serde_json::json!({"event": "begin", "call_id": "0029", "stage": "patterns"}),
                serde_json::json!({"event": "end", "call_id": "0029", "success": true}),
                serde_json::json!({"event": "progress_tick", "ts": "2026-05-07T12:02:20Z", "stage": "insights", "total": 37, "in_flight_calls": 1}),
            ],
        );
        let s = derive_run_state(&dir);
        assert_eq!(s.status, "running", "no terminator after cycle 2 resume → running");
        assert_eq!(s.progress.stage.as_deref(), Some("insights"),
                   "latest progress_tick stage must win across cycles; got {:?}", s.progress.stage);
        assert_eq!(s.progress.total, Some(37),
                   "latest progress_tick total must win across cycles; got {:?}", s.progress.total);
        // Cycle 1 + cycle 2 leaves: 0001 + 0023 + 0029 = 3 successes.
        assert_eq!(s.progress.completed, 3, "leaves across cycles");
    }

    #[test]
    fn derive_cache_concurrent_walkers_no_stale_poisoning() {
        // Under concurrent list_runs calls + a writer thread appending
        // progress_ticks, a slow walker can complete AFTER a fast
        // walker and overwrite the cache with an older (key, derived)
        // pair. Subsequent calls must still observe the freshest jsonl
        // content (i.e. mtime-key staleness must not persist beyond
        // one call).
        clear_derive_cache_for_tests();
        let tmp = tempfile::tempdir().unwrap();
        let dir = write_run_jsonl(
            tmp.path(),
            "full-pipeline",
            "run-x",
            &[
                serde_json::json!({"event": "cycle_start", "ts": "2026-05-07T12:00:00Z", "cycle_seq": 1}),
                serde_json::json!({"event": "progress_tick", "ts": "2026-05-07T12:00:01Z", "stage": "extract", "total": 10}),
            ],
        );
        let jsonl_path = dir.join("llm-calls.jsonl");
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        // Writer thread: appends progress_ticks every few ms, advancing
        // stage entities→patterns→insights→embeddings + bumping total.
        let writer_jsonl = jsonl_path.clone();
        let writer_stop = stop.clone();
        let writer = std::thread::spawn(move || {
            let stages = ["entities", "patterns", "insights", "embeddings"];
            let mut total = 11u64;
            let mut idx = 0;
            while !writer_stop.load(std::sync::atomic::Ordering::Relaxed) {
                let stage = stages[idx % stages.len()];
                idx += 1;
                total += 1;
                let line = format!(
                    "{}\n",
                    serde_json::json!({
                        "event": "progress_tick",
                        "ts": format!("2026-05-07T12:00:{:02}Z", (idx % 60) + 2),
                        "stage": stage,
                        "total": total,
                    })
                );
                let mut f = std::fs::OpenOptions::new()
                    .append(true)
                    .open(&writer_jsonl)
                    .unwrap();
                use std::io::Write;
                f.write_all(line.as_bytes()).unwrap();
                drop(f);
                std::thread::sleep(std::time::Duration::from_micros(500));
            }
            total
        });
        // Reader threads: hammer derive_run_state for 200ms, looking
        // for ANY return whose `total` lags behind the writer thread's
        // most recent insertion at observation time.
        let mut readers = Vec::new();
        for _ in 0..4 {
            let r_dir = dir.clone();
            readers.push(std::thread::spawn(move || {
                let mut max_seen: u64 = 0;
                let deadline = std::time::Instant::now()
                    + std::time::Duration::from_millis(200);
                while std::time::Instant::now() < deadline {
                    let d = derive_run_state(&r_dir);
                    if let Some(t) = d.progress.total {
                        if t > max_seen { max_seen = t; }
                    }
                }
                max_seen
            }));
        }
        std::thread::sleep(std::time::Duration::from_millis(150));
        stop.store(true, std::sync::atomic::Ordering::Relaxed);
        let final_total = writer.join().unwrap();
        let max_seen: u64 = readers.into_iter().map(|h| h.join().unwrap()).max().unwrap_or(0);
        // Final read after the writer stopped — should always see the
        // freshest content (no concurrent invalidator left).
        let after = derive_run_state(&dir);
        assert_eq!(
            after.progress.total, Some(final_total),
            "after writer stops, derive must see the freshest total (= {}); got {:?}. \
             Readers' max during concurrent run = {}",
            final_total, after.progress.total, max_seen,
        );
    }

    #[test]
    fn derive_cache_returns_cached_when_jsonl_unchanged() {
        // First call walks the file; second call hits the cache and
        // returns the SAME shape without re-walking. Force this by
        // walking, mutating one in-memory field, calling again, and
        // verifying the cache-served value still matches.
        clear_derive_cache_for_tests();
        let tmp = tempfile::tempdir().unwrap();
        let dir = write_run_jsonl(
            tmp.path(),
            "full-pipeline",
            "run-x",
            &[
                serde_json::json!({"event": "cycle_start", "ts": "2026-05-07T12:00:00Z"}),
                serde_json::json!({"event": "begin", "call_id": "0001", "stage": "extract"}),
                serde_json::json!({"event": "end", "call_id": "0001", "success": true}),
            ],
        );
        let first = derive_run_state(&dir);
        assert_eq!(first.progress.completed, 1);
        // Append directly without flushing mtime — read again. Naive
        // re-walk would pick up the new event, cache must NOT (mtime
        // hasn't progressed within the same nanosecond).
        let second = derive_run_state(&dir);
        assert_eq!(second.progress.completed, first.progress.completed);
        assert_eq!(second.progress.in_flight_calls, first.progress.in_flight_calls);
    }

    #[test]
    fn derive_cache_invalidates_when_paused_flag_appears() {
        // paused.flag is a runtime control marker the runner doesn't
        // emit. Without it in the cache key, a `set_run_status
        // "paused"` would be invisible until the next jsonl event
        // landed (which on a paused-ergo-dead runner is never).
        clear_derive_cache_for_tests();
        let tmp = tempfile::tempdir().unwrap();
        let dir = write_run_jsonl(
            tmp.path(),
            "full-pipeline",
            "run-x",
            &[serde_json::json!({"event": "cycle_start", "ts": "2026-05-07T12:00:00Z"})],
        );
        // First call — running.
        assert_eq!(derive_run_state(&dir).status, "running");
        // Drop paused.flag without touching the jsonl. Without the
        // marker mtime in the cache key, the second call would still
        // return "running" from the stale cache entry.
        std::fs::write(dir.join("paused.flag"), "user paused").unwrap();
        assert_eq!(derive_run_state(&dir).status, "paused");
    }

    #[test]
    fn derive_cache_invalidates_when_paused_flag_removed() {
        // Inverse: removing paused.flag (resume_run does this before
        // the runner re-emits cycle_start) must drop the cached
        // "paused" so the very next list_runs sees "running".
        clear_derive_cache_for_tests();
        let tmp = tempfile::tempdir().unwrap();
        let dir = write_run_jsonl(
            tmp.path(),
            "full-pipeline",
            "run-x",
            &[serde_json::json!({"event": "cycle_start", "ts": "2026-05-07T12:00:00Z"})],
        );
        std::fs::write(dir.join("paused.flag"), "u").unwrap();
        assert_eq!(derive_run_state(&dir).status, "paused");
        // Resume path: drop the marker.
        std::fs::remove_file(dir.join("paused.flag")).unwrap();
        assert_eq!(derive_run_state(&dir).status, "running");
    }

    #[test]
    fn derive_cache_invalidates_when_jsonl_mtime_changes() {
        clear_derive_cache_for_tests();
        let tmp = tempfile::tempdir().unwrap();
        let dir = write_run_jsonl(
            tmp.path(),
            "full-pipeline",
            "run-x",
            &[
                serde_json::json!({"event": "cycle_start", "ts": "2026-05-07T12:00:00Z"}),
                serde_json::json!({"event": "begin", "call_id": "0001", "stage": "extract"}),
                serde_json::json!({"event": "end", "call_id": "0001", "success": true}),
            ],
        );
        let first = derive_run_state(&dir);
        assert_eq!(first.progress.completed, 1);

        // Sleep just past the FS mtime resolution so the rewrite below
        // bumps the mtime visibly. macOS HFS+/APFS = 1ns; ext4 = 1ns;
        // some FUSE / network mounts = 1s. 50ms covers all.
        std::thread::sleep(std::time::Duration::from_millis(50));

        // Append a new completed call; rewrite the file so mtime changes.
        let new_events = [serde_json::json!({"event": "cycle_start", "ts": "2026-05-07T12:00:00Z"}),
            serde_json::json!({"event": "begin", "call_id": "0001", "stage": "extract"}),
            serde_json::json!({"event": "end", "call_id": "0001", "success": true}),
            serde_json::json!({"event": "begin", "call_id": "0002", "stage": "extract"}),
            serde_json::json!({"event": "end", "call_id": "0002", "success": true})];
        let body = new_events
            .iter()
            .map(|e| serde_json::to_string(e).unwrap())
            .collect::<Vec<_>>()
            .join("\n")
            + "\n";
        std::fs::write(dir.join("llm-calls.jsonl"), body).unwrap();
        let second = derive_run_state(&dir);
        assert_eq!(second.progress.completed, 2, "mtime change must bust the cache");
    }

    #[test]
    fn derive_cache_invalidates_when_last_stage_marker_appears() {
        // Stage-5 marker is the only "completed" signal. The runner
        // materializes it deterministically when the actions stage
        // finishes; in some configurations the surrounding writes may
        // not bump the jsonl in the same nanosecond. Without the
        // marker mtime in the cache key, the cached "running" entry
        // would shadow the freshly-completed run on the next walk.
        clear_derive_cache_for_tests();
        let tmp = tempfile::tempdir().unwrap();
        let dir = write_run_jsonl(
            tmp.path(),
            "full-pipeline",
            "run-x",
            &[serde_json::json!({
                "event": "cycle_start",
                "ts": "2026-05-07T12:00:00Z",
                "pid": std::process::id(),
            })],
        );
        // First call — running (alive pid, no marker yet).
        assert_eq!(derive_run_state(&dir).status, "running");
        // Stage 5 finishes — marker materializes without touching the
        // jsonl. Second call must re-walk and flip to completed.
        write_last_stage_marker(&dir);
        assert_eq!(derive_run_state(&dir).status, "completed");
    }

    #[test]
    fn append_cycle_event_appends_one_line_with_event_field() {
        let tmp = tempfile::tempdir().unwrap();
        let jsonl = tmp.path().join("llm-calls.jsonl");
        std::fs::write(
            &jsonl,
            "{\"event\":\"cycle_start\",\"ts\":\"2026-05-07T12:00:00Z\"}\n",
        )
        .unwrap();
        let mut extras = serde_json::Map::new();
        extras.insert(
            "message".into(),
            serde_json::Value::String("user cancelled".into()),
        );
        append_cycle_event_to_jsonl(tmp.path(), "cycle_cancelled", extras);
        let body = std::fs::read_to_string(&jsonl).unwrap();
        let lines: Vec<&str> = body.lines().filter(|l| !l.is_empty()).collect();
        assert_eq!(lines.len(), 2, "second event appended on its own line");
        let last: serde_json::Value = serde_json::from_str(lines[1]).unwrap();
        assert_eq!(last["event"], "cycle_cancelled");
        assert_eq!(last["message"], "user cancelled");
        assert_eq!(last["schema"], "llm-calls/v1");
        // Every line in llm-calls.jsonl carries an ISO-Z `ts` (#353).
        // The Python emitter stamps `ts` in `_append_event_jsonl`;
        // this Rust emitter is a separate sibling that the runner's
        // cancel/error paths flow through. Pinning the invariant on
        // both sides catches drift if one is updated without the other.
        let ts = last["ts"].as_str().expect("ts present on every line");
        // ISO-Z shape: `YYYY-MM-DDTHH:MM:SSZ` — 20 chars, T at 10, Z at 19.
        assert_eq!(ts.len(), 20, "ts wrong length for ISO-Z: {ts:?}");
        assert!(ts.ends_with('Z'), "ts must end with Z: {ts:?}");
        assert_eq!(&ts[10..11], "T", "ts must have T at pos 10: {ts:?}");
        let (_, time_part) = ts[..ts.len() - 1].split_once('T').unwrap();
        assert_eq!(
            time_part.matches(':').count(),
            2,
            "ts time-portion must use colons (ISO-Z, not filename-safe dashes): {ts:?}",
        );
    }

    #[test]
    fn append_cycle_event_no_op_when_jsonl_missing() {
        // A run dir with no jsonl has no cycle to close: don't create
        // one.
        let tmp = tempfile::tempdir().unwrap();
        append_cycle_event_to_jsonl(tmp.path(), "cycle_cancelled", Default::default());
        assert!(!tmp.path().join("llm-calls.jsonl").exists());
    }

    #[test]
    fn materialize_inflight_returns_null_when_jsonl_absent() {
        let tmp = tempfile::tempdir().unwrap();
        let v = materialize_llm_stats_from_jsonl(tmp.path());
        assert!(v.is_null());
    }

    #[test]
    fn materialize_inflight_builds_calls_and_per_stage() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = write_run_jsonl(
            tmp.path(),
            "full-pipeline",
            "run-x",
            &[
                serde_json::json!({"event": "cycle_start", "ts": "2026-05-07T12:00:00Z"}),
                serde_json::json!({
                    "event": "begin", "call_id": "0001", "stage": "extract",
                    "model": "kimi-k2-6", "started_at_iso": "2026-05-07T12:00:01.000Z",
                }),
                serde_json::json!({
                    "event": "end", "call_id": "0001", "success": true,
                    "duration_ms": 1200, "prompt_tokens": 100,
                    "completion_tokens": 50, "ttft_ms": 250,
                    "reasoning_tokens": 10, "cached": false,
                }),
                serde_json::json!({
                    "event": "begin", "call_id": "0002", "stage": "extract",
                    "model": "kimi-k2-6", "started_at_iso": "2026-05-07T12:00:02.000Z",
                }),
                serde_json::json!({
                    "event": "end", "call_id": "0002", "success": true,
                    "duration_ms": 800, "prompt_tokens": 80,
                    "completion_tokens": 40, "ttft_ms": 200,
                    "cached": true, "cache_key": "abc",
                }),
                // In-flight third call — never gets an end event.
                serde_json::json!({
                    "event": "begin", "call_id": "0003", "stage": "patterns",
                    "model": "qwen3", "started_at_iso": "2026-05-07T12:00:03.000Z",
                }),
            ],
        );
        let v = materialize_llm_stats_from_jsonl(&dir);
        assert!(!v.is_null());
        assert_eq!(v["in_flight"], serde_json::Value::Bool(true));
        let calls = v["calls"].as_array().expect("calls array");
        assert_eq!(calls.len(), 3);
        // Order preserved (insertion order from begin events).
        assert_eq!(calls[0]["call_id"], "0001");
        assert_eq!(calls[2]["call_id"], "0003");
        // Unmatched begin on an IN-FLIGHT run → pending, NOT aborted.
        // The discriminator in materialize_llm_stats_from_jsonl uses
        // run_terminated (cycle terminator on disk OR paused.flag) to
        // pick between pending (live) and aborted (run wound down).
        assert_eq!(calls[2]["pending"], true);
        assert_eq!(calls[2]["aborted"], false);
        assert!(calls[2]["success"].is_null(), "pending leaves success=null");
        assert!(calls[2]["error"].is_null(), "pending must NOT carry a synthetic error");
        assert_eq!(calls[2]["outcome"], "pending");
        // Cached call from end event preserved.
        assert_eq!(calls[1]["cached"], true);
        assert_eq!(calls[1]["cache_key"], "abc");
        // Per-stage rollup: extract has 2 calls (1 cached, both
        // success); patterns has 1 pending (NOT aborted, NOT failed).
        let extract = &v["per_stage"]["extract"];
        assert_eq!(extract["calls_total"], 2);
        assert_eq!(extract["calls_cached"], 1);
        assert_eq!(extract["calls_failed"], 0);
        assert_eq!(extract["calls_aborted"], 0);
        assert_eq!(extract["calls_pending"], 0);
        assert_eq!(extract["outcomes"]["success"], 2);
        // Median duration of [800, 1200] = 1000.
        assert_eq!(extract["duration_ms"]["median"], 1000);
        assert_eq!(extract["ttft_ms"]["median"], 225);
        assert_eq!(extract["reasoning_tokens"]["total"], 10);
        let patterns = &v["per_stage"]["patterns"];
        assert_eq!(patterns["calls_total"], 1);
        assert_eq!(patterns["calls_pending"], 1);
        assert_eq!(patterns["calls_aborted"], 0);
        assert_eq!(patterns["calls_failed"], 0);
        assert_eq!(patterns["outcomes"]["pending"], 1);
        // Top-level totals reflect pending too: successful excludes pending.
        let totals = &v["totals"];
        assert_eq!(totals["calls"], 3);
        assert_eq!(totals["pending"], 1);
        assert_eq!(totals["aborted"], 0);
        assert_eq!(totals["successful"], 2);
        // Models used.
        let models = extract["models_used"].as_array().unwrap();
        assert_eq!(models.len(), 1);
        assert_eq!(models[0], "kimi-k2-6");
    }

    #[test]
    fn materialize_inflight_unmatched_begin_on_terminated_run_is_aborted() {
        // Discriminator side B: when the jsonl carries a terminator
        // (cycle_end / cycle_cancelled / cycle_error) OR a paused.flag
        // is on disk, unmatched begins are INCOMPLETE — the call's
        // begin landed but no end ever did, and never will from this
        // jsonl. Pre-#206 the call was tagged "cancelled" with a
        // synthetic Cancelled error; that polluted outcome stats and
        // confused paused-and-resumed-completed runs whose cycle-1
        // in-flight calls reported as failed.
        let tmp = tempfile::tempdir().unwrap();
        let dir = write_run_jsonl(
            tmp.path(),
            "full-pipeline",
            "run-x",
            &[
                serde_json::json!({"event": "cycle_start", "ts": "2026-05-07T12:00:00Z"}),
                serde_json::json!({
                    "event": "begin", "call_id": "0001", "stage": "extract",
                    "model": "kimi-k2-6", "started_at_iso": "2026-05-07T12:00:01.000Z",
                }),
                // No end event for 0001 — call was in flight when the
                // user clicked Cancel.
                serde_json::json!({"event": "cycle_cancelled", "ts": "2026-05-07T12:00:05Z"}),
            ],
        );
        let v = materialize_llm_stats_from_jsonl(&dir);
        let calls = v["calls"].as_array().unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0]["aborted"], true);
        assert!(calls[0]["success"].is_null(), "aborted leaves success=null");
        assert!(calls[0]["error"].is_null(), "aborted must NOT synthesize an error — the call didn't fail, the run wound down");
        assert_eq!(calls[0]["outcome"], "aborted");
        // pending field absent (or false) — the discriminator picked
        // the aborted branch.
        let pending = calls[0].get("pending").and_then(|v| v.as_bool()).unwrap_or(false);
        assert!(!pending, "terminated runs do NOT mark unmatched begins pending");
    }

    #[test]
    fn materialize_skip_marker_overrides_error_and_aborted() {
        // Issue #333: per-call user-skip marker scan. The Tauri
        // `skip_call` command writes `skipped_calls/<call_id>` while
        // a call is in flight; the materializer reads the marker and
        // stamps `skipped=true`, nulls the error payload, and clears
        // the aborted flag so the outcome classifier produces
        // `skipped` (priority over pending and aborted).
        //
        // This test covers two configurations under one run:
        //   0001 — wrapper finalized the call with an error payload
        //          (the user clicked ✕ mid-stream, _SkippedByUser
        //          raised, the wrapper recorded the exception in the
        //          end event), then the marker wins.
        //   0002 — call has only a begin event (no end ever fired)
        //          AND a marker. The aborted default would normally
        //          take over here; the marker overrides.
        let tmp = tempfile::tempdir().unwrap();
        let dir = write_run_jsonl(
            tmp.path(),
            "full-pipeline",
            "run-x",
            &[
                serde_json::json!({"event": "cycle_start", "ts": "2026-05-12T10:00:00Z"}),
                serde_json::json!({
                    "event": "begin", "call_id": "0001", "stage": "extract",
                    "model": "kimi-k2-6", "started_at_iso": "2026-05-12T10:00:01.000Z",
                }),
                serde_json::json!({
                    "event": "end", "call_id": "0001",
                    "duration_ms": 1200, "success": false,
                    "error": {
                        "class": "retry._SkippedByUser",
                        "message": "skipped by user (call_id=0001)",
                    },
                    "model": "kimi-k2-6", "mode": "tinfoil",
                }),
                serde_json::json!({
                    "event": "begin", "call_id": "0002", "stage": "extract",
                    "model": "kimi-k2-6", "started_at_iso": "2026-05-12T10:00:02.000Z",
                }),
                // No end for 0002; would default to aborted.
                serde_json::json!({"event": "cycle_cancelled", "ts": "2026-05-12T10:00:05Z"}),
            ],
        );
        // Drop markers for both calls.
        let skip_dir = dir.join("skipped_calls");
        std::fs::create_dir_all(&skip_dir).unwrap();
        std::fs::write(skip_dir.join("0001"), "").unwrap();
        std::fs::write(skip_dir.join("0002"), "").unwrap();

        let v = materialize_llm_stats_from_jsonl(&dir);
        let calls = v["calls"].as_array().unwrap();
        let by_id: std::collections::HashMap<&str, &serde_json::Value> = calls
            .iter()
            .map(|c| (c["call_id"].as_str().unwrap(), c))
            .collect();

        // 0001 — wrapper finalized, marker overrode.
        assert_eq!(by_id["0001"]["skipped"], true);
        assert_eq!(by_id["0001"]["aborted"], false);
        assert!(by_id["0001"]["error"].is_null(),
                "skip marker nulls error — user signal, not a failure");
        assert_eq!(by_id["0001"]["outcome"], "skipped");

        // 0002 — would have been aborted; marker wins.
        assert_eq!(by_id["0002"]["skipped"], true);
        assert_eq!(by_id["0002"]["aborted"], false);
        assert_eq!(by_id["0002"]["outcome"], "skipped");

        // totals.skipped surfaces alongside aborted / failed.
        assert_eq!(v["totals"]["skipped"], 2);
        assert_eq!(v["totals"]["aborted"], 0);

        // per_stage carries calls_skipped.
        let extract = v["per_stage"]["extract"].as_object().unwrap();
        assert_eq!(extract["calls_skipped"], 2);
        assert_eq!(extract["calls_aborted"], 0);
    }

    #[test]
    fn materialize_inflight_paused_flag_treats_run_as_terminated() {
        // paused.flag is the runtime control marker — when present the
        // runner is dead and unmatched begins are aborted (not
        // pending). The user can resume; the runner restarts from the
        // latest phase marker and redoes whatever work was in flight,
        // so calling these "failed" lies about the call's outcome.
        let tmp = tempfile::tempdir().unwrap();
        let dir = write_run_jsonl(
            tmp.path(),
            "full-pipeline",
            "run-x",
            &[
                serde_json::json!({"event": "cycle_start", "ts": "2026-05-07T12:00:00Z"}),
                serde_json::json!({
                    "event": "begin", "call_id": "0001", "stage": "extract",
                    "model": "kimi-k2-6", "started_at_iso": "2026-05-07T12:00:01.000Z",
                }),
            ],
        );
        std::fs::write(dir.join("paused.flag"), "user paused").unwrap();
        let v = materialize_llm_stats_from_jsonl(&dir);
        let calls = v["calls"].as_array().unwrap();
        assert_eq!(calls[0]["aborted"], true);
        assert_eq!(calls[0]["outcome"], "aborted");
        let pending = calls[0].get("pending").and_then(|v| v.as_bool()).unwrap_or(false);
        assert!(!pending);
    }

    #[test]
    fn materialize_paused_then_resumed_running_run_splits_orphans_from_in_flight() {
        // Issue #206 follow-up (s9e3 mid-resume): a paused-and-resumed
        // run that is currently RUNNING in cycle 2 has TWO classes of
        // unmatched begins on disk:
        //   - Cycle-1 orphans: SIGTERM cut their stream; the work is
        //     being redone in cycle 2. → INCOMPLETE (superseded).
        //   - Cycle-2 in-flight: response stream still arriving.
        //     → PENDING.
        //
        // Discriminator: the begin's cycle_seq vs the latest cycle's
        // seq. Pre-fix iterations of this test got both wrong:
        //   v1 (pre-#206): cycle_end sigterm tagged everything
        //                  cancelled→failed.
        //   v2 (cycle_start resets ended_at_iso): cycle-1 orphans
        //                  flipped to pending alongside cycle-2.
        //   v3 (per-call cycle_seq): cycle-1 → aborted,
        //                  cycle-2 → pending. This is v3.
        let tmp = tempfile::tempdir().unwrap();
        let dir = write_run_jsonl(
            tmp.path(),
            "full-pipeline",
            "run-x",
            &[
                // Cycle 1: pause-orphaned begin, cycle_end (sigterm).
                serde_json::json!({"event": "cycle_start", "ts": "2026-05-09T23-09-26Z", "cycle_seq": 1}),
                serde_json::json!({
                    "event": "begin", "call_id": "0001", "stage": "entities",
                    "model": "gpt-oss-120b", "started_at_iso": "2026-05-09T23:09:30.000Z",
                }),
                serde_json::json!({"event": "cycle_end", "ts": "2026-05-09T23-09-57Z", "reason": "sigterm"}),
                // Cycle 2: resume, fresh in-flight begin, NO terminator
                // yet (run is currently running).
                serde_json::json!({"event": "cycle_start", "ts": "2026-05-09T23-10-12Z", "cycle_seq": 2, "is_resume": true}),
                serde_json::json!({
                    "event": "begin", "call_id": "0002", "stage": "entities",
                    "model": "gpt-oss-120b", "started_at_iso": "2026-05-09T23:10:15.000Z",
                }),
            ],
        );
        let v = materialize_llm_stats_from_jsonl(&dir);
        let calls = v["calls"].as_array().unwrap();
        assert_eq!(calls.len(), 2);
        // Cycle-1 orphan: superseded by cycle 2's cycle_start →
        // aborted. Work was redone in cycle 2 (or is being
        // redone); this record is just an artifact.
        assert_eq!(calls[0]["call_id"], "0001");
        assert_eq!(calls[0]["aborted"], true);
        assert_eq!(calls[0]["outcome"], "aborted");
        assert_eq!(calls[0]["cycle_seq"], 1);
        // Cycle-2 in-flight: latest cycle, no terminator yet → pending.
        assert_eq!(calls[1]["call_id"], "0002");
        assert_eq!(calls[1]["pending"], true);
        assert_eq!(calls[1]["outcome"], "pending");
        assert_eq!(calls[1]["cycle_seq"], 2);
        // Top-level: run is in_flight, 1 pending, 1 aborted.
        assert_eq!(v["in_flight"], serde_json::Value::Bool(true));
        let totals = &v["totals"];
        assert_eq!(totals["pending"], 1);
        assert_eq!(totals["aborted"], 1);
        assert_eq!(totals["successful"], 0);
    }

    #[test]
    fn materialize_paused_then_resumed_completed_run_marks_orphan_call_aborted() {
        // Issue #206 follow-up: a paused-and-resumed-completed run had
        // its cycle-1 in-flight calls (begin landed, SIGTERM hit
        // before end) showing as "failed" in the per-call view of a
        // completed run. The work was redone in cycle 2 (LLM cache
        // accelerates the redo per the spec); these calls aren't
        // failures, they're just aborted records of superseded
        // work. Mirrors k955's on-disk shape (28 begins, 27 ends, 2
        // cycle_starts, 2 cycle_ends).
        let tmp = tempfile::tempdir().unwrap();
        let dir = write_run_jsonl(
            tmp.path(),
            "full-pipeline",
            "run-x",
            &[
                // Cycle 1: begin 0001, no end (paused mid-flight),
                // cycle_end (sigterm).
                serde_json::json!({"event": "cycle_start", "ts": "2026-05-09T22-40-14Z", "cycle_seq": 1}),
                serde_json::json!({
                    "event": "begin", "call_id": "0001", "stage": "extract",
                    "model": "kimi-k2-6", "started_at_iso": "2026-05-09T22:40:14.891Z",
                }),
                serde_json::json!({"event": "cycle_end", "ts": "2026-05-09T22-40-35Z", "reason": "sigterm"}),
                // Cycle 2: begin 0002, end 0002, cycle_end (atexit).
                serde_json::json!({"event": "cycle_start", "ts": "2026-05-09T22-40-44Z", "cycle_seq": 2, "is_resume": true}),
                serde_json::json!({
                    "event": "begin", "call_id": "0002", "stage": "extract",
                    "model": "kimi-k2-6", "started_at_iso": "2026-05-09T22:40:44.730Z",
                }),
                serde_json::json!({
                    "event": "end", "call_id": "0002",
                    "duration_ms": 17000, "success": true,
                    "prompt_tokens": 100, "completion_tokens": 50, "ttft_ms": 200,
                }),
                serde_json::json!({"event": "cycle_end", "ts": "2026-05-09T22-42-21Z", "reason": "atexit"}),
            ],
        );
        // Last-stage marker so the run derives as completed at the
        // run level (the user sees the run as Completed in the UI;
        // the call-level per-row status is what we're testing here).
        let p = dir.join("stages").join(stage_layout::EMBEDDINGS).join("phase_1_marker.json");
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(&p, "{}").unwrap();

        let v = materialize_llm_stats_from_jsonl(&dir);
        let calls = v["calls"].as_array().unwrap();
        assert_eq!(calls.len(), 2);
        // Cycle-1 orphan call is INCOMPLETE — not failed, not
        // cancelled, not pending. The work was redone in cycle 2.
        assert_eq!(calls[0]["call_id"], "0001");
        assert_eq!(calls[0]["aborted"], true);
        assert_eq!(calls[0]["outcome"], "aborted");
        assert!(calls[0]["error"].is_null(), "aborted calls must not synthesize an error");
        // Cycle-2 redo completed cleanly.
        assert_eq!(calls[1]["call_id"], "0002");
        assert_eq!(calls[1]["outcome"], "success");
        // Top-level totals: 1 aborted, 1 successful, 0 failed.
        let totals = &v["totals"];
        assert_eq!(totals["calls"], 2);
        assert_eq!(totals["successful"], 1);
        assert_eq!(totals["aborted"], 1);
        assert_eq!(totals["failed"], 0);
        assert_eq!(totals["pending"], 0);
        // Per-stage tally matches.
        let extract = &v["per_stage"]["extract"];
        assert_eq!(extract["calls_total"], 2);
        assert_eq!(extract["calls_aborted"], 1);
        assert_eq!(extract["calls_failed"], 0);
        assert_eq!(extract["outcomes"]["aborted"], 1);
        assert_eq!(extract["outcomes"]["success"], 1);
    }

    #[test]
    fn live_classifier_buckets_apitimeouterror_as_timeout_load() {
        // No ttft on the rec → timeout classifies as load (the
        // TTFT discriminator: tokens never flowed).
        let tmp = tempfile::tempdir().unwrap();
        let dir = write_run_jsonl(
            tmp.path(),
            "full-pipeline",
            "run-x",
            &[
                serde_json::json!({"event": "cycle_start", "ts": "2026-05-07T12:00:00Z"}),
                serde_json::json!({
                    "event": "begin", "call_id": "0001", "stage": "extract",
                    "model": "kimi-k2-6", "started_at_iso": "2026-05-07T12:00:01.000Z",
                }),
                serde_json::json!({
                    "event": "end", "call_id": "0001",
                    "success": false, "duration_ms": 1800,
                    "error": {"class": "openai.APITimeoutError", "message": "timeout"},
                }),
                serde_json::json!({"event": "cycle_end", "ts": "2026-05-07T12:00:30Z"}),
            ],
        );
        let v = materialize_llm_stats_from_jsonl(&dir);
        let calls = v["calls"].as_array().unwrap();
        assert_eq!(calls[0]["outcome"], "timeout (load)",
            "APITimeoutError with no ttft must classify as 'timeout (load)', not 'failed (X)'");
    }

    #[test]
    fn live_classifier_kernel_load_status_buckets_as_failed_load() {
        // #963: a no-exception kernel failure (`from_status`: success=false,
        // error=None) carries the kernel's categorized `llm_status` on the
        // end event. The live classifier must read it as authoritative —
        // LOAD -> `failed (load)`. Pre-fix the classifier never read
        // `llm_status` and, with no error class to match, fell through to
        // the `other` catch-all, so an injected/real LOAD mislabeled as
        // `failed (other)` (the run-details acceptance-shot bug).
        let tmp = tempfile::tempdir().unwrap();
        let dir = write_run_jsonl(
            tmp.path(),
            "full-pipeline",
            "run-x",
            &[
                serde_json::json!({"event": "cycle_start", "ts": "2026-06-29T00:00:00Z"}),
                serde_json::json!({
                    "event": "begin", "call_id": "0001", "stage": "extract",
                    "model": "gpt-oss-120b", "started_at_iso": "2026-06-29T00:00:01.000Z",
                    "attempt": 1,
                }),
                serde_json::json!({
                    "event": "end", "call_id": "0001",
                    "success": false, "duration_ms": 7000,
                    // No `error` object (the from_status path raised nothing)
                    // and no error class to heuristically bucket on.
                    "llm_status": "LOAD",
                }),
                serde_json::json!({"event": "cycle_end", "ts": "2026-06-29T00:00:30Z"}),
            ],
        );
        let v = materialize_llm_stats_from_jsonl(&dir);
        let calls = v["calls"].as_array().unwrap();
        assert_eq!(calls[0]["outcome"], "failed (load)",
            "no-exception LOAD must read llm_status and bucket as 'failed (load)', not 'failed (other)'");
    }

    #[test]
    fn live_classifier_no_llm_status_failure_stays_other() {
        // Regression guard for the fallback: a failure with neither an
        // `llm_status` nor an error class (e.g. a pre-kernel archived run)
        // still buckets to the `other` catch-all — the heuristic chain is
        // unchanged when `llm_status` is absent.
        let tmp = tempfile::tempdir().unwrap();
        let dir = write_run_jsonl(
            tmp.path(),
            "full-pipeline",
            "run-x",
            &[
                serde_json::json!({"event": "cycle_start", "ts": "2026-06-29T00:00:00Z"}),
                serde_json::json!({
                    "event": "begin", "call_id": "0001", "stage": "extract",
                    "model": "m", "started_at_iso": "2026-06-29T00:00:01.000Z",
                }),
                serde_json::json!({
                    "event": "end", "call_id": "0001",
                    "success": false, "duration_ms": 500,
                }),
                serde_json::json!({"event": "cycle_end", "ts": "2026-06-29T00:00:30Z"}),
            ],
        );
        let v = materialize_llm_stats_from_jsonl(&dir);
        let calls = v["calls"].as_array().unwrap();
        assert_eq!(calls[0]["outcome"], "failed (other)");
    }

    #[test]
    fn live_classifier_cap_hit_on_finish_reason_length() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = write_run_jsonl(
            tmp.path(),
            "full-pipeline",
            "run-x",
            &[
                serde_json::json!({"event": "cycle_start", "ts": "2026-05-07T12:00:00Z"}),
                serde_json::json!({
                    "event": "begin", "call_id": "0001", "stage": "actions",
                    "model": "m", "started_at_iso": "2026-05-07T12:00:01.000Z",
                }),
                serde_json::json!({
                    "event": "end", "call_id": "0001",
                    "success": true, "duration_ms": 800,
                    "finish_reason": "length",
                    "prompt_tokens": 1000, "completion_tokens": 200,
                }),
                serde_json::json!({"event": "cycle_end", "ts": "2026-05-07T12:00:05Z"}),
            ],
        );
        let v = materialize_llm_stats_from_jsonl(&dir);
        let calls = v["calls"].as_array().unwrap();
        assert_eq!(calls[0]["outcome"], "cap_hit (sizing)");
    }

    #[test]
    fn live_classifier_chain_aware_sampled_rebucket() {
        // The load-bearing chain-aware re-bucket: a successful leaf
        // whose chain has any /sample-N ancestor must classify as
        // "sampled" (not "success"). Pre-fix the live view showed
        // sample retries as green "ok"; post-rollup they showed
        // yellow "sampled". User: "I want consistency."
        let tmp = tempfile::tempdir().unwrap();
        let dir = write_run_jsonl(
            tmp.path(),
            "full-pipeline",
            "run-x",
            &[
                serde_json::json!({"event": "cycle_start", "ts": "2026-05-07T12:00:00Z"}),
                // Parent (work-reducing trigger).
                serde_json::json!({
                    "event": "begin", "call_id": "0001", "stage": "patterns",
                    "category": "work", "model": "m",
                    "started_at_iso": "2026-05-07T12:00:01.000Z",
                }),
                serde_json::json!({
                    "event": "end", "call_id": "0001",
                    "success": false, "duration_ms": 1000,
                    "error": {"class": "openai.APITimeoutError", "message": "t"},
                }),
                // Sample-1 retry succeeded with reduced facts.
                // Category mirrors the production format from
                // `category_for_retry` for the sizing sample cascade
                // (patterns / insights / actions / entities_dedupe):
                // `<stage>/sample-N - retry/sizing`.
                serde_json::json!({
                    "event": "begin", "call_id": "0002", "stage": "patterns",
                    "category": "patterns/sample-1 - retry/sizing", "model": "m",
                    "retry_of_call_id": "0001",
                    "started_at_iso": "2026-05-07T12:00:02.000Z",
                }),
                serde_json::json!({
                    "event": "end", "call_id": "0002",
                    "success": true, "duration_ms": 800,
                    "prompt_tokens": 500, "completion_tokens": 100,
                }),
                serde_json::json!({"event": "cycle_end", "ts": "2026-05-07T12:00:10Z"}),
            ],
        );
        let v = materialize_llm_stats_from_jsonl(&dir);
        let calls = v["calls"].as_array().unwrap();
        let leaf = calls.iter()
            .find(|c| c["call_id"] == "0002").unwrap();
        assert_eq!(leaf["outcome"], "success_sampled",
            "leaf with /sample- in chain must re-bucket success → success_sampled");
        // Parent unchanged — chain re-bucket only applies to leaves.
        let parent = calls.iter()
            .find(|c| c["call_id"] == "0001").unwrap();
        assert_eq!(parent["outcome"], "timeout (load)");
    }

    #[test]
    fn live_classifier_halve_chain_does_not_become_sampled() {
        // Halve children have categories like "split_00/half-1" —
        // NOT "/sample-". Don't accidentally re-bucket them as
        // "sampled". Defensive against a sloppy substring match.
        let tmp = tempfile::tempdir().unwrap();
        let dir = write_run_jsonl(
            tmp.path(),
            "full-pipeline",
            "run-x",
            &[
                serde_json::json!({"event": "cycle_start", "ts": "2026-05-07T12:00:00Z"}),
                serde_json::json!({
                    "event": "begin", "call_id": "0001", "stage": "extract",
                    "category": "split_00", "model": "m",
                    "started_at_iso": "2026-05-07T12:00:01.000Z",
                }),
                serde_json::json!({
                    "event": "end", "call_id": "0001",
                    "success": false, "duration_ms": 1000,
                    "error": {"class": "openai.APITimeoutError", "message": "t"},
                }),
                serde_json::json!({
                    "event": "begin", "call_id": "0002", "stage": "extract",
                    "category": "split_00/half-1", "model": "m",
                    "retry_of_call_id": "0001",
                    "started_at_iso": "2026-05-07T12:00:02.000Z",
                }),
                serde_json::json!({
                    "event": "end", "call_id": "0002",
                    "success": true, "duration_ms": 500,
                    "prompt_tokens": 500, "completion_tokens": 100,
                }),
                serde_json::json!({"event": "cycle_end", "ts": "2026-05-07T12:00:10Z"}),
            ],
        );
        let v = materialize_llm_stats_from_jsonl(&dir);
        let calls = v["calls"].as_array().unwrap();
        let leaf = calls.iter()
            .find(|c| c["call_id"] == "0002").unwrap();
        // half-1 ≠ sample-N → stays plain success.
        assert_eq!(leaf["outcome"], "success",
            "halve child must stay 'success', not re-bucket to 'sampled'");
    }

    #[test]
    fn not_embedded_warning_reflects_the_latest_embeddings_pass() {
        // The run-row badge's `not_embedded` is the state of the index after
        // the latest completed embeddings pass, across resumed cycles.
        let miss = || serde_json::json!({
            "event": "embeddings_result", "stage": "embeddings",
            "not_embedded": [{"kind": "document", "record_id": "guide.md"}],
        });
        let clean = || serde_json::json!({
            "event": "embeddings_result", "stage": "embeddings", "not_embedded": [],
        });
        let cycle = |seq: u64, mid: Vec<serde_json::Value>| {
            let mut evs = vec![serde_json::json!({
                "event": "cycle_start", "cycle_seq": seq, "ts": "2026-05-07T12:00:00Z"})];
            evs.extend(mid);
            evs.push(serde_json::json!({"event": "cycle_end", "ts": "2026-05-07T12:00:10Z"}));
            evs
        };
        let not_embedded = |name: &str, evs: Vec<serde_json::Value>| {
            let tmp = tempfile::tempdir().unwrap();
            let dir = write_run_jsonl(tmp.path(), "full-pipeline", name, &evs);
            materialize_llm_stats_from_jsonl(&dir)["warnings"]["not_embedded"].clone()
        };

        // Miss on a completed run → 1.
        assert_eq!(not_embedded("miss", cycle(1, vec![miss()])), 1);
        // A resumed pass that embedded it clears the warning.
        let mut evs = cycle(1, vec![miss()]);
        evs.extend(cycle(2, vec![clean()]));
        assert_eq!(not_embedded("recovered", evs), 0);
        // The same miss in both passes is still one record.
        let mut evs = cycle(1, vec![miss()]);
        evs.extend(cycle(2, vec![miss()]));
        assert_eq!(not_embedded("repeated", evs), 1);
        // A resume that skips embeddings keeps the previous result.
        let mut evs = cycle(1, vec![miss()]);
        evs.extend(cycle(2, vec![]));
        assert_eq!(not_embedded("skipped", evs), 1);
        // A malformed list counts nothing.
        let bad = serde_json::json!({"event": "embeddings_result", "not_embedded": 3});
        assert_eq!(not_embedded("malformed", cycle(1, vec![bad])), 0);
    }

    #[test]
    fn live_warnings_block_counts_leaves_only() {
        // The run-row banner reads the inflight payload's `warnings`
        // block. Counts MUST be leaf-only — a chain that timed out
        // then succeeded on retry shouldn't surface the intermediate
        // timeout in the banner. Pre-fix the live counter inflated
        // because every attempt contributed (msgj run had 15
        // intermediate timeouts but 0 leaf timeouts; banner showed
        // 17 flagged calls).
        let tmp = tempfile::tempdir().unwrap();
        let dir = write_run_jsonl(
            tmp.path(),
            "full-pipeline",
            "run-x",
            &[
                serde_json::json!({"event": "cycle_start", "ts": "2026-05-07T12:00:00Z"}),
                // Chain: timeout (parent) → success (leaf).
                serde_json::json!({
                    "event": "begin", "call_id": "0001", "stage": "extract",
                    "category": "split_00", "model": "m",
                    "started_at_iso": "2026-05-07T12:00:01.000Z",
                }),
                serde_json::json!({
                    "event": "end", "call_id": "0001",
                    "success": false, "duration_ms": 1000,
                    "error": {"class": "openai.APITimeoutError", "message": "t"},
                }),
                serde_json::json!({
                    "event": "begin", "call_id": "0002", "stage": "extract",
                    "category": "split_00", "model": "m",
                    "retry_of_call_id": "0001",
                    "started_at_iso": "2026-05-07T12:00:02.000Z",
                }),
                serde_json::json!({
                    "event": "end", "call_id": "0002",
                    "success": true, "duration_ms": 500,
                    "prompt_tokens": 500, "completion_tokens": 100,
                }),
                serde_json::json!({"event": "cycle_end", "ts": "2026-05-07T12:00:10Z"}),
            ],
        );
        let v = materialize_llm_stats_from_jsonl(&dir);
        let warnings = &v["warnings"];
        // Leaf 0002 is success → zero leaf timeouts.
        assert_eq!(warnings["timeouts"], 0,
            "intermediate timeout must NOT inflate leaf-only count");
    }

    #[test]
    fn live_warnings_block_carries_python_rollup_field_shape() {
        // Issue #189: the Rust live materializer's `warnings` block
        // must mirror Python's leaf-aware rollup field shape so the
        // run-row banner sums consistently across in-flight + post-run
        // states. Vocabulary follows the post-#190 + #225 + #232 spec.
        // input_overflows stays 0 (in-memory-only `_call_warnings`
        // counter in Python; can't be derived from jsonl alone).
        // Issues #225 / #232: `empty_responses` and `interrupted` ARE
        // derivable now (counts events carry the flag), so they
        // surface non-zero from the leaf-bucket walk above —
        // dropped the pre-#225 0-only contract.
        let tmp = tempfile::tempdir().unwrap();
        let dir = write_run_jsonl(
            tmp.path(),
            "full-pipeline",
            "run-w",
            &[
                serde_json::json!({"event": "cycle_start", "ts": "2026-05-08T12:00:00Z"}),
                serde_json::json!({
                    "event": "begin", "call_id": "0001", "stage": "extract",
                    "category": "doc-1", "model": "m",
                    "started_at_iso": "2026-05-08T12:00:01.000Z",
                }),
                serde_json::json!({
                    "event": "end", "call_id": "0001",
                    "success": true, "duration_ms": 100,
                    "finish_reason": "length",
                    "prompt_tokens": 100, "completion_tokens": 4096,
                }),
                serde_json::json!({"event": "cycle_end", "ts": "2026-05-08T12:00:02Z"}),
            ],
        );
        let v = materialize_llm_stats_from_jsonl(&dir);
        let w = v["warnings"].as_object().expect("warnings is an object");
        // All required keys present. cap_hit / timeout already cover
        // those failure shapes via their sizing / load suffix.
        for key in [
            "cap_hits", "empty_responses", "interrupted",
            "input_overflows", "timeouts", "success_empty", "parse_errors",
            "sampled", "reasoning_off", "failed",
        ] {
            assert!(w.contains_key(key),
                "warnings missing required key {}: {:?}", key, w);
        }
        // The cap_hit leaf is counted under cap_hits (plural).
        assert_eq!(w["cap_hits"], 1,
            "leaf finish_reason=length must surface as cap_hits=1");
        // empty_responses + interrupted both 0 in this fixture —
        // only the cap_hit leaf is present. Pin this so a regression
        // that double-counts surfaces immediately.
        assert_eq!(w["empty_responses"], 0);
        assert_eq!(w["interrupted"], 0);
        // input_overflows stays 0 — in-memory-only counter, not in jsonl.
        assert_eq!(w["input_overflows"], 0);
    }

    #[test]
    fn live_classifier_empty_response_from_counts_event() {
        // Wire-empty extract call: complete() raises
        // `_EmptyResponse`, wrapper finalizes failure and emits a
        // counts event with empty_response=true. The materializer
        // reads the flag from counts and the classifier routes to
        // OUTCOME_EMPTY_RESPONSE.
        let tmp = tempfile::tempdir().unwrap();
        let dir = write_run_jsonl(
            tmp.path(),
            "full-pipeline",
            "run-empty",
            &[
                serde_json::json!({"event": "cycle_start", "ts": "2026-05-10T04:00:00Z"}),
                serde_json::json!({
                    "event": "begin", "call_id": "0001", "stage": "extract",
                    "category": "doc-1", "model": "kimi-k2-6",
                    "started_at_iso": "2026-05-10T04:00:01.000Z",
                    "prompt_tokens_est": 14000,
                }),
                serde_json::json!({
                    "event": "end", "call_id": "0001",
                    "success": false, "duration_ms": 1412000,
                    "error": {"class": "retry._EmptyResponse",
                              "message": "empty_response (stage=extract)"},
                    "prompt_tokens": 0, "completion_tokens": 0,
                    "finish_reason": serde_json::Value::Null,
                }),
                serde_json::json!({
                    "event": "counts", "call_id": "0001",
                    "input": serde_json::Value::Null,
                    "output": serde_json::Value::Null,
                    "empty_response": true,
                }),
                serde_json::json!({"event": "cycle_end", "ts": "2026-05-10T04:24:06Z"}),
            ],
        );
        let v = materialize_llm_stats_from_jsonl(&dir);
        let calls = v["calls"].as_array().unwrap();
        assert_eq!(calls[0]["outcome"], "empty_response (load)");
        // The wire-cut response's 0 must NOT clobber the begin-time
        // prompt-token estimate.
        assert_eq!(calls[0]["prompt_tokens"], 14000);
    }

    #[test]
    fn live_classifier_success_empty_from_kernel_status() {
        // entities_dedupe no-merges retry: the call SUCCEEDS with a valid
        // but empty result (`{"merges": []}`). The kernel stamps
        // llm_status=SUCCESS_EMPTY on the end event. That output shape has
        // no zero integer leaf, so `output_is_zero_size` misses it — the
        // classifier must fall back to the authoritative kernel status and
        // bucket as `success_empty`, not plain `success`. Regression: pre
        // -fix these rendered as a clean "ok" pill in the run-details modal.
        let tmp = tempfile::tempdir().unwrap();
        let dir = write_run_jsonl(
            tmp.path(),
            "full-pipeline",
            "run-se",
            &[
                serde_json::json!({"event": "cycle_start", "ts": "2026-05-10T04:00:00Z"}),
                serde_json::json!({
                    "event": "begin", "call_id": "0001", "stage": "entities",
                    "category": "entities_dedupe", "model": "gpt-oss-120b",
                    "started_at_iso": "2026-05-10T04:00:01.000Z",
                    "prompt_tokens_est": 1000,
                }),
                serde_json::json!({
                    "event": "end", "call_id": "0001",
                    "success": true, "duration_ms": 3000,
                    "llm_status": "SUCCESS_EMPTY",
                    "error": serde_json::Value::Null,
                    "prompt_tokens": 1000, "completion_tokens": 171,
                    "content_tokens": 6, "finish_reason": "stop",
                }),
                serde_json::json!({
                    "event": "counts", "call_id": "0001",
                    "input": serde_json::Value::Null,
                    "output": serde_json::json!({"merges": []}),
                }),
                serde_json::json!({"event": "cycle_end", "ts": "2026-05-10T04:24:06Z"}),
            ],
        );
        let v = materialize_llm_stats_from_jsonl(&dir);
        let calls = v["calls"].as_array().unwrap();
        assert_eq!(calls[0]["outcome"], "success_empty");
    }

    #[test]
    fn live_classifier_interrupted_from_counts_event() {
        // Partial-stream cut: bytes flowed, no terminating
        // finish_reason chunk; complete() raises
        // `_InterruptedResponse`. Counts event carries the flag;
        // interrupted routes to Load unconditionally (application-
        // level "stream cut with tokens" — same spec category as
        // transport-level RemoteProtocolError).
        let tmp = tempfile::tempdir().unwrap();
        let dir = write_run_jsonl(
            tmp.path(),
            "full-pipeline",
            "run-intr",
            &[
                serde_json::json!({"event": "cycle_start", "ts": "2026-05-10T04:00:00Z"}),
                serde_json::json!({
                    "event": "begin", "call_id": "0001", "stage": "extract",
                    "category": "doc-1", "model": "kimi-k2-6",
                    "started_at_iso": "2026-05-10T04:00:01.000Z",
                    "prompt_tokens_est": 6700,
                }),
                serde_json::json!({
                    "event": "end", "call_id": "0001",
                    "success": false, "duration_ms": 30000,
                    "error": {"class": "retry._InterruptedResponse",
                              "message": "interrupted (stage=extract)"},
                    "prompt_tokens": 0,
                    "completion_tokens": 42,  // streamed-text estimate
                    "finish_reason": serde_json::Value::Null,
                    "ttft_ms": 5000, "last_token_ms": 28000,
                }),
                serde_json::json!({
                    "event": "counts", "call_id": "0001",
                    "input": serde_json::Value::Null,
                    "output": serde_json::Value::Null,
                    "interrupted": true,
                }),
                serde_json::json!({"event": "cycle_end", "ts": "2026-05-10T04:00:31Z"}),
            ],
        );
        let v = materialize_llm_stats_from_jsonl(&dir);
        let calls = v["calls"].as_array().unwrap();
        assert_eq!(calls[0]["outcome"], "interrupted (load)");
        // Estimated completion_tokens from streamed text passes
        // through the materializer's truthy-overwrite check.
        assert_eq!(calls[0]["completion_tokens"], 42);
    }

    #[test]
    fn legacy_umbrella_class_name_still_classifies() {
        // Runs archived before the umbrella exception was split
        // carry the single legacy class name plus the kind in the
        // rec flag. The compat shim must still route them.
        let tmp = tempfile::tempdir().unwrap();
        let dir = write_run_jsonl(
            tmp.path(),
            "full-pipeline",
            "run-legacy",
            &[
                serde_json::json!({"event": "cycle_start", "ts": "2026-05-10T04:00:00Z"}),
                serde_json::json!({
                    "event": "begin", "call_id": "0001", "stage": "extract",
                    "category": "doc-1", "model": "kimi-k2-6",
                    "started_at_iso": "2026-05-10T04:00:01.000Z",
                }),
                serde_json::json!({
                    "event": "end", "call_id": "0001",
                    "success": false, "duration_ms": 1000,
                    "error": {"class": "retry._ErraticResponse",
                              "message": "erratic response: parse_error (stage=extract)"},
                }),
                serde_json::json!({
                    "event": "counts", "call_id": "0001",
                    "input": serde_json::Value::Null,
                    "output": serde_json::Value::Null,
                    "parse_error": true,
                }),
                serde_json::json!({"event": "cycle_end", "ts": "2026-05-10T04:00:10Z"}),
            ],
        );
        let v = materialize_llm_stats_from_jsonl(&dir);
        let calls = v["calls"].as_array().unwrap();
        assert_eq!(calls[0]["outcome"], "parse_error (sizing)");
    }

    #[test]
    fn live_classifier_kept_zero_with_reasoning_stays_success_empty() {
        // The post-stream-failure labels (empty_response /
        // interrupted / parse_error) are reserved for zero-content-
        // token failure shapes. Model emitted a clean valid empty
        // payload after burning reasoning tokens — that's a
        // legitimate "no findings applied" answer, not a failure;
        // the empty_response bucket must not false-positive here.
        let tmp = tempfile::tempdir().unwrap();
        let dir = write_run_jsonl(
            tmp.path(),
            "full-pipeline",
            "run-eras",
            &[
                serde_json::json!({"event": "cycle_start", "ts": "2026-05-10T04:00:00Z"}),
                serde_json::json!({
                    "event": "begin", "call_id": "0001", "stage": "patterns",
                    "category": "topic", "model": "kimi-k2-6",
                    "started_at_iso": "2026-05-10T04:00:01.000Z",
                }),
                serde_json::json!({
                    "event": "end", "call_id": "0001",
                    "success": true, "duration_ms": 14000,
                    "prompt_tokens": 400, "completion_tokens": 21000,
                    "reasoning_tokens": 20995,
                    "finish_reason": "stop", "ttft_ms": 100,
                }),
                serde_json::json!({
                    "event": "counts", "call_id": "0001",
                    "input": serde_json::Value::Null,
                    "output": {"patterns": 0},
                }),
                serde_json::json!({"event": "cycle_end", "ts": "2026-05-10T04:00:14Z"}),
            ],
        );
        let v = materialize_llm_stats_from_jsonl(&dir);
        let calls = v["calls"].as_array().unwrap();
        assert_eq!(calls[0]["outcome"], "success_empty");
    }

    #[test]
    fn live_classifier_kept_zero_no_reasoning_stays_success_empty() {
        // Discriminator regression guard: explicit reasoning_tokens=0
        // stays as success_empty (the legitimate "no findings"
        // shape). Mirrors the matching Python test.
        let tmp = tempfile::tempdir().unwrap();
        let dir = write_run_jsonl(
            tmp.path(),
            "full-pipeline",
            "run-empt",
            &[
                serde_json::json!({"event": "cycle_start", "ts": "2026-05-10T04:00:00Z"}),
                serde_json::json!({
                    "event": "begin", "call_id": "0001", "stage": "extract",
                    "category": "doc-1", "model": "kimi-k2-6",
                    "started_at_iso": "2026-05-10T04:00:01.000Z",
                }),
                serde_json::json!({
                    "event": "end", "call_id": "0001",
                    "success": true, "duration_ms": 1000,
                    "prompt_tokens": 200, "completion_tokens": 5,
                    "reasoning_tokens": 0,
                    "finish_reason": "stop", "ttft_ms": 100,
                }),
                serde_json::json!({
                    "event": "counts", "call_id": "0001",
                    "input": serde_json::Value::Null,
                    "output": {"facts": 0},
                }),
                serde_json::json!({"event": "cycle_end", "ts": "2026-05-10T04:00:02Z"}),
            ],
        );
        let v = materialize_llm_stats_from_jsonl(&dir);
        let calls = v["calls"].as_array().unwrap();
        assert_eq!(calls[0]["outcome"], "success_empty");
    }

    #[test]
    fn live_classifier_insights_empty_with_caps_is_success_empty() {
        // The insights stage records its primary entry counts FIRST
        // in `output`, then auxiliary cap fields. A clean empty result
        // (0 entries across the three buckets) must classify as
        // success_empty even though the cap ints are non-zero. Pre-fix
        // the live materializer summed every int and surfaced this as
        // plain `success`. Anchored on the live m7pp insights call
        // shape (0 entries, caps 10/6/4). Mirrors the Python test.
        let tmp = tempfile::tempdir().unwrap();
        let dir = write_run_jsonl(
            tmp.path(),
            "full-pipeline",
            "run-ins",
            &[
                serde_json::json!({"event": "cycle_start", "ts": "2026-05-10T04:00:00Z"}),
                serde_json::json!({
                    "event": "begin", "call_id": "0001", "stage": "insights",
                    "category": "insights", "model": "kimi-k2-6",
                    "started_at_iso": "2026-05-10T04:00:01.000Z",
                }),
                serde_json::json!({
                    "event": "end", "call_id": "0001",
                    "success": true, "duration_ms": 45000,
                    "prompt_tokens": 14523, "completion_tokens": 2422,
                    "reasoning_tokens": 2408,
                    "finish_reason": "stop", "ttft_ms": 44858,
                }),
                serde_json::json!({
                    "event": "counts", "call_id": "0001",
                    "input": {"patterns": 150, "topics_with_patterns": 9},
                    "output": {
                        "insights": 0, "cross_domain": 0, "critical": 0,
                        "kinds": {}, "total_cap": 10, "cross_cap": 6,
                        "critical_cap": 4,
                    },
                }),
                serde_json::json!({"event": "cycle_end", "ts": "2026-05-10T04:00:46Z"}),
            ],
        );
        let v = materialize_llm_stats_from_jsonl(&dir);
        let calls = v["calls"].as_array().unwrap();
        assert_eq!(calls[0]["outcome"], "success_empty");
    }

    #[test]
    fn live_classifier_actions_empty_with_cap_is_success_empty() {
        // Same convention for actions: primary count first, cap field
        // afterward. Clean empty result must classify as success_empty.
        let tmp = tempfile::tempdir().unwrap();
        let dir = write_run_jsonl(
            tmp.path(),
            "full-pipeline",
            "run-act",
            &[
                serde_json::json!({"event": "cycle_start", "ts": "2026-05-10T04:00:00Z"}),
                serde_json::json!({
                    "event": "begin", "call_id": "0001", "stage": "actions",
                    "category": "actions", "model": "kimi-k2-6",
                    "started_at_iso": "2026-05-10T04:00:01.000Z",
                }),
                serde_json::json!({
                    "event": "end", "call_id": "0001",
                    "success": true, "duration_ms": 8000,
                    "prompt_tokens": 3000, "completion_tokens": 50,
                    "reasoning_tokens": 0,
                    "finish_reason": "stop", "ttft_ms": 100,
                }),
                serde_json::json!({
                    "event": "counts", "call_id": "0001",
                    "input": {"insights": 7},
                    "output": {
                        "actions": 0, "kinds": {},
                        "max_actions_cap": 8, "recommendation_lengths": {},
                    },
                }),
                serde_json::json!({"event": "cycle_end", "ts": "2026-05-10T04:00:09Z"}),
            ],
        );
        let v = materialize_llm_stats_from_jsonl(&dir);
        let calls = v["calls"].as_array().unwrap();
        assert_eq!(calls[0]["outcome"], "success_empty");
    }

    #[test]
    fn live_classifier_insights_nonzero_with_caps_stays_success() {
        // Counter-check: a non-zero primary count classifies as clean
        // success even with cap fields beside it. Guards against an
        // over-eager fix that ignores the primary count too.
        let tmp = tempfile::tempdir().unwrap();
        let dir = write_run_jsonl(
            tmp.path(),
            "full-pipeline",
            "run-insn",
            &[
                serde_json::json!({"event": "cycle_start", "ts": "2026-05-10T04:00:00Z"}),
                serde_json::json!({
                    "event": "begin", "call_id": "0001", "stage": "insights",
                    "category": "insights", "model": "kimi-k2-6",
                    "started_at_iso": "2026-05-10T04:00:01.000Z",
                }),
                serde_json::json!({
                    "event": "end", "call_id": "0001",
                    "success": true, "duration_ms": 45000,
                    "prompt_tokens": 14523, "completion_tokens": 2422,
                    "reasoning_tokens": 2408,
                    "finish_reason": "stop", "ttft_ms": 44858,
                }),
                serde_json::json!({
                    "event": "counts", "call_id": "0001",
                    "input": {"patterns": 150, "topics_with_patterns": 9},
                    "output": {
                        "insights": 7, "cross_domain": 4, "critical": 3,
                        "kinds": {"opportunity": 4, "risk": 3},
                        "total_cap": 50, "cross_cap": 30, "critical_cap": 20,
                    },
                }),
                serde_json::json!({"event": "cycle_end", "ts": "2026-05-10T04:00:46Z"}),
            ],
        );
        let v = materialize_llm_stats_from_jsonl(&dir);
        let calls = v["calls"].as_array().unwrap();
        assert_eq!(calls[0]["outcome"], "success");
    }

    #[test]
    fn live_classifier_timeout_with_ttft_set_routes_to_sizing() {
        // TTFT discriminator (matches Python's
        // `_failure_class_for_label`): a timeout AFTER tokens started
        // flowing classifies as sizing (mid-stream cut), not load
        // (provider never emitted).
        let tmp = tempfile::tempdir().unwrap();
        let dir = write_run_jsonl(
            tmp.path(),
            "full-pipeline",
            "run-tw",
            &[
                serde_json::json!({"event": "cycle_start", "ts": "2026-05-10T04:00:00Z"}),
                serde_json::json!({
                    "event": "begin", "call_id": "0001", "stage": "extract",
                    "category": "doc-1", "model": "kimi-k2-6",
                    "started_at_iso": "2026-05-10T04:00:01.000Z",
                }),
                serde_json::json!({
                    "event": "end", "call_id": "0001",
                    "success": false, "duration_ms": 1800000,
                    "error": {"class": "openai.APITimeoutError", "message": "timeout"},
                    // ttft_ms set ⇒ sizing (vs load when null —
                    // covered by live_classifier_buckets_apitimeouterror_as_timeout_load
                    // up above).
                    "ttft_ms": 5000,
                }),
                serde_json::json!({"event": "cycle_end", "ts": "2026-05-10T04:30:01Z"}),
            ],
        );
        let v = materialize_llm_stats_from_jsonl(&dir);
        let calls = v["calls"].as_array().unwrap();
        assert_eq!(calls[0]["outcome"], "timeout (sizing)");
    }

    #[test]
    fn live_materializer_picks_up_stream_progress() {
        // Issue #237: a stream_progress event between begin and end
        // updates the rec's completion_tokens / reasoning_tokens /
        // last_token_ms so the in-flight pane shows moving counts.
        let tmp = tempfile::tempdir().unwrap();
        let dir = write_run_jsonl(
            tmp.path(),
            "full-pipeline",
            "run-prog",
            &[
                serde_json::json!({"event": "cycle_start", "ts": "2026-05-10T11:00:00Z"}),
                serde_json::json!({
                    "event": "begin", "call_id": "0001", "stage": "extract",
                    "category": "doc-1", "model": "kimi-k2-6",
                    "started_at_iso": "2026-05-10T11:00:01.000Z",
                    "prompt_tokens_est": 14000,
                }),
                serde_json::json!({
                    "event": "stream_progress", "call_id": "0001",
                    "completion_tokens": 1200, "reasoning_tokens": 800,
                    "ttft_ms": 5000, "ttfr_ms": 1500, "last_token_ms": 28000,
                }),
                // No end event — call still in-flight.
            ],
        );
        let v = materialize_llm_stats_from_jsonl(&dir);
        let calls = v["calls"].as_array().unwrap();
        assert_eq!(calls[0]["completion_tokens"], 1200);
        assert_eq!(calls[0]["reasoning_tokens"], 800);
        assert_eq!(calls[0]["last_token_ms"], 28000);
        // prompt_tokens_est still surfaces from begin (#225 Bug 2).
        assert_eq!(calls[0]["prompt_tokens"], 14000);
    }

    #[test]
    fn end_event_flags_a_kept_prompt_estimate() {
        let tmp = tempfile::tempdir().unwrap();
        let begin = |cid: &str| {
            serde_json::json!({
                "event": "begin", "call_id": cid, "stage": "extract",
                "category": "doc-1", "model": "kimi-k2-6",
                "started_at_iso": "2026-05-10T11:00:01.000Z",
                "prompt_tokens_est": 14000,
            })
        };
        let dir = write_run_jsonl(
            tmp.path(),
            "full-pipeline",
            "run-est",
            &[
                serde_json::json!({"event": "cycle_start", "ts": "2026-05-10T11:00:00Z"}),
                begin("0001"),
                begin("0002"),
                begin("0003"),
                // Provider reported usage.
                serde_json::json!({
                    "event": "end", "call_id": "0001", "success": true,
                    "prompt_tokens": 6800, "prompt_tokens_estimated": false,
                }),
                // Wire cut: the estimate is kept.
                serde_json::json!({
                    "event": "end", "call_id": "0002", "success": false,
                    "prompt_tokens": 14000, "prompt_tokens_estimated": true,
                }),
                // Log written before the flag existed.
                serde_json::json!({
                    "event": "end", "call_id": "0003", "success": true,
                    "prompt_tokens": 6800,
                }),
                serde_json::json!({"event": "cycle_end", "ts": "2026-05-10T11:00:09Z"}),
            ],
        );
        let v = materialize_llm_stats_from_jsonl(&dir);
        let calls = v["calls"].as_array().unwrap();
        assert_eq!(calls[0]["prompt_tokens"], 6800);
        assert_eq!(calls[0]["prompt_tokens_estimated"], false);
        assert_eq!(calls[1]["prompt_tokens"], 14000);
        assert_eq!(calls[1]["prompt_tokens_estimated"], true);
        assert!(calls[2]["prompt_tokens_estimated"].is_null());
    }

    #[test]
    fn live_tokens_heartbeat_updates_in_memory_state() {
        // Streaming LLM call writes a `live_tokens` JSON line to stdout
        // every ~1s. spawn_python_job's stdout reader feeds each line to
        // apply_stdout_event_to_live_state, which mutates the run's
        // per-call entry without any disk I/O.
        let run_id = "run-live-update";
        apply_stdout_event_to_live_state(
            run_id,
            r#"{"event":"live_tokens","call_id":"0001","completion_tokens":42,"reasoning_tokens":10,"content_tokens":32,"last_token_ms":4500}"#,
        );
        let map = live_token_state().lock().unwrap();
        let entry = map.get(run_id).unwrap().get("0001").unwrap();
        assert_eq!(entry.completion_tokens, Some(42));
        assert_eq!(entry.reasoning_tokens, Some(10));
        assert_eq!(entry.content_tokens, Some(32));
        assert_eq!(entry.last_token_ms, Some(4500));
    }

    #[test]
    fn live_tokens_heartbeat_overwrites_prior_state() {
        // Successive heartbeats for the same call_id update the same
        // entry in place — the LATEST is what the overlay surfaces.
        // chars/3 is monotonically non-decreasing within one stream so
        // later values dominate. Asserting on all four fields keeps
        // the contract honest if any one of them ever drops out of
        // the apply path.
        let run_id = "run-live-overwrite";
        apply_stdout_event_to_live_state(
            run_id,
            r#"{"event":"live_tokens","call_id":"0001","completion_tokens":10,"reasoning_tokens":2,"content_tokens":8,"last_token_ms":1000}"#,
        );
        apply_stdout_event_to_live_state(
            run_id,
            r#"{"event":"live_tokens","call_id":"0001","completion_tokens":99,"reasoning_tokens":15,"content_tokens":80,"last_token_ms":9000}"#,
        );
        let map = live_token_state().lock().unwrap();
        let entry = map.get(run_id).unwrap().get("0001").unwrap();
        assert_eq!(entry.completion_tokens, Some(99));
        assert_eq!(entry.reasoning_tokens, Some(15));
        assert_eq!(entry.content_tokens, Some(80));
        assert_eq!(entry.last_token_ms, Some(9000));
    }

    #[test]
    fn apply_stdout_event_ignores_non_live_tokens_events() {
        // The stdout reader sees every line — non-JSON garbage, the
        // `_emit()` progress_tick / stage tags (which carry no
        // call_id), and event-shaped lines that aren't `live_tokens`.
        // Only `live_tokens` should mutate the live state. Notably
        // `end` / `counts` events are jsonl-only and would never
        // reach this function from real runner output, but we
        // exercise an end-shaped line here as a regression guard:
        // adding an `end` branch later would silently drop work
        // unless the test forces an explicit choice.
        let run_id = "run-live-noop";
        apply_stdout_event_to_live_state(run_id, "not-json-at-all");
        apply_stdout_event_to_live_state(
            run_id,
            r#"{"stage":"extract","total":32}"#,
        );
        apply_stdout_event_to_live_state(
            run_id,
            r#"{"event":"begin","call_id":"0001","stage":"extract"}"#,
        );
        apply_stdout_event_to_live_state(
            run_id,
            r#"{"event":"end","call_id":"0001","success":true,"duration_ms":3000}"#,
        );
        let map = live_token_state().lock().unwrap();
        assert!(map.get(run_id).is_none_or(|r| r.is_empty()));
    }

    #[test]
    fn clear_live_state_for_run_drops_whole_entry() {
        // spawn_python_job calls clear_live_state_for_run when the
        // runner exits — anything left in the map at that point is
        // stale by definition (no longer being updated).
        let run_id = "run-live-clear";
        apply_stdout_event_to_live_state(
            run_id,
            r#"{"event":"live_tokens","call_id":"0001","completion_tokens":42}"#,
        );
        apply_stdout_event_to_live_state(
            "other-run",
            r#"{"event":"live_tokens","call_id":"0001","completion_tokens":99}"#,
        );
        clear_live_state_for_run(run_id);
        let map = live_token_state().lock().unwrap();
        assert!(!map.contains_key(run_id));
        // Other runs untouched.
        assert!(map.contains_key("other-run"));
    }

    #[test]
    fn overlay_live_state_writes_inflight_records() {
        // The materializer leaves in-flight records with success=null
        // and null token-count fields. overlay_live_token_state
        // fills those in from the in-memory map.
        let run_id = "run-live-overlay";
        apply_stdout_event_to_live_state(
            run_id,
            r#"{"event":"live_tokens","call_id":"0001","completion_tokens":1200,"reasoning_tokens":800,"content_tokens":400,"last_token_ms":28000}"#,
        );
        let mut materialized = serde_json::json!({
            "calls": [
                {
                    "call_id": "0001",
                    "stage": "extract",
                    "success": serde_json::Value::Null,
                    "completion_tokens": serde_json::Value::Null,
                    "reasoning_tokens": serde_json::Value::Null,
                    "content_tokens": serde_json::Value::Null,
                    "last_token_ms": serde_json::Value::Null,
                },
            ],
        });
        overlay_live_token_state(&mut materialized, run_id);
        let c = &materialized["calls"][0];
        assert_eq!(c["completion_tokens"], 1200);
        assert_eq!(c["reasoning_tokens"], 800);
        assert_eq!(c["content_tokens"], 400);
        assert_eq!(c["last_token_ms"], 28000);
    }

    #[test]
    fn overlay_live_state_skips_terminated_records() {
        // Once success is set (true or false) the end event has
        // landed and its counts are ground truth. The overlay must
        // not clobber those even if the live state still has an
        // entry for the call_id (eviction races, cross-session
        // restart with stale map, etc.).
        let run_id = "run-live-skip-terminal";
        apply_stdout_event_to_live_state(
            run_id,
            r#"{"event":"live_tokens","call_id":"0001","completion_tokens":1200}"#,
        );
        let mut materialized = serde_json::json!({
            "calls": [
                {
                    "call_id": "0001",
                    "stage": "extract",
                    "success": true,
                    "completion_tokens": 1180,  // end-event ground truth
                },
            ],
        });
        overlay_live_token_state(&mut materialized, run_id);
        assert_eq!(materialized["calls"][0]["completion_tokens"], 1180);
    }

    #[test]
    fn overlay_live_state_writes_duration_ms_for_inflight_rec() {
        // duration_ms = now - started_at_iso for any in-flight rec
        // with a parseable timestamp. Surfaces the per-call elapsed
        // in the modal table without Python needing to compute or
        // emit it. Runs even when there's no live-token state for
        // the run (TTFT phase before first chunk).
        // started_at_iso a known interval in the past via a date
        // far enough back that any "now" the test sees is past it.
        let mut materialized = serde_json::json!({
            "calls": [
                {
                    "call_id": "0001",
                    "stage": "extract",
                    "success": serde_json::Value::Null,
                    "started_at_iso": "2020-01-01T00:00:00.000Z",
                    "duration_ms": serde_json::Value::Null,
                },
            ],
        });
        overlay_live_token_state(&mut materialized, "run-live-duration");
        let d = materialized["calls"][0]["duration_ms"]
            .as_u64()
            .expect("duration_ms must be set as a positive number");
        // 2020-01-01 → any clock reading after that point. Generous
        // sanity floor (years' worth of ms) verifies the formula
        // without pinning a specific now.
        assert!(d > 100_000_000, "duration_ms should be huge for 2020 start; got {d}");
    }

    #[test]
    fn overlay_live_state_duration_ms_skips_terminated_records() {
        // Once success is set the materializer's duration_ms is the
        // canonical wrapper-measured value. The overlay must not
        // re-compute against the wall clock and overwrite it.
        let mut materialized = serde_json::json!({
            "calls": [
                {
                    "call_id": "0001",
                    "success": true,
                    "started_at_iso": "2020-01-01T00:00:00.000Z",
                    "duration_ms": 5432,
                },
            ],
        });
        overlay_live_token_state(&mut materialized, "run-terminated-dur");
        assert_eq!(materialized["calls"][0]["duration_ms"], 5432);
    }

    #[test]
    fn overlay_live_state_duration_ms_handles_missing_started_at() {
        // Defensive: if for some reason the begin event lacked
        // started_at_iso (legacy log, malformed) the overlay
        // skips duration_ms without panicking. The token overlay
        // still applies if its state is present.
        apply_stdout_event_to_live_state(
            "run-no-start",
            r#"{"event":"live_tokens","call_id":"0001","completion_tokens":42}"#,
        );
        let mut materialized = serde_json::json!({
            "calls": [
                {
                    "call_id": "0001",
                    "success": serde_json::Value::Null,
                    "completion_tokens": serde_json::Value::Null,
                    "duration_ms": serde_json::Value::Null,
                },
            ],
        });
        overlay_live_token_state(&mut materialized, "run-no-start");
        // Token overlay still applies.
        assert_eq!(materialized["calls"][0]["completion_tokens"], 42);
        // duration_ms stays null — no start timestamp to compute from.
        assert!(materialized["calls"][0]["duration_ms"].is_null());
    }

    #[test]
    fn overlay_live_state_noop_when_run_absent() {
        // Cross-session reads (Tauri restart, completed runs) and
        // sweep-mode runs (agent != "app", filtered out of list_runs)
        // have nothing in the live map. The overlay must return the
        // materialized payload untouched.
        let mut materialized = serde_json::json!({
            "calls": [
                {
                    "call_id": "0001",
                    "success": serde_json::Value::Null,
                    "completion_tokens": serde_json::Value::Null,
                },
            ],
        });
        overlay_live_token_state(&mut materialized, "no-such-run");
        // Nothing inserted; the field stays null.
        assert!(materialized["calls"][0]["completion_tokens"].is_null());
    }

    #[test]
    fn live_materializer_end_overwrites_stream_progress() {
        // End event's provider-reported usage is ground truth; must
        // overwrite anything stream_progress estimated.
        let tmp = tempfile::tempdir().unwrap();
        let dir = write_run_jsonl(
            tmp.path(),
            "full-pipeline",
            "run-pend",
            &[
                serde_json::json!({"event": "cycle_start", "ts": "2026-05-10T11:00:00Z"}),
                serde_json::json!({
                    "event": "begin", "call_id": "0001", "stage": "extract",
                    "category": "doc-1", "model": "kimi-k2-6",
                    "started_at_iso": "2026-05-10T11:00:01.000Z",
                }),
                serde_json::json!({
                    "event": "stream_progress", "call_id": "0001",
                    "completion_tokens": 1200, "reasoning_tokens": 800,
                }),
                serde_json::json!({
                    "event": "end", "call_id": "0001",
                    "success": true, "duration_ms": 30000,
                    "prompt_tokens": 14000, "completion_tokens": 1180,
                    "reasoning_tokens": 790,
                    "finish_reason": "stop",
                }),
                serde_json::json!({"event": "cycle_end", "ts": "2026-05-10T11:00:31Z"}),
            ],
        );
        let v = materialize_llm_stats_from_jsonl(&dir);
        let calls = v["calls"].as_array().unwrap();
        assert_eq!(calls[0]["completion_tokens"], 1180);  // end wins
        assert_eq!(calls[0]["reasoning_tokens"], 790);
    }

    #[test]
    fn live_classifier_chain_aware_reasoning_off_rebucket() {
        // A leaf whose chain went through the sizing cascade's
        // reasoning-off step (`<chain>/reasoning-off - retry/sizing`)
        // re-buckets success → success_reasoning_off. Pin that case.
        let tmp = tempfile::tempdir().unwrap();
        let dir = write_run_jsonl(
            tmp.path(),
            "full-pipeline",
            "run-wro",
            &[
                serde_json::json!({"event": "cycle_start", "ts": "2026-05-10T04:00:00Z"}),
                // Parent times out (work-reducing trigger).
                serde_json::json!({
                    "event": "begin", "call_id": "0001", "stage": "patterns",
                    "category": "topic", "model": "m",
                    "started_at_iso": "2026-05-10T04:00:01.000Z",
                }),
                serde_json::json!({
                    "event": "end", "call_id": "0001",
                    "success": false, "duration_ms": 1000,
                    "error": {"class": "openai.APITimeoutError", "message": "t"},
                    "ttft_ms": 5000,
                }),
                // Reasoning-off retry succeeds with full input but
                // degraded compute path. Uses the production category.
                serde_json::json!({
                    "event": "begin", "call_id": "0002", "stage": "patterns",
                    "category": "patterns/reasoning-off - retry/sizing",
                    "model": "m",
                    "retry_of_call_id": "0001",
                    "started_at_iso": "2026-05-10T04:00:02.000Z",
                }),
                serde_json::json!({
                    "event": "end", "call_id": "0002",
                    "success": true, "duration_ms": 800,
                    "prompt_tokens": 500, "completion_tokens": 100,
                    "finish_reason": "stop", "ttft_ms": 100,
                }),
                serde_json::json!({"event": "cycle_end", "ts": "2026-05-10T04:00:10Z"}),
            ],
        );
        let v = materialize_llm_stats_from_jsonl(&dir);
        let calls = v["calls"].as_array().unwrap();
        let leaf = calls.iter().find(|c| c["call_id"] == "0002").unwrap();
        assert_eq!(leaf["outcome"], "success_reasoning_off",
            "leaf with /reasoning-off in chain must re-bucket success → success_reasoning_off");
    }

    #[test]
    fn materialize_cache_hit_shares_the_payload_instead_of_copying_it() {
        // list_runs reads two summary fields from every run's cached stats
        // on every refresh; a hit must hand back the stored payload, not a
        // deep copy of every call record.
        let tmp = tempfile::tempdir().unwrap();
        let dir = write_run_jsonl(
            tmp.path(),
            "full-pipeline",
            "run-shared",
            &[
                serde_json::json!({"event": "cycle_start", "ts": "2026-05-08T12:00:00Z"}),
                serde_json::json!({
                    "event": "begin", "call_id": "0001", "stage": "extract",
                    "category": "doc-1", "model": "m",
                    "started_at_iso": "2026-05-08T12:00:01.000Z",
                }),
                serde_json::json!({
                    "event": "end", "call_id": "0001",
                    "success": true, "duration_ms": 100,
                    "prompt_tokens": 50, "completion_tokens": 20,
                }),
            ],
        );
        let first = materialize_llm_stats_shared(&dir);
        let second = materialize_llm_stats_shared(&dir);
        assert!(std::sync::Arc::ptr_eq(&first, &second),
            "an unchanged jsonl must be served from the cache without copying");
        assert_eq!(second["totals"]["calls"], 1);
        // The owned accessor (the stats modal overlays live state onto it)
        // still returns the same content.
        assert_eq!(materialize_llm_stats_cached(&dir), *second);
    }

    #[test]
    fn materialize_cache_invalidates_on_jsonl_mtime_change() {
        // Issue #189: the on-demand materializer is mtime-cached so
        // list_runs / read_run_llm_stats / overlay don't re-parse the
        // jsonl on every poll. A write must invalidate the cached
        // payload — without invalidation, an in-flight run's call
        // count stays frozen at the last refresh.
        let tmp = tempfile::tempdir().unwrap();
        let dir = write_run_jsonl(
            tmp.path(),
            "full-pipeline",
            "run-mtime",
            &[
                serde_json::json!({"event": "cycle_start", "ts": "2026-05-08T12:00:00Z"}),
                serde_json::json!({
                    "event": "begin", "call_id": "0001", "stage": "extract",
                    "category": "doc-1", "model": "m",
                    "started_at_iso": "2026-05-08T12:00:01.000Z",
                }),
                serde_json::json!({
                    "event": "end", "call_id": "0001",
                    "success": true, "duration_ms": 100,
                    "prompt_tokens": 50, "completion_tokens": 20,
                }),
            ],
        );
        forget_materialize_cache_for_tests(&dir);
        let v1 = materialize_llm_stats_cached(&dir);
        assert_eq!(v1["totals"]["calls"], 1);

        // Append a second call — bumps the jsonl mtime, the cache
        // entry must invalidate. Sleep a beat to defeat 1-second
        // mtime resolution on some filesystems (tempdirs commonly
        // sit on tmpfs or ext4 with second-precision mtimes).
        std::thread::sleep(std::time::Duration::from_millis(1100));
        let jsonl = dir.join("llm-calls.jsonl");
        let mut content = std::fs::read_to_string(&jsonl).unwrap();
        content.push_str(&serde_json::json!({
            "event": "begin", "call_id": "0002", "stage": "extract",
            "category": "doc-2", "model": "m",
            "started_at_iso": "2026-05-08T12:00:02.000Z",
        }).to_string());
        content.push('\n');
        content.push_str(&serde_json::json!({
            "event": "end", "call_id": "0002",
            "success": true, "duration_ms": 100,
            "prompt_tokens": 60, "completion_tokens": 30,
        }).to_string());
        content.push('\n');
        std::fs::write(&jsonl, content).unwrap();

        let v2 = materialize_llm_stats_cached(&dir);
        assert_eq!(v2["totals"]["calls"], 2,
            "cache must invalidate after jsonl mtime change");
    }

    #[test]
    fn live_warnings_persistent_chain_failure_counts_once() {
        // Chain: timeout → timeout → timeout (no recovery). Final
        // leaf is the LAST timeout — counts ONCE, not three times.
        let tmp = tempfile::tempdir().unwrap();
        let dir = write_run_jsonl(
            tmp.path(),
            "full-pipeline",
            "run-x",
            &[
                serde_json::json!({"event": "cycle_start", "ts": "2026-05-07T12:00:00Z"}),
                serde_json::json!({
                    "event": "begin", "call_id": "0001", "stage": "extract",
                    "category": "split_00", "model": "m",
                    "started_at_iso": "2026-05-07T12:00:01.000Z",
                }),
                serde_json::json!({
                    "event": "end", "call_id": "0001",
                    "success": false, "duration_ms": 1000,
                    "error": {"class": "openai.APITimeoutError", "message": "t"},
                }),
                serde_json::json!({
                    "event": "begin", "call_id": "0002", "stage": "extract",
                    "category": "split_00", "model": "m",
                    "retry_of_call_id": "0001",
                    "started_at_iso": "2026-05-07T12:00:02.000Z",
                }),
                serde_json::json!({
                    "event": "end", "call_id": "0002",
                    "success": false, "duration_ms": 1000,
                    "error": {"class": "openai.APITimeoutError", "message": "t"},
                }),
                serde_json::json!({
                    "event": "begin", "call_id": "0003", "stage": "extract",
                    "category": "split_00", "model": "m",
                    "retry_of_call_id": "0002",
                    "started_at_iso": "2026-05-07T12:00:03.000Z",
                }),
                serde_json::json!({
                    "event": "end", "call_id": "0003",
                    "success": false, "duration_ms": 1000,
                    "error": {"class": "openai.APITimeoutError", "message": "t"},
                }),
                serde_json::json!({"event": "cycle_end", "ts": "2026-05-07T12:00:10Z"}),
            ],
        );
        let v = materialize_llm_stats_from_jsonl(&dir);
        let warnings = &v["warnings"];
        assert_eq!(warnings["timeouts"], 1,
            "persistent failure chain leaf counts ONCE, not per attempt");
    }

    #[test]
    fn set_run_status_paused_writes_marker_file() {
        // Post-#165: pause is a runtime control signal recorded as a
        // filesystem marker (not a jsonl event — the runner is dead at
        // this point). Derived status reads the marker → "paused".
        with_home_dir(|home| {
            clear_derive_cache_for_tests();
            let jobs = home.join(".basevault").join("jobs");
            // Mid-flight cycle_start; no terminator yet.
            let _ = write_run_jsonl(
                &jobs,
                "full-pipeline",
                "run-xyz",
                &[serde_json::json!({"event": "cycle_start", "ts": "2026-04-29T12:00:00Z"})],
            );
            // config.json so find_run_dir resolves the run.
            write_config_json(
                &jobs,
                "run-xyz",
                serde_json::json!({"agent": "app", "mode": "tee"}),
            );
            set_run_status("run-xyz", "paused", Some("user paused".into()))
                .expect("set_run_status");
            let dir = find_run_dir("run-xyz").unwrap();
            let flag = dir.join("paused.flag");
            assert!(flag.exists(), "paused.flag must be written");
            // Body carries the reason for post-mortem.
            assert!(std::fs::read_to_string(&flag).unwrap().contains("user paused"));
            // Static config.json is untouched (write-once invariant).
            let cfg = std::fs::read_to_string(dir.join("config.json")).unwrap();
            assert!(!cfg.contains("paused"), "config.json must not be mutated");
        });
    }

    #[test]
    fn a_voluntary_pause_write_overwrites_an_involuntary_one() {
        // Why `ActiveRun.involuntary` has to exist. The app-exit
        // sweep marks a run involuntary-paused, but the host's
        // cooperative `job_done` can still land before the process dies
        // — and that handler ALSO writes "paused". If it wrote the
        // voluntary marker, the app-close case (the single most common
        // way a job gets interrupted) would silently lose its
        // auto-resume eligibility. This pins the clobber, so the
        // handler's branch on the entry's involuntary bit can't be
        // "simplified" away later.
        with_home_dir(|home| {
            clear_derive_cache_for_tests();
            let jobs = home.join(".basevault").join("jobs");
            let _ = write_run_jsonl(
                &jobs,
                "full-pipeline",
                "run-exit",
                &[serde_json::json!({"event": "cycle_start", "ts": "2026-07-22T12:00:00Z"})],
            );
            write_config_json(
                &jobs,
                "run-exit",
                serde_json::json!({"agent": "app", "mode": "local", "job_type": "ingestion-full"}),
            );
            set_run_status_involuntary("run-exit", "paused", Some("app closed".into()))
                .expect("exit sweep");
            let dir = find_run_dir("run-exit").unwrap();
            assert!(paused_flag_is_involuntary(&dir));

            // The late cooperative settle, taking the voluntary path.
            set_run_status("run-exit", "paused", None).expect("late job_done");
            assert!(
                !paused_flag_is_involuntary(&dir),
                "the last writer wins — which is exactly why the job_done \
                 handler must know the wind-down was involuntary"
            );
        });
    }

    #[test]
    fn set_run_status_cancelled_appends_cycle_event() {
        // Post-#165: cancel writes `cycle_cancelled` to the jsonl so
        // the derivation + the post-run rollup both see it. config.json
        // is never mutated.
        with_home_dir(|home| {
            clear_derive_cache_for_tests();
            let jobs = home.join(".basevault").join("jobs");
            let _ = write_run_jsonl(
                &jobs,
                "full-pipeline",
                "run-can",
                &[serde_json::json!({"event": "cycle_start", "ts": "2026-04-29T12:00:00Z"})],
            );
            write_config_json(
                &jobs,
                "run-can",
                serde_json::json!({"agent": "app"}),
            );
            set_run_status("run-can", "cancelled", Some("by user".into())).expect("set");
            let dir = find_run_dir("run-can").unwrap();
            let body = std::fs::read_to_string(dir.join("llm-calls.jsonl")).unwrap();
            assert!(body.contains("cycle_cancelled"), "{body}");
            assert!(body.contains("by user"), "{body}");
        });
    }

    #[test]
    fn set_run_status_failed_appends_cycle_error_event() {
        with_home_dir(|home| {
            clear_derive_cache_for_tests();
            let jobs = home.join(".basevault").join("jobs");
            let _ = write_run_jsonl(
                &jobs,
                "full-pipeline",
                "run-fail",
                &[serde_json::json!({"event": "cycle_start", "ts": "2026-04-29T12:00:00Z"})],
            );
            write_config_json(
                &jobs,
                "run-fail",
                serde_json::json!({"agent": "app"}),
            );
            set_run_status("run-fail", "failed", Some("subprocess crashed".into()))
                .expect("set");
            let dir = find_run_dir("run-fail").unwrap();
            let body = std::fs::read_to_string(dir.join("llm-calls.jsonl")).unwrap();
            assert!(body.contains("cycle_error"));
            assert!(body.contains("subprocess crashed"));
        });
    }

    #[test]
    fn set_run_status_refuses_to_demote_derived_terminal() {
        // Sticky-terminal: a derived status of `completed` (stage-5
        // marker on disk) should NOT be flipped to `paused` even if
        // the user races a pause click against natural completion.
        with_home_dir(|home| {
            clear_derive_cache_for_tests();
            let jobs = home.join(".basevault").join("jobs");
            let dir = write_run_jsonl(
                &jobs,
                "full-pipeline",
                "run-done",
                &[
                    serde_json::json!({"event": "cycle_start", "ts": "2026-04-29T12:00:00Z"}),
                    serde_json::json!({"event": "cycle_end", "ts": "2026-04-29T12:01:00Z"}),
                ],
            );
            // The stage-5 marker is the canonical "completed" signal
            // post-#206 — without it, cycle_end alone is treated as a
            // SIGTERM-paused state, not a terminal.
            write_last_stage_marker(&dir);
            write_config_json(
                &jobs,
                "run-done",
                serde_json::json!({"agent": "app"}),
            );
            set_run_status("run-done", "paused", None).expect("ok no-op");
            // No paused.flag was written.
            assert!(!dir.join("paused.flag").exists());
        });
    }

    #[test]
    fn cleanup_orphaned_runs_leaves_dead_pid_post_165_orphans_paused() {
        // Issue #206: a post-#165 run dir with cycle_start in jsonl,
        // no terminator, and a dead pid is now derived as "paused"
        // directly (marker missing AND runner pid not alive). The user
        // can resume from the latest phase marker — there's no need
        // for cleanup_orphaned_runs to mark it failed.
        //
        // cleanup_orphaned_runs only acts on derive=="running" runs,
        // so it's a no-op for these orphans now: no cycle_error
        // appended, status stays "paused".
        with_home_dir(|home| {
            clear_derive_cache_for_tests();
            let jobs = home.join(".basevault").join("jobs");
            // jsonl with cycle_start, no terminator, dead pid.
            let dir = write_run_jsonl(
                &jobs,
                "full-pipeline",
                "run-orphan",
                &[serde_json::json!({
                    "event": "cycle_start",
                    "ts": "2026-05-07T12:00:00Z",
                    "pid": 999999999u64,
                })],
            );
            // config.json so the run is visible to walk_run_configs.
            std::fs::write(
                dir.join("config.json"),
                serde_json::to_string(&serde_json::json!({
                    "agent": "app",
                    "mode": "tee",
                })).unwrap(),
            ).unwrap();

            assert_eq!(derive_run_state(&dir).status, "paused");
            cleanup_orphaned_runs(None, std::time::SystemTime::now());
            // Status unchanged — cleanup skipped this run because its
            // derive is "paused", not "running".
            assert_eq!(derive_run_state(&dir).status, "paused");
            // The jsonl must NOT carry cycle_error: marking a resumable
            // run as failed would strand the user's mid-run progress.
            let body = std::fs::read_to_string(dir.join("llm-calls.jsonl")).unwrap();
            assert!(
                !body.contains("cycle_error"),
                "cleanup must not flip a dead-pid orphan to failed; it's resumable"
            );
        });
    }

    /// A run dir whose open cycle started at `start_secs` and whose
    /// recorded runner pid is a live child process — derived "running".
    fn live_running_run(jobs: &std::path::Path, run_id: &str, start_secs: u64, pid: u32) -> std::path::PathBuf {
        let dir = write_run_jsonl(
            jobs,
            "full-pipeline",
            run_id,
            &[serde_json::json!({
                "event": "cycle_start",
                "ts": iso_z_full_at(start_secs),
                "pid": pid,
            })],
        );
        std::fs::write(
            dir.join("config.json"),
            serde_json::to_string(&serde_json::json!({"agent": "app", "mode": "tee"})).unwrap(),
        )
        .unwrap();
        dir
    }

    #[test]
    fn cleanup_orphaned_runs_never_touches_a_run_started_by_this_launch() {
        // The sweep runs in the background after launch, so a job this
        // launch started can already be live when the sweep reaches it.
        // Its pid is ours (for a hosted job, the engine host): killing it
        // and pausing the run would break the live job.
        with_home_dir(|home| {
            clear_derive_cache_for_tests();
            let jobs = home.join(".basevault").join("jobs");
            let mut child = std::process::Command::new("sleep").arg("30").spawn().unwrap();
            let launched_at = std::time::SystemTime::now() - std::time::Duration::from_secs(5);
            let launch_secs = launched_at.duration_since(std::time::UNIX_EPOCH).unwrap().as_secs();
            let dir = live_running_run(&jobs, "run-live", launch_secs + 2, child.id());
            assert_eq!(derive_run_state(&dir).status, "running");

            assert_eq!(cleanup_orphaned_runs(None, launched_at), 0);

            assert!(child.try_wait().unwrap().is_none(), "the live job's process was killed");
            assert!(!dir.join("paused.flag").exists(), "the live job was paused");
            assert_eq!(derive_run_state(&dir).status, "running");
            let _ = child.kill();
            let _ = child.wait();
        });
    }

    /// A live process whose command line carries the engine marker, the
    /// way the engine host's does (`python -m engine.host`), as a direct
    /// child of the test. The trailing `:` keeps sh from exec'ing into
    /// sleep, so the marker stays.
    fn spawn_engine_like() -> std::process::Child {
        std::process::Command::new("sh")
            .args(["-c", "sleep 30; :", "engine.host"])
            .spawn()
            .unwrap()
    }

    /// An engine-marked process whose parent has exited, as after an app
    /// crash: it is reparented away from any BaseVault app. Returns its pid.
    fn spawn_orphaned_engine() -> u32 {
        let out = std::process::Command::new("sh")
            .args(["-c", "sh -c 'sleep 30; :' engine.host >/dev/null 2>&1 & echo $!"])
            .output()
            .unwrap();
        String::from_utf8(out.stdout).unwrap().trim().parse().unwrap()
    }

    /// An engine-marked process attached to a live parent whose executable
    /// is named like the app's (`…/target/debug/basevault`). Returns the
    /// parent (kill it to clean up) and the engine pid.
    fn spawn_engine_under_live_app() -> (std::process::Child, u32) {
        use std::io::BufRead;
        let mut parent = std::process::Command::new("bash")
            .args([
                "-c",
                "exec -a /tmp/app/target/debug/basevault bash -c \
                 \"sh -c 'sleep 30; :' engine.host >/dev/null 2>&1 & echo \\$!; sleep 30\"",
            ])
            .stdout(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        let mut line = String::new();
        std::io::BufReader::new(parent.stdout.as_mut().unwrap()).read_line(&mut line).unwrap();
        (parent, line.trim().parse().unwrap())
    }

    fn kill_pid_tree(pid: u32) {
        let _ = std::process::Command::new("pkill").args(["-P", &pid.to_string()]).status();
        unsafe { libc::kill(pid as libc::pid_t, libc::SIGKILL) };
    }

    fn gone_within(pid: u32, ms: u64) -> bool {
        let deadline = std::time::Instant::now() + std::time::Duration::from_millis(ms);
        while std::time::Instant::now() < deadline {
            if !is_pid_alive(pid) {
                return true;
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        false
    }

    /// Times for a run whose cycle provably began after a process spawned
    /// just before this call, without waiting for the process to age.
    /// `ps` ages and cycle stamps are whole seconds, so "provably after"
    /// needs a full second of clearance: the cycle is stamped 3 s ahead,
    /// the launch 4 s ahead. Returns (cycle stamp secs, launch instant).
    fn cycle_and_launch_after_spawn() -> (u64, std::time::SystemTime) {
        let now = secs(std::time::SystemTime::now());
        (now + 3, std::time::UNIX_EPOCH + std::time::Duration::from_secs(now + 4))
    }

    fn secs(t: std::time::SystemTime) -> u64 {
        t.duration_since(std::time::UNIX_EPOCH).unwrap().as_secs()
    }

    #[test]
    fn cleanup_orphaned_runs_kills_and_pauses_an_orphaned_runner() {
        // The case the sweep exists for: the previous app died, its engine
        // process (started before the run's cycle) is still alive with no
        // app parent. It is killed and the run paused.
        with_home_dir(|home| {
            clear_derive_cache_for_tests();
            let jobs = home.join(".basevault").join("jobs");
            let pid = spawn_orphaned_engine();
            let (cycle, launched_at) = cycle_and_launch_after_spawn();
            let dir = live_running_run(&jobs, "run-orphan", cycle, pid);

            assert_eq!(cleanup_orphaned_runs(None, launched_at), 1);

            let killed = gone_within(pid, 3_000);
            kill_pid_tree(pid);
            assert!(killed, "the orphaned runner should have been killed");
            assert!(dir.join("paused.flag").exists(), "the orphan should be paused");
        });
    }

    #[test]
    fn cleanup_orphaned_runs_handles_a_predecessor_cycle_from_the_launch_second() {
        // Cycle stamps have whole-second precision. A predecessor's cycle
        // that began earlier in the launch second must still be swept,
        // not mistaken for this launch's.
        with_home_dir(|home| {
            clear_derive_cache_for_tests();
            let jobs = home.join(".basevault").join("jobs");
            let pid = spawn_orphaned_engine();
            // The launch lands half a second into its second; the cycle is
            // stamped with that same second, just before it.
            let (cycle, launched_at) = cycle_and_launch_after_spawn();
            let launched_at = launched_at + std::time::Duration::from_millis(500);
            let dir = live_running_run(&jobs, "run-same-second", cycle + 1, pid);

            assert_eq!(cleanup_orphaned_runs(None, launched_at), 1);

            let killed = gone_within(pid, 3_000);
            kill_pid_tree(pid);
            assert!(killed, "the predecessor's runner should have been killed");
            assert!(dir.join("paused.flag").exists());
        });
    }

    #[test]
    fn cleanup_orphaned_runs_never_signals_an_engine_that_reused_the_pid() {
        // The recorded runner died long ago and its pid now belongs to
        // another engine process (here also orphaned, the most permissive
        // case). It started after the run's cycle began, so it is not this
        // run's runner: the run is settled, the process is not signalled.
        with_home_dir(|home| {
            clear_derive_cache_for_tests();
            let jobs = home.join(".basevault").join("jobs");
            let pid = spawn_orphaned_engine();
            let (_, launched_at) = cycle_and_launch_after_spawn();
            let dir = live_running_run(&jobs, "run-engine-reuse", secs(launched_at) - 3_600, pid);

            assert_eq!(cleanup_orphaned_runs(None, launched_at), 1);

            let alive = is_pid_alive(pid);
            kill_pid_tree(pid);
            assert!(alive, "an engine that merely reused the pid was signalled");
            assert!(dir.join("paused.flag").exists(), "the run whose runner is gone should be paused");
        });
    }

    #[test]
    fn cleanup_orphaned_runs_leaves_a_runner_still_attached_to_a_live_app() {
        // The recorded runner is alive and older than the cycle, but its
        // parent is a running BaseVault app: not an orphan. Untouched.
        with_home_dir(|home| {
            clear_derive_cache_for_tests();
            let jobs = home.join(".basevault").join("jobs");
            let (mut parent, pid) = spawn_engine_under_live_app();
            let (cycle, launched_at) = cycle_and_launch_after_spawn();
            let dir = live_running_run(&jobs, "run-attached", cycle, pid);

            assert_eq!(cleanup_orphaned_runs(None, launched_at), 0);

            let alive = is_pid_alive(pid);
            kill_pid_tree(pid);
            let _ = parent.kill();
            let _ = parent.wait();
            assert!(alive, "a runner attached to a live app was signalled");
            assert!(!dir.join("paused.flag").exists());
        });
    }

    #[test]
    fn cleanup_orphaned_runs_never_signals_a_reused_pid() {
        // The recorded pid is alive but belongs to an unrelated process
        // that started after the run's cycle began: the runner is gone.
        // The run is settled and the unrelated process is not signalled.
        with_home_dir(|home| {
            clear_derive_cache_for_tests();
            let jobs = home.join(".basevault").join("jobs");
            let mut child = std::process::Command::new("sleep").arg("30").spawn().unwrap();
            let (_, launched_at) = cycle_and_launch_after_spawn();
            let dir = live_running_run(&jobs, "run-reused", secs(launched_at) - 60, child.id());

            assert_eq!(cleanup_orphaned_runs(None, launched_at), 1);

            assert!(child.try_wait().unwrap().is_none(), "an unrelated process was signalled");
            assert!(dir.join("paused.flag").exists(), "the run whose runner is gone should be paused");
            let _ = child.kill();
            let _ = child.wait();
        });
    }

    #[test]
    fn cleanup_orphaned_runs_leaves_a_stale_record_naming_a_current_process() {
        // A stale run (cycle from long before this launch) whose recorded
        // pid now belongs to a process this launch started, such as its
        // engine host. That process is never signalled; the run, whose
        // real runner is long gone, is settled.
        with_home_dir(|home| {
            clear_derive_cache_for_tests();
            let jobs = home.join(".basevault").join("jobs");
            let launched_at = std::time::SystemTime::now() - std::time::Duration::from_secs(5);
            let mut child = spawn_engine_like();
            let dir = live_running_run(&jobs, "run-stale", secs(launched_at) - 3_600, child.id());

            assert_eq!(cleanup_orphaned_runs(None, launched_at), 1);

            assert!(child.try_wait().unwrap().is_none(), "this launch's process was killed");
            let _ = child.kill();
            let _ = child.wait();
            assert!(dir.join("paused.flag").exists());
        });
    }

    #[test]
    fn cleanup_orphaned_runs_skips_runs_that_are_not_the_apps() {
        // Eval and CLI runs belong to other processes that may still be
        // working: the app's sweep never touches them.
        with_home_dir(|home| {
            clear_derive_cache_for_tests();
            let jobs = home.join(".basevault").join("jobs");
            let pid = spawn_orphaned_engine();
            let (cycle, launched_at) = cycle_and_launch_after_spawn();
            let dir = live_running_run(&jobs, "run-eval", cycle, pid);
            std::fs::write(
                dir.join("config.json"),
                serde_json::to_string(&serde_json::json!({"agent": "eval", "mode": "tee"})).unwrap(),
            )
            .unwrap();

            assert_eq!(cleanup_orphaned_runs(None, launched_at), 0);

            let alive = is_pid_alive(pid);
            kill_pid_tree(pid);
            assert!(alive, "another process's runner was killed");
            assert!(!dir.join("paused.flag").exists());
        });
    }

    #[test]
    fn classify_process_signals_only_on_affirmative_evidence() {
        use ProcessOrigin::*;
        let engine = "/x/python3 -m engine.host";
        // now = 1000 s; launch at 990 s; a cycle that began at 900 s.
        let (now, launch, cycle) = (1_000_000, 990_000, 900_000);
        // Orphaned engine that started at ~800 s: well before the cycle.
        assert_eq!(classify_process(200, 1, engine, now, launch, cycle), OrphanedRunner);
        // Same process, but its parent is alive (any parent, named like
        // the app or not, a path with spaces, anything but pid 1).
        assert_eq!(classify_process(200, 4242, engine, now, launch, cycle), Unproven);
        // Not an engine process.
        assert_eq!(classify_process(200, 1, "/bin/sleep 30", now, launch, cycle), Unproven);
        // Started provably after the cycle began: a reused pid, engine or not.
        assert_eq!(classify_process(50, 1, engine, now, launch, cycle), Reused);
        assert_eq!(classify_process(50, 4242, "/bin/sleep 30", now, launch, cycle), Reused);
        // Start interval touches or overlaps the cycle's second, (900, 901]
        // or (899, 900] against [900, 901): too close to call.
        assert_eq!(classify_process(99, 1, engine, now, launch, cycle), Unproven);
        assert_eq!(classify_process(100, 1, engine, now, launch, cycle), Unproven);
        // Clear of it on either side decides: (898, 899] is before the
        // cycle, (901, 902] is after it.
        assert_eq!(classify_process(101, 1, engine, now, launch, cycle), OrphanedRunner);
        assert_eq!(classify_process(98, 1, engine, now, launch, cycle), Reused);
    }

    #[test]
    fn process_origin_is_unproven_without_readable_process_info() {
        // No cycle stamp, or a pid ps can't describe: never signalled.
        let now = std::time::SystemTime::now();
        assert_eq!(process_origin(std::process::id(), now, None), ProcessOrigin::Unproven);
        assert_eq!(process_origin(u32::MAX - 1, now, Some(0)), ProcessOrigin::Unproven);
    }

    #[test]
    fn parse_ps_etime_shapes() {
        assert_eq!(parse_ps_etime("00:07"), Some(7));
        assert_eq!(parse_ps_etime("12:34"), Some(754));
        assert_eq!(parse_ps_etime("01:02:03"), Some(3_723));
        assert_eq!(parse_ps_etime("2-01:02:03"), Some(2 * 86_400 + 3_723));
        assert_eq!(parse_ps_etime("garbage"), None);
    }

    #[test]
    fn cleanup_orphaned_runs_marks_a_running_run_with_no_live_runner_failed() {
        // An open cycle that recorded no pid has no runner to pause: the
        // sweep closes it as failed, involuntarily, with the reason.
        with_home_dir(|home| {
            clear_derive_cache_for_tests();
            let jobs = home.join(".basevault").join("jobs");
            let dir = write_run_jsonl(
                &jobs,
                "full-pipeline",
                "run-orph",
                &[serde_json::json!({"event": "cycle_start", "ts": "2026-04-29T12:00:00Z"})],
            );
            write_config_json(&jobs, "run-orph", serde_json::json!({"agent": "app"}));
            assert_eq!(derive_run_state(&dir).status, "running");
            assert_eq!(cleanup_orphaned_runs(None, std::time::SystemTime::now()), 1);
            clear_derive_cache_for_tests();
            let d = derive_run_state(&dir);
            assert_eq!(d.status, "failed");
            assert!(d.error.as_deref().unwrap_or("").contains("app restarted"), "{:?}", d.error);
        });
    }

    #[test]
    fn cleanup_orphaned_runs_leaves_terminal_runs_alone() {
        with_home_dir(|home| {
            clear_derive_cache_for_tests();
            let jobs = home.join(".basevault").join("jobs");
            let dir = write_run_jsonl(
                &jobs,
                "full-pipeline",
                "run-done",
                &[
                    serde_json::json!({"event": "cycle_start", "ts": "2026-04-29T12:00:00Z"}),
                    serde_json::json!({"event": "cycle_end", "ts": "2026-04-29T12:01:00Z", "reason": "completed"}),
                ],
            );
            write_config_json(&jobs, "run-done", serde_json::json!({"agent": "app"}));
            let before = std::fs::read_to_string(dir.join("llm-calls.jsonl")).unwrap();
            assert_eq!(cleanup_orphaned_runs(None, std::time::SystemTime::now()), 0);
            assert_eq!(std::fs::read_to_string(dir.join("llm-calls.jsonl")).unwrap(), before);
            clear_derive_cache_for_tests();
            assert_eq!(derive_run_state(&dir).status, "completed");
        });
    }

    // Issue #581: in_flight_calls must count only PENDING unmatched
    // begins. A wound-down run (cancelled / paused / etc.) has zero
    // calls executing — every dangling begin is an aborted artifact,
    // not "in progress". And after a resume, begins stranded in the
    // superseded earlier cycle are aborted, not in flight.
    #[test]
    fn in_flight_excludes_aborted_and_superseded_begins() {
        let tmp = tempfile::tempdir().unwrap();
        let run_dir = tmp.path();

        // 1) Live latest cycle: two begins still open, one begin/end
        //    pair closed → 2 pending in flight.
        std::fs::write(
            run_dir.join("llm-calls.jsonl"),
            concat!(
                r#"{"event":"cycle_start","ts":"2026-05-17T00-00-00Z","cycle_seq":1}"#, "\n",
                r#"{"event":"begin","call_id":"a","stage":"extract"}"#, "\n",
                r#"{"event":"begin","call_id":"b","stage":"extract"}"#, "\n",
                r#"{"event":"begin","call_id":"c","stage":"extract"}"#, "\n",
                r#"{"event":"end","call_id":"c","success":true}"#, "\n",
            ),
        )
        .unwrap();
        let st = derive_run_state_uncached(run_dir);
        assert_eq!(st.status, "running");
        assert_eq!(st.progress.in_flight_calls, 2);

        // 2) Same dangling begins, but the run was cancelled → the
        //    begins are aborted, NOT in flight. Pre-fix this reported 2.
        std::fs::write(
            run_dir.join("llm-calls.jsonl"),
            concat!(
                r#"{"event":"cycle_start","ts":"2026-05-17T00-00-00Z","cycle_seq":1}"#, "\n",
                r#"{"event":"begin","call_id":"a","stage":"extract"}"#, "\n",
                r#"{"event":"begin","call_id":"b","stage":"extract"}"#, "\n",
                r#"{"event":"cycle_cancelled","ts":"2026-05-17T00-01-00Z"}"#, "\n",
            ),
        )
        .unwrap();
        let st = derive_run_state_uncached(run_dir);
        assert_eq!(st.status, "cancelled");
        assert_eq!(st.progress.in_flight_calls, 0);

        // 3) Resume: cycle 1's begin was stranded, cycle 2 is live with
        //    one open begin → only the cycle-2 begin is in flight.
        std::fs::write(
            run_dir.join("llm-calls.jsonl"),
            concat!(
                r#"{"event":"cycle_start","ts":"2026-05-17T00-00-00Z","cycle_seq":1}"#, "\n",
                r#"{"event":"begin","call_id":"old","stage":"extract"}"#, "\n",
                r#"{"event":"cycle_start","ts":"2026-05-17T00-05-00Z","cycle_seq":2}"#, "\n",
                r#"{"event":"begin","call_id":"new","stage":"patterns"}"#, "\n",
            ),
        )
        .unwrap();
        let st = derive_run_state_uncached(run_dir);
        assert_eq!(st.status, "running");
        assert_eq!(st.progress.in_flight_calls, 1);
    }
}
