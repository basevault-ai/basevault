use crate::*;

/// Find the Python interpreter that carries the pipeline + MLX deps.
/// - Release: the bundled sidecar at Resources/python/bin/python3.
/// - Dev: PIPELINE_PYTHON env var wins; otherwise the dev-time sidecar at
///   src-tauri/binaries/python/bin/python3 (populated by
///   `scripts/setup-bundled-python.sh`) so `tauri dev` has the same
///   interpreter + deps as release.
///
/// There is deliberately no system-`python3` fallback. The pipeline and
/// the local MLX inference path both require the bundled 3.14 tree with
/// its pinned deps; a clean Mac's `/usr/bin/python3` (Apple's 3.9.6)
/// lacks every one of them. A build with no bundled runtime is always a
/// broken build, never a degraded-but-usable config — so fail loudly
/// with a reinstall instruction instead of limping into an opaque
/// ImportError traceback downstream.
pub(crate) fn python_bin(app: &tauri::AppHandle) -> Result<String, String> {
    if !cfg!(debug_assertions) {
        if let Ok(resource_dir) = app.path().resource_dir() {
            let bundled = resource_dir.join("python").join("bin").join("python3");
            if bundled.exists() {
                return Ok(bundled.to_string_lossy().into_owned());
            }
        }
        return Err(
            "BaseVault's bundled Python runtime is missing from the app \
             bundle. This is a broken installation — reinstall BaseVault \
             from the original download."
                .to_string(),
        );
    }
    if let Ok(p) = std::env::var("PIPELINE_PYTHON") {
        return Ok(p);
    }
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let dev_bundled = manifest_dir
        .join("binaries")
        .join("python")
        .join("bin")
        .join("python3");
    if dev_bundled.exists() {
        return Ok(dev_bundled.to_string_lossy().into_owned());
    }
    Err(format!(
        "No bundled Python runtime found at {} and PIPELINE_PYTHON is \
         unset. Build it with `scripts/setup-bundled-python.sh` \
         before running `tauri dev`.",
        dev_bundled.display()
    ))
}

/// Resolve the single Python package root (`python/`). Every Python spawn
/// runs from here so `engine.*` / `kernel.*` / `testing.*` resolve as
/// fully-qualified imports — runner/chatbot launch as `python -m engine.<mod>`,
/// script entrypoints as `python python/engine/<mod>.py` with this on
/// PYTHONPATH.
/// - Dev:  relative to Cargo manifest dir → src-tauri/../python
/// - Prod: bundled into resource_dir()/python/
pub(crate) fn python_root_dir(app: &tauri::AppHandle) -> Result<PathBuf, String> {
    if cfg!(debug_assertions) {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("python");
        let dir = dir.canonicalize().map_err(|e| {
            format!("Cannot resolve python root {:?}: {}", dir, e)
        })?;
        Ok(dir)
    } else {
        app.path()
            .resource_dir()
            .map(|d| d.join("python"))
            .map_err(|e| e.to_string())
    }
}

#[derive(Serialize, Deserialize)]
pub(crate) struct StepResult {
    pub(crate) error: Option<String>,
}

// ── Pipeline execution ───────────────────────────────────────────────────────

/// Auto-chain after a job completes naturally (#618 job pipeline):
/// a finished `ingestion-fast` job spawns `ingestion-full` for the
/// same paths (deep artifacts follow the fast chat-usable pass), and
/// EVERY finished ingestion job re-evaluates the set-consolidation
/// trigger, spawning a consolidation job per ready set. Best-effort:
/// chain failures are logged, never fatal to the finished job.
pub(crate) fn auto_chain_after_completion(app: &tauri::AppHandle, run_id: &str) {
    use tauri::Manager;
    let Some(run_dir) = find_run_dir(run_id) else { return };
    let Some(val) = read_run_state(&run_dir) else { return };
    let job_type = val
        .get("job_type")
        .and_then(|s| s.as_str())
        .unwrap_or("full-pipeline")
        .to_string();
    let mode = val
        .get("mode")
        .and_then(|s| s.as_str())
        .unwrap_or("local")
        .to_string();
    if job_type == "consolidation" {
        return; // consolidation is the end of the chain
    }
    if job_type == "ingestion-fast" {
        let paths: Vec<String> = val
            .get("inputs")
            .and_then(|v| v.as_array())
            .map(|a| a.iter()
                .filter_map(|x| x.as_str().map(|s| s.to_string()))
                .collect())
            .unwrap_or_default();
        if !paths.is_empty() {
            let full_id = format!("{}-{}", iso_z(), short_id());
            info!("auto_chain: {} (fast) -> full {}", run_id, full_id);
            let state = app.state::<AppState>();
            if let Err(e) = submit_job_to_host(
                app, state.inner(), full_id, paths, mode.clone(),
                "ingestion-full", None, None, false,
            ) {
                warn!("auto_chain: full submit failed: {}", e);
            }
        }
        // The full job just spawned hasn't registered in the jobs
        // tracker yet — a consolidation check here races it (and a
        // fast job adds no facts anyway). The full's own completion
        // runs the check.
        return;
    }
    check_and_spawn_consolidations(app, &mode);
}

/// Re-evaluate the set-consolidation trigger after a job was CANCELLED
/// (#1081). The completion auto-chain (`auto_chain_after_completion`)
/// never runs for a cancel, but `wind_down_cancelled` now closes the
/// cancelled job's tracker entry — so a set that was blocked only by
/// that still-open member is now consolidation-ready and must be kicked.
/// A cancelled `consolidation` job is skipped (consolidation is the end
/// of the chain; re-checking would just re-spawn the set it belongs to).
pub(crate) fn recheck_consolidation_after_cancel(app: &tauri::AppHandle, run_id: &str) {
    let Some(run_dir) = find_run_dir(run_id) else { return };
    let Some(val) = read_run_state(&run_dir) else { return };
    let job_type = val
        .get("job_type")
        .and_then(|s| s.as_str())
        .unwrap_or("full-pipeline");
    if job_type == "consolidation" {
        return;
    }
    let mode = val
        .get("mode")
        .and_then(|s| s.as_str())
        .unwrap_or("local")
        .to_string();
    check_and_spawn_consolidations(app, &mode);
}

/// Evaluate the consolidation trigger (Python owns the logic:
/// `--consolidation-ready` prints the ready sets — a short-lived query
/// subprocess, deliberately NOT a hosted job) and submit a consolidation
/// job per ready set to the in-process host. Called after ingestion
/// completions and from the interval loop (the 6-hour floor).
pub(crate) fn check_and_spawn_consolidations(app: &tauri::AppHandle, mode: &str) {
    use tauri::Manager;
    let (Ok(py_bin), Ok(py_root)) = (python_bin(app), python_root_dir(app))
    else { return };
    let out = std::process::Command::new(&py_bin)
        .arg("-m").arg("engine.runner")
        .arg("--consolidation-ready")
        .arg("--mode").arg(mode)
        .current_dir(&py_root)
        .env("BASEVAULT_AGENT", "app")
        .env("BASEVAULT_SESSION_DIR", session_dir())
        .output();
    let Ok(out) = out else { return };
    let stdout = String::from_utf8_lossy(&out.stdout);
    let Some(line) = stdout.lines().rev().find(|l| l.contains("consolidation_ready"))
    else { return };
    let Ok(val) = serde_json::from_str::<serde_json::Value>(line) else { return };
    let ready: Vec<String> = val
        .get("ready")
        .and_then(|v| v.as_array())
        .map(|a| a.iter()
            .filter_map(|x| x.as_str().map(|s| s.to_string()))
            .collect())
        .unwrap_or_default();
    // Duplicate protection lives in the trigger itself: a running
    // consolidation makes should_consolidate return false UNLESS newer
    // facts-bearing work ended after it started — then the set is ready
    // anyway and the new run SUPERSEDES the stale one (spec: "a new job
    // cancels any previous incomplete Consolidation job"). Cancel the
    // live prior cooperatively BEFORE submitting so two consolidations
    // never write the set concurrently.
    let state = app.state::<AppState>();
    for set_id in ready {
        cancel_active_consolidation_for_set(state.inner(), &set_id);
        let run_id = format!("{}-{}", iso_z(), short_id());
        info!("auto_chain: consolidation ready for set {} -> {}", set_id, run_id);
        if let Err(e) = submit_job_to_host(
            app, state.inner(), run_id, Vec::new(), mode.to_string(),
            "consolidation", Some(set_id.clone()), None, false,
        ) {
            warn!("auto_chain: consolidation submit failed for {}: {}", set_id, e);
        }
    }
}

/// Front-end-invoked consolidation re-check, run ONCE after a batch of
/// per-file delete cascades has settled. Each cascade (`delete_ingested_file`)
/// may have dropped the set-vault below the gate; this evaluates the FINAL
/// membership through the same `--consolidation-ready` decision every other
/// path uses — a shrink that stays at 2+ re-consolidates the survivors, a
/// below-gate shrink finds nothing ready. Keeping the re-check out of the
/// per-file cascade is what prevents a batch delete from spawning a
/// consolidation for an intermediate membership. Mode is resolved from the
/// config-backed default, matching the app's other consolidation re-checks.
///
/// Async so it runs off the main thread: the check spawns a Python
/// process and waits for it, and the page fires it during launch.
#[tauri::command]
pub(crate) async fn recheck_consolidation(app: tauri::AppHandle) {
    let _ = tauri::async_runtime::spawn_blocking(move || {
        let mode = read_config_json()
            .get("mode")
            .and_then(|v| v.as_str())
            .unwrap_or("local")
            .to_string();
        check_and_spawn_consolidations(&app, &mode);
    })
    .await;
}

/// Cooperatively cancel any ACTIVE consolidation run for `set_id` — the
/// supersede half of "only 1 active Consolidation per set". Scans this
/// session's active runs, reads each run's sidecar state for its
/// job_type + set, and terminate_run's the match (fires its CancelToken;
/// the runner's wind-down settles the ledger row and discards the set's
/// stages-new overlay). Best-effort: a miss just means the Python-side
/// before_pipeline settles the row instead.
pub(crate) fn cancel_active_consolidation_for_set(state: &AppState, set_id: &str) {
    let ids: Vec<String> = {
        let guard = state.active_runs.lock().unwrap();
        guard.keys().cloned().collect()
    };
    for run_id in ids {
        let Some(run_dir) = find_run_dir(&run_id) else { continue };
        let Some(val) = read_run_state(&run_dir) else { continue };
        let is_match = val.get("job_type").and_then(|s| s.as_str())
            == Some("consolidation")
            && val.get("set").and_then(|s| s.as_str()) == Some(set_id);
        if !is_match {
            continue;
        }
        info!(
            "auto_chain: superseding running consolidation {} for set {}",
            run_id, set_id
        );
        if let Err(e) = terminate_run(
            state, &run_id, "cancelled",
            Some("superseded by a newer consolidation".into()),
        ) {
            warn!("auto_chain: supersede cancel of {} failed: {}", run_id, e);
        }
    }
}


// ── In-process job host submission (#1043) ──────────────────────────────────
//
// Every regular job — full-pipeline, ingestion-fast, ingestion-full,
// consolidation, LOCAL and TEE alike — now executes INSIDE the chatbot
// sidecar (one process, one resident local model) instead of a per-job
// `python -m engine.runner` subprocess. Submission is one newline-framed
// `{"kind":"job", "job":{...}}` line over the sidecar's kept-open stdin
// (the same pipe `chatbot` and `push_run_available_to_chatbot` write);
// job lifecycle comes back on the sidecar's stdout as `job_queued` /
// `job_progress` / `job_done` / `job_cancel_result` events, routed by
// the reader thread in `spawn_engine_host`:
//
//   job_progress → the exact progress-tick dicts the runner used to
//     print on its stdout, plus `client_job_id`. The reader strips the
//     envelope and replays each tick through the same machinery the old
//     stdout parser drove: `apply_stdout_event_to_live_state` + a
//     "pipeline-progress" emit.
//   job_done → clears the ActiveRun entry, marks the run failed when
//     ok=false (the old nonzero-exit marking), and runs the same
//     completion chain the spawn thread ran (chatbot run push,
//     auto-chain, "runs-changed").
//
// The minted run_id doubles as BOTH the frame's `client_job_id` (event
// correlation) and `job.run_name` (the run-dir name Python previously
// took from the BASEVAULT_RUN_NAME env var — per-job env is impossible
// in a shared process, so the frame carries it).

/// Write one newline-framed JSON line to the live sidecar's stdin.
/// Serialised through the same `engine_host` mutex every other writer
/// uses, so job frames cannot interleave with turn-request bytes.
pub(crate) fn write_frame_to_chatbot(state: &AppState, frame: &serde_json::Value) -> std::io::Result<()> {
    use std::io::Write;
    let mut g = state.engine_host.lock().unwrap();
    let p = g.as_mut().ok_or_else(|| {
        std::io::Error::new(std::io::ErrorKind::NotConnected, "no sidecar")
    })?;
    // A corpus rebind (one that carries `store_path`) is numbered HERE,
    // under the lock and per host, so its number reflects its place on
    // this pipe; the watermark only advances once the bytes are written.
    let req = is_corpus_rebind(frame).then(|| p.sent_req + 1);
    let mut line = match req {
        Some(r) => {
            let mut f = frame.clone();
            f["req"] = serde_json::json!(r);
            f.to_string()
        }
        None => frame.to_string(),
    };
    line.push('\n');
    p.stdin.write_all(line.as_bytes())?;
    p.stdin.flush()?;
    if let Some(r) = req {
        p.sent_req = r;
    }
    Ok(())
}

/// A `rebind` frame that (re)binds the corpus — the only kind the host
/// answers with `chatbot_bound`. A convo-only rebind has no `store_path`.
pub(crate) fn is_corpus_rebind(frame: &serde_json::Value) -> bool {
    frame.get("kind").and_then(|k| k.as_str()) == Some("rebind")
        && frame.get("store_path").is_some()
}

/// Submit one job to the in-process host. Replaces the per-job
/// `engine.runner` subprocess spawn: same gate, same run-id contract,
/// same completion behavior — different transport.
///
/// Registration ordering: the ActiveRun entry is inserted (under the
/// same lock as the gate check) BEFORE the frame is written, so a
/// `job_done` racing back on the reader thread can never observe an
/// unregistered job (which would leak a permanent gate-blocking entry
/// when it later got inserted). A failed write rolls the entry back.
#[allow(clippy::too_many_arguments)]
pub(crate) fn submit_job_to_host(
    app: &tauri::AppHandle,
    state: &AppState,
    run_id: String,
    paths: Vec<String>,
    mode: String,
    job_type: &str,
    set_id: Option<String>,
    resume_run_id: Option<String>,
    gate_mode: bool,
) -> Result<String, String> {
    // Subject + sentiment mirror what the runner CLI resolved for
    // itself from ~/.basevault/config.json (the job frame is explicit
    // where the CLI had defaulting logic). "the author" / "neutral"
    // are the host-side defaults for a pre-wizard config.
    let cfg = get_config();
    let subject = cfg
        .get("subject")
        .and_then(|s| s.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("the author")
        .to_string();
    let sentiment = cfg
        .get("sentiment_bias")
        .and_then(|s| s.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("neutral")
        .to_string();

    let frame = serde_json::json!({
        "kind": "job",
        "job": {
            "client_job_id": &run_id,
            "paths": paths,
            "mode": &mode,
            "job_type": job_type,
            "subject": subject,
            "sentiment": sentiment,
            "set_id": set_id,
            "resume_run_dir": serde_json::Value::Null,
            "resume_run_id": resume_run_id,
            "run_name": &run_id,
        },
    });

    // One submission attempt against a given live sidecar: gate-check +
    // register under ONE lock (a gate pass and its reservation must be
    // atomic against a concurrent submit), then write; roll back on
    // write failure. Gate refusals are terminal — never retried.
    enum SubmitErr {
        Gate(String),
        Write(String),
    }
    let try_once = |host_pid: u32| -> Result<(), SubmitErr> {
        {
            let mut guard = state.active_runs.lock().unwrap();
            // A run_id already registered here is already executing inside
            // the shared host — a second frame with the same client_job_id
            // starts a SECOND job thread writing the same run dir (the
            // host spawns a thread per frame; it does not dedupe). This is
            // reachable without a double-click: the startup auto-resume
            // pass submits a run, and until the resumed runner's first
            // cycle_start lands the runs list still shows it paused/failed
            // with a live Resume button. Same "still executing in this
            // session" semantics delete_run enforces. Checked under the
            // SAME lock as the insert, so two racing submits cannot both
            // pass.
            if guard.contains_key(&run_id) {
                return Err(SubmitErr::Gate(format!(
                    "run {} is already executing in this session",
                    run_id
                )));
            }
            if gate_mode {
                if let Some(existing) =
                    guard.values().find(|a| a.mode == mode && a.run_id != run_id)
                {
                    return Err(SubmitErr::Gate(format!(
                        "a {} run is already active ({})",
                        mode, existing.run_id
                    )));
                }
            }
            guard.insert(
                run_id.clone(),
                ActiveRun {
                    run_id: run_id.clone(),
                    host_pid: Some(host_pid),
                    mode: mode.clone(),
                    terminal_override: None,
                    involuntary: false,
                },
            );
        }
        write_frame_to_chatbot(state, &frame).map_err(|e| {
            let mut guard = state.active_runs.lock().unwrap();
            guard.remove(&run_id);
            SubmitErr::Write(format!("job submit write failed: {}", e))
        })
    };

    let host_pid = ensure_engine_host_alive(app, state)?;
    match try_once(host_pid) {
        Ok(()) => {}
        Err(SubmitErr::Gate(msg)) => return Err(msg),
        Err(SubmitErr::Write(first_err)) => {
            // Same one-retry contract as the `chatbot` command: the pipe
            // may have broken between the liveness probe and the write.
            warn!(
                "submit_job_to_host: first write failed ({}) — respawning sidecar once",
                first_err
            );
            {
                let mut g = state.engine_host.lock().unwrap();
                *g = None;
            }
            let host_pid = ensure_engine_host_alive(app, state)?;
            try_once(host_pid).map_err(|e| match e {
                SubmitErr::Gate(m) | SubmitErr::Write(m) => m,
            })?;
        }
    }
    ltrace_rust("job_submitted_to_host"); // dev_tracing instrumentation
    info!(
        "submit_job_to_host: run_id={} job_type={} mode={} paths={}",
        run_id,
        job_type,
        mode,
        frame["job"]["paths"].as_array().map_or(0, |a| a.len())
    );
    Ok(run_id)
}

/// Ask the host to cancel a hosted job cooperatively. Returns the write
/// result so the caller can settle the run directly when the frame never
/// reached the host — a swallowed write failure would leave the run with
/// `terminal_override` set but no `job_done` ever coming back, and the
/// EOF sweeper would then keep it derived `running` forever.
pub(crate) fn push_job_cancel_to_chatbot(
    state: &AppState,
    client_job_id: &str,
    reason: &str,
) -> std::io::Result<()> {
    // `reason` distinguishes a user Stop ("cancelled" — terminal, the
    // job's stages-new vault overlay is reverted) from a pause ("paused"
    // — resumable, overlay kept). It rides the frame to JobHost.cancel →
    // CancelToken.request(reason) → the runner's wind-down stamps the
    // matching ledger state. Without it every pause landed as CANCELLED
    // (the hrt9 incident: paused job, cancelled ledger, discarded overlay).
    let frame = serde_json::json!({
        "kind": "job_cancel",
        "client_job_id": client_job_id,
        "reason": reason,
    });
    let res = write_frame_to_chatbot(state, &frame);
    match &res {
        Ok(()) => info!(
            "push_job_cancel_to_chatbot: sent for {} (reason={})",
            client_job_id, reason
        ),
        Err(e) => warn!(
            "push_job_cancel_to_chatbot: write failed for {}: {}",
            client_job_id, e
        ),
    }
    res
}

/// Route one hosted-job lifecycle event from the sidecar's stdout into
/// the exact machinery the per-job subprocess's stdout parser + wait
/// handler used to drive. Runs on the sidecar reader thread — anything
/// slow (the auto-chain's Python query) is pushed to its own thread so
/// chat streaming never stalls behind job bookkeeping.
pub(crate) fn handle_hosted_job_event(
    app: &tauri::AppHandle,
    active_runs: &Arc<Mutex<std::collections::HashMap<String, ActiveRun>>>,
    proc_slot: &Arc<Mutex<Option<EngineHost>>>,
    v: &serde_json::Value,
) {
    let event = v.get("event").and_then(|e| e.as_str()).unwrap_or("");
    let Some(cid) = v.get("client_job_id").and_then(|c| c.as_str()) else {
        warn!("hosted job event without client_job_id: {}", event);
        return;
    };
    match event {
        "job_queued" => {
            info!("hosted job queued: {}", cid);
        }
        "job_progress" => {
            // Reconstruct the tick exactly as the runner printed it on
            // its own stdout: the payload minus the host envelope.
            let mut tick = v.clone();
            if let Some(obj) = tick.as_object_mut() {
                obj.remove("event");
                obj.remove("client_job_id");
                obj.remove("turn_id");
            }
            let line = tick.to_string();
            // Same order as the old stdout loop: overlay update BEFORE
            // the pipeline-progress emit so a listener that refetches
            // on the event sees a consistent overlay.
            apply_stdout_event_to_live_state(cid, &line);
            let _ = app.emit("pipeline-progress", &line);
        }
        "live_tokens" => {
            // Hosted per-call token heartbeat (#1043 follow-up). Drive the
            // live-token overlay + a pipeline-progress refresh exactly as the
            // spawn-era stdout reader did. The payload KEEPS its own
            // `event: "live_tokens"` (apply_stdout_event_to_live_state keys
            // on it); only the host envelope is stripped.
            let mut tick = v.clone();
            if let Some(obj) = tick.as_object_mut() {
                obj.remove("client_job_id");
                obj.remove("turn_id");
            }
            let line = tick.to_string();
            apply_stdout_event_to_live_state(cid, &line);
            let _ = app.emit("pipeline-progress", &line);
        }
        "job_cancel_result" => {
            let cancelled = v.get("cancelled").and_then(|b| b.as_bool()).unwrap_or(false);
            let reason = v.get("reason").and_then(|r| r.as_str()).unwrap_or("");
            // Today's host always refuses (cancelled=false) — the
            // synchronous Err from terminate_run already told the UI.
            // Log the authoritative answer either way.
            info!(
                "hosted job cancel result: {} cancelled={} reason={:?}",
                cid, cancelled, reason
            );
        }
        "job_done" => {
            let (terminal_override, involuntary): (Option<String>, bool) = {
                let mut guard = active_runs.lock().unwrap();
                let ov = guard.get(cid).and_then(|a| a.terminal_override.clone());
                let inv = guard.get(cid).map(|a| a.involuntary).unwrap_or(false);
                guard.remove(cid);
                (ov, inv)
            };
            let override_was_set = terminal_override.is_some();
            // The host is no longer streaming this job — whatever
            // in-flight counts remain in the overlay are stale.
            clear_live_state_for_run(cid);
            let ok = v.get("ok").and_then(|b| b.as_bool()).unwrap_or(false);
            let cancelled = v.get("cancelled").and_then(|b| b.as_bool()).unwrap_or(false);
            if ok && !override_was_set {
                info!("hosted job completed: {}", cid);
                // Same completion chain as the spawn thread's success
                // arm, same order — on a detached thread because the
                // auto-chain's consolidation-ready check runs a short
                // Python subprocess and must not block this reader.
                let app2 = app.clone();
                let proc2 = Arc::clone(proc_slot);
                let cid2 = cid.to_string();
                std::thread::spawn(move || {
                    // The vault first: an unpicked chat then never binds
                    // the job's file on the way (that push is dropped as
                    // "already bound").
                    {
                        use tauri::Manager;
                        follow_vault_after_job(app2.state::<AppState>().inner());
                    }
                    push_run_available_to_chatbot(&proc2, &cid2);
                    auto_chain_after_completion(&app2, &cid2);
                    let _ = app2.emit("runs-changed", &cid2);
                });
            } else if ok {
                info!(
                    "hosted job {} finished after app-exit flag — skipping chatbot push",
                    cid
                );
            } else if cancelled {
                // Cooperative cancel of a HOSTED job (#1043 follow-up): it
                // unwound cleanly on RunCancelled and left resumable state
                // behind (the interrupted phase persisted no completion
                // marker, so resume re-runs it). No spawn thread to settle
                // it — set the user-chosen resumable status here. NOT a
                // failure: no diagnostic, no error payload.
                let status = terminal_override.as_deref().unwrap_or("paused");
                info!("hosted job {} cancelled by user → {}", cid, status);
                // An app-exit wind-down can reach here too — the host
                // cancels cooperatively and its job_done lands before
                // the process dies. Settling that as a USER pause would
                // strip the marker startup auto-resume keys on, so the
                // entry's involuntary bit picks the writer.
                let _ = if involuntary {
                    set_run_status_involuntary(cid, status, None)
                } else {
                    set_run_status(cid, status, None)
                };
                let _ = app.emit("runs-changed", &cid.to_string());
                // #1081: re-evaluate the set-consolidation trigger on a
                // cancel, not just on natural completion. wind_down now
                // closes the cancelled job's tracker entry (finished_at
                // set), so a member that was holding the set's gate open
                // (any_open) is now cleared — but the auto-chain only
                // fires the ready-check from the completion arm. Without
                // this, a set whose LAST straggler is CANCELLED (rather
                // than completed) never gets its consolidation kicked off
                // (the incident: completed members couldn't trigger it
                // while the skipped ones sat open). Detached thread — the
                // check runs a short Python subprocess and must not block
                // the reader. Consolidation's own cancel is a no-op here
                // (a set with no ready members yields nothing to spawn).
                let app2 = app.clone();
                let cid_cancel = cid.to_string();
                std::thread::spawn(move || {
                    recheck_consolidation_after_cancel(&app2, &cid_cancel);
                });
            } else if override_was_set {
                info!(
                    "hosted job {} failed post-exit-flag — status left to the exit path",
                    cid
                );
            } else {
                let err = v
                    .get("error")
                    .and_then(|e| e.as_str())
                    .unwrap_or("unknown error");
                let trace = v.get("trace").and_then(|t| t.as_str()).unwrap_or("");
                error!(
                    "hosted job {} failed: {} trace_tail=<<<{}>>>",
                    cid,
                    err,
                    tail_lines(trace, 20)
                );
                // Same marking as the old nonzero-exit path: if Python
                // wrote a terminal state already (the FATAL preflight
                // path), leave it.
                if let Ok(Some(current)) = read_run_status(cid) {
                    if current == "running" {
                        let _ = set_run_status(
                            cid,
                            "failed",
                            Some(format!("job failed: {}", err)),
                        );
                        // A crash is a wind-down — capture the diagnostic.
                        spawn_run_diagnostic_emit(app, cid);
                    }
                }
            }
        }
        other => {
            warn!("unrecognized hosted job event {:?} for {}", other, cid);
        }
    }
}

pub(crate) fn read_run_status(run_id: &str) -> Result<Option<String>, String> {
    // Status comes from the derived state walk (jsonl + markers);
    // "unknown" (no cycle markers yet) is no status.
    let Some(run_dir) = find_run_dir(run_id) else { return Ok(None) };
    let derived = derive_run_state(&run_dir);
    Ok((derived.status != "unknown").then_some(derived.status))
}


/// Fast-ingestion background job (`ingestion-fast`, #618 Job 1): the
/// added files become chat-usable via RAG (optional vision + chunk +
/// embed with content-hash reuse) within seconds — no extraction, no
/// synthesis. Submitted per add-event with NO exclusivity gate: any
/// number run in parallel, alongside each other and a run.
#[tauri::command]
pub(crate) fn run_fast_ingest(
    app: tauri::AppHandle,
    state: State<'_, AppState>,
    paths: Vec<String>,
    mode: String,
    register: Option<bool>,
) -> Result<FastIngestSubmitted, String> {
    if paths.is_empty() {
        return Err("run_fast_ingest: no paths".into());
    }
    // An Err from here on means nothing was submitted (registration refused).
    let paths = fast_ingest_paths(paths, register.unwrap_or(false))?;
    let mut out = FastIngestSubmitted::default();
    // Spec (Vault Jobs): a Fast Ingestion job is PER FILE — a multi-file
    // add/refresh submits one job per path (the fast→full auto-chain
    // then yields per-file full jobs too), never one batch job spanning
    // the selection. And Note 1: a file change cancels ALL the file's
    // incomplete ingestion jobs BEFORE its new fast job starts — the
    // same cooperative cancel the delete flow uses; a cancelled job's
    // stages-new overlay is discarded by the runner's wind-down (revert
    // to last successful).
    // One path's failed submit doesn't stop the others: the files are all
    // registered, and the caller is told which ones didn't start.
    for p in paths {
        cancel_inflight_jobs_for_file(&app, state.inner(), &p);
        let run_id = format!("{}-{}", iso_z(), short_id());
        info!("run_fast_ingest: run_id={} mode={} path={}", run_id, mode, p);
        match submit_job_to_host(
            &app, state.inner(), run_id.clone(), vec![p.clone()], mode.clone(),
            "ingestion-fast", None, None, false,
        ) {
            Ok(_) => out.last_id = run_id,
            Err(error) => {
                warn!("run_fast_ingest: submit failed for {}: {}", p, error);
                out.failed.push(FailedSubmit { path: p, error });
            }
        }
    }
    Ok(out)
}

/// What a fast-ingest request started: the last job id, and each path
/// whose job could not be submitted (it stays registered; Refresh retries).
#[derive(Serialize, Default, Debug)]
pub(crate) struct FastIngestSubmitted {
    pub(crate) last_id: String,
    pub(crate) failed: Vec<FailedSubmit>,
}

#[derive(Serialize, Debug)]
pub(crate) struct FailedSubmit {
    pub(crate) path: String,
    pub(crate) error: String,
}

/// The paths a fast-ingest request may submit.
///
/// `register` (an add or a relocate): the files go into `inputs` first,
/// so no job reaches its set-membership write before its file is
/// registered (see `register_inputs`). If that write fails, nothing is
/// submitted: a job would race the page's later save.
///
/// Otherwise (startup backfill, refresh) the paths come from an earlier
/// read of the registry: one removed since is dropped, never re-added.
pub(crate) fn fast_ingest_paths(paths: Vec<String>, register: bool) -> Result<Vec<String>, String> {
    if register {
        register_inputs(&paths)
            .map_err(|e| format!("run_fast_ingest: could not register the files, nothing submitted: {e}"))?;
        return Ok(paths);
    }
    let known: std::collections::HashSet<String> = registered_inputs_in_order().into_iter().collect();
    let (keep, gone): (Vec<String>, Vec<String>) = paths.into_iter().partition(|p| known.contains(p));
    if !gone.is_empty() {
        info!("run_fast_ingest: {} path(s) no longer in inputs, not submitted", gone.len());
    }
    Ok(keep)
}

/// Full-ingestion background job (`ingestion-full`, #618 Job 2): ALL
/// pipeline steps for the batch, embeddings re-done at the end — the
/// per-file rows REPLACE the fast rows in the live set dbs. Same
/// pipeline body as a run; background trigger shape (no run-slot
/// exclusivity).
#[tauri::command]
pub(crate) fn run_full_ingest(
    app: tauri::AppHandle,
    state: State<'_, AppState>,
    paths: Vec<String>,
    mode: String,
) -> Result<String, String> {
    if paths.is_empty() {
        return Err("run_full_ingest: no paths".into());
    }
    let run_id = format!("{}-{}", iso_z(), short_id());
    info!(
        "run_full_ingest: run_id={} mode={} paths={}",
        run_id,
        mode,
        paths.len()
    );
    submit_job_to_host(
        &app, state.inner(), run_id, paths, mode,
        "ingestion-full", None, None, false,
    )
}

/// Startup reconciliation backlog: the tracker-known files that still
/// need a fast ingest (no completed ingestion-fast job whose run dir
/// exists) — backfill for pre-Job-1 vaults + crash recovery. The
/// frontend calls this once per launch and fires a per-file
/// `run_fast_ingest` over the result, so the backfill honours the
/// one-job-per-file invariant instead of a single batch sweep job.
///
/// The backlog computation lives in Python
/// (`engine.jobs.ingestion_fast_job_driver.staged_files_needing_ingest`,
/// exposed as `runner --staged-files`) so app + CLI can never drift.
/// Best-effort: any failure (no python, query error) yields an empty
/// list and the launch simply does no backfill.
pub(crate) fn staged_files_needing_ingest(app: tauri::AppHandle) -> Vec<String> {
    let (Ok(py_bin), Ok(py_root)) = (python_bin(&app), python_root_dir(&app))
    else { return Vec::new() };
    let out = std::process::Command::new(&py_bin)
        .arg("-m").arg("engine.runner")
        .arg("--staged-files")
        .current_dir(&py_root)
        .env("BASEVAULT_AGENT", "app")
        .env("BASEVAULT_SESSION_DIR", session_dir())
        .output();
    let Ok(out) = out else { return Vec::new() };
    let stdout = String::from_utf8_lossy(&out.stdout);
    let Some(line) = stdout.lines().rev().find(|l| l.contains("staged_files"))
    else { return Vec::new() };
    let Ok(val) = serde_json::from_str::<serde_json::Value>(line)
    else { return Vec::new() };
    val.get("staged_files")
        .and_then(|v| v.as_array())
        .map(|a| a.iter().filter_map(|x| x.as_str().map(str::to_string)).collect())
        .unwrap_or_default()
}

/// A file the add step refuses, and why.
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug)]
pub(crate) struct Refusal {
    pub path: String,
    pub reason: String,
}

/// A file being added that looks like a newer version of the loaded file
/// `of`; `unchanged` is the share of `of`'s text found unchanged in it.
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug)]
pub(crate) struct NewerVersion {
    pub path: String,
    pub of: String,
    pub unchanged: f64,
}

/// The engine's answer about files being added.
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug, Default)]
pub(crate) struct AddCheck {
    pub refusals: Vec<Refusal>,
    #[serde(default)]
    pub versions: Vec<NewerVersion>,
}

/// Which of `paths` not to add (empty, unsupported, or a loaded file's
/// text again) and which look like a newer version of one of `loaded`,
/// asked of the engine (`engine.add_check`), where the file formats are
/// known. Best-effort: any failure answers nothing, and the files are
/// added as before.
pub(crate) fn check_added_files(app: tauri::AppHandle, paths: Vec<String>, loaded: Vec<String>) -> AddCheck {
    use std::io::Write;
    use std::process::Stdio;
    let (Ok(py_bin), Ok(py_root)) = (python_bin(&app), python_root_dir(&app))
    else { return AddCheck::default() };
    let Ok(mut child) = std::process::Command::new(&py_bin)
        .arg("-m").arg("engine.add_check")
        .current_dir(&py_root)
        .env("BASEVAULT_AGENT", "app")
        .env("BASEVAULT_SESSION_DIR", session_dir())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
    else { return AddCheck::default() };
    if let Some(mut stdin) = child.stdin.take() {
        let req = serde_json::json!({ "paths": paths, "loaded": loaded });
        let _ = stdin.write_all(req.to_string().as_bytes());
    }
    let Ok(out) = child.wait_with_output() else { return AddCheck::default() };
    if !out.status.success() { return AddCheck::default() }
    let stdout = String::from_utf8_lossy(&out.stdout);
    let Some(line) = stdout.lines().rev().find(|l| l.contains("\"refusals\""))
    else { return AddCheck::default() };
    serde_json::from_str::<AddCheck>(line).unwrap_or_default()
}

/// Cancel a file's in-flight jobs before its rows are deleted (#1081).
/// Asks Python for the open job ids covering the file (`--open-jobs`)
/// and fires a cooperative cancel for each via `terminate_run` — the
/// same path `cancel_run` uses, so a hosted job unwinds cleanly and
/// `wind_down_cancelled` closes its tracker entry. Best-effort: every
/// failure mode (no python, query error, a job that already finished)
/// is logged and skipped; the delete cascade proceeds regardless.
pub(crate) fn cancel_inflight_jobs_for_file(
    app: &tauri::AppHandle,
    state: &AppState,
    file_ref: &str,
) {
    let (Ok(py_bin), Ok(py_root)) = (python_bin(app), python_root_dir(app))
    else { return };
    let out = std::process::Command::new(&py_bin)
        .arg("-m").arg("engine.runner")
        .arg("--open-jobs").arg(file_ref)
        .current_dir(&py_root)
        .env("BASEVAULT_AGENT", "app")
        .env("BASEVAULT_SESSION_DIR", session_dir())
        .output();
    let Ok(out) = out else { return };
    let stdout = String::from_utf8_lossy(&out.stdout);
    let Some(line) = stdout.lines().rev().find(|l| l.contains("open_jobs"))
    else { return };
    let Ok(val) = serde_json::from_str::<serde_json::Value>(line) else { return };
    let jobs: Vec<String> = val
        .get("jobs")
        .and_then(|v| v.as_array())
        .map(|a| a.iter()
            .filter_map(|x| x.as_str().map(|s| s.to_string()))
            .collect())
        .unwrap_or_default();
    for job_id in jobs {
        // Only cancel jobs still live in the host. The --open-jobs query
        // filters on the tracker (finished_at is None), but a job can
        // finish in the gap before we cancel — and terminate_run's
        // no-active-pid fallthrough calls set_run_status("cancelled"),
        // whose sticky-terminal guard only refuses terminal→NON-terminal,
        // so it would happily demote an already-completed run to
        // cancelled. Gating on active_runs keeps us on terminate_run's
        // cooperative hosted branch (fire the CancelToken) and never
        // touches a run that already settled.
        let active = {
            let g = state.active_runs.lock().unwrap();
            g.contains_key(&job_id)
        };
        if !active {
            info!("delete: job {} for {} already settled — skipping cancel",
                  job_id, file_ref);
            continue;
        }
        info!("delete: cancelling in-flight job {} for {}", job_id, file_ref);
        if let Err(e) = terminate_run(
            state, &job_id, "cancelled",
            Some("file deleted".into()),
        ) {
            warn!("delete: cancel of {} failed: {}", job_id, e);
        }
    }
}

/// Per-file deletion cascade: vector rows out of every live set db +
/// tombstone in the files tracker (entry kept — manifest positions are
/// prompt-cache-load-bearing). `file_ref` is a manifest key or the
/// file's source path (what the staging list has in hand). Synchronous
/// — the cascade is local sqlite + one small JSON rewrite.
#[tauri::command]
pub(crate) fn delete_ingested_file(
    app: tauri::AppHandle,
    state: State<'_, AppState>,
    file_ref: String,
) -> Result<String, String> {
    let py_bin = python_bin(&app)?;
    let py_root = python_root_dir(&app)?;
    // #1081: cancel the file's in-flight jobs BEFORE the delete cascade.
    // A job still writing while its file's rows are torn out re-adds
    // orphaned rows; more importantly, deleting a file the director no
    // longer wants must stop the work it triggered. Cooperative cancel
    // via terminate_run (the same path cancel_run uses): fires each
    // hosted job's CancelToken, which unwinds the run and — via
    // wind_down_cancelled — closes its tracker entry so the set's
    // consolidation gate isn't left held open by a job whose file is
    // now gone. Best-effort: a failure to enumerate/cancel never blocks
    // the delete itself (the cascade is the user's actual ask).
    cancel_inflight_jobs_for_file(&app, state.inner(), &file_ref);
    let out = std::process::Command::new(&py_bin)
        .arg("-m")
        .arg("engine.runner")
        .arg("--delete")
        .arg(&file_ref)
        .current_dir(&py_root)
        .env("BASEVAULT_AGENT", "app")
        .env("BASEVAULT_SESSION_DIR", session_dir())
        .output()
        .map_err(|e| format!("delete_ingested_file: spawn failed: {}", e))?;
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(format!(
            "delete_ingested_file: exit {:?}: {}",
            out.status.code(),
            tail_lines(&stderr, 5)
        ));
    }
    info!("delete_ingested_file: {} -> {}", file_ref, stdout.trim());
    // The consolidation re-check is deliberately NOT here. A multi-select
    // delete runs one cascade per file; re-checking inside each cascade
    // would evaluate an INTERMEDIATE set membership — spawning a
    // consolidation for a set that a still-pending sibling cascade is
    // about to shrink below the gate (and racing that sibling's cancel,
    // since a just-submitted hosted job can sit in active_runs before its
    // ledger row exists). The caller runs ONE `recheck_consolidation`
    // after all cascades settle, against the FINAL membership — mirroring
    // the CLI `delete` verb's single post-cascade `_consolidate_ready`.
    Ok(stdout)
}

/// Run one `engine.runner` replace verb and return its outcome: the last
/// stdout line that is a JSON object with a `stage`.
fn replace_verb(app: &tauri::AppHandle, args: &[&str]) -> Result<serde_json::Value, String> {
    let py_bin = python_bin(app)?;
    let py_root = python_root_dir(app)?;
    let out = std::process::Command::new(&py_bin)
        .arg("-m").arg("engine.runner")
        .args(args)
        .current_dir(&py_root)
        .env("BASEVAULT_AGENT", "app")
        .env("BASEVAULT_SESSION_DIR", session_dir())
        .output()
        .map_err(|e| format!("{}: spawn failed: {e}", args[0]))?;
    if !out.status.success() {
        return Err(format!("{}: exit {:?}: {}", args[0], out.status.code(),
                           tail_lines(&String::from_utf8_lossy(&out.stderr), 5)));
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    stdout.lines().rev()
        .find_map(|l| serde_json::from_str::<serde_json::Value>(l).ok()
            .filter(|v| v.get("stage").is_some()))
        .ok_or_else(|| format!("{}: no answer", args[0]))
}

/// Replace the loaded file `old` with its newer version `new`, first half:
/// the engine carries `old`'s last completed state into `new`'s vault dir
/// as `new`'s previous version. Nothing is loaded or removed here; the
/// caller loads `new`. Returns the engine's outcome: `stage` "refused"
/// (with `reason`; nothing written) or "done".
#[tauri::command]
pub(crate) async fn replace_prepare(
    app: tauri::AppHandle,
    old: String,
    new: String,
) -> Result<serde_json::Value, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let out = replace_verb(&app, &["--replace-prepare", &old, &new]);
        info!("replace_prepare: {} -> {}: {:?}", old, new, out);
        out
    })
    .await
    .map_err(|e| format!("replace_prepare failed: {e}"))?
}

/// The replacements under way: `[{old, new, done}]`; `done` once `new`'s
/// full job has completed.
#[tauri::command]
pub(crate) async fn list_replacements(app: tauri::AppHandle) -> Result<serde_json::Value, String> {
    tauri::async_runtime::spawn_blocking(move || {
        replace_verb(&app, &["--replacements"])
            .map(|v| v.get("replacements").cloned().unwrap_or_else(|| serde_json::json!([])))
    })
    .await
    .map_err(|e| format!("list_replacements failed: {e}"))?
}

/// Second half, once `new`'s full job has completed: `old`'s in-flight
/// jobs are cancelled as for a delete, then the engine gives `new` every
/// set `old` is in and runs `old`'s delete cascade. `old`'s source file is
/// never touched. The caller drops `old` from the inputs list and runs
/// the consolidation re-check.
#[tauri::command]
pub(crate) async fn finish_replacement(
    app: tauri::AppHandle,
    old: String,
    new: String,
) -> Result<serde_json::Value, String> {
    tauri::async_runtime::spawn_blocking(move || {
        use tauri::Manager;
        let state = app.state::<AppState>();
        cancel_inflight_jobs_for_file(&app, state.inner(), &old);
        let out = replace_verb(&app, &["--replace-finish", &old, &new]);
        info!("finish_replacement: {} -> {}: {:?}", old, new, out);
        out
    })
    .await
    .map_err(|e| format!("finish_replacement failed: {e}"))?
}

/// Resume a paused or failed run from its last checkpoint.
#[tauri::command]
pub(crate) fn resume_run(
    app: tauri::AppHandle,
    state: State<'_, AppState>,
    run_id: String,
) -> Result<String, String> {
    // Already resuming → benign no-op, not an error. A user can click
    // Resume in the window between the startup auto-resume submitting
    // this run and the resumed runner's first cycle_start flipping the
    // derived status to running. The atomic backstop lives in
    // `submit_job_to_host` (checked under the active_runs lock); this
    // precheck just keeps the common case from surfacing an error toast
    // for a run that is doing exactly what the user asked.
    if state.active_runs.lock().unwrap().contains_key(&run_id) {
        info!(
            "resume_run: {} is already executing in this session — no-op",
            run_id
        );
        return Ok(run_id);
    }
    // mode + inputs are STATIC — recover them from config.json.
    let run_dir = find_run_dir(&run_id)
        .ok_or_else(|| format!("run dir not found for run_id {}", run_id))?;
    let val = read_run_state(&run_dir)
        .ok_or_else(|| format!("no state sidecar for run_id {}", run_id))?;
    let mode = val
        .get("mode")
        .and_then(|s| s.as_str())
        .unwrap_or("local")
        .to_string();
    let paths: Vec<String> = val
        .get("inputs")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|x| x.as_str().map(|s| s.to_string()))
                .collect()
        })
        .unwrap_or_default();
    info!(
        "resume_run: run_id={} mode={} paths={}",
        run_id,
        mode,
        paths.len()
    );
    // Resume is job-type-aware: resuming an ingestion-fast job must
    // re-enter the FAST composition root, not the legacy runner —
    // the runner would read the job's ingestion marker and "continue"
    // into fact extraction over documents the fast job deliberately
    // never extracts (caught live: a paused 14-file sweep resumed
    // into a full pipeline run). Fast jobs re-run into the same job
    // dir; the content-hash reuse makes the redo cheap.
    //
    // No mode gate on ANY resume (gate_mode=false): jobs run
    // concurrently by design, and the legacy same-mode gate counted
    // background jobs too — resuming a paused consolidation while its
    // set's full ingest ran threw "a tee run is already active" (the
    // ynda field finding).
    let job_type = val
        .get("job_type")
        .and_then(|s| s.as_str())
        .unwrap_or("full-pipeline");
    let res = match job_type {
        // Re-enter the fast job in the same dir (rerun-in-place; the
        // content-hash reuse makes the redo cheap — run_name = run_id
        // re-targets the existing run dir). Same dispatch-by-job_type
        // the runner CLI had.
        "ingestion-fast" => submit_job_to_host(
            &app, state.inner(), run_id.clone(), paths, mode,
            "ingestion-fast", None, None, false,
        ),
        // Marker-style resume like a run, but the job_type re-fires
        // the job's stamp + tracker hooks; background (no mode gate).
        "ingestion-full" => submit_job_to_host(
            &app, state.inner(), run_id.clone(), paths, mode,
            "ingestion-full", None, Some(run_id.clone()), false,
        ),
        // Consolidation re-runs in place over its set (no marker
        // resume; the warm LLM cache makes the redo cheap). Routing
        // this through the legacy spawn re-ran it as the WRONG job
        // type behind the mode gate. The set comes from the sidecar
        // state → the job's LEDGER row (older run dirs never recorded
        // it). A resume NEVER throws a modal: if the set is unknowable
        // (both sources gone), the job is cancelled outright — same
        // rule as a deleted set, which the driver itself enforces on
        // startup (set deleted while paused → self-cancel).
        "consolidation" => {
            match val
                .get("set")
                .and_then(|s| s.as_str())
                .map(|s| s.to_string())
                .or_else(|| set_for_job_in_ledger(&run_id))
            {
                Some(set_id) => submit_job_to_host(
                    &app, state.inner(), run_id.clone(), paths, mode,
                    "consolidation", Some(set_id), None, false,
                ),
                None => {
                    info!(
                        "resume_run: consolidation {} has no set anywhere \
                         — cancelling outright",
                        run_id
                    );
                    set_run_status(
                        &run_id, "cancelled",
                        Some("its set no longer exists".into()),
                    )?;
                    Ok(run_id.clone())
                }
            }
        }
        _ => submit_job_to_host(
            &app, state.inner(), run_id.clone(), paths, mode,
            "full-pipeline", None, Some(run_id.clone()), false,
        ),
    };
    // Clear paused.flag only AFTER a successful submit. The old eager
    // removal corrupted refused resumes: with the flag gone and the
    // sidecar pid alive, the status ladder read "running" for a job
    // that wasn't (the ynda ghost).
    if res.is_ok() {
        let _ = std::fs::remove_file(run_dir.join("paused.flag"));
    }
    res
}

/// The `set` recorded for a job in the jobs-manifest ledger
/// (`~/.basevault/jobs-manifest.json`), or None. Read-only fallback for
/// resuming consolidations whose run-dir sidecar predates the `set`
/// field — the Python ledger is the authoritative store; Rust only
/// reads the one field it needs here.
pub(crate) fn set_for_job_in_ledger(run_id: &str) -> Option<String> {
    let path = state_root().join("jobs-manifest.json");
    let text = std::fs::read_to_string(path).ok()?;
    let rows: serde_json::Value = serde_json::from_str(&text).ok()?;
    rows.as_array()?.iter().find_map(|e| {
        (e.get("job_id").and_then(|v| v.as_str()) == Some(run_id))
            .then(|| e.get("set").and_then(|v| v.as_str()).map(String::from))
            .flatten()
    })
}

/// SIGKILL the active subprocess (if run_id matches) and mark the run as
/// `paused`. No-op if no process is active; still flips disk state to
/// paused so the UI reflects intent. Atomic write. Like every wind-down,
/// a pause drops the run-diagnostics shareable once settled (latest-wins,
/// so a later resume→complete overwrites this partial snapshot).
#[tauri::command]
pub(crate) fn pause_run(
    app: tauri::AppHandle,
    state: State<'_, AppState>,
    run_id: String,
) -> Result<(), String> {
    let res = terminate_run(state.inner(), &run_id, "paused", None);
    if res.is_ok() {
        spawn_run_diagnostic_emit(&app, &run_id);
    }
    res
}

/// SIGKILL + mark `cancelled`. No resume possible after this. Like every
/// run wind-down, a cancel drops the content-free run-diagnostics
/// shareable once the run has settled — see `spawn_run_diagnostic_emit`.
#[tauri::command]
pub(crate) fn cancel_run(
    app: tauri::AppHandle,
    state: State<'_, AppState>,
    run_id: String,
) -> Result<(), String> {
    let res = terminate_run(state.inner(), &run_id, "cancelled", Some("cancelled by user".into()));
    if res.is_ok() {
        spawn_run_diagnostic_emit(&app, &run_id);
    }
    res
}

/// Best-effort: drop the content-free run-diagnostics shareable for a run
/// that just wound down (completed / paused / cancelled / failed /
/// app-close), by spawning `runner.py --emit-run-diagnostic <run_dir>`.
/// Fired AFTER the run has settled and its sidecar is gone, off the
/// SIGKILL-grace window an in-process emit would race. The RUN shareable
/// is latest-wins (overwrite), so emitting on every wind-down — including
/// a resumable pause — is safe: a later, more-complete state replaces an
/// earlier partial one (a pause snapshot is superseded by the eventual
/// resume→complete).
///
/// The child is spawned synchronously (so the app-exit path launches it
/// before the process dies — a spawned child outlives its parent) and
/// reaped on a detached thread (so we neither block the caller nor leak a
/// zombie in the long-running app). Every failure is logged and swallowed
/// — the diagnostic is an aid, never a gate on the path that called us.
pub(crate) fn spawn_run_diagnostic_emit(app: &tauri::AppHandle, run_id: &str) {
    use std::process::{Command, Stdio};
    let Some(run_dir) = find_run_dir(run_id) else {
        info!("emit-run-diagnostic: no run dir for {}, skipping", run_id);
        return;
    };
    let py_bin = match python_bin(app) {
        Ok(p) => p,
        Err(e) => { error!("emit-run-diagnostic: python_bin: {}", e); return; }
    };
    let py_root = match python_root_dir(app) {
        Ok(p) => p,
        Err(e) => { error!("emit-run-diagnostic: python_root_dir: {}", e); return; }
    };
    let jobs_root_s = jobs_root().to_string_lossy().into_owned();
    let vault_root_s = vault_root().to_string_lossy().into_owned();
    let run_dir_s = run_dir.to_string_lossy().into_owned();
    let run_id_owned = run_id.to_string();
    // Launch synchronously — a spawned child survives the parent, so the
    // app-exit path still gets the emit even as the app process dies.
    let child = Command::new(&py_bin)
        .arg("-m")
        .arg("engine.runner")
        .arg("--emit-run-diagnostic")
        .arg(&run_dir_s)
        .current_dir(&py_root)
        // Match the env the in-run emit sees so the shareable lands in the
        // same place. run_dir is passed absolute, so these are
        // belt-and-suspenders.
        .env("BASEVAULT_JOBS_ROOT", &jobs_root_s)
        .env("BASEVAULT_VAULT_ROOT", &vault_root_s)
        .env("BASEVAULT_AGENT", "app")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn();
    match child {
        // Reap on a detached thread: no block, no zombie. If the app exits
        // first the thread dies, but the child (a separate process)
        // finishes the emit regardless.
        Ok(mut child) => {
            std::thread::spawn(move || match child.wait() {
                Ok(s) => info!(
                    "emit-run-diagnostic: run={} exit={:?}", run_id_owned, s.code()
                ),
                Err(e) => error!(
                    "emit-run-diagnostic: run={} wait failed: {}", run_id_owned, e
                ),
            });
        }
        Err(e) => error!(
            "emit-run-diagnostic: run={} spawn failed: {}", run_id_owned, e
        ),
    }
}

/// Issue #333: user-skip for a single in-flight LLM call. Atomic
/// touch under `<run_dir>/skipped_calls/<call_id>` — mirrors the
/// paused.flag pattern (tmp + rename) so a SIGKILL mid-write can't
/// leave a torn file. The Python runner's marker-dir poller picks up
/// the file within ~500ms and registers the id in
/// `llm._skipped_call_ids`; the next chunk read by
/// `_consume_chat_stream` for that call raises `_SkippedByUser`,
/// which short-circuits the wrapper through `decide_next_action` →
/// `give_up`. The scheduler is not charged (orthogonal to the
/// load/sizing/other taxonomy — user intervention, not a provider
/// shape).
///
/// No process signal — pure marker write. The poller + the per-chunk
/// stream check do the work on the Python side. Slightly slower for
/// a call hanging pre-TTFT (worst case is next provider keepalive)
/// but no cross-thread stream-state risk.
#[tauri::command]
pub(crate) fn skip_call(run_id: String, call_id: String) -> Result<(), String> {
    // Basic input sanitation: refuse anything that could escape the
    // run dir. call_id is a 4-digit zero-padded counter from the
    // Python wrapper today, but tighten defensively to alphanumeric
    // + dash + underscore so a malicious / mistyped id can't traverse
    // into a sibling directory.
    if call_id.is_empty()
        || call_id.len() > 64
        || !call_id.chars().all(|c| {
            c.is_ascii_alphanumeric() || c == '-' || c == '_'
        })
    {
        return Err(format!("invalid call_id: {:?}", call_id));
    }
    let run_dir = find_run_dir(&run_id)
        .ok_or_else(|| format!("run dir not found for run_id {}", run_id))?;
    let skip_dir = run_dir.join("skipped_calls");
    std::fs::create_dir_all(&skip_dir)
        .map_err(|e| format!("create skipped_calls dir: {}", e))?;
    let marker = skip_dir.join(&call_id);
    let tmp = skip_dir.join(format!("{}.tmp", call_id));
    // Empty body — presence is the signal. The file is never read,
    // only stat'd by the materializer + the poller's iterdir.
    std::fs::write(&tmp, "")
        .map_err(|e| format!("write tmp skip marker: {}", e))?;
    std::fs::rename(&tmp, &marker)
        .map_err(|e| format!("rename skip marker: {}", e))?;
    info!("skip_call: run={} call={}", run_id, call_id);
    Ok(())
}

pub(crate) fn terminate_run(
    state: &AppState,
    run_id: &str,
    new_status: &str,
    error: Option<String>,
) -> Result<(), String> {
    // Every live job runs on a thread INSIDE the shared engine host —
    // there is no per-job process to signal (the last dedicated job
    // subprocess, the startup sweep, is hosted too, #1177). Killing the
    // host would take chat and every other hosted job down with it, so
    // cancel is COOPERATIVE: fire the run's CancelToken via the host,
    // which aborts the live phase's kernel CancellationManager (and the
    // local generation owner polls it per token). Record the
    // user-chosen resumable status as terminal_override so the eventual
    // cancelled job_done settles there instead of the failure branch.
    let hosted = {
        let mut guard = state.active_runs.lock().unwrap();
        match guard.get_mut(run_id) {
            Some(a) => {
                a.terminal_override = Some(new_status.to_string());
                true
            }
            None => false,
        }
    };
    if hosted {
        // new_status is "paused" (pause_run) or "cancelled" (cancel_run /
        // delete cascade) — the frame reason keeps the Python ledger +
        // overlay handling in lockstep with the run-status side. On a
        // clean send, the host's cancelled `job_done` settles the disk
        // status (handle_hosted_job_event). If the send FAILS (the host
        // pipe is broken / dying), that job_done will never come, so
        // settle the terminal state here instead of reporting a success
        // that silently leaves the run derived `running`. The override
        // is already set, so the EOF sweeper won't also mark it failed.
        if push_job_cancel_to_chatbot(state, run_id, new_status).is_err() {
            warn!(
                "terminate_run: cancel frame for {} did not reach the host — \
                 settling {} on disk directly",
                run_id, new_status
            );
            return set_run_status(run_id, new_status, error);
        }
        return Ok(());
    }

    // Not live (already settled, or a stale row from a prior app
    // session) — record the terminal state on disk only.
    info!(
        "terminate_run: no live job for run_id {} — updating disk state only",
        run_id
    );
    set_run_status(run_id, new_status, error)
}

/// Delete both the log dir and the vault dir for a given run. Requires
/// an explicit confirm dialog in the UI before calling (destructive).
///
/// For in-flight runs (status `running` or `paused`) the pipeline
/// subprocess MUST be stopped before `rm -rf` — otherwise the runner
/// keeps writing into the deleted dir, and several of its writers
/// (e.g. `_append_fact_jsonl`) call `path.parent.mkdir(parents=True,
/// exist_ok=True)` which silently re-creates the freshly-deleted run
/// dir. The user perceives this as "I deleted it but it came back."
#[tauri::command]
pub(crate) fn delete_run(state: State<'_, AppState>, run_id: String) -> Result<(), String> {
    delete_run_in(state.inner(), &run_id)
}

/// `delete_run`'s body. The id is checked once, here, before any lookup,
/// signal or delete: every path below joins it under a root, and only a
/// plain name (see `is_leaf_name`) stays inside that root.
pub(crate) fn delete_run_in(state: &AppState, run_id: &str) -> Result<(), String> {
    if !is_leaf_name(run_id) {
        return Err(format!("not a job id: {run_id:?}"));
    }
    let run_id = run_id.to_string();
    // A LIVE hosted job (#1043) cannot be stopped without killing the
    // shared engine process (chat + every other hosted job), and
    // rm -rf'ing a dir the job is still writing just resurrects it
    // (the issue-#112 symptom). Refuse honestly; the run is deletable
    // the moment it settles.
    {
        let guard = state.active_runs.lock().unwrap();
        if guard.contains_key(&run_id) {
            return Err(format!(
                "run {} is still executing inside the shared engine process \
                 and can't be stopped mid-flight yet — wait for it to finish, \
                 then delete it",
                run_id
            ));
        }
    }

    // Log dir: the run dir holding its config.json.
    let log_dir = find_run_dir(&run_id);

    if log_dir.is_none() && delete_record_job(&run_id)? {
        return Ok(());
    }

    // If the run is in-flight, kill the pipeline subprocess (graceful
    // SIGTERM → wait 5s → SIGKILL) BEFORE rm -rf'ing the dir. Reads pid
    // from the run's derived state so this works for runs the current app
    // session didn't start (theoretical orphan survivors).
    if let Some(ref dir) = log_dir {
        stop_inflight_pipeline(state, &run_id, dir);
    }

    if let Some(dir) = log_dir {
        if dir.exists() {
            std::fs::remove_dir_all(&dir)
                .map_err(|e| format!("remove log dir {:?}: {}", dir, e))?;
            info!("delete_run: removed log dir {}", dir.display());
        }
    }
    // Vault dir: <vault_root>/<run_id>/
    let vault_dir = vault_root().join(&run_id);
    if vault_dir.exists() {
        std::fs::remove_dir_all(&vault_dir)
            .map_err(|e| format!("remove vault dir {:?}: {}", vault_dir, e))?;
        info!("delete_run: removed vault dir {}", vault_dir.display());
    }
    Ok(())
}

/// If `run_id`'s derived state shows an in-flight status (`running` /
/// `paused`) and records a live pid, stop the subprocess so a follow-up `rm -rf`
/// of the run dir won't race the runner's writers.
///
/// SIGTERM first so the Python sidecar's signal handler can flush its
/// rollup (matching pause_run / cancel_run); SIGKILL after a 5s grace.
/// Best-effort — silently skips when the run is terminal, its state is
/// unknown, or it has no recorded pid.
pub(crate) fn stop_inflight_pipeline(state: &AppState, run_id: &str, run_dir: &Path) {
    // Status + pid come from the derived state (jsonl walk + markers).
    let derived = derive_run_state(run_dir);
    let (status, pid) = (derived.status.clone(), derived.pid);
    if !matches!(status.as_str(), "running" | "paused") {
        return;
    }
    let Some(pid) = pid else {
        info!(
            "stop_inflight_pipeline: run={} is in-flight but has no recorded pid — skipping",
            run_id
        );
        return;
    };

    // If the run is in this session's active_runs map, mark
    // terminal_override so the spawn thread's wait-result handler
    // doesn't try to flip the run to "failed" after we've removed the
    // dir (the write would fail anyway, but it spams the log).
    {
        let mut guard = state.active_runs.lock().unwrap();
        if let Some(a) = guard.get_mut(run_id) {
            a.terminal_override = Some("cancelled".to_string());
        }
    }

    // #1043: a hosted job's recorded pid IS the shared engine host
    // (Python stamps os.getpid() on cycle_start). Never signal it on
    // behalf of a run — that would kill chat and every hosted job.
    let sidecar_pid = {
        let g = state.engine_host.lock().unwrap();
        g.as_ref().map(|p| p.pid)
    };
    if Some(pid) == sidecar_pid {
        warn!(
            "stop_inflight_pipeline: run={} recorded pid {} is the shared \
             engine sidecar — skipping the kill",
            run_id, pid
        );
        return;
    }

    if !is_pid_alive(pid) {
        return;
    }
    info!("stop_inflight_pipeline: stopping pid={} run_id={}", pid, run_id);
    stop_pid_with_grace(pid, std::time::Duration::from_secs(5));
}

/// SIGTERM `pid`, poll for exit until `grace` elapses, then SIGKILL.
/// Pure libc — no AppState coupling so this is unit-testable against
/// a real (forked) child.
pub(crate) fn stop_pid_with_grace(pid: u32, grace: std::time::Duration) {
    let pid_t = pid as libc::pid_t;
    // SAFETY: kill is a thread-safe libc call; signum is a constant.
    unsafe { libc::kill(pid_t, libc::SIGTERM) };

    let deadline = std::time::Instant::now() + grace;
    while std::time::Instant::now() < deadline {
        if !is_pid_alive(pid) {
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    }

    // Grace expired — hard kill. After SIGKILL the kernel destroys the
    // process; userspace writers cannot run another instruction. Safe to
    // rm -rf the run dir on return.
    unsafe { libc::kill(pid_t, libc::SIGKILL) };
    info!(
        "stop_pid_with_grace: SIGTERM grace expired, SIGKILL pid={}",
        pid
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::*;

    // An add or relocate registers its files before any job; a failed
    // registration submits nothing (a job would race the page's save).
    #[test]
    fn delete_refuses_an_id_that_is_not_a_plain_name_before_touching_anything() {
        // Every path delete joins the id under a root (the run folder, the
        // job records, the vault output). Sentinels sit where a path-shaped
        // id would land beside each root; none may go.
        with_home_dir(|home| {
            let docs_sentinel = home.join("Documents").join("precious");
            let state_sentinel = home.join(".basevault").join("precious");
            for d in [&docs_sentinel, &state_sentinel] {
                std::fs::create_dir_all(d).unwrap();
                std::fs::write(d.join("config.json"), r#"{"agent": "app"}"#).unwrap();
            }
            std::fs::create_dir_all(vault_root()).unwrap();
            std::fs::create_dir_all(jobs_root().join("ingestion-fast")).unwrap();
            let state = AppState::default();
            let abs = docs_sentinel.to_string_lossy().into_owned();
            for id in ["../precious", "../../precious", abs.as_str(), "..", ".", ""] {
                let err = delete_run_in(&state, id).unwrap_err();
                assert!(err.contains("not a job id"), "{id:?}: {err}");
            }
            assert!(docs_sentinel.join("config.json").exists());
            assert!(state_sentinel.join("config.json").exists());
            assert!(vault_root().exists());
        });
    }

    #[test]
    fn fast_ingest_paths_registers_an_add_or_submits_nothing() {
        with_home_dir(|_home| {
            let got = fast_ingest_paths(vec!["/in/a.md".into()], true).expect("registered");
            assert_eq!(got, ["/in/a.md"]);
            assert_eq!(crate::registered_inputs_in_order(), ["/in/a.md"]);

            let tmp = crate::config_path().with_extension("json.tmp");
            std::fs::create_dir_all(&tmp).unwrap(); // the atomic write now fails
            assert!(fast_ingest_paths(vec!["/in/b.md".into()], true).is_err());
            assert_eq!(crate::registered_inputs_in_order(), ["/in/a.md"]);
        });
    }

    // Backfill and refresh carry paths read earlier from the registry: a
    // file removed since is dropped, never re-registered.
    #[test]
    fn fast_ingest_paths_drops_a_path_removed_since() {
        with_home_dir(|_home| {
            crate::update_config(serde_json::json!({ "vault_files": ["/in/kept.md"] })).unwrap();
            let got = fast_ingest_paths(vec!["/in/removed.md".into(), "/in/kept.md".into()], false)
                .expect("filtered");
            assert_eq!(got, ["/in/kept.md"]);
            assert_eq!(crate::registered_inputs_in_order(), ["/in/kept.md"]);
        });
    }

    #[test]
    fn read_run_status_returns_derived_status() {
        with_home_dir(|home| {
            clear_derive_cache_for_tests();
            let jobs = home.join(".basevault").join("jobs");
            let _ = write_run_jsonl(
                &jobs,
                "full-pipeline",
                "run-rs",
                &[serde_json::json!({"event": "cycle_start", "ts": "2026-04-29T12:00:00Z"})],
            );
            write_config_json(
                &jobs,
                "run-rs",
                serde_json::json!({"agent": "app"}),
            );
            assert_eq!(
                read_run_status("run-rs").unwrap(),
                Some("running".to_string())
            );
        });
    }

    #[test]
    fn terminate_run_disk_state_only_when_not_live() {
        // terminate_run is dual-purpose: with a live entry it fires the
        // cooperative in-host cancel; with no entry in active_runs it
        // just records the terminal state. Post-#165, that record is a
        // `cycle_cancelled` event in llm-calls.jsonl (cancel) — the
        // derivation surfaces it as status="cancelled".
        with_home_dir(|home| {
            clear_derive_cache_for_tests();
            let jobs = home.join(".basevault").join("jobs");
            // Mid-flight cycle_start so the derived status starts at "running".
            let _ = write_run_jsonl(
                &jobs,
                "full-pipeline",
                "run-noactive",
                &[serde_json::json!({"event": "cycle_start", "ts": "2026-04-29T12:00:00Z"})],
            );
            write_config_json(
                &jobs,
                "run-noactive",
                serde_json::json!({"agent": "app"}),
            );
            let state = AppState::default();
            terminate_run(&state, "run-noactive", "cancelled", Some("by user".into()))
                .expect("terminate_run");
            // Bust the derive-cache so the post-event read picks up
            // the freshly-appended `cycle_cancelled`.
            clear_derive_cache_for_tests();
            assert_eq!(
                read_run_status("run-noactive").unwrap(),
                Some("cancelled".to_string())
            );
            // The cancellation message landed in the jsonl event payload.
            let dir = find_run_dir("run-noactive").unwrap();
            let body = std::fs::read_to_string(dir.join("llm-calls.jsonl")).unwrap();
            assert!(body.contains("by user"));
        });
    }

    #[test]
    fn pause_then_set_terminal_override_blocks_failed_race() {
        // Documented behavior of `terminal_override`: when set on the
        // ActiveRun before the cooperative cancel settles, the hosted
        // job_done handler sees override_was_set=true and skips the
        // "mark failed" branch. This is purely a struct-level test — we
        // assert that setting the override is the in-memory effect of
        // calling terminate_run with a live entry.
        with_home_dir(|home| {
            let jobs = home.join(".basevault").join("jobs");
            write_config_json(
                &jobs,
                "run-override",
                serde_json::json!({"agent": "app"}),
            );
            let state = AppState::default();
            {
                let mut guard = state.active_runs.lock().unwrap();
                guard.insert(
                    "run-override".to_string(),
                    ActiveRun {
                        run_id: "run-override".to_string(),
                        host_pid: None,
                        mode: "tee".to_string(),
                        terminal_override: None,
                        involuntary: false,
                    },
                );
            }
            terminate_run(&state, "run-override", "paused", None).expect("ok");
            // After terminate_run returns, the entry remains in active_runs
            // (the hosted job_done handler removes it when the cancel
            // settles). Confirm terminal_override was set.
            let guard = state.active_runs.lock().unwrap();
            let entry = guard.get("run-override").expect("entry still present");
            assert_eq!(
                entry.terminal_override.as_deref(),
                Some("paused"),
                "terminal_override is the user-initiated signal that prevents the job_done handler from racing to 'failed'"
            );
        });
    }

    /// Register a real stdin-reading child as the live engine host, so
    /// `write_frame_to_chatbot` actually writes. Returns the child (kill
    /// it to clean up). The realest host stand-in a unit test can hold.
    fn register_live_host(state: &AppState) -> std::process::Child {
        use std::process::{Command, Stdio};
        let mut child = Command::new("sh")
            .arg("-c")
            .arg("exec cat >/dev/null")
            .stdin(Stdio::piped())
            .spawn()
            .expect("spawn cat child");
        let pid = child.id();
        let stdin = child.stdin.take().expect("child stdin");
        *state.engine_host.lock().unwrap() = Some(EngineHost::new(pid, stdin));
        child
    }

    #[test]
    fn terminate_run_cooperatively_cancels_hosted_jobs() {
        // A hosted job has no process of its own — killing the host would
        // take chat + every other hosted job down. So cancel is
        // COOPERATIVE: terminate_run records the user-chosen resumable
        // status as terminal_override (so the eventual cancelled job_done
        // settles THERE instead of the failure branch), fires the cancel
        // frame to the LIVE host, and reports SUCCESS — no refusal.
        let state = AppState::default();
        let mut child = register_live_host(&state);
        {
            let mut guard = state.active_runs.lock().unwrap();
            guard.insert(
                "run-hosted".to_string(),
                ActiveRun {
                    run_id: "run-hosted".to_string(),
                    host_pid: Some(child.id()),
                    mode: "local".to_string(),
                    terminal_override: None,
                    involuntary: false,
                },
            );
        }
        let res = terminate_run(&state, "run-hosted", "paused", None);
        assert!(res.is_ok(), "hosted cancel is cooperative, not refused");
        let entry_override = {
            let guard = state.active_runs.lock().unwrap();
            guard
                .get("run-hosted")
                .expect("entry must survive for the cancelled job_done")
                .terminal_override
                .clone()
        };
        assert_eq!(
            entry_override.as_deref(),
            Some("paused"),
            "override records the resumable status the cancelled job_done \
             settles to (not a failure)"
        );
        *state.engine_host.lock().unwrap() = None; // close stdin
        let _ = child.kill();
        let _ = child.wait();
    }

    #[test]
    fn terminate_run_settles_on_disk_when_host_pipe_broken() {
        // The reviewer's blocker: if the cancel frame can't reach the host
        // (pipe broken / host dying), a swallowed write left the run with
        // terminal_override set but no job_done ever coming — and the EOF
        // sweeper then skipped it, leaving it derived `running` after the
        // UI got a "successful" pause. Now the write failure settles the
        // terminal status on disk directly.
        with_home_dir(|home| {
            clear_derive_cache_for_tests();
            let jobs = home.join(".basevault").join("jobs");
            let _ = write_run_jsonl(
                &jobs,
                "full-pipeline",
                "run-broken",
                &[serde_json::json!({"event": "cycle_start", "ts": "2026-04-29T12:00:00Z"})],
            );
            write_config_json(
                &jobs,
                "run-broken",
                serde_json::json!({"agent": "app"}),
            );
            let state = AppState::default(); // NO live host → the write fails
            {
                let mut guard = state.active_runs.lock().unwrap();
                guard.insert(
                    "run-broken".to_string(),
                    ActiveRun {
                        run_id: "run-broken".to_string(),
                        host_pid: Some(424242),
                        mode: "local".to_string(),
                        terminal_override: None,
                        involuntary: false,
                    },
                );
            }
            terminate_run(&state, "run-broken", "cancelled", Some("by user".into()))
                .expect("settles on disk rather than reporting a phantom success");
            clear_derive_cache_for_tests();
            assert_eq!(
                read_run_status("run-broken").unwrap(),
                Some("cancelled".to_string()),
                "a cancel whose frame never reached the host must still \
                 settle the run — never leave it derived running",
            );
        });
    }

    #[test]
    fn stop_pid_with_grace_sigterm_kills_obedient_child_within_grace() {
        // `exec sleep 30` makes the spawned process BE sleep (not a sh
        // wrapper). sleep exits on default-disposition SIGTERM. The
        // reaper thread calls wait() in the background so kill(0)
        // observes ESRCH promptly (matches production: spawn_pipeline's
        // own thread reaps the child).
        let (pid, reaper) = spawn_sh_child_with_reaper("exec sleep 30");
        std::thread::sleep(std::time::Duration::from_millis(80));
        assert!(is_pid_alive(pid), "child should be alive before SIGTERM");

        let started = std::time::Instant::now();
        stop_pid_with_grace(pid, std::time::Duration::from_secs(5));
        let elapsed = started.elapsed();

        let status = reaper.join().expect("reaper thread");
        assert!(
            elapsed < std::time::Duration::from_secs(2),
            "obedient child should exit on SIGTERM well before the 5s grace; took {:?}",
            elapsed
        );
        assert!(
            !status.success(),
            "killed-by-signal exit should not report success"
        );
    }

    #[test]
    fn stop_pid_with_grace_sigkill_when_child_ignores_sigterm() {
        // `trap "" TERM` makes the shell IGNORE SIGTERM, so the only way to
        // stop it is SIGKILL after the grace expires. Use a short grace so
        // the test runs in well under a second.
        let (pid, reaper) =
            spawn_sh_child_with_reaper(r#"trap "" TERM; sleep 30"#);
        std::thread::sleep(std::time::Duration::from_millis(80));
        assert!(is_pid_alive(pid), "child should be alive before SIGTERM");

        let started = std::time::Instant::now();
        stop_pid_with_grace(pid, std::time::Duration::from_millis(300));
        let elapsed = started.elapsed();

        let status = reaper.join().expect("reaper thread");
        // Grace must have actually elapsed (we waited it out before SIGKILL).
        assert!(
            elapsed >= std::time::Duration::from_millis(300),
            "must have waited the full grace before SIGKILL; elapsed={:?}",
            elapsed
        );
        // And we shouldn't be hanging around forever — SIGKILL is prompt.
        assert!(
            elapsed < std::time::Duration::from_secs(2),
            "SIGKILL should land promptly after grace; elapsed={:?}",
            elapsed
        );
        assert!(
            !status.success(),
            "SIGKILL'd child should not report success"
        );
    }

    #[test]
    fn delete_run_stops_inflight_subprocess_before_removing_dir() {
        // End-to-end for the issue #112 fix: an in-flight run with a live
        // pid recorded on its open cycle must have its subprocess killed BEFORE
        // the dir is removed. Otherwise the runner's mkdir-p writers
        // re-create the freshly-deleted dir.
        with_home_dir(|home| {
            // Spawn a real long-lived child to act as the pipeline subprocess.
            let (pid, reaper) = spawn_sh_child_with_reaper("exec sleep 30");
            std::thread::sleep(std::time::Duration::from_millis(80));
            assert!(is_pid_alive(pid));

            let jobs = home.join(".basevault").join("jobs");
            clear_derive_cache_for_tests();
            let run_dir = write_run_jsonl(
                &jobs,
                "full-pipeline",
                "run-inflight",
                &[serde_json::json!({"event": "cycle_start", "ts": "2026-04-29T12:00:00Z", "pid": pid as u64})],
            );
            write_config_json(&jobs, "run-inflight", serde_json::json!({"agent": "app", "mode": "tee"}));
            assert!(run_dir.exists());

            let state = AppState::default();
            // Simulate the run being tracked by this app session so we can
            // assert the override side-effect too.
            {
                let mut guard = state.active_runs.lock().unwrap();
                guard.insert(
                    "run-inflight".to_string(),
                    ActiveRun {
                        run_id: "run-inflight".to_string(),
                        host_pid: None,
                        mode: "tee".to_string(),
                        terminal_override: None,
                        involuntary: false,
                    },
                );
            }

            // The Tauri command takes State<'_, AppState>; the underlying
            // logic is inline so we drive it via the helpers directly,
            // matching what delete_run does in production.
            stop_inflight_pipeline(&state, "run-inflight", &run_dir);
            assert!(
                !is_pid_alive(pid),
                "subprocess must be dead before the dir is removed"
            );
            // Override is set so the (would-be) spawn thread doesn't race
            // to write status="failed" after we delete.
            {
                let guard = state.active_runs.lock().unwrap();
                let entry = guard.get("run-inflight").expect("entry");
                assert_eq!(entry.terminal_override.as_deref(), Some("cancelled"));
            }

            // Now safe to remove the dir.
            std::fs::remove_dir_all(&run_dir).expect("remove dir");
            assert!(!run_dir.exists());

            // Drain the reaper thread to keep the test process tidy.
            let _ = reaper.join().expect("reaper");
        });
    }

    #[test]
    fn stop_inflight_pipeline_skips_terminal_runs() {
        // For terminal runs (completed/failed/cancelled) there's no
        // subprocess to coordinate with — the helper must NOT signal
        // anything (the recorded pid may belong to an unrelated process
        // due to PID reuse). Use our own pid as the bait: if the helper
        // mistakenly SIGTERM'd it the test process would die.
        with_home_dir(|home| {
            let jobs = home.join(".basevault").join("jobs");
            clear_derive_cache_for_tests();
            let run_dir = write_run_jsonl(
                &jobs,
                "full-pipeline",
                "run-done",
                &[
                    serde_json::json!({"event": "cycle_start", "ts": "2026-04-29T12:00:00Z", "pid": std::process::id() as u64}),
                    serde_json::json!({"event": "cycle_end", "ts": "2026-04-29T12:01:00Z", "reason": "completed"}),
                ],
            );
            write_config_json(&jobs, "run-done", serde_json::json!({"agent": "app", "mode": "tee"}));
            assert_eq!(derive_run_state(&run_dir).status, "completed");
            let state = AppState::default();
            stop_inflight_pipeline(&state, "run-done", &run_dir);
            // We're still alive — that's the assertion.
            assert!(is_pid_alive(std::process::id()));
        });
    }
}
