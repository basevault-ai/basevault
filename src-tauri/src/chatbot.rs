use crate::*;

/// Spawn the in-process host (engine host) if none is live, returning once
/// the process handle exists. Hoisted into app bootstrap so the launch-time
/// `verify_attestation` reuses ONE canonical warm host instead of racing its
/// own cold spawn — the id=1 "host exited before attestation completed"
/// cold-start flake (#1135). The launch verify already triggers this same
/// spawn internally; doing it once up front (not concurrently from verify) is
/// what removes the race, so this adds no new process. Idempotent: a live host
/// is reused via `ensure_engine_host_alive`, never re-spawned. Best-effort
/// on the JS side — if it errors, the verify's transient-classification +
/// auto-recheck still recover the badge to green.
#[tauri::command]
pub(crate) fn ensure_engine_host(app: tauri::AppHandle) -> Result<(), String> {
    let state = app.state::<AppState>();
    ensure_engine_host_alive(&app, state.inner()).map(|_| ())
}

// ── Chatbot UI surface (issue #422) ────────────────────────────────────────────
//
// The engine host is a **persistent** process: spawned once per
// session and kept alive across turns so the ~2 s attested-client
// (TUF + ATC + enclave handshake) construction is paid once per
// process, not once per message. `chatbot` writes one newline-framed
// JSON request per turn over the kept-open stdin; a single long-lived
// reader thread drains stdout for the process's whole lifetime.
//
// Event flow (unchanged, still incremental — the streaming fix this
// builds on must survive the persistent framing):
//   sidecar stdout (JSON line)  →  Rust line reader  →  app.emit("chatbot-event", payload)  →  React listener
//
// Lifecycle:
//   - Lazy spawn on the first message of a session; `_warm_attested_client`
//     runs at sidecar startup so a freshly-spawned process is warm by
//     the time the first request arrives.
//   - Normal turn finish (`chatbot_done`/`chatbot_error`): the process
//     is NOT killed — it stays warm and loops to the next request.
//     This is where the entire P1 win comes from.
//   - User Stop: `chatbot_cancel` SIGTERM→SIGKILLs the pid via the
//     unchanged #457 mechanism (in-flight TEE request abandoned —
//     generation actually stops), clears the handle, and EAGERLY
//     re-spawns so the ~2 s re-warm overlaps the user's next compose.
//   - Unexpected death (segfault / OOM): the reader thread sees EOF,
//     synthesizes a `chatbot_error` for the active turn, clears the
//     handle; the next message transparently re-spawns + re-warms.
//
// Turn fencing: each request carries a monotonic `turn_id` echoed on
// every event, so a late event from a finished/cancelled turn cannot
// bleed into the next turn's UI — defense-in-depth alongside the React
// panel's own monotonic counter (see ChatbotHelper.jsx).

// Spawn the persistent sidecar, register its cancel token + I/O handle,
// and start the long-lived stdout reader + stderr drainer. The reader
// runs for the whole process lifetime: on EOF it reaps the child and,
// unless this was a user-Stop, synthesizes a `chatbot_error` for the
// active turn and clears the handle so the next message re-spawns.
/// Map a just-completed run to the chat SOURCE TOKEN that currently
/// exposes it — the `set:`/`file:` row in `enumerate_chatbot_sources`
/// whose presented store this run backs. Returns `(token, store_path)`,
/// or `None` when no visible source row corresponds:
///   - the run produced no usable vectors.db (empty input / aborted
///     before embeddings) — `chatbot_run_store` returns `None`;
///   - a fast-ingest run already superseded by a full run for the same
///     file (the file row presents the FULL run's store, not this one);
///   - a file deleted from the vault (no `file-*` dir → no row);
///   - a consolidation run (its store is not any selector row's store —
///     the `set:vault` row presents the materialised set store).
///
/// The selector speaks source tokens now, so auto-binding must too: the
/// store the run wrote IS the row's presented store, so store-string
/// equality is the exact "this run backs that row" test (both are built
/// as `chatbot_store_path(<run dir>)`, so identical for the
/// backing run and different for a superseded one).
fn source_token_for_completed_run(run_id: &str) -> Option<(String, String)> {
    let store = chatbot_run_store(run_id)?;
    let store_str = store.to_string_lossy().into_owned();
    enumerate_chatbot_sources()
        .into_iter()
        .find(|r| r.store_path == store_str)
        .map(|r| (r.run_id, r.store_path))
}

/// Push a `run_available` frame to a live engine host, if any, so
/// a session that started before any run existed can bind to this
/// just-finished run without restart or dropdown interaction (#780).
/// Called from `spawn_pipeline`'s wait thread on a clean run completion.
///
/// The frame carries a SOURCE TOKEN (`set:`/`file:`), never a raw
/// run_id: the sidecar echoes `run_id` back as `chatbot_bound.run`, and
/// React highlights the selector row whose `run_id` matches — a row that
/// only ever exists for a source token. Pushing a raw run_id would bind
/// a live unbound sidecar to a run no source row exposes, desyncing the
/// real binding from the UI highlight. `source_token_for_completed_run`
/// resolves that token (and skips if none corresponds — see its docs).
///
/// Two further preconditions, checked before any write:
///   - A engine host is currently alive. If none exists, the next
///     `spawn_engine_host` will pick up the source via
///     `resolve_chatbot_binding` at spawn-time anyway.
///
/// Sidecar binding logic on receipt (in `_handle_run_available`):
///   - Unbound → bind + emit `chatbot_bound` (React's reducer refreshes
///     the selector so the new source is marked current).
///   - Already bound to the SAME token, newer store → store UPGRADE
///     (a `file:` source's backing run went fast → full): swap the
///     store, re-emit `chatbot_bound`, keep the token + selection.
///   - Already bound to a DIFFERENT token → no-op (NO silent swap;
///     preserves the user's settled binding). The new source still
///     appears in the dropdown via the existing `chatbot_list_runs` fs
///     scan; the user picks it manually if they want to switch.
///
/// Writes are serialised through the same `engine_host.stdin` mutex
/// the `chatbot` command uses, so push frames cannot interleave with
/// turn-request bytes. The sidecar's stdin read loop is single-
/// threaded, so a push line buffered behind an in-flight turn is
/// processed after that turn completes — no interruption mid-stream.
pub(crate) fn push_run_available_to_chatbot(
    proc_slot: &Arc<Mutex<Option<EngineHost>>>,
    run_id: &str,
) {
    use std::io::Write;

    let Some((source_token, store_path)) = source_token_for_completed_run(run_id) else {
        // No usable store, or no visible source row corresponds
        // (superseded fast run / deleted file / consolidation). Skip —
        // the next spawn resolves the default source anyway. Never push
        // a raw run_id the selector can't highlight.
        return;
    };
    let mut g = proc_slot.lock().unwrap();
    let Some(proc) = g.as_mut() else {
        // No live sidecar; the next spawn picks up the source via
        // `resolve_chatbot_binding` at start.
        return;
    };
    if !is_pid_alive(proc.pid) {
        // Stale handle (process died but the reader thread hasn't
        // cleared the slot yet). Skip and let the next `chatbot`
        // command re-spawn fresh — that fresh sidecar will resolve
        // the same source at start.
        return;
    }
    let mut line = serde_json::json!({
        "kind": "run_available",
        "run_id": source_token,
        "store_path": store_path,
        // Only the explicit dropdown pick (`chatbot_select_run`)
        // produces a "user" binding — that path respawns the
        // sidecar with a fresh env. A Rust auto-push is always the
        // default source.
        "selection": "default",
    })
    .to_string();
    line.push('\n');
    let pid = proc.pid;
    if let Err(e) = proc
        .stdin
        .write_all(line.as_bytes())
        .and_then(|_| proc.stdin.flush())
    {
        warn!(
            "push_run_available_to_chatbot: write failed pid={} token={}: {}",
            pid, source_token, e
        );
    } else {
        info!(
            "push_run_available_to_chatbot: pushed pid={} token={}",
            pid, source_token
        );
    }
}

/// THE entry point for getting a live engine host: returns the pid of
/// the running host, spawning one if there isn't one.
///
/// Check-and-spawn happens under `engine_host_spawn`, and that is the
/// whole point of routing every caller through here. Two callers that
/// independently observe "no live host" would both spawn, and the
/// second's handle would overwrite the first — orphaning a Python
/// process with a model loaded. Startup makes that genuinely
/// concurrent: the auto-resume pass submits its first job from its own
/// thread at the same moment the frontend fires `prewarm_local_chat`.
///
/// `spawn_engine_host` below is deliberately private so a future caller
/// cannot re-introduce an unguarded check-then-spawn from outside this
/// module. Callers that need a FORCED respawn (a broken pipe over a
/// still-live pid) clear the handle first; this then sees no live host
/// and spawns.
///
/// LOCK ORDER: `engine_host_spawn` before `engine_host`, never reversed.
pub(crate) fn ensure_engine_host_alive(
    app: &tauri::AppHandle,
    state: &AppState,
) -> Result<u32, String> {
    let _spawn_guard = state.engine_host_spawn.lock().unwrap();
    let live_pid = {
        let g = state.engine_host.lock().unwrap();
        g.as_ref().filter(|p| is_pid_alive(p.pid)).map(|p| p.pid)
    };
    if let Some(pid) = live_pid {
        return Ok(pid);
    }
    spawn_engine_host(app, state)?;
    let g = state.engine_host.lock().unwrap();
    g.as_ref()
        .map(|p| p.pid)
        .ok_or_else(|| "sidecar spawn left no live handle".to_string())
}

/// Raw spawn. PRIVATE ON PURPOSE — go through `ensure_engine_host_alive`,
/// which serialises check-and-spawn. Calling this directly races every
/// other spawner.
fn spawn_engine_host(
    app: &tauri::AppHandle,
    state: &AppState,
) -> Result<(), String> {
    use std::io::{BufRead, BufReader};
    use std::process::{Command, Stdio};

    let py_bin = python_bin(app)?;
    let py_root = python_root_dir(app)?;
    let chats_root_s = chats_root().to_string_lossy().into_owned();
    let jobs_root_s = jobs_root().to_string_lossy().into_owned();
    let vault_root_s = vault_root().to_string_lossy().into_owned();

    let mut cmd = Command::new(&py_bin);
    cmd.arg("-m").arg("engine.host")
        .current_dir(&py_root)
        // BASEVAULT_AGENT=app marks the runs the GUI lists.
        // BASEVAULT_CHATS_ROOT: chat conversation data, which lives
        // OUTSIDE the jobs tree.
        .env("BASEVAULT_CHATS_ROOT", &chats_root_s)
        // Every job's run dir (jobs/<type>/) and record (prewarm,
        // attestation) lands under jobs/; keep the sidecar's `jobs_root()`
        // in lockstep with the Rust `jobs_root()` the shell reads.
        .env("BASEVAULT_JOBS_ROOT", &jobs_root_s)
        .env("BASEVAULT_VAULT_ROOT", &vault_root_s)
        .env("BASEVAULT_AGENT", "app")
        // Shared session dir (same pattern as the pipeline subprocess).
        .env("BASEVAULT_SESSION_DIR", session_dir())
        // #1043: this process also HOSTS every pipeline job, so it gets
        // the job-relevant env the per-job `engine.runner` spawn used to
        // set. App version → run_config snapshot (cosmetic; absent →
        // null). The legacy session/eval/sweep vars are scrubbed for the
        // same reason the retired per-job spawn scrubbed them: stray shell exports
        // must not confuse the runner's path resolution.
        .env("BASEVAULT_APP_VERSION", env!("CARGO_PKG_VERSION"))
        .env_remove("BASEVAULT_SESSION")
        .env_remove("BASEVAULT_EVAL_ID")
        .env_remove("BASEVAULT_SWEEP_ID")
        // dev_tracing handoff: scrub any shell-exported value so the
        // Settings toggle is the only knob; the runner module (imported
        // by hosted jobs) keys off it.
        .env_remove("BASEVAULT_DEV_TRACING")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if dev_tracing_on() {
        cmd.env("BASEVAULT_DEV_TRACING", "1");
    }

    // Bundled-key fallback (#609), verbatim from the retired per-job
    // spawn: Python's load_dotenv runs with override=False, so the env
    // var is set ONLY when the user has no key — otherwise the dotenv
    // value would be shadowed. TEE jobs hosted here need it exactly as
    // much as the subprocess did.
    if user_tinfoil_key(app).is_none() {
        if let Some(k) = bundled_tinfoil_key() {
            cmd.env("TINFOIL_API_KEY", k);
        }
    }
    // Same fallback for the chat web_search tool's Brave key.
    if user_brave_key(app).is_none() {
        if let Some(k) = bundled_brave_key() {
            cmd.env("BRAVE_SEARCH_API_KEY", k);
        }
    }

    // NOTE (#1177): the corpus binding and conversation scope are NOT
    // passed as env. Session-mutable state carried as spawn-time env was
    // the root defect — the only way to change it was a fresh process,
    // which also killed every hosted job. Both now travel as the initial
    // `rebind` frame pushed right after spawn (below), the same frame
    // every later source/conversation switch uses.

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("failed to start engine host: {}", e))?;
    let pid = child.id();
    // One line per host spawn. In the steady state this fires ONCE per
    // app session — the host is never killed by the shell (#1177), so a
    // second line in one session means an unexpected process death.
    // Grep `[prewarm] engine host spawned` to verify.
    info!("[prewarm] engine host spawned pid={}", pid);
    let mut stdin = child
        .stdin
        .take()
        .ok_or_else(|| "engine host stdin pipe missing".to_string())?;

    // Write the initial binding — the same in-process `rebind` frame
    // every later source/conversation switch uses (#1177) — DIRECTLY to
    // the child's stdin BEFORE the handle is published to
    // `state.engine_host`. Ordering matters: the host starts
    // deliberately unbound, so this frame must reach the pipe before any
    // concurrent `chatbot` turn can. Writing it here (while the handle is
    // still private to this function) makes it the first line on the
    // wire — a turn writer can't obtain the handle until we store it
    // below. Best-effort: on a write failure the host stays unbound and
    // the next explicit action (or a run completion's `run_available`)
    // re-binds.
    let mut initial_req = 0;
    {
        use std::io::Write;
        let mut frame = corpus_rebind_frame(state);
        if let Some(id) = state.chatbot_active_convo.lock().unwrap().clone() {
            // active_convo holds the IMMUTABLE ISO id; resolve it to the
            // current dir name (a rename changes the name, never the id).
            if let Some(name) = find_convo_dir(&id) {
                let cdir = convos_root().join(&name);
                let _ = std::fs::create_dir_all(&cdir);
                frame["convo_dir"] =
                    serde_json::json!(cdir.to_string_lossy().into_owned());
            }
        }
        // The first corpus rebind on this pipe: request 1 of this host.
        frame["req"] = serde_json::json!(1);
        let mut line = frame.to_string();
        line.push('\n');
        match stdin.write_all(line.as_bytes()).and_then(|_| stdin.flush()) {
            Ok(()) => initial_req = 1,
            Err(e) => warn!("engine host: initial rebind push failed: {}", e),
        }
    }

    {
        let mut g = state.engine_host.lock().unwrap();
        let mut host = EngineHost::new(pid, stdin);
        host.sent_req = initial_req;
        *g = Some(host);
    }

    // Stderr drainer — a tracebacked sidecar must not block on a full
    // stderr pipe. Logged at warn! so app.log captures the Python
    // trace; the user only sees the in-band `chatbot_error`.
    if let Some(stderr) = child.stderr.take() {
        std::thread::spawn(move || {
            for line in BufReader::new(stderr).lines().map_while(Result::ok) {
                warn!("engine host stderr: {}", line);
            }
        });
    }

    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| "engine host stdout pipe missing".to_string())?;
    let app_clone = app.clone();
    let proc_slot = state.engine_host.clone();
    let turn_seq_slot = state.chatbot_turn_seq.clone();
    let active_runs_slot = state.active_runs.clone();
    let active_turn_slot = state.chatbot_active_turn.clone();

    std::thread::spawn(move || {
        for line in BufReader::new(stdout).lines().map_while(Result::ok) {
            // One JSON object per line. Forward the parsed Value so
            // React can switch on `payload.event` without re-parsing.
            // Non-JSON lines (import warnings, telemetry overlay) are
            // dropped — the sidecar's stdout contract is JSON-only.
            if line.trim().is_empty() {
                continue;
            }
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(&line) {
                let ev = v.get("event").and_then(|e| e.as_str()).unwrap_or("");
                // #1043 hosted-job lifecycle events are pipeline
                // telemetry, not chat — route them into the machinery
                // the per-job subprocess's stdout parser used to drive
                // and keep them out of the chat reducer.
                if matches!(
                    ev,
                    "job_queued" | "job_progress" | "job_done" | "job_cancel_result"
                ) {
                    handle_hosted_job_event(
                        &app_clone, &active_runs_slot, &proc_slot, &v,
                    );
                    continue;
                }
                // A `live_tokens` heartbeat. The host's per-run sink now
                // stamps it with client_job_id (from the run's job_id), so
                // an ATTRIBUTED one routes as a hosted event and drives the
                // per-call tick overlay. An unattributed one (a raw runner
                // print that bypassed the sink) can't be pinned to a run —
                // drop it rather than spam the chat reducer.
                if ev == "live_tokens" {
                    if v.get("client_job_id")
                        .and_then(|c| c.as_str())
                        .is_some_and(|c| !c.is_empty())
                    {
                        handle_hosted_job_event(
                            &app_clone, &active_runs_slot, &proc_slot, &v,
                        );
                    }
                    continue;
                }
                // #1064: attestation runs on this host now. Its result rides
                // back as an `attestation_result` event correlated by
                // `attest_id`; resolve the waiting `verify_attestation` call
                // instead of forwarding to the chat reducer.
                if ev == "attestation_result" {
                    if let Some(id) = v.get("attest_id").and_then(|x| x.as_u64()) {
                        if let Some(tx) = attest_pending().lock().unwrap().remove(&id) {
                            let result =
                                v.get("result").cloned().unwrap_or(serde_json::Value::Null);
                            let _ = tx.send(result);
                        }
                    }
                    continue;
                }
                // A turn reached its terminal event → it is no longer
                // the streaming turn a Stop could target. Fenced on the
                // event's own turn_id so a late terminal from an
                // already-superseded turn can't clear a newer one.
                if matches!(ev, "chatbot_done" | "chatbot_error") {
                    if let Some(tid) = v.get("turn_id").and_then(|t| t.as_u64()) {
                        let mut g = active_turn_slot.lock().unwrap();
                        if *g == Some(tid) {
                            *g = None;
                        }
                    }
                }
                if ev == "chatbot_bound" {
                    if !record_bound_announcement(&proc_slot, pid, &v) {
                        // A replaced host's late line: it describes no live
                        // binding, so neither record nor forward it.
                        continue;
                    }
                }
                let _ = app_clone.emit("chatbot-event", v);
            }
        }

        // stdout hit EOF → the process is exiting/exited. Reap it so it
        // doesn't linger as a zombie.
        let _ = child.wait();

        // #1064: the host is gone — any in-flight attest can never get its
        // `attestation_result`. Drop the pending senders so a waiting
        // verify_attestation resolves at once (recv sees Disconnected →
        // ok:false) instead of eating the full 120s timeout.
        attest_pending().lock().unwrap().clear();

        // #1043: this process HOSTED jobs. Its death orphans any hosted
        // run still registered against THIS pid — no job_done will ever
        // arrive, so settle them here (the analog of the spawn thread's
        // post-wait handling). The shell NEVER kills the host (#1177 —
        // chat Stop / rebinds are in-process frames), so EOF here is
        // either app exit or an unexpected death. Scoped by host_pid so
        // jobs already submitted to a replacement process (spawned after
        // a death) are never swept.
        //
        // Settlement carries the run's `terminal_override`: a run a user
        // paused/cancelled settles to that override status (its
        // cooperative job_done never arrived because the host died
        // first); a run with no override settles to "failed". EVERY case
        // is guarded on the run still being derived "running" — if a path
        // that already wrote the terminal status ran first (the app-exit
        // cleanup writes "paused"; terminate_run's write-failure fallback
        // writes its status), this is a no-op and never double-emits a
        // diagnostic.
        let orphaned: Vec<(String, Option<String>, bool)> = {
            let mut g = active_runs_slot.lock().unwrap();
            let ids: Vec<String> = g
                .iter()
                .filter(|(_, a)| a.host_pid == Some(pid))
                .map(|(k, _)| k.clone())
                .collect();
            ids.into_iter()
                .filter_map(|k| {
                    g.remove(&k).map(|a| (k, a.terminal_override, a.involuntary))
                })
                .collect()
        };
        for (run_id, override_status, exit_involuntary) in orphaned {
            clear_live_state_for_run(&run_id);
            if !matches!(read_run_status(&run_id), Ok(Some(ref s)) if s == "running") {
                continue; // already settled by an exit/write-failure path
            }
            // An override means a user/app stop was already in flight, so
            // the app-exit bit decides. No override means the host died
            // UNDER a live job — an involuntary death by definition, and
            // the case startup auto-resume exists to rescue.
            let involuntary = override_status.is_none() || exit_involuntary;
            let (status, msg) = match override_status {
                Some(s) => {
                    let m = format!(
                        "settled {} — the engine process exited before the \
                         cooperative cancel completed",
                        s
                    );
                    (s, m)
                }
                None => (
                    "failed".to_string(),
                    "the engine process exited while this job was running"
                        .to_string(),
                ),
            };
            warn!("engine host EOF: settling hosted run {} → {}", run_id, status);
            let _ = if involuntary {
                set_run_status_involuntary(&run_id, &status, Some(msg))
            } else {
                set_run_status(&run_id, &status, Some(msg))
            };
            // Every wind-down drops the diagnostic shareable.
            spawn_run_diagnostic_emit(&app_clone, &run_id);
        }

        // Unexpected death (the shell never kills the host). Synthesize
        // a `chatbot_error` for whatever turn was active so the UI
        // doesn't hang waiting for `chatbot_done`, then clear the
        // handle so the next message transparently re-spawns + re-warms.
        // Only clear if the slot still points at THIS pid (a
        // replacement spawn may already have taken it, in which case
        // its turn is a newer id and must not be error-fenced by this
        // stale death).
        let active_turn = {
            let g = proc_slot.lock().unwrap();
            g.as_ref()
                .filter(|p| p.pid == pid)
                .map(|_| turn_seq_slot.load(Ordering::SeqCst))
        };
        error!("engine host died unexpectedly (pid {})", pid);
        let mut payload = serde_json::json!({
            "event": "chatbot_error",
            "message": "the chat process stopped unexpectedly — \
                        your next message will restart it",
        });
        if let Some(t) = active_turn {
            payload["turn_id"] = serde_json::json!(t);
        }
        let _ = app_clone.emit("chatbot-event", payload);
        {
            let mut g = proc_slot.lock().unwrap();
            if g.as_ref().map(|p| p.pid) == Some(pid) {
                *g = None;
            }
        }
        {
            // No turn can be streaming on a dead process.
            let mut g = active_turn_slot.lock().unwrap();
            *g = None;
        }
    });

    Ok(())
}

#[tauri::command]
pub(crate) fn chatbot(
    app: tauri::AppHandle,
    state: State<'_, AppState>,
    query: String,
    history: Vec<serde_json::Value>,
    // The client's transcript turn id (queryIdRef) — distinct from the
    // process-monotonic fence below. Threaded into the frame so the
    // after-response chat ingest keys on the exact turn the UI shows (#1181).
    convo_turn_id: Option<i64>,
) -> Result<u64, String> {
    use std::io::Write;

    // Spawn lazily if there's no live persistent process (first message
    // of a session, or after an unexpected death the reader cleared).
    // Check-and-spawn belongs to `ensure_engine_host_alive` — doing it
    // here would race the other spawners.
    ensure_engine_host_alive(&app, &state)?;

    // Frame one turn: assign the next monotonic turn_id and write a
    // single newline-delimited JSON request over the kept-open stdin.
    // stdin is NOT closed — closing it is the shutdown signal.
    let write_one = |state: &AppState| -> std::io::Result<u64> {
        let mut g = state.engine_host.lock().unwrap();
        let p = g.as_mut().ok_or_else(|| {
            std::io::Error::new(std::io::ErrorKind::NotConnected, "no sidecar")
        })?;
        // Process-global monotonic id — survives sidecar re-spawns so a
        // re-issued turn after a cancel→respawn (the resume path) gets a
        // strictly higher id than the generation it replaces. The
        // client fences on the returned id; a stale pre-respawn event
        // can never collide.
        let turn_id = state.chatbot_turn_seq.fetch_add(1, Ordering::SeqCst) + 1;
        // `kind: "turn"` is explicit alongside the #780 `run_available`
        // push frame the same pipe now carries. The sidecar defaults
        // an absent `kind` to `"turn"` for one-shipped-pair backward
        // compat with older sidecars; an explicit tag here is the
        // forward-compatible shape and makes the dispatch contract
        // symmetric across the two writers (this command + the
        // push helper).
        let mut line = serde_json::json!({
            "kind": "turn",
            "query": &query,
            "history": &history,
            "turn_id": turn_id,
            "convo_turn_id": convo_turn_id,
        })
        .to_string();
        line.push('\n');
        p.stdin.write_all(line.as_bytes())?;
        p.stdin.flush()?;
        Ok(turn_id)
    };

    let issued = match write_one(&state) {
        Ok(turn_id) => Ok(turn_id),
        Err(_) => {
            // The pipe broke between the liveness check and the write
            // (the process died in that window). Clear the stale handle
            // and re-spawn once; a second failure is surfaced to the UI.
            {
                let mut g = state.engine_host.lock().unwrap();
                *g = None;
            }
            // Handle cleared just above, so this spawns — unless another
            // thread already replaced the host, in which case reusing it
            // is what we want anyway.
            ensure_engine_host_alive(&app, &state)?;
            write_one(&state).map_err(|e| {
                let _ = app.emit(
                    "chatbot-event",
                    serde_json::json!({
                        "event": "chatbot_error",
                        "message": format!("could not reach the chat process: {}", e),
                    }),
                );
                format!("engine host write failed: {}", e)
            })
        }
    }?;
    // This turn is now the one a Stop targets; the reader clears it on
    // the turn's terminal event (done/error).
    {
        let mut g = state.chatbot_active_turn.lock().unwrap();
        *g = Some(issued);
    }
    Ok(issued)
}

/// Stop the streaming chat turn IN PROCESS, if any. Returns whether one
/// was streaming. Writes a `{"kind":"chat_cancel"}` frame — the chat
/// mirror of `push_job_cancel_to_chatbot` — that fires the turn's
/// cooperative CancelToken inside the host: the kernel
/// CancellationManager aborts the live generation (TEE stream close /
/// mlx per-token poll), so Stop still ACTUALLY terminates generation
/// (the #457 requirement) without touching the process. The host also
/// runs every pipeline job (#1043), so the process-kill Stop this
/// replaced aborted them all (#1177). Pure state — no AppHandle
/// coupling, unit-testable against a real spawned child.
pub(crate) fn send_chat_cancel(state: &AppState) -> bool {
    let turn_id = {
        let mut g = state.chatbot_active_turn.lock().unwrap();
        match g.take() {
            Some(t) => t,
            None => return false,
        }
    };
    let frame = serde_json::json!({ "kind": "chat_cancel", "turn_id": turn_id });
    match write_frame_to_chatbot(state, &frame) {
        Ok(()) => info!("chat Stop: chat_cancel frame sent for turn {}", turn_id),
        // The write can only fail if the host died (its EOF handler
        // already synthesizes the turn's terminal error) — nothing to
        // stop, log and move on.
        Err(e) => warn!(
            "chat Stop: chat_cancel write failed for turn {}: {}",
            turn_id, e
        ),
    }
    true
}

#[tauri::command]
pub(crate) fn chatbot_cancel(app: tauri::AppHandle, state: State<'_, AppState>) -> Result<(), String> {
    // In-process Stop (#1177): one frame down the kept-open stdin. The
    // host — its warm model, prefill cache, and every job it hosts —
    // keeps running; only the streaming turn's generation is aborted.
    if send_chat_cancel(&state) {
        // Tell the UI the turn stopped so it leaves the streaming
        // state while keeping whatever partial answer arrived. The
        // cancelled turn itself ends silently (no done, no error).
        let _ = app.emit(
            "chatbot-event",
            serde_json::json!({ "event": "chatbot_stopped" }),
        );
    }
    Ok(())
}

/// Prewarm the local chat prefill cache (issue #1060).
///
/// Called by the frontend when the user ENTERS local mode OR launches the app
/// already in local mode — the intent signal that they're about to chat
/// locally. The goal is a HEAD START: the resident model load (~20 s) + the
/// static-preamble prefill (~16 s) must overlap the user's reading/compose
/// time instead of landing on their first keystroke.
///
/// So this EAGERLY ENSURES a warm sidecar exists:
///   - No live sidecar → spawn one now. A sidecar that comes up in local mode
///     self-warms at spawn (`_warm_local_model` → loads the model + warms the
///     preamble KV cache in the background). This is the case that was broken:
///     the sidecar is otherwise lazy-spawned at first-message time, so the
///     whole cold cost landed on message 1 with no chance to prewarm ahead.
///   - Already live → send one `{"kind":"prewarm"}` frame so it warms in
///     place (the running sidecar already did its spawn-time warm, or is
///     newly in local mode after a mode flip).
///
/// Best-effort: spawn/pipe failures are logged and swallowed — the first
/// message then pays the cold cost exactly as before. The frame is serialised
/// through the same `engine_host` mutex every writer uses, so it can't
/// interleave with turn-request bytes; the sidecar handles it off the request
/// loop, so it never blocks an in-flight turn.
#[tauri::command]
pub(crate) fn prewarm_local_chat(app: tauri::AppHandle, state: State<'_, AppState>) {
    use std::io::Write;

    // Was a host already running before this call? A cold start spawns
    // one, and its spawn-time self-warm loads the model + warms the
    // preamble cache — so the ~36 s cost lands here rather than on the
    // user's first message, and the in-place warm frame below would be
    // redundant work on a process that is already warming itself.
    let was_live = {
        let g = state.engine_host.lock().unwrap();
        g.as_ref().is_some_and(|p| is_pid_alive(p.pid))
    };
    // Serialised check-and-spawn — this fires at startup concurrently
    // with the auto-resume pass's first job submit, and two spawns would
    // leave an orphaned host holding a model.
    let pid = match ensure_engine_host_alive(&app, &state) {
        Ok(pid) => pid,
        Err(e) => {
            warn!("[prewarm] eager spawn failed: {}", e);
            return;
        }
    };
    if !was_live {
        info!("[prewarm] eager spawn on local-mode entry/startup (self-warms at spawn)");
        return;
    }
    // Already live: warm it in place with one frame.
    let mut g = state.engine_host.lock().unwrap();
    let Some(proc) = g.as_mut() else { return };
    let mut line = serde_json::json!({ "kind": "prewarm" }).to_string();
    line.push('\n');
    if let Err(e) = proc
        .stdin
        .write_all(line.as_bytes())
        .and_then(|_| proc.stdin.flush())
    {
        warn!("[prewarm] frame write failed pid={}: {}", pid, e);
    } else {
        info!("[prewarm] frame pushed to live sidecar pid={}", pid);
    }
}

// ── Chatbot run selector (#507) ────────────────────────────────────────────
//
// The user explicitly picks which processed run's vectors.db a chat
// session answers from, fixing the corpus-blind binding. The old
// resolver bound whichever vectors.db FILE was touched last (an older
// run's db, written last, could shadow a newer run) and accepted 0-byte
// in-flight stores (its docstring claimed "non-empty" but only checked
// is_file). The selector lists the 10 most-recent runs that have a
// non-empty store, labelled by their ingested input + creation date
// (not the opaque run-dir slug — the load-bearing UX point). Picking a
// run re-spawns the persistent sidecar bound to it: a fresh pick is a
// fresh session, reusing the exact clear-handle + re-spawn machinery
// the Stop path already uses — the sidecar's persistent-lifecycle
// internals (#506) are not touched, only its single resolution input.
//
// ONE predicate, ONE ordering, used for BOTH the list and the
// no-explicit-selection default — the default is literally the most
// recent list entry — so list and default can never disagree (the
// "consistent by construction" gate-1 commitment).

/// `<run_dir>/stages/08-embeddings/vectors.db` iff it is a regular file
/// with content. A 0-byte file is an in-flight / aborted store
/// (embeddings never finished writing) and is excluded from the list
/// AND any default (#507 defect #2 — the non-empty guarantee callers
/// long claimed but never enforced).
pub(crate) fn chatbot_store_path(run_dir: &Path) -> Option<PathBuf> {
    let p = embeddings_artifact(run_dir, "vectors.db");
    let md = std::fs::metadata(&p).ok()?;
    (md.is_file() && md.len() > 0).then_some(p)
}

/// First 14 digits (`YYYYMMDDHHMMSS`) of an ISO-8601-UTC timestamp,
/// punctuation-agnostic so both the run-dir form (`2026-05-16T03-14-54Z`)
/// and the `created_at` form (`2026-05-16T03:14:54Z`) normalise to the
/// same comparable key. `None` if fewer than 14 digits (not a stamp).
pub(crate) fn iso_digits(s: &str) -> Option<String> {
    let d: String = s.chars().filter(|c| c.is_ascii_digit()).collect();
    (d.len() >= 14).then(|| d[..14].to_string())
}

/// A chronologically-sortable key for when the run was CREATED, not
/// when its db file was last touched. File-mtime is the direct cause of
/// the shadowing defect #507 fixes, so it is deliberately never used.
/// Source order: the run-dir name's ISO-8601-UTC prefix (authoritative
/// for run order); else `config.json`'s `created_at`; else `None` — a
/// run with no determinable creation time is excluded entirely rather
/// than allowed to sort arbitrarily and silently win the default.
pub(crate) fn chatbot_run_time_key(run_dir: &Path) -> Option<String> {
    let name = run_dir
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("");
    let b = name.as_bytes();
    // Fixed-width `YYYY-MM-DDTHH-MM-SSZ` = 20 bytes. Validate the shape
    // so a slug that merely starts with digits can't masquerade as one.
    let looks_iso = b.len() >= 20
        && b[0..4].iter().all(u8::is_ascii_digit)
        && b[4] == b'-'
        && b[5..7].iter().all(u8::is_ascii_digit)
        && b[7] == b'-'
        && b[8..10].iter().all(u8::is_ascii_digit)
        && b[10] == b'T'
        && b[11..13].iter().all(u8::is_ascii_digit)
        && b[13] == b'-'
        && b[14..16].iter().all(u8::is_ascii_digit)
        && b[16] == b'-'
        && b[17..19].iter().all(u8::is_ascii_digit)
        && b[19] == b'Z';
    if looks_iso {
        return iso_digits(&name[0..20]);
    }
    // Malformed / legacy dir name → fall to the recorded created_at.
    let created = read_run_state(run_dir)?
        .get("created_at")?
        .as_str()?
        .to_string();
    iso_digits(&created)
}

/// `YYYYMMDDHHMMSS` (the run time-key) → RFC3339 `YYYY-MM-DDTHH:MM:SSZ`,
/// a string `new Date()` parses on the frontend so the shared
/// `prettyDate`/`prettyDateTime` formatter renders it in the user's
/// local tz like every other timestamp surface. The run-dir prefix is
/// UTC, so the trailing `Z` labels the instant correctly and the client
/// converts to local on render. Empty when the key isn't the 14-digit
/// shape (caller omits the date line rather than printing a malformed one).
pub(crate) fn run_time_key_to_rfc3339(key: &str) -> String {
    if key.len() < 14 || !key.chars().all(|c| c.is_ascii_digit()) {
        return String::new();
    }
    format!(
        "{}-{}-{}T{}:{}:{}Z",
        &key[0..4], &key[4..6], &key[6..8],
        &key[8..10], &key[10..12], &key[12..14],
    )
}

#[derive(serde::Serialize)]
pub(crate) struct ChatbotRunOption {
    /// The run-dir name (also the run_id sent back to `chatbot_select_run`
    /// and matched against `chatbot_bound`'s `run`).
    run_id: String,
    /// Input-source corpus subject, e.g. `personal-os.txt`. The run's
    /// time is NOT here — surfaces render it client-side from
    /// `created_at` in local tz (a server-side date would be UTC-skewed).
    label: String,
    /// The non-empty vectors.db this run binds; empty for the vault
    /// before its first file lands.
    store_path: String,
    /// Whether this is the run the next message will answer from (the
    /// explicit pick if still valid, else the default).
    bound: bool,
    /// The run's creation timestamp as parseable RFC3339 (UTC), so the
    /// shared 2-line dropdown can format line 2 with the SAME
    /// `prettyDateTime` every other surface uses — NOT string-parsed
    /// back out of `label`. Empty when the dir name carries no usable
    /// time-key (the row then shows just the title + `#short_id`).
    created_at: String,
    /// The run's 4-letter perma-id (#574/#576) — the immutable identity
    /// the dir-name suffix encodes. A real field so the dropdown's
    /// `#<id>` subline reads it directly instead of re-deriving it.
    short_id: String,
}

/// Live per-set DBs (`~/.basevault/vault/set-<id>/vectors.db`, #618)
/// as chat source options. `vault` (everything) first, `golden`
/// second, other sets alphabetical — the sets are the TOP choices in
/// the source selector, above the runs. run_id carries the `set:<id>`
/// token the binding path + sidecar recognise. Existence = has been
/// propagated to at least once (set dbs are created on first write),
/// and the same non-empty predicate the run stores use guards
/// zero-byte files. The exception is the vault: it is always listed,
/// because a chat nobody pointed anywhere is always on it. Until its
/// first file lands it has an empty `store_path`, which binds nothing.
pub(crate) fn enumerate_chatbot_sets() -> Vec<ChatbotRunOption> {
    let vault = state_root().join("vault");
    let mut found: std::collections::BTreeMap<String, PathBuf> =
        std::collections::BTreeMap::new();
    if let Ok(entries) = std::fs::read_dir(&vault) {
        for e in entries.flatten() {
            let Some(name) = e.file_name().to_str().map(|s| s.to_string())
            else {
                continue;
            };
            let Some(id) = name.strip_prefix("set-") else { continue };
            let db = e.path().join("vectors.db");
            found.insert(id.to_string(), db);
        }
    }
    let mut ids: Vec<String> = Vec::new();
    let mut paths: std::collections::BTreeMap<String, PathBuf> =
        std::collections::BTreeMap::new();
    for (id, p) in found {
        let ok = std::fs::metadata(&p)
            .map(|m| m.is_file() && m.len() > 0)
            .unwrap_or(false);
        if ok {
            ids.push(id.clone());
            paths.insert(id, p);
        }
    }
    if !ids.iter().any(|id| id == "vault") {
        ids.push("vault".to_string());
    }
    ids.sort_by_key(|id| match id.as_str() {
        "vault" => (0, String::new()),
        "golden" => (1, String::new()),
        other => (2, other.to_string()),
    });
    // The vault entry is the consolidated set, so stamp it with the last
    // consolidation run's date + #id (like any other row's meta).
    let vault_meta = last_consolidation_meta();
    ids.into_iter()
        .map(|id| {
            let (created_at, short_id) = if id == "vault" {
                vault_meta.clone().unwrap_or_default()
            } else {
                (String::new(), String::new())
            };
            ChatbotRunOption {
                run_id: format!("set:{}", id),
                label: match id.as_str() {
                    "vault" => "Vault - everything".to_string(),
                    "golden" => "Golden".to_string(),
                    other => other.to_string(),
                },
                store_path: paths
                    .get(&id)
                    .map(|p| p.to_string_lossy().into_owned())
                    .unwrap_or_default(),
                bound: false,
                created_at,
                short_id,
            }
        })
        .collect()
}

/// Date + short_id of the most recent consolidation run that produced a
/// store (a proxy for "last COMPLETED consolidation" — a written store is
/// the job's output). Used to stamp the `vault` source entry so it reads
/// like any other row (title + date + #id) instead of a bare title.
fn last_consolidation_meta() -> Option<(String, String)> {
    let mut best: Option<(String, String)> = None; // (time_key, short_id)
    let Ok(entries) = std::fs::read_dir(jobs_root().join("consolidation")) else { return None };
    for e in entries.flatten() {
        let dir = e.path();
        if !dir.is_dir() {
            continue;
        }
        let Some(key) = chatbot_run_time_key(&dir) else { continue };
        if chatbot_store_path(&dir).is_none() {
            continue; // no store written → not a completed consolidation
        }
        let run_id = dir.file_name().and_then(|n| n.to_str()).unwrap_or("");
        let short = short_id_from_run_name(run_id).unwrap_or_default();
        if best.as_ref().map(|(bk, _)| &key > bk).unwrap_or(true) {
            best = Some((key, short));
        }
    }
    best.map(|(key, short)| (run_time_key_to_rfc3339(&key), short))
}

/// One chat source per INPUT FILE, backed by that file's BEST ingestion
/// run: a full-ingest run if one exists (extract → synthesis → embeddings),
/// else the fast-ingest run (vision + embeddings, searchable immediately).
/// Collapses the raw per-job list into one row per file so the selector
/// reads as "the vault, then each file", not a job log.
fn enumerate_chatbot_files() -> Vec<ChatbotRunOption> {
    // Authoritative source_path → vault file-dir (`file_key`) map, the SAME
    // one `list_vault_inputs` builds: scan `file-*` dirs, read each
    // `.source.json`. Using the REAL dir name (not a synthesized
    // `file-<basename>`) is what keeps duplicate basenames distinct —
    // "notes.txt" and its collision-suffixed "notes.txt (2)" get different
    // file_keys. Membership in this map also IS the "still exists in the
    // vault" test (deleted files leave no dir).
    let mut by_source: std::collections::HashMap<String, String> =
        std::collections::HashMap::new();
    if let Ok(entries) = std::fs::read_dir(vault_state_root()) {
        for e in entries.flatten() {
            let Some(name) = e.file_name().to_str().map(|s| s.to_string()) else { continue };
            if !name.starts_with("file-") {
                continue;
            }
            let marker = e.path().join(".source.json");
            if let Some(sp) = std::fs::read_to_string(&marker)
                .ok()
                .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok())
                .and_then(|v| {
                    v.get("source_path").and_then(|x| x.as_str()).map(|s| s.to_string())
                })
            {
                by_source.insert(sp, name);
            }
        }
    }

    // file_key -> (rank, time_key, source_path, run_dir, store). full=1 > fast=0.
    let mut best: std::collections::HashMap<
        String,
        (u8, String, String, PathBuf, PathBuf),
    > = std::collections::HashMap::new();
    for (job_type, rank) in [("ingestion-full", 1u8), ("ingestion-fast", 0u8)] {
        let Ok(entries) = std::fs::read_dir(jobs_root().join(job_type)) else { continue };
        for e in entries.flatten() {
            let dir = e.path();
            if !dir.is_dir() {
                continue;
            }
            let Some(store) = chatbot_store_path(&dir) else { continue };
            let Some(key) = chatbot_run_time_key(&dir) else { continue };
            let Some(state) = read_run_state(&dir) else { continue };
            let Some(source_path) = state
                .get("inputs")
                .and_then(|v| v.as_array())
                .and_then(|a| a.first())
                .and_then(|v| v.as_str())
                .map(|s| s.to_string())
            else {
                continue;
            };
            // Resolve to the file's REAL vault dir; skip if it's not a
            // current member (deleted, or never ingested into the vault).
            let Some(file_key) = by_source.get(&source_path).cloned() else { continue };
            let better = match best.get(&file_key) {
                None => true,
                // Higher rank wins (full > fast); same rank → newer run.
                Some(cur) => (rank, &key) > (cur.0, &cur.1),
            };
            if better {
                best.insert(file_key, (rank, key, source_path, dir, store));
            }
        }
    }
    let mut out: Vec<(String, String, String, PathBuf, PathBuf)> = best
        .into_iter()
        .map(|(file_key, (_rank, key, source_path, dir, store))| {
            (file_key, key, source_path, dir, store)
        })
        .collect();
    out.sort_by(|a, b| b.1.cmp(&a.1)); // newest first
    out.into_iter()
        .map(|(file_key, key, source_path, dir, store)| {
            let label = Path::new(&source_path)
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or(&source_path)
                .to_string();
            let run_dir_name = dir
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("")
                .to_string();
            ChatbotRunOption {
                // A STABLE `file:` source token built from the REAL vault
                // file_key — NOT the ingestion run's own run_id (binding the
                // chat to a live job's run_id made its cancel/respawn
                // machinery act on that running job, #1177). Resolves to the
                // row's store via `resolve_chatbot_binding` and to the file's
                // stages via `source_stages_dir` for citations.
                run_id: format!("file:{}", file_key),
                label,
                store_path: store.to_string_lossy().into_owned(),
                bound: false,
                created_at: run_time_key_to_rfc3339(&key),
                // #id still comes from the backing run's dir, for the row.
                short_id: short_id_from_run_name(&run_dir_name).unwrap_or_default(),
            }
        })
        .collect()
}

/// After a job finishes, put a chat that has no hand-picked source on
/// "Vault - everything" as soon as the vault's store has records. A host
/// that has bound nothing yet gets the vault's store here, and a host
/// still on a file (from before this rule, or a pick since removed) moves.
/// A hand pick is never moved. Runs before the job's `run_available`
/// push, so the file a first job produced is never bound on the way.
///
/// The move is an in-place `rebind`, which the host queues behind any
/// answer in progress: that answer finishes from the old source and the
/// next question uses the vault. Nothing is cancelled. With no live host
/// there is nothing to move; the next spawn resolves the same default.
pub(crate) fn follow_vault_after_job(state: &AppState) {
    // Held across the write, so a hand pick made meanwhile is either seen
    // here (and kept) or written after this frame (and wins).
    let selected = state.chatbot_selected_run.lock().unwrap();
    let applied = {
        let g = state.engine_host.lock().unwrap();
        match g.as_ref().filter(|h| is_pid_alive(h.pid)) {
            None => return,
            Some(h) => h.applied.as_ref().and_then(|a| a.run.clone()),
        }
    };
    // A pick counts only while it is still listed, the resolver's rule: a
    // stale one has already fallen back to the default.
    let sources = enumerate_chatbot_sources();
    let pick = selected
        .as_deref()
        .filter(|id| sources.iter().any(|r| r.run_id == *id));
    let Some(frame) = vault_follow_frame(pick, applied.as_deref(), &sources) else {
        return;
    };
    match write_frame_to_chatbot(state, &frame) {
        Ok(()) => info!("chat source follows the vault: in-place rebind"),
        Err(e) => warn!("chat source follow-vault rebind failed: {}", e),
    }
}

/// Pure half of `follow_vault_after_job`: the rebind frame to send, or
/// `None` when the chat stays where it is (a hand pick of another source,
/// a vault with no records yet, or already on the vault). A hand pick of
/// the vault made before it had records still gets its records here.
pub(crate) fn vault_follow_frame(
    selected: Option<&str>,
    applied: Option<&str>,
    sources: &[ChatbotRunOption],
) -> Option<serde_json::Value> {
    const VAULT: &str = "set:vault";
    if selected.is_some_and(|s| s != VAULT) || applied == Some(VAULT) {
        return None;
    }
    let row = sources
        .iter()
        .find(|r| r.run_id == VAULT && !r.store_path.is_empty())?;
    Some(serde_json::json!({
        "kind": "rebind",
        "store_path": row.store_path,
        "run_id": row.run_id,
        "selection": if selected.is_some() { "user" } else { "default" },
    }))
}

/// The full chat-source list: sets on top (vault, golden, …), then one
/// row per vault input file (its best ingestion run). Every consumer
/// (dropdown list, binding resolution, validity checks) anchors on THIS
/// combined list so a set pick and a file pick behave identically. Runs
/// from before the single vault are not sources: the app starts from a
/// clean sheet and never reads them.
pub(crate) fn enumerate_chatbot_sources() -> Vec<ChatbotRunOption> {
    let mut rows = enumerate_chatbot_sets();
    rows.extend(enumerate_chatbot_files());
    rows
}

/// The non-empty store for a specific run_id, if it still exists — the
/// validity check that lets a stale explicit selection degrade to the
/// default instead of binding a vanished/emptied store. Resolved via
/// the SAME `jobs/<type>/<run_id>` layout + non-empty predicate the
/// source enumeration uses (not the config-sidecar walk), so a pick can
/// never disagree with the list: a run is bindable iff it has a
/// non-empty store, config.json or not.
pub(crate) fn chatbot_run_store(run_id: &str) -> Option<PathBuf> {
    PIPELINE_JOB_TYPES
        .iter()
        .find_map(|t| run_dir_for(t, run_id).and_then(|d| chatbot_store_path(&d)))
}

/// Resolve the binding for a freshly-spawned sidecar:
///   * a still-valid explicit user pick  → that run, source `"user"`;
///   * otherwise (no pick, or it went stale) → the most-recent
///     non-empty run, source `"default"`;
///   * no qualifying run at all → `None` (sidecar gets no binding env
///     and reports an unbound session, exactly as before this feature).
///
/// An explicit pick is honoured even if newer runs have since pushed it
/// out of the most-recent-10 *list* — silently rebinding a run the user
/// deliberately chose is the very bug class this fixes.
pub(crate) fn resolve_chatbot_binding(
    state: &AppState,
) -> Option<(PathBuf, String, &'static str)> {
    // Resolve membership against the SAME top-10 list `chatbot_list_runs`
    // uses for the dropdown, not a bare "store exists on disk" check.
    // Pre-fix the two functions diverged: the dropdown capped at 10 and
    // visually defaulted to the most-recent when the pick was older than
    // the 10th, but the spawn binding only checked the store file
    // existed — so a pick aged out of the top-10 silently kept binding
    // (sidecar bound to invisible-in-UI run X while the dropdown
    // highlighted Y as bound). The user's mental model is the dropdown:
    // if their pick isn't in the list they see, it must not be the
    // binding either. Anchoring both functions on the same list keeps
    // them honest.
    let rows = enumerate_chatbot_sources();
    let selected = state.chatbot_selected_run.lock().unwrap().clone();
    let (row, source) = match selected
        .and_then(|id| rows.iter().find(|r| r.run_id == id))
    {
        Some(row) => (row, "user"),
        // No pick, or a stale one (run deleted, store emptied, OR aged
        // out of the top-10 active list): the default.
        None => (default_source(&rows)?, "default"),
    };
    // The vault before its first file has no store: nothing to bind.
    (!row.store_path.is_empty())
        .then(|| (PathBuf::from(&row.store_path), row.run_id.clone(), source))
}

/// The source a chat with no hand pick answers from: "Vault - everything",
/// which the list always has, first.
fn default_source(rows: &[ChatbotRunOption]) -> Option<&ChatbotRunOption> {
    rows.first()
}

/// The 10 most-recent non-empty runs for the selector, with `bound`
/// marking the one the next message will answer from (the explicit pick
/// if still valid, else the default = the first entry). The marked run
/// is always exactly the one `resolve_chatbot_binding` would pick, so
/// the UI's "current" highlight can't drift from the real binding.
pub(crate) fn chatbot_list_runs_for(state: &AppState) -> Vec<ChatbotRunOption> {
    let mut rows = enumerate_chatbot_sources();
    let selected = state.chatbot_selected_run.lock().unwrap().clone();
    let effective = match &selected {
        Some(id) if rows.iter().any(|r| &r.run_id == id) => Some(id.clone()),
        // No pick, or the pick dropped out of the top-10 list: the
        // selector highlights the default (first entry).
        // `resolve_chatbot_binding` anchors on the same list, so a
        // pick that aged out also stops binding — the UI's highlight
        // and the real spawn binding agree by construction.
        _ => default_source(&rows).map(|r| r.run_id.clone()),
    };
    for r in &mut rows {
        r.bound = effective.as_deref() == Some(r.run_id.as_str());
    }
    rows
}

/// Resolve the CURRENT selection state into a corpus `rebind` frame —
/// the explicit pick if still valid, else the default (same predicate,
/// same ordering as the dropdown); no qualifying source → an explicit
/// unbind (`store_path: ""`). Pure state → value, unit-testable.
pub(crate) fn corpus_rebind_frame(state: &AppState) -> serde_json::Value {
    let mut frame = serde_json::json!({ "kind": "rebind" });
    match resolve_chatbot_binding(state) {
        Some((store, run_id, source)) => {
            frame["store_path"] =
                serde_json::json!(store.to_string_lossy().into_owned());
            frame["run_id"] = serde_json::json!(run_id);
            frame["selection"] = serde_json::json!(source);
        }
        None => {
            frame["store_path"] = serde_json::json!("");
        }
    }
    frame
}

/// Record one host's `chatbot_bound` announcement on its handle.
/// Returns false, and records nothing, when `reader_pid` is not the
/// installed host: the check and the write happen under the one
/// `engine_host` lock, so a replaced host's reader can never publish over
/// its replacement. `req` (echoed only for a corpus rebind) raises the
/// acknowledged watermark; an unsolicited announcement keeps it.
pub(crate) fn record_bound_announcement(
    proc_slot: &Mutex<Option<EngineHost>>,
    reader_pid: u32,
    event: &serde_json::Value,
) -> bool {
    let mut g = proc_slot.lock().unwrap();
    let Some(host) = g.as_mut().filter(|h| h.pid == reader_pid) else {
        return false;
    };
    let run = event.get("run").and_then(|r| r.as_str())
        .filter(|r| !r.is_empty()).map(str::to_string);
    let prev = host.applied.as_ref().map_or(0, |a| a.acked_req);
    let acked_req = event.get("req").and_then(|r| r.as_u64()).map_or(prev, |r| r.max(prev));
    host.applied = Some(AppliedBinding { run, acked_req });
    true
}

/// The binding a send would really use, for the UI:
/// `live` = an engine host is running; `announced` = that host has said
/// what it serves; `settled` = it has answered every corpus rebind
/// written to it (none still in flight); `run` = its source token (null
/// when unbound or not announced). A cold host (`live: false`) binds on
/// its next spawn to exactly the row `chatbot_list_runs` marks.
#[tauri::command]
pub(crate) fn chatbot_applied_binding(state: State<'_, AppState>) -> serde_json::Value {
    applied_binding_of(&state)
}

pub(crate) fn applied_binding_of(state: &AppState) -> serde_json::Value {
    let g = state.engine_host.lock().unwrap();
    match g.as_ref().filter(|p| is_pid_alive(p.pid)) {
        None => applied_binding_view(false, None, 0),
        Some(h) => applied_binding_view(true, h.applied.as_ref(), h.sent_req),
    }
}

/// Pure half of `chatbot_applied_binding`.
pub(crate) fn applied_binding_view(
    live: bool,
    applied: Option<&AppliedBinding>,
    sent_req: u64,
) -> serde_json::Value {
    match (live, applied) {
        (false, _) => serde_json::json!({
            "live": false, "announced": false, "settled": false, "run": null,
        }),
        (true, Some(a)) => serde_json::json!({
            "live": true, "announced": true,
            "settled": a.acked_req >= sent_req, "run": a.run,
        }),
        (true, None) => serde_json::json!({
            "live": true, "announced": false, "settled": false, "run": null,
        }),
    }
}

/// Pick (or clear, with `None`) the run the chat answers from. An
/// IN-PLACE rebind (#1177): a streaming turn is stopped via the
/// in-process `chat_cancel`, then a `rebind` frame swaps the host's
/// bound store — the process, its warm model + prefill cache (which is
/// corpus-independent), and every hosted job all survive. The host
/// re-emits `chatbot_bound`, refreshing the selector's current mark.
#[tauri::command]
pub(crate) fn chatbot_select_run(
    app: tauri::AppHandle,
    state: State<'_, AppState>,
    run_id: Option<String>,
) -> Result<(), String> {
    let pick = run_id
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    *state.chatbot_selected_run.lock().unwrap() = pick.clone();
    // `same_source`: the host already answers from the pick (it got there
    // by default), so the pick only marks it as chosen by hand.
    let (proc_alive, same_source) = {
        let g = state.engine_host.lock().unwrap();
        let live = g.as_ref().filter(|p| is_pid_alive(p.pid));
        let applied = live
            .and_then(|h| h.applied.as_ref())
            .and_then(|a| a.run.clone());
        (live.is_some(), pick.is_some() && applied == pick)
    };
    if !proc_alive {
        // Cold (or the host died): spawn now so the new binding is live
        // and warm for the next message — the spawn pushes the initial
        // rebind frame reflecting the selection just stored.
        return ensure_engine_host_alive(&app, &state).map(|_| ());
    }
    // A turn streaming against the OLD corpus is stopped in process —
    // same contract as Stop (UI keeps whatever partial arrived).
    if !same_source && send_chat_cancel(&state) {
        let _ = app.emit(
            "chatbot-event",
            serde_json::json!({ "event": "chatbot_stopped" }),
        );
    }
    info!("chat source switch: in-place rebind (host + jobs keep running)");
    write_frame_to_chatbot(&state, &corpus_rebind_frame(&state))
        .map_err(|e| format!("rebind write failed: {}", e))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::*;

    fn ab(run: Option<&str>, acked_req: u64) -> AppliedBinding {
        AppliedBinding { run: run.map(str::to_string), acked_req }
    }
    fn bound(run: &str, req: Option<u64>) -> serde_json::Value {
        let mut v = serde_json::json!({"event": "chatbot_bound", "run": run});
        if let Some(r) = req {
            v["req"] = serde_json::json!(r);
        }
        v
    }
    fn rebind_to(run: &str) -> serde_json::Value {
        serde_json::json!({"kind": "rebind", "store_path": "/s.db", "run_id": run})
    }

    /// The vault's store, as a file's ingestion leaves it.
    fn make_vault_store(home: &std::path::Path) {
        let set_dir = home.join(".basevault/vault/set-vault");
        std::fs::create_dir_all(&set_dir).unwrap();
        std::fs::write(set_dir.join("vectors.db"), b"not empty").unwrap();
    }

    fn vault_row() -> ChatbotRunOption {
        ChatbotRunOption {
            run_id: "set:vault".into(),
            label: "Vault - everything".into(),
            store_path: "/v/set-vault/vectors.db".into(),
            bound: false,
            created_at: String::new(),
            short_id: String::new(),
        }
    }

    #[test]
    fn vault_follow_moves_an_unpicked_chat_once_the_vault_has_a_store() {
        let sets = [vault_row()];
        let f = vault_follow_frame(None, Some("file:file-a.md"), &sets)
            .expect("a chat left on the file follows the vault");
        assert_eq!(f["kind"], "rebind");
        assert_eq!(f["run_id"], "set:vault");
        assert_eq!(f["store_path"], "/v/set-vault/vectors.db");
        assert_eq!(f["selection"], "default");
        // An unbound host follows too.
        assert!(vault_follow_frame(None, None, &sets).is_some());
        // A hand pick of another source stays.
        assert!(vault_follow_frame(Some("file:file-a.md"), Some("file:file-a.md"), &sets).is_none());
        // The vault picked by hand while it had no records (the host unbound)
        // gets them, as the user's pick.
        let picked = vault_follow_frame(Some("set:vault"), None, &sets)
            .expect("a vault picked before its first record still binds it");
        assert_eq!(picked["run_id"], "set:vault");
        assert_eq!(picked["selection"], "user");
        // Already on the vault, or a vault with no records yet: nothing to send.
        assert!(vault_follow_frame(None, Some("set:vault"), &sets).is_none());
        let empty = [ChatbotRunOption { store_path: String::new(), ..vault_row() }];
        assert!(vault_follow_frame(None, None, &empty).is_none());
    }

    #[test]
    fn follow_vault_after_job_rebinds_the_live_host_in_place() {
        with_home_dir(|home| {
            let state = AppState::default();
            let out = home.join("wire.jsonl");
            let pid = register_stdin_child(&state, &out);
            assert!(record_bound_announcement(
                &state.engine_host,
                pid,
                &bound("file:file-a.md", None)
            ));
            make_file_source(
                home,
                "2026-05-16T01-14-42Z-f66s",
                "/data/a.md",
                "ingestion-full",
                "file-a.md",
            );
            let set_dir = home.join(".basevault/vault/set-vault");
            std::fs::create_dir_all(&set_dir).unwrap();
            std::fs::write(set_dir.join("vectors.db"), b"not empty").unwrap();

            // The vault store has records and consolidation has not run:
            // a chat nobody pointed anywhere moves to the vault already.
            follow_vault_after_job(&state);
            // Picked by hand: it stays.
            *state.chatbot_selected_run.lock().unwrap() = Some("file:file-a.md".into());
            follow_vault_after_job(&state);
            // A pick of a file since removed has already fallen back to
            // the default, so it does not hold the chat: it moves.
            *state.chatbot_selected_run.lock().unwrap() = Some("file:file-gone.md".into());
            follow_vault_after_job(&state);
            // Not picked by hand: moves (the host has not acknowledged the
            // earlier moves, so it is sent again).
            *state.chatbot_selected_run.lock().unwrap() = None;
            follow_vault_after_job(&state);

            std::thread::sleep(std::time::Duration::from_millis(100));
            let wire = std::fs::read_to_string(&out).unwrap_or_default();
            let frames: Vec<serde_json::Value> = wire
                .lines()
                .map(|l| serde_json::from_str(l).unwrap())
                .collect();
            assert_eq!(
                frames.len(),
                3,
                "every case but the hand pick writes: {wire}"
            );
            for (i, f) in frames.iter().enumerate() {
                assert_eq!(f["kind"], "rebind");
                assert_eq!(f["run_id"], "set:vault");
                assert_eq!(f["selection"], "default");
                assert_eq!(f["req"], i as u64 + 1);
                assert_eq!(
                    f["store_path"],
                    set_dir.join("vectors.db").to_string_lossy().as_ref(),
                );
            }
        });
    }

    #[test]
    fn a_reopened_unpicked_conversation_is_on_the_vault() {
        with_home_dir(|home| {
            make_file_source(
                home,
                "2026-05-16T01-14-42Z-f66s",
                "/data/notes.md",
                "ingestion-full",
                "file-notes.md",
            );
            let state = AppState::default();
            let restore = |s: &AppState, picked| {
                crate::convos::restore_source(s, Some("file:file-notes.md".into()), picked)
            };
            let marked = |s: &AppState| -> Vec<String> {
                chatbot_list_runs_for(s)
                    .into_iter()
                    .filter(|r| r.bound)
                    .map(|r| r.run_id)
                    .collect()
            };
            let binding = |s: &AppState| {
                let (_, run, src) = resolve_chatbot_binding(s).unwrap();
                assert_eq!(marked(s), vec![run.clone()], "list mark = binding");
                (run, src)
            };

            // Reopened on a file that was never picked by hand: the vault,
            // which before its first records binds nothing.
            assert!(!restore(&state, false));
            assert_eq!(*state.chatbot_selected_run.lock().unwrap(), None);
            assert!(resolve_chatbot_binding(&state).is_none());
            assert_eq!(marked(&state), vec!["set:vault".to_string()]);
            // Once the vault's store has records (no consolidation yet), it
            // binds the vault.
            let set_dir = home.join(".basevault/vault/set-vault");
            std::fs::create_dir_all(&set_dir).unwrap();
            std::fs::write(set_dir.join("vectors.db"), b"not empty").unwrap();
            assert!(!set_dir.join("stages").exists());
            assert_eq!(binding(&state), ("set:vault".into(), "default"));

            // A hand pick (or a turn from before picks were recorded) is
            // restored as the pick, and stays put.
            assert!(restore(&state, true));
            assert_eq!(binding(&state), ("file:file-notes.md".into(), "user"));
            assert!(!restore(&state, true));
            // A scope-only call (no source) leaves it.
            assert!(!crate::convos::restore_source(&state, None, true));
            assert_eq!(binding(&state), ("file:file-notes.md".into(), "user"));
            // Reopening an unpicked conversation drops the pick: the vault.
            assert!(restore(&state, false));
            assert_eq!(binding(&state), ("set:vault".into(), "default"));
            // So does one whose last turn was answered unpicked before
            // the vault had any source.
            assert!(restore(&state, true));
            assert!(crate::convos::restore_source(&state, None, false));
            assert_eq!(binding(&state), ("set:vault".into(), "default"));
        });
    }

    #[test]
    fn applied_binding_cold_host_is_not_live() {
        let v = applied_binding_view(false, Some(&ab(Some("set:vault"), 3)), 3);
        assert_eq!(v["live"], false);
        assert!(v["run"].is_null());
    }

    #[test]
    fn interleaved_writes_and_acks_settle_only_on_the_last_written_request() {
        with_home_dir(|home| {
            let state = AppState::default();
            let out = home.join("wire.jsonl");
            let pid = register_stdin_child(&state, &out);
            // Two picks written; the host has answered neither.
            write_frame_to_chatbot(&state, &rebind_to("file:a")).unwrap();
            write_frame_to_chatbot(&state, &rebind_to("set:vault")).unwrap();
            // A convo-only rebind is not numbered and is not answered.
            write_frame_to_chatbot(&state, &serde_json::json!({"kind": "rebind", "convo_dir": "/c"})).unwrap();
            let v = applied_binding_of(&state);
            assert_eq!(v["announced"], false);
            // The first is answered: the host serves the file, one still out.
            assert!(record_bound_announcement(&state.engine_host, pid, &bound("file:a", Some(1))));
            let v = applied_binding_of(&state);
            assert_eq!(v["run"], "file:a");
            assert_eq!(v["settled"], false);
            // A third pick is written before the second is answered.
            write_frame_to_chatbot(&state, &rebind_to("file:a")).unwrap();
            assert!(record_bound_announcement(&state.engine_host, pid, &bound("set:vault", Some(2))));
            let v = applied_binding_of(&state);
            assert_eq!(v["run"], "set:vault");
            assert_eq!(v["settled"], false, "request 3 is still out");
            // An unsolicited announcement settles nothing either.
            assert!(record_bound_announcement(&state.engine_host, pid, &bound("set:vault", None)));
            assert_eq!(applied_binding_of(&state)["settled"], false);
            assert!(record_bound_announcement(&state.engine_host, pid, &bound("file:a", Some(3))));
            let v = applied_binding_of(&state);
            assert_eq!(v["run"], "file:a");
            assert_eq!(v["settled"], true);
            // The numbers on the wire follow the write order.
            std::thread::sleep(std::time::Duration::from_millis(100));
            let wire = std::fs::read_to_string(&out).unwrap();
            let reqs: Vec<Option<u64>> = wire.lines()
                .map(|l| serde_json::from_str::<serde_json::Value>(l).unwrap())
                .map(|f| f.get("req").and_then(|r| r.as_u64()))
                .collect();
            assert_eq!(reqs, vec![Some(1), Some(2), None, Some(3)]);
        });
    }

    #[test]
    fn a_failed_write_does_not_raise_the_watermark() {
        use std::process::{Command, Stdio};
        with_home_dir(|home| {
            let state = AppState::default();
            let out = home.join("wire.jsonl");
            let pid = register_stdin_child(&state, &out);
            write_frame_to_chatbot(&state, &rebind_to("set:vault")).unwrap();
            assert!(record_bound_announcement(&state.engine_host, pid, &bound("set:vault", Some(1))));
            assert_eq!(applied_binding_of(&state)["settled"], true);
            // Swap in a stdin whose reader is gone: the next write fails.
            let mut dead = Command::new("sh").arg("-c").arg("exit 0")
                .stdin(Stdio::piped()).spawn().unwrap();
            let dead_stdin = dead.stdin.take().unwrap();
            dead.wait().unwrap();
            {
                let mut g = state.engine_host.lock().unwrap();
                g.as_mut().unwrap().stdin = dead_stdin;
            }
            assert!(write_frame_to_chatbot(&state, &rebind_to("file:a")).is_err());
            let g = state.engine_host.lock().unwrap();
            let h = g.as_ref().unwrap();
            assert_eq!(h.sent_req, 1, "nothing was sent, nothing to answer");
            assert_eq!(applied_binding_view(true, h.applied.as_ref(), h.sent_req)["settled"], true);
        });
    }

    #[test]
    fn a_replaced_hosts_reader_cannot_publish_over_its_replacement() {
        with_home_dir(|home| {
            let state = AppState::default();
            let old_pid = register_stdin_child(&state, &home.join("a.jsonl"));
            let new_pid = register_stdin_child(&state, &home.join("b.jsonl"));
            assert_ne!(old_pid, new_pid);
            // The replacement starts with its own, empty counters.
            assert_eq!(applied_binding_of(&state)["announced"], false);
            // The old host's late line (even with a high req) is dropped.
            assert!(!record_bound_announcement(&state.engine_host, old_pid, &bound("file:old", Some(9))));
            assert_eq!(applied_binding_of(&state)["announced"], false);
            write_frame_to_chatbot(&state, &rebind_to("set:vault")).unwrap();
            assert!(record_bound_announcement(&state.engine_host, new_pid, &bound("set:vault", Some(1))));
            let v = applied_binding_of(&state);
            assert_eq!(v["run"], "set:vault");
            assert_eq!(v["settled"], true);
            // With no host installed at all, nothing is recorded.
            *state.engine_host.lock().unwrap() = None;
            assert!(!record_bound_announcement(&state.engine_host, new_pid, &bound("set:vault", Some(2))));
        });
    }

    #[test]
    fn an_older_ack_cannot_lower_the_watermark() {
        let slot = Mutex::new(None::<EngineHost>);
        assert!(!record_bound_announcement(&slot, 1, &bound("x", Some(1))));
        let a = ab(Some("set:vault"), 5);
        assert_eq!(applied_binding_view(true, Some(&a), 5)["settled"], true);
        assert_eq!(applied_binding_view(true, Some(&a), 6)["settled"], false);
    }

    /// Spawn a REAL child that copies its stdin to `out`, and register
    /// it as the live engine host. Returns the child's pid. This is the
    /// realest host stand-in a unit test can hold: a live process on
    /// the other end of the exact stdin pipe the frame writers use.
    fn register_stdin_child(state: &AppState, out: &std::path::Path) -> u32 {
        use std::process::{Command, Stdio};
        let child = Command::new("sh")
            .arg("-c")
            .arg(format!("exec cat > '{}'", out.display()))
            .stdin(Stdio::piped())
            .spawn()
            .expect("spawn cat child");
        let pid = child.id();
        let mut child = child;
        let stdin = child.stdin.take().expect("child stdin");
        // Reap on exit so the test process never leaks a zombie.
        std::thread::spawn(move || {
            let _ = child.wait();
        });
        *state.engine_host.lock().unwrap() = Some(EngineHost::new(pid, stdin));
        pid
    }

    fn hosted_run(run_id: &str, host_pid: u32) -> ActiveRun {
        ActiveRun {
            run_id: run_id.to_string(),
            host_pid: Some(host_pid),
            mode: "local".to_string(),
            terminal_override: None,
            involuntary: false,
        }
    }

    #[test]
    fn chat_stop_is_a_frame_the_host_and_its_jobs_survive() {
        // #1177's contract, at the process boundary: Stop writes ONE
        // chat_cancel frame down the real stdin pipe — the host process
        // stays alive (it hosts every pipeline job) and the registered
        // hosted runs are untouched. The pre-frame Stop SIGKILLed this
        // pid, orphaning both jobs. (Generation actually stopping is
        // proven end-to-end on the Python side:
        // test_host_cancel_rebind.py drives the real CancelToken →
        // CancellationManager → provider-poll chain.)
        let tmp = tempfile::tempdir().unwrap();
        let out = tmp.path().join("frames.jsonl");
        let state = AppState::default();
        let pid = register_stdin_child(&state, &out);
        std::thread::sleep(std::time::Duration::from_millis(80));
        assert!(is_pid_alive(pid), "host stand-in should be alive");

        // Two hosted jobs live on this host + a streaming turn.
        {
            let mut g = state.active_runs.lock().unwrap();
            g.insert("j1".into(), hosted_run("j1", pid));
            g.insert("j2".into(), hosted_run("j2", pid));
        }
        *state.chatbot_active_turn.lock().unwrap() = Some(41);

        assert!(send_chat_cancel(&state), "a turn was streaming");

        // The frame reached the pipe (the child copies stdin to `out`).
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        let mut written = String::new();
        while std::time::Instant::now() < deadline {
            written = std::fs::read_to_string(&out).unwrap_or_default();
            if written.contains('\n') {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        let frame: serde_json::Value =
            serde_json::from_str(written.lines().next().expect("one frame line"))
                .expect("frame is JSON");
        assert_eq!(frame["kind"], "chat_cancel");
        assert_eq!(frame["turn_id"], 41);

        // THE point: the host process survives Stop...
        assert!(
            is_pid_alive(pid),
            "chat Stop must never kill the engine host — it hosts every job"
        );
        // ...and both hosted jobs are exactly as registered.
        {
            let g = state.active_runs.lock().unwrap();
            assert_eq!(g.len(), 2);
            assert!(g.contains_key("j1") && g.contains_key("j2"));
            assert!(g.values().all(|a| a.terminal_override.is_none()));
        }
        // The streaming-turn slot is consumed: a second Stop is a no-op.
        assert!(state.chatbot_active_turn.lock().unwrap().is_none());
        assert!(!send_chat_cancel(&state), "no turn left to stop");

        // Cleanup: drop the handle (closes stdin → child exits).
        *state.engine_host.lock().unwrap() = None;
    }

    #[test]
    fn send_chat_cancel_noop_when_no_turn_streaming() {
        let state = AppState::default();
        assert!(
            !send_chat_cancel(&state),
            "no streaming turn → Stop reports nothing was running"
        );
    }

    #[test]
    fn source_switch_rebind_is_a_frame_the_host_survives() {
        // The other half of #1177 at the process boundary: a source
        // switch resolves the selection into ONE rebind frame written
        // down the live stdin — never a respawn. The host process (and
        // its registered hosted run) survive the switch.
        with_home_dir(|home| {
            make_file_source(
                home,
                "2026-05-16T03-14-54Z-xttq",
                "/data/beta.txt",
                "ingestion-full",
                "file-beta.txt",
            );
            let tmp = tempfile::tempdir().unwrap();
            let out = tmp.path().join("frames.jsonl");
            let state = AppState::default();
            let pid = register_stdin_child(&state, &out);
            std::thread::sleep(std::time::Duration::from_millis(80));
            {
                let mut g = state.active_runs.lock().unwrap();
                g.insert("j1".into(), hosted_run("j1", pid));
            }

            // The user's explicit pick resolves into the frame.
            *state.chatbot_selected_run.lock().unwrap() =
                Some("file:file-beta.txt".into());
            let frame = corpus_rebind_frame(&state);
            assert_eq!(frame["kind"], "rebind");
            assert_eq!(frame["run_id"], "file:file-beta.txt");
            assert_eq!(frame["selection"], "user");
            assert!(frame["store_path"].as_str().unwrap().ends_with("vectors.db"));
            write_frame_to_chatbot(&state, &frame).expect("frame write");

            let deadline =
                std::time::Instant::now() + std::time::Duration::from_secs(5);
            let mut written = String::new();
            while std::time::Instant::now() < deadline {
                written = std::fs::read_to_string(&out).unwrap_or_default();
                if written.contains('\n') {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
            let sent: serde_json::Value =
                serde_json::from_str(written.lines().next().expect("frame line"))
                    .expect("frame is JSON");
            assert_eq!(sent["kind"], "rebind");
            assert_eq!(sent["run_id"], "file:file-beta.txt");

            // The host and its hosted job survive the switch.
            assert!(
                is_pid_alive(pid),
                "a source switch must never kill the engine host"
            );
            assert!(state.active_runs.lock().unwrap().contains_key("j1"));

            // No qualifying source → the frame is an explicit unbind,
            // still a frame, still no respawn.
            *state.chatbot_selected_run.lock().unwrap() = None;
            std::fs::remove_dir_all(vault_state_root()).unwrap();
            let unbind = corpus_rebind_frame(&state);
            assert_eq!(unbind["kind"], "rebind");
            assert_eq!(unbind["store_path"], "");

            *state.engine_host.lock().unwrap() = None; // closes stdin
        });
    }

    #[test]
    fn store_path_excludes_zero_byte_defect_2() {
        let tmp = tempfile::tempdir().unwrap();
        make_run(tmp.path(), "good", 16);
        make_run(tmp.path(), "inflight", 0);
        assert!(chatbot_store_path(&tmp.path().join("good")).is_some());
        // 0-byte store is in-flight/aborted — never bindable.
        assert!(chatbot_store_path(&tmp.path().join("inflight")).is_none());
        assert!(chatbot_store_path(&tmp.path().join("missing")).is_none());
    }

    #[test]
    fn run_time_key_dir_prefix_then_config_then_none() {
        let tmp = tempfile::tempdir().unwrap();
        let iso = tmp.path().join("2026-05-16T03-14-54Z-xttq");
        std::fs::create_dir_all(&iso).unwrap();
        assert_eq!(
            chatbot_run_time_key(&iso).as_deref(),
            Some("20260516031454")
        );
        // A slug that merely starts with digits is NOT a stamp.
        let legacy = tmp.path().join("99-not-a-stamp");
        std::fs::create_dir_all(&legacy).unwrap();
        std::fs::write(
            legacy.join("config.json"),
            r#"{"created_at":"2026-05-10T01:07:11Z"}"#,
        )
        .unwrap();
        assert_eq!(
            chatbot_run_time_key(&legacy).as_deref(),
            Some("20260510010711")
        );
        let bare = tmp.path().join("no-prefix-no-config");
        std::fs::create_dir_all(&bare).unwrap();
        assert!(chatbot_run_time_key(&bare).is_none());
    }

    #[test]
    fn run_time_key_to_rfc3339_is_parseable_utc_or_empty() {
        // #577 Part B: the run-option `created_at` must be a string
        // `new Date()` parses, so the shared dropdown formats it with
        // the same `prettyDateTime` as every other surface.
        assert_eq!(
            run_time_key_to_rfc3339("20260516031454"),
            "2026-05-16T03:14:54Z"
        );
        // Trailing garbage past the 14 digits is ignored (the key is
        // fixed-width); too-short / non-digit yields empty so the
        // caller drops the date line instead of printing a lie.
        assert_eq!(
            run_time_key_to_rfc3339("20260516031454999"),
            "2026-05-16T03:14:54Z"
        );
        assert_eq!(run_time_key_to_rfc3339("2026051603145"), "");
        assert_eq!(run_time_key_to_rfc3339("not-a-key"), "");
        assert_eq!(run_time_key_to_rfc3339(""), "");
    }

    /// Create a vault FILE source: an ingestion run with a non-empty
    /// store and a `job_type`/`inputs` config, plus the vault `file-*`
    /// dir + its `.source.json` marker that makes it a current member.
    /// This is the fixture `enumerate_chatbot_files` (and thus the
    /// binding list) needs — the source list is sets+files, not runs.
    fn make_file_source(
        home: &Path,
        run_name: &str,
        source_path: &str,
        job_type: &str,
        file_key: &str,
    ) {
        let jobs = home.join(".basevault").join("jobs");
        make_run(&jobs.join(job_type), run_name, 16);
        write_config_json(
            &jobs,
            run_name,
            serde_json::json!({ "job_type": job_type, "inputs": [source_path] }),
        );
        let vault_dir = vault_state_root().join(file_key);
        std::fs::create_dir_all(&vault_dir).unwrap();
        std::fs::write(
            vault_dir.join(".source.json"),
            serde_json::json!({ "source_path": source_path }).to_string(),
        )
        .unwrap();
    }

    #[test]
    fn runs_left_in_the_old_logs_folder_are_never_chat_sources() {
        // Clean sheet: a corpus a release before the single vault left in
        // the flat logs/ folder is neither listed nor bindable, even when
        // it is the only corpus on disk and even when it was the pick.
        with_home_dir(|home| {
            let old = home.join(".basevault/logs");
            make_run(&old, "2026-05-16T01-14-42Z-aaaa", 16);
            std::fs::write(
                old.join("2026-05-16T01-14-42Z-aaaa").join("config.json"),
                r#"{"agent": "app", "job_type": "ingestion-full", "inputs": ["/data/pepys-diary.txt"]}"#,
            )
            .unwrap();
            assert!(enumerate_chatbot_sources()
                .iter()
                .all(|r| r.run_id.starts_with("set:")));
            assert!(chatbot_run_store("2026-05-16T01-14-42Z-aaaa").is_none());
            let state = AppState::default();
            *state.chatbot_selected_run.lock().unwrap() =
                Some("2026-05-16T01-14-42Z-aaaa".into());
            assert!(resolve_chatbot_binding(&state)
                .map(|(_, run, _)| run != "2026-05-16T01-14-42Z-aaaa")
                .unwrap_or(true));
        });
    }

    #[test]
    fn resolve_binding_user_pick_then_stale_fallback_to_default() {
        with_home_dir(|home| {
            // Two vault files, each backed by a full-ingest run + store,
            // and the vault's store they were propagated into.
            make_file_source(
                home,
                "2026-05-16T01-14-42Z-f66s",
                "/data/alpha.txt",
                "ingestion-full",
                "file-alpha.txt",
            );
            make_file_source(
                home,
                "2026-05-16T03-14-54Z-xttq",
                "/data/beta.txt",
                "ingestion-full",
                "file-beta.txt",
            );
            make_vault_store(home);
            let state = AppState::default();

            // No pick → the vault, source "default".
            let (_, run, src) = resolve_chatbot_binding(&state).unwrap();
            assert_eq!(run, "set:vault");
            assert_eq!(src, "default");

            // Explicit pick honoured even though it's the older file.
            *state.chatbot_selected_run.lock().unwrap() =
                Some("file:file-alpha.txt".into());
            let (_, run, src) = resolve_chatbot_binding(&state).unwrap();
            assert_eq!(run, "file:file-alpha.txt");
            assert_eq!(src, "user");

            // Stale pick (source gone) → silently degrade to the default,
            // never bind nothing / a vanished store.
            *state.chatbot_selected_run.lock().unwrap() =
                Some("file:file-deleted.txt".into());
            let (_, run, src) = resolve_chatbot_binding(&state).unwrap();
            assert_eq!(run, "set:vault");
            assert_eq!(src, "default");
        });
    }

    /// Regression: a store still on disk but whose vault file was
    /// DELETED (no `file-*` dir / `.source.json`) is NOT a current
    /// source, so a pick referencing it must stop binding too, not
    /// just stop displaying. Pre-fix `resolve_chatbot_binding` only
    /// checked the store-on-disk — so a sidecar respawn kept binding a
    /// store the selector no longer showed. Membership in the vault dir
    /// set IS the existence test; both functions anchor on the same list.
    #[test]
    fn resolve_binding_deleted_file_pick_falls_through_to_default() {
        with_home_dir(|home| {
            let jobs = home.join(".basevault").join("jobs");
            // A live vault file (present in the source list).
            make_file_source(
                home,
                "2026-05-16T05-00-00Z-live",
                "/data/live.txt",
                "ingestion-full",
                "file-live.txt",
            );
            make_vault_store(home);
            // An ingestion run whose store is still on disk but whose
            // vault file has been deleted — no `file-*` dir / marker.
            make_run(&jobs.join("ingestion-full"), "2026-05-16T06-00-00Z-gone", 16);
            write_config_json(
                &jobs,
                "2026-05-16T06-00-00Z-gone",
                serde_json::json!({
                    "job_type": "ingestion-full",
                    "inputs": ["/data/gone.txt"],
                }),
            );
            let state = AppState::default();

            // Sanity: the gone run's store IS on disk (a bare
            // store-exists check would wrongly honour it).
            assert!(chatbot_store_path(&jobs.join("ingestion-full").join("2026-05-16T06-00-00Z-gone")).is_some());

            // But it's absent from the source list (no vault member).
            let rows = enumerate_chatbot_sources();
            assert!(!rows.iter().any(|r| r.run_id == "file:file-gone.txt"));
            assert!(!rows.iter().any(|r| r.label == "gone.txt"));

            // Pick the deleted file. Its store is still on disk, but the
            // file is no longer a vault member — degrade to default.
            *state.chatbot_selected_run.lock().unwrap() =
                Some("file:file-gone.txt".into());
            let (_, run, src) = resolve_chatbot_binding(&state).unwrap();
            assert_ne!(run, "file:file-gone.txt"); // did NOT bind deleted file
            assert_eq!(src, "default");
            // The default = first row of the list = whichever row the
            // dropdown highlights as bound. UI and binding agree.
            assert_eq!(run, rows[0].run_id);
            assert_eq!(run, "set:vault");
        });
    }

    #[test]
    fn completion_push_maps_run_to_source_token_or_skips() {
        with_home_dir(|home| {
            let jobs = home.join(".basevault").join("jobs");
            // One vault file with BOTH a fast and a full ingest run. The
            // file source presents the FULL run's store (rank full > fast).
            make_file_source(
                home,
                "2026-05-16T01-00-00Z-fast",
                "/data/x.txt",
                "ingestion-fast",
                "file-x.txt",
            );
            make_file_source(
                home,
                "2026-05-16T02-00-00Z-full",
                "/data/x.txt",
                "ingestion-full",
                "file-x.txt",
            );

            // The full run backs the visible `file:` row → auto-push
            // speaks that token, never the raw run id.
            assert_eq!(
                source_token_for_completed_run("2026-05-16T02-00-00Z-full"),
                Some((
                    "file:file-x.txt".to_string(),
                    jobs.join("ingestion-full").join("2026-05-16T02-00-00Z-full")
                        .join("stages")
                        .join(stage_layout::EMBEDDINGS)
                        .join("vectors.db")
                        .to_string_lossy()
                        .into_owned(),
                ))
            );
            // The fast run is superseded — its store backs no visible
            // row, so the push is skipped (no invisible-run binding).
            assert_eq!(
                source_token_for_completed_run("2026-05-16T01-00-00Z-fast"),
                None
            );

            // A run whose vault file was deleted (store on disk, no
            // `file-*` dir) → no source row → skip.
            make_run(&jobs.join("ingestion-full"), "2026-05-16T03-00-00Z-gone", 16);
            write_config_json(
                &jobs,
                "2026-05-16T03-00-00Z-gone",
                serde_json::json!({
                    "job_type": "ingestion-full",
                    "inputs": ["/data/gone.txt"],
                }),
            );
            assert_eq!(
                source_token_for_completed_run("2026-05-16T03-00-00Z-gone"),
                None
            );

            // An empty-store run (aborted before embeddings) → skip.
            make_run(&jobs.join("ingestion-full"), "2026-05-16T04-00-00Z-empty", 0);
            assert_eq!(
                source_token_for_completed_run("2026-05-16T04-00-00Z-empty"),
                None
            );
        });
    }
}
