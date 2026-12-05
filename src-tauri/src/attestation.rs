use crate::*;

/// Validate a Tinfoil API key through the Python kernel's attested provider.
/// The engine entrypoint constructs the same attested TinfoilAI client that
/// inference uses, then sends a deliberately shape-invalid empty chat request
/// through that pinned client so the auth gate runs without user data.
///
/// `key` is optional: when caller passes a typed key it overrides
/// dotenv for this call (Settings/Wizard pre-save verify of a new key);
/// when empty or omitted we read `TINFOIL_API_KEY` from the user
/// dotenv (re-verify of the on-file key).
#[tauri::command]
pub(crate) async fn verify_tinfoil_key(app: tauri::AppHandle, key: Option<String>) -> Result<(), String> {
    let typed = key.unwrap_or_default().trim().to_string();
    // No typed key → re-verify whatever the run would actually use:
    // user key first, bundled key (#609) as fallback.
    let key = if typed.is_empty() {
        user_tinfoil_key(&app).or_else(bundled_tinfoil_key).unwrap_or_default()
    } else {
        typed
    };
    if key.is_empty() {
        return Err("key is empty".into());
    }
    let py_bin = python_bin(&app)?;
    let py_root = python_root_dir(&app)?;

    let key_clone = key.clone();
    tauri::async_runtime::spawn_blocking(move || -> Result<(), String> {
        info!("verify_tinfoil_key: spawning attested python verify…");
        let mut child = std::process::Command::new(&py_bin)
            .arg("-m")
            .arg("engine.tinfoil_key_check")
            .current_dir(&py_root)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .map_err(|e| format!("spawn python: {}", e))?;
        {
            use std::io::Write;
            let stdin = child
                .stdin
                .as_mut()
                .ok_or_else(|| "open python stdin".to_string())?;
            stdin
                .write_all(key_clone.as_bytes())
                .map_err(|e| format!("write key to python stdin: {}", e))?;
        }
        let _ = child.stdin.take();
        let output = child
            .wait_with_output()
            .map_err(|e| format!("wait for python verify: {}", e))?;

        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr).to_string();
            let stderr_trim = stderr.trim();
            error!("verify_tinfoil_key: failed: {}", stderr_trim);
            let lower = stderr_trim.to_lowercase();
            let summary = if lower.contains("401") || lower.contains("unauthorized") {
                "Invalid API key — check the key at tinfoil.sh and try again.".to_string()
            } else if lower.contains("connection")
                || lower.contains("resolve")
                || lower.contains("timeout")
                || lower.contains("name or service")
            {
                "Couldn't reach Tinfoil — check your network.".to_string()
            } else {
                // Fall back to the script's "ERROR: ..." first line.
                stderr_trim
                    .lines()
                    .next()
                    .unwrap_or(stderr_trim)
                    .trim_start_matches("ERROR: ")
                    .to_string()
            };
            // Ship summary + full sanitized stderr (traceback or
            // multi-line classifier context) separated by a blank line.
            // The frontend splits on the first "\n\n" to render the
            // summary on its own and the rest in a <details> block.
            let sanitized = sanitize_home_paths(stderr_trim);
            let has_trace = sanitized.lines().count() > 1;
            return Err(if has_trace {
                format!("{}\n\n{}", summary, sanitized)
            } else {
                summary
            });
        }

        info!("verify_tinfoil_key: ok");
        Ok(())
    })
    .await
    .map_err(|e| format!("verify task panicked: {}", e))?
}

/// Run remote attestation for the currently-configured TEE provider+model.
/// Returns an `AttestationResult`-shaped JSON object built by
/// `engine.attestation_view` from the kernel provider's attestation output.
///
/// This command is the single entrypoint for sanctioned attestation
/// call sites #1 and #2: the frontend invokes it for #1 (app-startup
/// verify, on mount + after wizard finish — see App.jsx
/// `refreshAttestation`) and #2 (the Settings re-check button). The
/// hourly background re-attest (sanctioned site #3, in `run()`'s
/// setup) reuses this exact path. Attestation runs from exactly these
/// three places and nowhere else; the pipeline / sidecar / inference
/// paths do not attest (per-request attestation is intrinsic to the
/// Tinfoil SDK client they build).
///
/// Reads `tee_provider` + `tee_model` from `~/.basevault/config.json` (the
/// app config). API keys come from the user dotenv via `parse_dotenv`.
/// Spawns Python (matches `verify_tinfoil_key`'s shape) to run the
/// same code path the pipeline uses at inference time.
///
/// The Python script returns a JSON object `{provider, model, ok,
/// fingerprint, error, ts, constituents}`. On any spawn / parse failure
/// we synthesize an `ok: false` result so the UI can render the failure
/// state without crashing.
///
/// `constituents` carries one entry per TEE model the current config routes
/// the pipeline + chat to (resolved by `engine.attestation_view` from the
/// kernel `ExecutionEnv`'s registered specs): each is the per-model
/// attestation result. Top-level `ok` is the AND across constituents. This
/// result is a non-blocking visibility surface — nothing gates cloud mode or
/// chat on it (the real per-connection guarantee lives in the kernel provider).
#[derive(Serialize, Deserialize, Debug, Default, Clone)]
pub(crate) struct EnclaveAttestation {
    host: String,
    #[serde(default)]
    predicate: Option<String>,
    #[serde(default)]
    live_measurement: Option<String>,
    // TDX RTMR2 (the second runtime measurement register); None for SEV-SNP,
    // which has a single measurement.
    #[serde(default)]
    live_measurement2: Option<String>,
    #[serde(default)]
    published_measurement: Option<String>,
    #[serde(default)]
    published_measurement2: Option<String>,
    #[serde(default)]
    tls_key_fp: Option<String>,
    #[serde(default)]
    hpke_key: Option<String>,
    #[serde(default)]
    raw_quote_b64gz: Option<String>,
    #[serde(default)]
    raw_quote_hex: Option<String>,
    #[serde(default)]
    release_repo: Option<String>,
    #[serde(default)]
    release_tag: Option<String>,
    #[serde(default)]
    live_url: Option<String>,
    #[serde(default)]
    release_url: Option<String>,
    #[serde(default)]
    r#match: bool,
    #[serde(default)]
    error: Option<String>,
}

#[derive(Serialize, Deserialize, Debug, Default, Clone)]
pub(crate) struct ConstituentAttestation {
    provider: String,
    model: String,
    ok: bool,
    fingerprint: Option<String>,
    error: Option<String>,
    ts: f64,
    // Recoverable TUF-race blip vs a real verification failure — see
    // attestation.AttestationResult.transient. Drives the soft
    // "re-checking…" UI state instead of the red failure banner.
    #[serde(default)]
    transient: bool,
    // Forensic context for failure paths — None on success. Trace is
    // a sanitized Python stack from the SDK construct / auth probe;
    // doc_steps is the per-step status snapshot when the SDK gate
    // failed without raising (security_verified=False). Both flow
    // through to the UI's <details> traceback block.
    #[serde(default)]
    traceback: Option<String>,
    #[serde(default)]
    doc_steps: Option<serde_json::Value>,
    #[serde(default)]
    deployment_tag: Option<String>,
    #[serde(default)]
    model_repo: Option<String>,
    #[serde(default)]
    enclaves: Vec<EnclaveAttestation>,
    // Pipeline role(s) this model serves (extract / patterns /
    // embeddings / …), from the active per-stage routing. Empty for a
    // registered-but-unused backend. Drives the health view's role
    // label so a model name reads meaningfully.
    #[serde(default)]
    roles: Vec<String>,
    // Failure kind: "enclave_down" / "attestation_mismatch" /
    // "router_down" / "auth". None when ok. Lets the UI tell apart
    // causes with different remedies.
    #[serde(default)]
    failure_class: Option<String>,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub(crate) struct AttestationResult {
    pub(crate) provider: String,
    pub(crate) model: String,
    pub(crate) ok: bool,
    fingerprint: Option<String>,
    error: Option<String>,
    ts: f64,
    // True only for the recoverable sigstore TUF symlink-race class
    // (retry budget exhausted). The UI renders this soft + auto-
    // rechecks; ``ok`` is still false so gating is unchanged.
    #[serde(default)]
    transient: bool,
    // Top-level forensic mirrors of the first-failed constituent's
    // fields. Per-constituent values still ride on `constituents[]`
    // for batches; the UI prefers the top-level pair so it has one
    // failure to surface without picking through the vec.
    #[serde(default)]
    traceback: Option<String>,
    #[serde(default)]
    doc_steps: Option<serde_json::Value>,
    #[serde(default)]
    constituents: Vec<ConstituentAttestation>,
    // Router enclave (same across constituents in one verify).
    #[serde(default)]
    router: Option<EnclaveAttestation>,
    // Top-level per-model fields populated only for single-constituent
    // results. Multi-constituent results (more than one registered
    // model) leave these None — UI iterates constituents.
    #[serde(default)]
    deployment_tag: Option<String>,
    #[serde(default)]
    model_repo: Option<String>,
    #[serde(default)]
    enclaves: Vec<EnclaveAttestation>,
    // Top-level mirror of the first-failed constituent's failure class
    // for the summary banner. Per-constituent classes still ride on
    // `constituents[]` for the health view.
    #[serde(default)]
    failure_class: Option<String>,
}

/// The one switch for the standalone attestation check, off until Tinfoil's
/// attestation v3 migration is complete (the published measurements the
/// check downloads are gone, so every check fails). While off: no attestation
/// job starts (launch, Wizard, Recheck, hourly), the UI hides the indicator,
/// and earlier records stay on disk but out of the Jobs list. Tinfoil's own
/// per-connection verification of every call is unaffected. `true` restores
/// all of it.
pub(crate) const ATTESTATION_ENABLED: bool = false;

// #1064: attestation runs on the ONE host process (the engine host), not a
// fresh python spawn per verify — `verify_attestation` sends an `attest` frame
// and awaits the correlated `attestation_result` the sidecar reader thread
// resolves here. Verifies are serial in practice (startup / hourly / modal);
// the id keeps any concurrent ones from being confused.
pub(crate) static ATTEST_SEQ: AtomicU64 = AtomicU64::new(1);
#[allow(clippy::type_complexity)]
pub(crate) static ATTEST_PENDING: OnceLock<
    Mutex<std::collections::HashMap<u64, std::sync::mpsc::Sender<serde_json::Value>>>,
> = OnceLock::new();
pub(crate) fn attest_pending(
) -> &'static Mutex<std::collections::HashMap<u64, std::sync::mpsc::Sender<serde_json::Value>>> {
    ATTEST_PENDING.get_or_init(|| Mutex::new(std::collections::HashMap::new()))
}

/// A fail-closed `AttestationResult` for the case where the HOST could not run
/// the verify (unavailable / send failed / exited / timed out). `ok=false` so
/// gating stays closed. The enclave-pin verify itself is unchanged — this only
/// covers the transport of the request to the in-process verifier.
///
/// `transient` distinguishes a *not-ready host* (the cold-start race where the
/// launch verify beats the sidecar coming up: unavailable / send-failed /
/// "exited before attestation completed") from a *durable* host problem (a
/// genuine 120s stall, a malformed result, a panic). The UI renders a
/// transient result as the soft ⏳ "verifying… (retrying)" state and auto-
/// rechecks, so a cold-start blip never flashes the hard-red badge; a durable
/// one still shows red (fail-closed visibility intact). Attestation itself is
/// not in question either way — this is purely how the verify reached the host.
pub(crate) fn attest_host_failure(
    provider: &str,
    model: &str,
    error: &str,
    transient: bool,
) -> AttestationResult {
    error!("verify_attestation: {}", error);
    AttestationResult {
        provider: provider.to_string(),
        model: model.to_string(),
        ok: false,
        fingerprint: None,
        error: Some(error.to_string()),
        ts: 0.0,
        transient,
        traceback: None,
        doc_steps: None,
        constituents: Vec::new(),
        router: None,
        deployment_tag: None,
        model_repo: None,
        enclaves: Vec::new(),
        failure_class: Some("router_down".to_string()),
    }
}

#[tauri::command]
pub(crate) async fn verify_attestation(
    app: tauri::AppHandle,
    provider: Option<String>,
    model: Option<String>,
    api_key: Option<String>,
) -> Result<AttestationResult, String> {
    // #1064: run the attestation on the ONE host process (the engine host)
    // rather than spawning a fresh python per verify (the human: "no random
    // processes"). This also lands the per-verify job record in `jobs/` (the
    // host has the app env), so each verify shows in the jobs list. Fail-closed
    // is preserved end to end: any host-unavailable / send / timeout / parse
    // failure returns an `ok:false` result — verify never silently passes. The
    // enclave-pin verification (`attest_tinfoil_pipeline`) is byte-unchanged.
    //
    // `api_key` is unused: the three sanctioned callsites invoke with no args
    // (App.jsx resolves nothing), and the host uses its own configured/bundled
    // key. Kept in the signature so the command contract is unchanged.
    let _ = api_key;
    if !ATTESTATION_ENABLED {
        return Err("attestation is turned off".to_string());
    }

    // Provider + model resolution: explicit args win; else config.json (the
    // persisted truth the next run will use).
    let cfg = read_config_json();
    let provider = provider
        .filter(|s| !s.trim().is_empty())
        .or_else(|| cfg.get("tee_provider").and_then(|v| v.as_str()).map(|s| s.to_string()))
        .unwrap_or_else(|| "tinfoil".to_string());
    let model = model
        .filter(|s| !s.trim().is_empty())
        .or_else(|| cfg.get("tee_model").and_then(|v| v.as_str()).map(|s| s.to_string()))
        .unwrap_or_else(|| "gpt-oss-120b".to_string());

    // Ensure the host is alive (spawned the way the chat surface spawns it when
    // none), then send a correlated attest frame.
    let state = app.state::<AppState>();
    if let Err(e) = ensure_engine_host_alive(&app, state.inner()) {
        // Not-ready host (spawn/ensure failed at launch) → transient: the
        // cold-start race, not a durable failure. UI shows ⏳ + auto-rechecks.
        return Ok(attest_host_failure(&provider, &model, &format!("host unavailable: {}", e), true));
    }
    let attest_id = ATTEST_SEQ.fetch_add(1, Ordering::SeqCst);
    let (tx, rx) = std::sync::mpsc::channel::<serde_json::Value>();
    attest_pending().lock().unwrap().insert(attest_id, tx);
    let frame = serde_json::json!({
        "kind": "attest", "attest_id": attest_id, "provider": provider, "model": model,
    });
    info!("verify_attestation: dispatch to host (id={} provider={} model={})", attest_id, provider, model);
    if let Err(e) = write_frame_to_chatbot(state.inner(), &frame) {
        attest_pending().lock().unwrap().remove(&attest_id);
        // Pipe to the host broke before the frame landed → not-ready host,
        // transient (same cold-start race family as "host unavailable").
        return Ok(attest_host_failure(&provider, &model, &format!("host send failed: {}", e), true));
    }

    let provider2 = provider.clone();
    let model2 = model.clone();
    tauri::async_runtime::spawn_blocking(move || -> Result<AttestationResult, String> {
        // Attestation does network I/O (sigstore/TUF + enclave fetch) — allow a
        // generous window; on timeout fail closed and drop the pending slot so
        // a late result can't resolve a stale channel.
        let value = match rx.recv_timeout(std::time::Duration::from_secs(120)) {
            Ok(v) => v,
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                attest_pending().lock().unwrap().remove(&attest_id);
                // A full 120s stall is NOT the cold-start race — durable, so
                // it surfaces red rather than an endlessly-⏳ soft state.
                return Ok(attest_host_failure(&provider2, &model2, "attestation timed out on host", false));
            }
            // The host died mid-attest: its reader thread drains ATTEST_PENDING
            // on EOF, dropping our sender → this resolves at once, so a sidecar
            // crash fast-fails instead of eating the full 120s window.
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                // The logged cold-start flake: the host's reader hit EOF (a
                // fresh/replaced sidecar) before answering the launch verify.
                // Transient → ⏳ + auto-recheck; the next verify (host up) is green.
                return Ok(attest_host_failure(&provider2, &model2, "host exited before attestation completed", true));
            }
        };
        // Fail closed STRUCTURALLY: a malformed result maps to an ok:false
        // result here (not an Err the callers must each remember to treat as
        // not-verified) — the attestation path never fails open on this exit.
        let result: AttestationResult = match serde_json::from_value(value.clone()) {
            Ok(r) => r,
            Err(e) => {
                // Malformed result: the host DID answer but the payload is
                // garbage — a durable protocol break, not the cold-start race.
                return Ok(attest_host_failure(
                    &provider2,
                    &model2,
                    &format!("parse host attestation result as JSON: {} (value={})", e, value),
                    false,
                ))
            }
        };
        if result.ok {
            info!("verify_attestation: ok provider={} model={} fp={:?}", result.provider, result.model, result.fingerprint);
        } else {
            info!("verify_attestation: failed provider={} model={} error={:?}", result.provider, result.model, result.error);
        }
        Ok(result)
    })
    .await
    // A JoinError (the blocking task panicked) is also fail-closed: an ok:false
    // result, never a bubbled Err — no exit of this command fails open.
    .unwrap_or_else(|e| {
        // An internal panic is a bug, not the cold-start race → durable/red.
        Ok(attest_host_failure(&provider, &model, &format!("verify task panicked: {}", e), false))
    })
}

/// Reveal the attestation records directory
/// (`~/.basevault/jobs/attestation/`) in Finder. Powers the "View
/// attestation records" button in the AttestationPanel — power users can
/// browse the per-run pretty-JSON records, audit fingerprints, replay
/// timing, etc.
///
/// As of #1064 each verification writes one `<id>.json` here (the former
/// single append-only `attestations.jsonl` is retired — nothing wrote it).
/// `open` on a directory yields a Finder window rather than a text view;
/// `create_dir_all` ensures the dir exists so the button is never a dud on
/// a fresh install before the first attestation has been recorded.
/// The attestation records dir (`jobs/attestation/`), created if absent so a
/// caller never errors on a fresh install before the first attestation has
/// been recorded. Factored out so the empty-dir guarantee is unit-testable
/// without spawning a Finder window.
pub(crate) fn attestation_records_dir() -> PathBuf {
    let dir = jobs_root().join("attestation");
    let _ = std::fs::create_dir_all(&dir);
    dir
}

#[tauri::command]
pub(crate) fn open_attestation_log() -> Result<(), String> {
    let dir = attestation_records_dir();
    info!("open_attestation_records: {}", dir.display());
    std::process::Command::new("open")
        .arg(&dir)
        .spawn()
        .map(|_| ())
        .map_err(|e| format!("spawn open: {}", e))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::*;

    #[test]
    fn attest_host_failure_classifies_not_ready_as_transient() {
        // The cold-start race family (host not up yet) is transient → the UI
        // shows ⏳ + auto-rechecks instead of flashing hard red. A durable host
        // problem stays non-transient → red (fail-closed visibility intact).
        // Both are always ok:false — fail-closed is unchanged either way.
        let transient = attest_host_failure(
            "tinfoil",
            "gpt-oss-120b",
            "host exited before attestation completed",
            true,
        );
        assert!(!transient.ok, "host failure is always fail-closed");
        assert!(transient.transient, "not-ready host must be transient");

        let durable = attest_host_failure(
            "tinfoil",
            "gpt-oss-120b",
            "attestation timed out on host",
            false,
        );
        assert!(!durable.ok, "host failure is always fail-closed");
        assert!(
            !durable.transient,
            "a durable host problem must stay non-transient (red)"
        );
    }

    #[test]
    fn attestation_records_dir_created_when_missing() {
        // The "View attestation records" button must not be a dud before the
        // first attestation writes — the dir is created on demand.
        with_home_dir(|home| {
            let dir = attestation_records_dir();
            assert!(dir.is_dir(), "attestation records dir should be created");
            assert_eq!(dir, home.join(".basevault").join("jobs").join("attestation"));
        });
    }
}
