use crate::*;

/// Run the local-mode setup verifier.
///
/// Setup is detect-only: the script never installs, pulls, or runs
/// brew. It verifies the selected local backend's precondition (MLX
/// model downloaded, or Ollama daemon up + model present) and emits a
/// structured diagnostic on failure. `mode` is accepted for caller
/// back-compat but no longer changes behavior.
#[tauri::command]
pub(crate) async fn setup_local(app: tauri::AppHandle, mode: Option<String>) -> Result<(), String> {
    let args: Vec<String> = match mode.as_deref() {
        Some("verify") => vec!["--verify-only".into()],
        _ => vec![],
    };
    stream_python_progress(&app, "engine.setup_local", args, "setup-progress", "setup_local").await
}

/// `~/.basevault/models/<repo-id>` — on-disk home for a downloaded MLX
/// model snapshot. Mirrors `llm.mlx_model_dir` (Python is the source of
/// truth for the convention); keep the two joins in sync.
pub(crate) fn mlx_model_dir(model_id: &str) -> PathBuf {
    state_root().join("models").join(model_id)
}

/// The bundled MLX model id when the user hasn't overridden it. Mirrors
/// `engine.models.DEFAULT_MLX_MODEL`; keep in sync.
pub(crate) const DEFAULT_MLX_MODEL: &str = "mlx-community/Qwen3.5-9B-4bit";

/// The model's MTP speculative drafter, downloaded alongside it. Mirrors
/// `engine.models.DEFAULT_MLX_DRAFTER`; keep in sync. Deleting the model
/// also deletes this (the drafter is useless without its target).
pub(crate) const DEFAULT_MLX_DRAFTER: &str = "mlx-community/Qwen3.5-9B-MTP-4bit";

/// RAM-tiered local model catalog: (model id, label, min RAM GB, drafter).
/// Mirrors `engine.models.LOCAL_MODEL_TIERS`; keep the two in sync. The
/// auto-pick takes the highest tier the machine's unified memory allows;
/// the Settings selector disables tiers the machine can't hold.
pub(crate) const LOCAL_MODEL_TIERS: [(&str, &str, u64, &str); 4] = [
    ("mlx-community/gemma-4-e4b-it-4bit", "Gemma 4 E4B — smallest, fastest", 0,
     "mlx-community/gemma-4-E4B-it-assistant-bf16"),
    ("mlx-community/Qwen3.5-9B-4bit", "Qwen3.5 9B — balanced (default)", 16,
     DEFAULT_MLX_DRAFTER),
    ("mlx-community/gemma-4-26b-a4b-it-4bit", "Gemma 4 26B-A4B — high quality", 24,
     "mlx-community/gemma-4-26B-A4B-it-assistant-bf16"),
    ("mlx-community/Qwen3.6-35B-A3B-4bit", "Qwen3.6 35B-A3B — highest quality, fast decode", 32,
     "mlx-community/Qwen3.6-35B-A3B-MTP-4bit"),
];

/// Unified memory in GB (sysctl hw.memsize).
pub(crate) fn machine_ram_gb() -> u64 {
    std::process::Command::new("sysctl")
        .args(["-n", "hw.memsize"])
        .output()
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .and_then(|s| s.trim().parse::<u64>().ok())
        .map(|b| b / (1024 * 1024 * 1024))
        .unwrap_or(16) // conservative middle tier on read failure
}

/// The highest catalog tier this machine's RAM allows. Mirrors
/// `engine.models.default_local_mlx_model`.
pub(crate) fn default_local_mlx_model() -> String {
    let ram = machine_ram_gb();
    LOCAL_MODEL_TIERS
        .iter()
        .rev()
        .find(|(_, _, min_ram, _)| ram >= *min_ram)
        .map(|(id, _, _, _)| id.to_string())
        .unwrap_or_else(|| DEFAULT_MLX_MODEL.to_string())
}

/// Drafter repo for a catalog model, if any.
pub(crate) fn drafter_for_model(model: &str) -> Option<&'static str> {
    LOCAL_MODEL_TIERS
        .iter()
        .find(|(id, _, _, _)| *id == model)
        .map(|(_, _, _, drafter)| *drafter)
}

/// Catalog for the Settings model selector: every tier with `enabled`
/// (RAM-gated), `selected` (config override else auto-pick), and
/// `downloaded` state. Cheap enough to poll.
#[tauri::command]
pub(crate) fn local_model_catalog() -> serde_json::Value {
    let ram = machine_ram_gb();
    let selected = configured_mlx_model();
    let models: Vec<serde_json::Value> = LOCAL_MODEL_TIERS
        .iter()
        .map(|(id, label, min_ram, _)| {
            let dir = mlx_model_dir(id);
            let downloaded =
                dir.is_dir() && dir.read_dir().map(|mut d| d.next().is_some()).unwrap_or(false);
            serde_json::json!({
                "id": id,
                "label": label,
                "min_ram_gb": min_ram,
                "enabled": ram >= *min_ram,
                "selected": *id == selected,
                "downloaded": downloaded,
            })
        })
        .collect();
    serde_json::json!({ "ram_gb": ram, "models": models })
}

/// Parse a "MAJOR.MINOR[.PATCH]" macOS version into (major, minor).
#[cfg(target_os = "macos")]
pub(crate) fn parse_macos_version(s: &str) -> Option<(isize, isize)> {
    let mut parts = s.split('.');
    let major = parts.next()?.trim().parse().ok()?;
    let minor = parts.next().unwrap_or("0").trim().parse().ok()?;
    Some((major, minor))
}

/// Whether the bundled MLX can run on this machine. MLX is
/// Apple-Silicon-macOS only and its `libmlx.dylib` is compiled for the
/// bundle's declared minimum macOS (`bundle.macOS.minimumSystemVersion` in
/// tauri.conf.json — the single source of truth shared with the
/// wheel-pinning build step); older macOS lacks the libc++ symbol it
/// references and crashes on `import mlx.core`. Gates the Local mode picker
/// so the user can't select a dead-end.
#[cfg(target_os = "macos")]
pub(crate) fn mlx_os_supported(app: &tauri::AppHandle) -> bool {
    let floor = app
        .config()
        .bundle
        .macos
        .minimum_system_version
        .as_deref()
        .and_then(parse_macos_version);
    // No declared floor (not a bundled build) → don't gate on OS; the
    // model-download check still applies and there's no floor to enforce.
    let Some(floor) = floor else { return true };
    let v = objc2_foundation::NSProcessInfo::processInfo().operatingSystemVersion();
    (v.majorVersion, v.minorVersion) >= floor
}

#[cfg(not(target_os = "macos"))]
pub(crate) fn mlx_os_supported(_app: &tauri::AppHandle) -> bool {
    false
}

/// Configured MLX model id: config.json `local_mlx_model` else default.
pub(crate) fn configured_mlx_model() -> String {
    get_config()
        .get("local_mlx_model")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(default_local_mlx_model)
}

pub(crate) fn dir_size_bytes(p: &std::path::Path) -> u64 {
    let Ok(rd) = std::fs::read_dir(p) else {
        return 0;
    };
    let mut total = 0u64;
    for entry in rd.flatten() {
        let Ok(meta) = entry.metadata() else { continue };
        if meta.is_dir() {
            total += dir_size_bytes(&entry.path());
        } else if meta.is_file() {
            total += meta.len();
        }
    }
    total
}

/// Spawn a bundled-Python script and stream its JSON progress lines to
/// the frontend on `event`. On non-zero exit, emits a structured error
/// on the same channel (so the UI stops spinning) and returns Err with
/// the stderr tail. Shared by every "long Python task with live
/// progress" command (setup verify, model download).
pub(crate) async fn stream_python_progress(
    app: &tauri::AppHandle,
    module: &'static str,
    args: Vec<String>,
    event: &'static str,
    label: &'static str,
) -> Result<(), String> {
    let py_bin = python_bin(app)?;
    let py_root = python_root_dir(app)?;
    info!("{}: started, python={}", label, py_bin);
    let app_clone = app.clone();
    tauri::async_runtime::spawn_blocking(move || {
        use std::io::{BufRead, BufReader};
        use std::process::{Command, Stdio};

        // Launch as a module from the package root so the entrypoint's
        // fully-qualified `from engine.* import …` resolves.
        let mut cmd = Command::new(&py_bin);
        cmd.arg("-m").arg(module).current_dir(&py_root);
        for a in &args {
            cmd.arg(a);
        }
        let mut child = cmd
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| {
                error!("{}: failed to spawn python: {}", label, e);
                format!("Failed to start Python: {}", e)
            })?;

        // Drain stderr on a background thread so a full pipe buffer never
        // deadlocks the stdout reader.
        let stderr_handle = child.stderr.take().map(|stderr| {
            std::thread::spawn(move || {
                let mut buf = String::new();
                BufReader::new(stderr)
                    .lines()
                    .map_while(Result::ok)
                    .for_each(|line| {
                        buf.push_str(&line);
                        buf.push('\n');
                    });
                buf
            })
        });

        if let Some(stdout) = child.stdout.take() {
            for line in BufReader::new(stdout).lines().map_while(Result::ok) {
                info!("{}: {}", label, line);
                app_clone.emit(event, &line).ok();
            }
        }

        let stderr_output = stderr_handle
            .map(|h| h.join().unwrap_or_default())
            .unwrap_or_default();

        let status = child.wait().map_err(|e| e.to_string())?;
        if !status.success() {
            let tail = tail_lines(&stderr_output, 20);
            error!("{}: exit={:?} stderr=<<<{}>>>", label, status.code(), tail);
            // Surface the failure so the UI stops spinning even when the
            // script died before emitting its own structured error
            // (e.g. an import crash from a broken bundled runtime).
            let msg = serde_json::json!({
                "status": "error",
                "step": "launch",
                "message": format!(
                    "{} exited with {:?}\n{}",
                    label, status.code(), tail
                ),
            })
            .to_string();
            app_clone.emit(event, &msg).ok();
            return Err(format!("{} failed (exit {:?})", label, status.code()));
        }

        info!("{}: completed successfully", label);
        Ok::<(), String>(())
    })
    .await
    .map_err(|e| e.to_string())?
}

/// Download the configured (or given) MLX model snapshot from the HF
/// Hub into `~/.basevault/models/<id>/`, streaming progress on
/// `model-download-progress`. User-triggered only — never auto-runs.
#[tauri::command]
pub(crate) async fn download_mlx_model(
    app: tauri::AppHandle,
    model: Option<String>,
) -> Result<(), String> {
    let model = model
        .map(|m| m.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(configured_mlx_model);
    stream_python_progress(
        &app,
        "engine.download_model",
        vec!["--model".into(), model],
        "model-download-progress",
        "download_mlx_model",
    )
    .await
}

/// Status of the configured MLX model: whether it's downloaded and how
/// big it is. Cheap enough for the Settings panel to poll.
#[tauri::command]
pub(crate) fn local_model_status(app: tauri::AppHandle) -> serde_json::Value {
    let model = configured_mlx_model();
    let dir = mlx_model_dir(&model);
    let downloaded = dir.is_dir() && dir.read_dir().map(|mut d| d.next().is_some()).unwrap_or(false);
    serde_json::json!({
        "model": model,
        "downloaded": downloaded,
        "os_supported": mlx_os_supported(&app),
        "path": dir.to_string_lossy(),
        "size_bytes": if downloaded { dir_size_bytes(&dir) } else { 0 },
    })
}

/// Delete a downloaded MLX model snapshot. The UI gates this behind a
/// confirm dialog (multi-GB, accidental deletes are expensive); this
/// command does the filesystem work only.
#[tauri::command]
pub(crate) fn delete_mlx_model(model: Option<String>) -> Result<(), String> {
    let model = model
        .map(|m| m.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(configured_mlx_model);
    let dir = mlx_model_dir(&model);
    if !dir.exists() {
        return Ok(());
    }
    let models_root = state_root().join("models");
    let canonical = dir.canonicalize().map_err(|e| e.to_string())?;
    // Refuse anything that isn't strictly inside the models root —
    // guards a config-supplied id like "../.." from escaping.
    if !canonical.starts_with(models_root.canonicalize().map_err(|e| e.to_string())?) {
        return Err(format!("refusing to delete outside models dir: {:?}", canonical));
    }
    std::fs::remove_dir_all(&canonical).map_err(|e| format!("delete model: {}", e))?;
    // Prune a now-empty org dir (e.g. models/mlx-community/).
    if let Some(parent) = dir.parent() {
        if parent != models_root && parent.read_dir().map(|mut d| d.next().is_none()).unwrap_or(false) {
            let _ = std::fs::remove_dir(parent);
        }
    }
    info!("delete_mlx_model: removed {:?}", canonical);
    // A drafter rides along with its target model: orphaned drafter
    // weights are dead a few hundred MB once the model is gone.
    if let Some(drafter) = drafter_for_model(&model) {
        let ddir = mlx_model_dir(drafter);
        if ddir.exists() {
            let _ = delete_mlx_model(Some(drafter.to_string()));
        }
    }
    Ok(())
}
