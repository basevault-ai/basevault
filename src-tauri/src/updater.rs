use crate::*;

#[derive(Serialize)]
pub(crate) struct UpdateInfo {
    current_version: String,
    available_version: String,
    body: Option<String>,
}

/// Stable channel: only stable releases ever land here. RC channel: the
/// newest build of either kind (a later stable supersedes its own rc by
/// semver precedence, which the updater compares natively — no tag-string
/// matching). The release pipeline writes both manifests on a stable cut
/// and only the rc manifest on an rc cut.
pub(crate) const STABLE_MANIFEST_URL: &str = "https://basevault-releases.s3.amazonaws.com/latest.json";
pub(crate) const RC_MANIFEST_URL: &str = "https://basevault-releases.s3.amazonaws.com/latest-rc.json";

pub(crate) fn include_release_candidates() -> bool {
    get_config()
        .get("include_release_candidates")
        .and_then(|v| v.as_bool())
        .unwrap_or(false)
}

/// Updater pointed at the rc or stable manifest per the developer toggle,
/// read fresh on every call so flipping it takes effect without a restart.
/// Both the check and the install paths go through here so they can never
/// resolve different channels for the same action.
pub(crate) fn channel_updater(app: &tauri::AppHandle) -> Result<tauri_plugin_updater::Updater, String> {
    let url = if include_release_candidates() {
        RC_MANIFEST_URL
    } else {
        STABLE_MANIFEST_URL
    };
    let endpoint = tauri::Url::parse(url).map_err(|e| e.to_string())?;
    app.updater_builder()
        .endpoints(vec![endpoint])
        .map_err(|e| e.to_string())?
        .build()
        .map_err(|e| e.to_string())
}

/// Probe the updater endpoint. Returns `Some(UpdateInfo)` if the remote
/// version is newer than the running build, `None` if up-to-date. Errors
/// surface as `String` so the frontend can show them verbatim.
#[tauri::command]
pub(crate) async fn check_update(app: tauri::AppHandle) -> Result<Option<UpdateInfo>, String> {
    info!("check_update: started");
    let updater = channel_updater(&app).map_err(|e| {
        error!("check_update: updater init failed: {}", e);
        e
    })?;
    match updater.check().await {
        Ok(Some(update)) => {
            info!("check_update: update available: {}", update.version);
            Ok(Some(UpdateInfo {
                current_version: update.current_version.clone(),
                available_version: update.version.clone(),
                body: update.body.clone(),
            }))
        }
        Ok(None) => {
            info!("check_update: no update");
            Ok(None)
        }
        Err(e) => {
            warn!("check_update: failed: {}", e);
            Err(e.to_string())
        }
    }
}

/// Walk up from `current_exe()` looking for the `.app` bundle root on macOS.
/// Returns `Some(/path/to/Foo.app)` for an installed bundle, `None` for a dev
/// binary launched directly (e.g. `target/debug/basevault` from `tauri dev`).
pub(crate) fn macos_app_bundle_path() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    let macos = exe.parent()?;
    if macos.file_name()? != "MacOS" {
        return None;
    }
    let contents = macos.parent()?;
    if contents.file_name()? != "Contents" {
        return None;
    }
    let bundle = contents.parent()?;
    if bundle.extension()? != "app" {
        return None;
    }
    Some(bundle.to_path_buf())
}

/// Download + install the update bundle, then relaunch via `open -n`.
/// The plugin verifies the minisign signature; bad signatures error out
/// before any install happens. Progress is broadcast on `update-progress`:
///   { phase: "download", downloaded, total }   — bytes received so far
///   { phase: "downloaded" }                    — download complete, install starting
///   { phase: "installing" }                    — bundle replacement in progress
///   { phase: "restarting" }                    — about to spawn `open -n`
///
/// We refuse to install when running outside an installed `.app` bundle
/// (e.g. `target/debug/basevault` via `restart.sh` / `tauri dev`). The
/// updater would otherwise log a misleading "install complete" while the
/// running dev binary isn't replaced and `app.restart()` errors with
/// ENOENT against a bundle path it never had.
///
/// Relaunch goes through `/usr/bin/open -n <bundle>` instead of the
/// builtin `app.restart()`. `restart()` re-execs `current_exe()`, but on
/// macOS the path inside the freshly-replaced `.app` may not match the
/// path the running process was launched with (especially when the
/// updater swaps the bundle by `mv`-ing into place). LaunchServices via
/// `open` resolves the bundle through the canonical path and starts a
/// new instance cleanly.
#[tauri::command]
pub(crate) async fn download_and_install_update(app: tauri::AppHandle) -> Result<(), String> {
    info!("download_and_install_update: started");

    let bundle = match macos_app_bundle_path() {
        Some(p) => {
            info!(
                "download_and_install_update: running from .app bundle {}",
                p.display()
            );
            p
        }
        None => {
            let exe = std::env::current_exe().ok();
            warn!(
                "download_and_install_update: not running from a .app bundle (current_exe={:?}); refusing install",
                exe
            );
            return Err(format!(
                "Auto-update only applies to installed BaseVault.app, not dev binaries \
                 (currently running from {}). Quit and relaunch from the installed \
                 BaseVault.app to test the update flow.",
                exe.as_ref().map(|p| p.display().to_string()).unwrap_or_else(|| "?".into())
            ));
        }
    };

    let updater = channel_updater(&app).map_err(|e| {
        error!("download_and_install_update: updater init failed: {}", e);
        e
    })?;
    let update = match updater.check().await {
        Ok(Some(u)) => u,
        Ok(None) => {
            info!("download_and_install_update: no update available");
            return Err("No update available".to_string());
        }
        Err(e) => {
            warn!("download_and_install_update: check failed: {}", e);
            return Err(e.to_string());
        }
    };

    let app_for_progress = app.clone();
    let app_for_finish = app.clone();
    let mut downloaded: u64 = 0;
    update
        .download_and_install(
            move |chunk_length, content_length| {
                downloaded = downloaded.saturating_add(chunk_length as u64);
                let payload = serde_json::json!({
                    "phase": "download",
                    "downloaded": downloaded,
                    "total": content_length,
                });
                let _ = app_for_progress.emit("update-progress", payload);
            },
            move || {
                info!("download_and_install_update: download finished, installing");
                let _ = app_for_finish.emit(
                    "update-progress",
                    serde_json::json!({ "phase": "downloaded" }),
                );
                let _ = app_for_finish.emit(
                    "update-progress",
                    serde_json::json!({ "phase": "installing" }),
                );
            },
        )
        .await
        .map_err(|e| {
            error!("download_and_install_update: install failed: {}", e);
            e.to_string()
        })?;

    info!(
        "download_and_install_update: install complete, relaunching via `open -n {}`",
        bundle.display()
    );
    let _ = app.emit(
        "update-progress",
        serde_json::json!({ "phase": "restarting" }),
    );

    match std::process::Command::new("/usr/bin/open")
        .arg("-n")
        .arg(&bundle)
        .spawn()
    {
        Ok(_) => {
            // Give LaunchServices a beat to start the new instance before
            // the parent process exits.
            std::thread::sleep(std::time::Duration::from_millis(500));
            info!("download_and_install_update: relaunched, exiting current process");
            app.exit(0);
            Ok(())
        }
        Err(e) => {
            error!("download_and_install_update: failed to spawn `open`: {}", e);
            Err(format!(
                "Update installed but couldn't relaunch automatically. \
                 Quit BaseVault and reopen it. ({})",
                e
            ))
        }
    }
}
