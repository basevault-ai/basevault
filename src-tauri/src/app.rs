use crate::*;

/// "Remove all data": wipe `~/.basevault/` entirely — models, logs,
/// vault, config, cache. The UI gates this behind a confirm dialog.
/// macOS doesn't run uninstall hooks, so this is the in-app cleanup
/// surface (matches Ollama / LM Studio).
#[tauri::command]
pub(crate) fn reset_basevault() -> Result<(), String> {
    let root = state_root();
    if !root.exists() {
        return Ok(());
    }
    std::fs::remove_dir_all(&root).map_err(|e| format!("reset: {}", e))?;
    info!("reset_basevault: wiped {:?}", root);
    Ok(())
}

#[tauri::command]
pub(crate) fn app_version() -> String {
    env!("CARGO_PKG_VERSION").to_string()
}

/// Set by the window-close handler so the run-loop's `ExitRequested`
/// arm can tell a user window-close (Cmd+W / red button / File ▸ Close
/// Window) apart from a real quit (Cmd+Q, the updater's `app.exit`, or
/// a system logout/shutdown `terminate:`). All of those surface as the
/// same `ExitRequested` event with no reliable built-in discriminator
/// — `code` is `None` for both menu-Quit and window-close — so a
/// window-close raises this flag first and the run loop consumes it.
/// A window-close keeps the process + pipeline subprocesses alive in
/// the background; everything else falls through to the run-pausing
/// cleanup.
pub(crate) static WINDOW_CLOSE_TRIGGERED: AtomicBool = AtomicBool::new(false);

/// Decide whether an `ExitRequested` should keep the process (and its
/// in-flight pipeline runs) alive instead of running the run-pausing
/// cleanup. Only a user window-close qualifies: `code` is `None` (user
/// interaction, not a programmatic `app.exit`) AND a `CloseRequested`
/// raised the flag first. A programmatic exit (`code` = Some: the
/// updater relaunch) or a quit with no preceding window-close (Cmd+Q /
/// menu Quit / system logout `terminate:`) falls through to cleanup.
pub(crate) fn exit_should_keep_alive(code: Option<i32>, from_window_close: bool) -> bool {
    code.is_none() && from_window_close
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn window_close_keeps_app_and_runs_alive() {
        // Cmd+W / red button / File ▸ Close Window: CloseRequested
        // raised the flag, exit is user interaction (code=None).
        assert!(exit_should_keep_alive(None, true));
    }

    #[test]
    fn quit_and_programmatic_exits_run_cleanup() {
        // Cmd+Q / menu Quit / system terminate: user-interaction exit
        // but no preceding window-close.
        assert!(!exit_should_keep_alive(None, false));
        // Updater relaunch via app.exit(0): programmatic (code=Some),
        // must pause runs so they resume after the new instance starts.
        assert!(!exit_should_keep_alive(Some(0), false));
        // Defensive: a programmatic exit always quits even if a
        // window-close flag is somehow still set — never strand a
        // requested quit.
        assert!(!exit_should_keep_alive(Some(0), true));
    }
}
