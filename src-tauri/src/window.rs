use crate::*;

/// Reset the main window to the ship-default size (1280×900).
/// Lives Rust-side so the JS layer doesn't need a separate
/// `core:window:allow-set-size` capability — the default capability
/// set already permits invoking arbitrary Tauri commands.
#[tauri::command]
pub(crate) fn reset_window_size(app: tauri::AppHandle) -> Result<(), String> {
    use tauri::LogicalSize;
    use tauri_plugin_window_state::{AppHandleExt, StateFlags};
    let window = app
        .get_webview_window("main")
        .ok_or_else(|| "main window not found".to_string())?;
    window
        .set_size(LogicalSize::new(1280.0, 900.0))
        .map_err(|e| format!("set_size: {}", e))?;
    // set_size only changes the live window. Window geometry is persisted by
    // the window-state plugin (~/Library/Application Support/ai.basevault/
    // .window-state.json — NOT ~/.basevault/config.json), and only on a clean
    // exit. If the app is killed instead of closed, the reset is lost and the
    // next launch restores the stale size. Flush the new size to disk now so a
    // reset always survives, exit path notwithstanding.
    //
    // Persist on the MAIN thread. This command runs on a worker thread;
    // calling save_window_state here directly locks the plugin's
    // WindowStateCache mutex and then blocks on main-thread window getters
    // (inner_size / is_maximized) inside update_state — while the main
    // thread, processing the Resized event set_size just emitted, blocks
    // trying to lock that same mutex in the plugin's Resized handler. That
    // is a deadlock (app hangs on "Reset window size"). Queuing the save
    // onto the main thread serializes it behind the Resized handler, so
    // there is no cross-thread mutex/main contention, and it captures the
    // post-resize geometry.
    let ah = app.clone();
    if let Err(e) = app.run_on_main_thread(move || {
        if let Err(e) = ah.save_window_state(StateFlags::all()) {
            warn!("reset_window_size: persist window state failed: {}", e);
        }
    }) {
        warn!("reset_window_size: schedule persist on main thread failed: {}", e);
    }
    info!("reset_window_size: set to 1280x900 and persisted");
    Ok(())
}
