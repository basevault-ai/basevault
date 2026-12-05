/// What the Add picker returns: the chosen paths unexpanded (folders stay
/// folders), and apart from them the chosen packages. Both empty on cancel.
#[derive(serde::Serialize, Debug, PartialEq)]
pub(crate) struct Picked {
    paths: Vec<String>,
    packages: Vec<String>,
}

/// The Add picker: one panel that takes files, folders or a mix, several at
/// once. The dialog plugin can show only a file panel or a folder panel, so
/// this drives the macOS panel directly.
#[tauri::command]
pub(crate) fn pick_inputs(
    app: tauri::AppHandle,
    default_path: Option<String>,
) -> Result<Picked, String> {
    #[cfg(target_os = "macos")]
    {
        let chosen = run_open_panel(&app, default_path, |panel| {
            panel.setCanChooseFiles(true);
            panel.setCanChooseDirectories(true);
            panel.setAllowsMultipleSelection(true);
        })?;
        Ok(split_packages(chosen))
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (app, default_path);
        Err("pick_inputs: only implemented on macOS".to_string())
    }
}

/// The panel shows a package (an app, a Photos library) as a single file, so
/// a picked one is set apart rather than walked into like a folder.
#[cfg(target_os = "macos")]
fn split_packages(chosen: Vec<String>) -> Picked {
    use objc2_app_kit::NSWorkspace;
    use objc2_foundation::NSString;
    let ws = NSWorkspace::sharedWorkspace();
    let (packages, paths) = chosen
        .into_iter()
        .partition(|p| ws.isFilePackageAtPath(&NSString::from_str(p)));
    Picked { paths, packages }
}

/// Show a macOS open panel modally on the main thread, starting in
/// `default_dir`, and return the chosen paths (empty on cancel).
/// `configure` sets the panel up before it is shown.
#[cfg(target_os = "macos")]
pub(crate) fn run_open_panel(
    app: &tauri::AppHandle,
    default_dir: Option<String>,
    configure: impl FnOnce(&objc2_app_kit::NSOpenPanel) + Send + 'static,
) -> Result<Vec<String>, String> {
    use objc2::MainThreadMarker;
    use objc2_app_kit::{NSModalResponseOK, NSOpenPanel};
    use objc2_foundation::{NSString, NSURL};

    let (tx, rx) = std::sync::mpsc::channel();
    app.run_on_main_thread(move || {
        let result = MainThreadMarker::new()
            .ok_or_else(|| "open panel: not on main thread".to_string())
            .map(|mtm| {
                let panel = NSOpenPanel::openPanel(mtm);
                configure(&panel);
                if let Some(p) = default_dir.as_deref() {
                    let url = NSURL::fileURLWithPath_isDirectory(&NSString::from_str(p), true);
                    panel.setDirectoryURL(Some(&url));
                }
                if panel.runModal() != NSModalResponseOK {
                    return Vec::new();
                }
                panel
                    .URLs()
                    .to_vec()
                    .iter()
                    .filter_map(|u| u.path())
                    .map(|s| s.to_string())
                    .collect()
            });
        let _ = tx.send(result);
    })
    .map_err(|e| format!("open panel: schedule on main thread: {e}"))?;
    rx.recv().map_err(|e| format!("open panel: {e}"))?
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::*;

    #[test]
    fn a_picked_package_is_set_apart_from_files_and_folders() {
        let dir = tempfile::tempdir().unwrap();
        let p = |rel: &str| dir.path().join(rel).to_str().unwrap().to_string();
        std::fs::create_dir_all(p("Photos.photoslibrary/originals")).unwrap();
        std::fs::write(p("Photos.photoslibrary/originals/IMG_1.jpg"), b"x").unwrap();
        std::fs::create_dir_all(p("Tool.app/Contents")).unwrap();
        std::fs::create_dir_all(p("notes")).unwrap();
        std::fs::write(p("notes/a.md"), b"x").unwrap();
        std::fs::write(p("b.md"), b"x").unwrap();

        let picked = split_packages(vec![
            p("b.md"),
            p("Photos.photoslibrary"),
            p("notes"),
            p("Tool.app"),
        ]);

        assert_eq!(
            picked,
            Picked {
                paths: vec![p("b.md"), p("notes")],
                packages: vec![p("Photos.photoslibrary"), p("Tool.app")],
            }
        );
    }
}
