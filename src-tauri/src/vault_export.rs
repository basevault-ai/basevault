use crate::*;

/// Write the whole-vault Obsidian export as a fresh snapshot directory
/// `<dest>/<leaf>/` (`leaf` = `<iso-z>-vault`), so each export is a
/// self-contained, sortable tree that never clobbers a prior one and
/// leaves everything else under `dest` (other snapshots, `.obsidian/`)
/// untouched. A pre-existing dir at the same leaf (a same-second
/// re-export) is replaced wholesale for a clean tree.
///
/// `files` is the manifest `exportRun` returns: relative paths → file
/// contents. `leaf` and every manifest key are validated to safe,
/// single-segment-chain relative paths so nothing can escape `dest`.
#[tauri::command]
pub(crate) fn export_vault(
    dest: String,
    leaf: String,
    files: std::collections::HashMap<String, String>,
) -> Result<(), String> {
    let dest_root = PathBuf::from(&dest);
    if !dest_root.is_dir() {
        return Err(format!("destination not a directory: {}", dest));
    }
    // `leaf` must be a single safe path segment — it names the snapshot dir.
    if leaf.is_empty()
        || leaf == "."
        || leaf == ".."
        || leaf.contains('/')
        || leaf.contains('\\')
        || leaf.contains('\0')
    {
        return Err(format!("invalid export leaf: {:?}", leaf));
    }
    let snapshot = dest_root.join(&leaf);

    // Validate every manifest key BEFORE touching the destination, so a
    // rejected manifest can't leave a half-written / wiped snapshot.
    let mut writes: Vec<(PathBuf, &String)> = Vec::with_capacity(files.len());
    for (rel, content) in &files {
        let rel_path = PathBuf::from(rel);
        if rel_path.is_absolute() {
            return Err(format!("rel path must be relative: {}", rel));
        }
        let mut segments = 0usize;
        for comp in rel_path.components() {
            use std::path::Component;
            match comp {
                Component::Normal(_) => segments += 1,
                _ => return Err(format!("rel path may not contain {:?}: {}", comp, rel)),
            }
        }
        // An empty / no-component key (e.g. "") would join to the snapshot
        // dir itself — reject it here in the pre-write validation pass.
        if segments == 0 {
            return Err(format!("rel path is empty: {:?}", rel));
        }
        writes.push((snapshot.join(&rel_path), content));
    }

    // Fresh tree: replace any same-leaf dir wholesale (it is entirely ours).
    if snapshot.exists() {
        std::fs::remove_dir_all(&snapshot)
            .map_err(|e| format!("remove {:?}: {}", snapshot, e))?;
    }
    for (target, content) in &writes {
        if let Some(parent) = target.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("mkdir {:?}: {}", parent, e))?;
        }
        std::fs::write(target, content.as_bytes())
            .map_err(|e| format!("write {:?}: {}", target, e))?;
    }
    info!(
        "export_vault: files={} → {}",
        files.len(), snapshot.display()
    );
    Ok(())
}

/// Open the vault index file for a run. Uses Obsidian's URL scheme if the
/// user has entered an Obsidian vault name in Settings (configured via
/// `~/.basevault/config.json`'s `obsidian_vault_name`); otherwise falls
/// back to opening the run's vault dir in Finder.
///
/// We rely on the user-entered name rather than detecting `.obsidian/`
/// because `.obsidian/` alone doesn't guarantee Obsidian knows the vault
/// (Obsidian maintains its own list of registered vaults indexed by
/// name, not by path; `obsidian://open?path=…` isn't honored).
#[tauri::command]
pub(crate) fn open_vault_for_run(run_id: String) -> Result<(), String> {
    // Prefer the vault_dir recorded in config.json (authoritative;
    // survives migration). Fall back to vault_root()/run_id when it
    // records none.
    let run_dir: PathBuf = find_run_config(&run_id)
        .and_then(|rj| {
            let text = std::fs::read_to_string(&rj).ok()?;
            let v: serde_json::Value = serde_json::from_str(&text).ok()?;
            let s = v.get("vault_dir").and_then(|x| x.as_str())?;
            Some(PathBuf::from(s))
        })
        .unwrap_or_else(|| vault_root().join(&run_id));

    if !run_dir.exists() {
        return Err(format!(
            "vault dir not found: {} (run {} may have been deleted or not yet written)",
            run_dir.display(),
            run_id
        ));
    }

    let vault = vault_root();
    let obsidian_vault_name = get_config()
        .get("obsidian_vault_name")
        .and_then(|v| v.as_str())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());

    if let Some(name) = obsidian_vault_name {
        // Obsidian resolves the file path from the vault ROOT it has
        // registered for this name — so we pass a path RELATIVE to
        // vault_root. Derived from run_dir so migrated runs whose on-disk
        // name differs from run_id still resolve.
        let rel = run_dir
            .strip_prefix(&vault)
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_else(|_| run_id.clone());
        let file_path = format!("{}/4-insights", rel);
        let url = format!(
            "obsidian://open?vault={}&file={}",
            url_encode(&name),
            url_encode(&file_path)
        );
        info!("open_vault_for_run: {}", url);
        let _ = std::process::Command::new("open").arg(&url).spawn();
    } else {
        info!(
            "open_vault_for_run: obsidian_vault_name not set — opening {} in Finder",
            run_dir.display()
        );
        let _ = std::process::Command::new("open").arg(&run_dir).spawn();
    }
    Ok(())
}

/// The source token the whole-vault export should read from, or `None`
/// when the vault holds nothing coherent to export.
///
/// Prefers the consolidated `set:vault` once it exists — the whole-vault
/// derived view produced past the consolidation gate (`GATE_MIN_FILES`).
/// Below that gate a single-file vault has no consolidated set, so it
/// falls back to that one file's own vault state (`file:<key>`) — without
/// this, a normal one-file vault would export only an empty skeleton.
/// The fallback is limited to a true ONE-MEMBER vault: with more than one
/// member the whole-vault view is the consolidated set, so a multi-file
/// load window where only one member has published yet returns `None`
/// (exporting one member as "the vault" would be a partial export).
pub(crate) fn vault_export_source() -> Option<String> {
    if vault_state_root().join("set-vault").join("stages").is_dir() {
        return Some("set:vault".to_string());
    }
    match list_vault_inputs().as_slice() {
        [only] if only.ready => Some(format!("file:{}", only.file_key)),
        _ => None,
    }
}

/// Handle to the File ▸ Export Vault menu item, managed in app state
/// so the toggle command can reach it directly. `Menu::get` only walks
/// top-level items and won't descend into the File submenu, so a held
/// handle is the reliable way to mutate a nested item.
pub(crate) struct ExportMenuItem(pub(crate) tauri::menu::MenuItem<tauri::Wry>);

/// Enable/disable the File ▸ Export Vault menu item. The vault export is
/// available whenever `vault_export_source` resolves a source; the
/// frontend reports that via a React effect.
#[tauri::command]
pub(crate) fn set_export_menu_enabled(item: State<'_, ExportMenuItem>, enabled: bool) {
    let _ = item.0.set_enabled(enabled);
}

/// Folder picker for the vault export with the action button labelled
/// "Export" instead of the system default ("Open"), which the dialog
/// plugin can't set.
#[tauri::command]
pub(crate) fn pick_export_dir(
    app: tauri::AppHandle,
    default_path: Option<String>,
) -> Result<Option<String>, String> {
    #[cfg(target_os = "macos")]
    {
        use objc2_foundation::NSString;
        let picked = run_open_panel(&app, default_path, |panel| {
            panel.setCanChooseDirectories(true);
            panel.setCanChooseFiles(false);
            panel.setAllowsMultipleSelection(false);
            panel.setCanCreateDirectories(true);
            panel.setPrompt(Some(&NSString::from_str("Export")));
            panel.setMessage(Some(&NSString::from_str("Export vault")));
        })?;
        Ok(picked.into_iter().next())
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (app, default_path);
        Err("pick_export_dir: only implemented on macOS".to_string())
    }
}

/// Default destination for the vault export. Lives at
/// `~/Documents/BaseVault/` — the picker dialog opens here on first
/// click; the user can navigate elsewhere. Created lazily if absent so
/// the dialog never opens at a missing path.
#[tauri::command]
pub(crate) fn export_default_dir() -> Result<String, String> {
    let dir = default_vault_root();
    if !dir.exists() {
        std::fs::create_dir_all(&dir)
            .map_err(|e| format!("create_dir_all {:?}: {}", dir, e))?;
        info!("export_default_dir: created {}", dir.display());
    }
    Ok(dir.to_string_lossy().into_owned())
}

/// Check that an Obsidian vault has been set up at the given path by
/// looking for a `.obsidian/` subdirectory (Obsidian creates this when
/// it first opens a folder as a vault). If `path` is empty/unprovided,
/// uses the default vault root.
#[tauri::command]
pub(crate) fn check_obsidian_vault(path: Option<String>) -> bool {
    let base = path
        .and_then(|s| {
            let trimmed = s.trim().to_string();
            if trimmed.is_empty() { None } else { Some(PathBuf::from(trimmed)) }
        })
        .unwrap_or_else(default_vault_root);
    let marker = base.join(".obsidian");
    let exists = marker.is_dir();
    info!("check_obsidian_vault: {} → {}", marker.display(), exists);
    exists
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::test_support::*;

    #[test]
    fn vault_export_source_falls_back_to_single_file_below_gate() {
        with_home_dir(|home| {
            let base = home.join(".basevault");
            std::fs::create_dir_all(&base).unwrap();
            // One-file vault: below the consolidation gate, so no set-vault.
            std::fs::write(
                base.join("config.json"),
                serde_json::json!({ "sets": { "vault": ["/in/a.md"] } }).to_string(),
            )
            .unwrap();
            let fdir = base.join("vault").join("file-a.md");
            std::fs::create_dir_all(fdir.join("stages").join(stage_layout::INGESTION)).unwrap();
            std::fs::write(
                fdir.join(".source.json"),
                serde_json::json!({ "source_path": "/in/a.md" }).to_string(),
            )
            .unwrap();

            // No consolidated set → export reads that one file's stages.
            assert_eq!(
                vault_export_source().as_deref(),
                Some("file:file-a.md"),
            );

            // Once the consolidated set exists (past the gate), prefer it.
            std::fs::create_dir_all(
                base.join("vault").join("set-vault").join("stages"),
            )
            .unwrap();
            assert_eq!(vault_export_source().as_deref(), Some("set:vault"));
        });
    }

    #[test]
    fn vault_export_source_none_for_multi_member_vault_without_set() {
        with_home_dir(|home| {
            let base = home.join(".basevault");
            std::fs::create_dir_all(&base).unwrap();
            // Two members, only one published — a multi-file load window
            // before consolidation. There is no whole-vault view yet, so
            // the single ready member must NOT be exported as "the vault".
            std::fs::write(
                base.join("config.json"),
                serde_json::json!({ "sets": { "vault": ["/in/a.md", "/in/b.md"] } })
                    .to_string(),
            )
            .unwrap();
            let fdir = base.join("vault").join("file-a.md");
            std::fs::create_dir_all(fdir.join("stages").join(stage_layout::INGESTION)).unwrap();
            std::fs::write(
                fdir.join(".source.json"),
                serde_json::json!({ "source_path": "/in/a.md" }).to_string(),
            )
            .unwrap();
            assert!(vault_export_source().is_none());
        });
    }

    #[test]
    fn vault_export_source_none_for_empty_vault() {
        with_home_dir(|home| {
            let base = home.join(".basevault");
            std::fs::create_dir_all(&base).unwrap();
            std::fs::write(
                base.join("config.json"),
                serde_json::json!({ "sets": { "vault": [] } }).to_string(),
            )
            .unwrap();
            assert!(vault_export_source().is_none());
        });
    }

    #[test]
    fn export_vault_writes_snapshot_dir_leaving_siblings_untouched() {
        with_home_dir(|home| {
            let dest = home.join("Documents").join("BaseVault");
            std::fs::create_dir_all(&dest).unwrap();
            // A prior snapshot + an Obsidian dotfile the export must not touch.
            std::fs::create_dir_all(dest.join("2026-01-01T00-00-00Z-vault")).unwrap();
            std::fs::write(
                dest.join("2026-01-01T00-00-00Z-vault").join("index.md"),
                "old snapshot",
            ).unwrap();
            std::fs::create_dir_all(dest.join(".obsidian")).unwrap();
            std::fs::write(dest.join(".obsidian").join("app.json"), "{}").unwrap();

            let leaf = "2026-07-18T21-45-00Z-vault";
            let mut files = std::collections::HashMap::new();
            files.insert("1-facts/work.md".into(), "facts body".into());
            files.insert("0-inputs/chat.txt/1-facts/work.md".into(), "per-file body".into());
            files.insert("index.md".into(), "index body".into());

            export_vault(dest.to_string_lossy().into_owned(), leaf.into(), files)
                .expect("export_vault");

            // Files land under the fresh <dest>/<leaf>/ snapshot tree,
            // including the per-file breakdown nested under 0-inputs/.
            let snap = dest.join(leaf);
            assert_eq!(
                std::fs::read_to_string(snap.join("1-facts").join("work.md")).unwrap(),
                "facts body",
            );
            assert_eq!(
                std::fs::read_to_string(
                    snap.join("0-inputs").join("chat.txt").join("1-facts").join("work.md")
                ).unwrap(),
                "per-file body",
            );
            // Prior snapshot + unrelated dotfiles left alone.
            assert_eq!(
                std::fs::read_to_string(
                    dest.join("2026-01-01T00-00-00Z-vault").join("index.md")
                ).unwrap(),
                "old snapshot",
            );
            assert!(dest.join(".obsidian").join("app.json").exists());
        });
    }

    #[test]
    fn export_vault_rejects_bad_leaf_and_manifest_key_without_writing() {
        with_home_dir(|home| {
            let dest = home.join("dest");
            std::fs::create_dir_all(&dest).unwrap();
            // Pre-existing snapshot that a rejected manifest must not destroy.
            std::fs::create_dir_all(dest.join("prior-vault").join("1-facts")).unwrap();
            std::fs::write(dest.join("prior-vault").join("1-facts").join("f.md"), "keep me").unwrap();
            let dest_s = dest.to_string_lossy().into_owned();
            let leaf = "2026-07-18T21-45-00Z-vault";

            // A bad leaf can't escape dest.
            let mut ok = std::collections::HashMap::new();
            ok.insert("index.md".into(), "x".into());
            assert!(export_vault(dest_s.clone(), "../evil".into(), ok).is_err(), "bad leaf");

            // A valid key alongside a traversal key: the whole call aborts,
            // and neither the valid write nor the snapshot dir appears.
            let mut files = std::collections::HashMap::new();
            files.insert("1-facts/new.md".into(), "should not land".into());
            files.insert("../escape.md".into(), "no".into());
            assert!(export_vault(dest_s.clone(), leaf.into(), files).is_err(), "expected Err for ..");

            let mut files2 = std::collections::HashMap::new();
            files2.insert("/etc/passwd".into(), "no".into());
            assert!(export_vault(dest_s.clone(), leaf.into(), files2).is_err(), "expected Err for absolute path");

            // Empty / no-component key must also reject before any write.
            let mut files3 = std::collections::HashMap::new();
            files3.insert("".into(), "no".into());
            assert!(export_vault(dest_s, leaf.into(), files3).is_err(), "expected Err for empty key");

            // Pre-existing content survived; no snapshot dir or escape landed.
            assert_eq!(
                std::fs::read_to_string(dest.join("prior-vault").join("1-facts").join("f.md")).unwrap(),
                "keep me",
            );
            assert!(!dest.join(leaf).exists());
            assert!(!dest.join("escape.md").exists());
        });
    }
}
