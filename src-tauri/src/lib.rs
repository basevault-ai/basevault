use log::{error, info, warn};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use tauri::menu::{AboutMetadataBuilder, MenuBuilder, MenuItemBuilder, SubmenuBuilder};
use tauri::{Emitter, Manager, State};
use tauri_plugin_log::{RotationStrategy, Target, TargetKind};
use tauri_plugin_updater::UpdaterExt;

mod stage_layout;
pub(crate) use stage_layout::*;

mod store_roots;
pub(crate) use store_roots::*;

mod dev_trace;
pub(crate) use dev_trace::*;

mod config;
pub(crate) use config::*;

mod llm_cache;
pub(crate) use llm_cache::*;

mod settings;
pub(crate) use settings::*;

mod local_models;
pub(crate) use local_models::*;

mod inputs;
pub(crate) use inputs::*;

mod window;
pub(crate) use window::*;

mod attestation;
pub(crate) use attestation::*;

mod run_state;
pub(crate) use run_state::*;

mod run_read;
pub(crate) use run_read::*;

mod convos;
pub(crate) use convos::*;

mod chatbot;
pub(crate) use chatbot::*;

mod runs;
pub(crate) use runs::*;

mod jobs;
pub(crate) use jobs::*;

mod pipeline;
pub(crate) use pipeline::*;

mod auto_resume;
pub(crate) use auto_resume::*;

mod vault_export;
pub(crate) use vault_export::*;

mod open_panel;
pub(crate) use open_panel::*;

mod os_shell;
pub(crate) use os_shell::*;

mod util;
pub(crate) use util::*;

mod state;
pub(crate) use state::*;

mod updater;
pub(crate) use updater::*;

mod app;
pub(crate) use app::*;

// IPC entry points for the read-only commands, served off the main thread.
// Registered by path (not glob-imported): their names match the readers'.
mod read_cmds;

// Dev-only UI driver for the dev-test harness. Never in release builds:
// scripts/trust_gates.py requires this exact gating.
#[cfg(debug_assertions)]
mod ui_driver;

// In debug builds every app command passes the driver's write guard (a
// pass-through unless a harness session armed it); release builds dispatch
// directly and contain no guard at all.
#[cfg(debug_assertions)]
macro_rules! dispatch_guard { ($h:expr) => { ui_driver::guard($h) }; }
#[cfg(not(debug_assertions))]
macro_rules! dispatch_guard { ($h:expr) => { $h }; }
// The app's generated context; in a harness session the driver adjusts the
// main window's config before the app is built (ui_driver::configure_context).
#[cfg(debug_assertions)]
macro_rules! harness_context { ($c:expr) => {{ let mut c = $c; ui_driver::configure_context(&mut c); c }}; }
#[cfg(not(debug_assertions))]
macro_rules! harness_context { ($c:expr) => { $c }; }
// Opener plugin: in a harness session, what the harness drives needs
// `external`; the person's own clicks open as usual (see ui_driver::opener_plugin).
#[cfg(debug_assertions)]
macro_rules! opener_plugin { ($p:expr) => { ui_driver::opener_plugin($p) }; }
#[cfg(not(debug_assertions))]
macro_rules! opener_plugin { ($p:expr) => { Box::new($p) }; }
// Dialog plugin: in a harness session, dialogs the harness drives take
// scripted answers and file pickers fail; the person's own are real (see
// ui_driver::dialog_plugin).
#[cfg(debug_assertions)]
macro_rules! dialog_plugin { ($p:expr) => { ui_driver::dialog_plugin($p) }; }
#[cfg(not(debug_assertions))]
macro_rules! dialog_plugin { ($p:expr) => { Box::new($p) }; }

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    // The orphan sweep (below) must tell runs this launch starts from runs
    // a previous process left behind, so take the launch time first.
    let launched_at = std::time::SystemTime::now();
    // Per-app-launch session dir holds the Rust shell's rotating
    // `app.log` and any session-scoped Python artifacts (run
    // diagnostics). One dir per launch, shared with
    // every Python subprocess via `BASEVAULT_SESSION_DIR`. Per-run
    // and per-conversation logs continue to live under their own
    // dirs (`jobs/<type>/<run-id>/`, `chats/<convo>/`).
    let log_dir = session_dir();

    tauri::Builder::default()
        .plugin(
            tauri_plugin_log::Builder::new()
                .level(log::LevelFilter::Info)
                // 5 MB max + KeepAll preserves the full log trail across
                // sessions; rotated files kept as app_<timestamp>.log.
                .max_file_size(5 * 1024 * 1024)
                .rotation_strategy(RotationStrategy::KeepAll)
                .targets([
                    Target::new(TargetKind::Stdout),
                    Target::new(TargetKind::Folder {
                        path: log_dir,
                        file_name: Some("app".to_string()),
                    }),
                ])
                .build(),
        )
        .plugin_boxed(opener_plugin!(tauri_plugin_opener::init()))
        .plugin_boxed(dialog_plugin!(tauri_plugin_dialog::init()))
        .plugin(tauri_plugin_updater::Builder::new().build())
        // Persists window size + position across launches. Without this,
        // every launch resets to the tauri.conf.json default (1200x800).
        // Plugin writes to the OS-standard app config dir; the .conf.json
        // values act as the first-launch default + the floor (minWidth /
        // minHeight prevent persisting a too-small size).
        .plugin(tauri_plugin_window_state::Builder::default().build())
        .manage(AppState::default())
        .setup(move |app| {
            // #618: the consolidation trigger's 6-hour floor needs a
            // clock, not just completion events — re-evaluate every
            // 15 minutes (cheap: one short python invocation reading
            // the jobs tracker).
            {
                let handle = app.handle().clone();
                std::thread::spawn(move || loop {
                    std::thread::sleep(std::time::Duration::from_secs(900));
                    let mode = get_config()
                        .get("mode")
                        .and_then(|m| m.as_str())
                        .unwrap_or("local")
                        .to_string();
                    check_and_spawn_consolidations(&handle, &mode);
                });
            }
            // Ensure ~/Documents/BaseVault/ exists eagerly so users can
            // point Obsidian at it from "Open folder as vault" even
            // before they've run their first pipeline.
            let _ = std::fs::create_dir_all(vault_root());
            // Same for the state dir, in case anything below wants to
            // read config.json before the first write.
            let _ = std::fs::create_dir_all(state_root());

            // Move BASEVAULT_SUBJECT from dotenv into config.json (the new
            // rule: dotenv = API keys only, everything else = config.json).
            // Idempotent and silent on no-op.
            migrate_subject_to_config(app.handle());
            // Rewrite any legacy `mode` / `tee_provider` values that point
            // at retired providers — the production binary routes only
            // through TEE (Tinfoil) or LOCAL. Idempotent.
            migrate_legacy_modes(app.handle());
            // Move model ids the provider retired to their per-stage
            // successors, persisted, before anything reads stage_models.
            // Idempotent.
            migrate_retired_models(app.handle());
            // Startup recovery, off the setup thread: the window can't
            // appear until setup returns, and the orphan sweep derives
            // the state of every past run (seconds on a real-size
            // history), while the first auto-resume submit may spawn and
            // warm the engine host.
            //   1. Orphaned runs (a previous process died under them) are
            //      settled: paused or failed, so the UI doesn't show them
            //      as live. This launch's own processes and runs are left
            //      alone (see cleanup_orphaned_runs). Until the sweep
            //      lands, an orphan can show as running; the page polls
            //      while any run is running, so it updates by itself.
            //   2. Every ingestion job the app died under is re-fired — a
            //      clean quit left it paused, a crash left it failed, and
            //      neither should need a click. Ordering is load-bearing:
            //      the sweep is what writes the states this pass reads.
            {
                let handle = app.handle().clone();
                std::thread::spawn(move || {
                    cleanup_orphaned_runs(Some(&handle), launched_at);
                    auto_resume_interrupted_runs(&handle);
                });
            }

            // macOS menu bar: custom BaseVault submenu with About (populated
            // with a description), Settings (Cmd+,), and standard hide/quit.
            // Services is deliberately omitted — friends don't need it, and
            // the menu is cleaner without it.
            let handle = app.handle();
            // macOS About panel: don't set `version` or `short_version`
            // explicitly. AppKit reads them from Info.plist
            // (CFBundleShortVersionString → leading "Version X",
            // CFBundleVersion → parens "(N)"). Tauri's bundler populates
            // both from tauri.conf.json: short version comes from the
            // package version (Cargo.toml [package].version after the
            // release pipeline's sed), build number comes from
            // `bundle.macOS.bundleVersion` (also sed-bumped by the
            // release pipeline to the cumulative `v*` git tag count).
            // Single source of truth on disk; no version strings live in
            // Rust code.
            let about_metadata = AboutMetadataBuilder::new()
                .name(Some("BaseVault"))
                .comments(Some(
                    "BaseVault turns your journals, notes, and chat archives \
                     into a private knowledge base. The pipeline runs on your \
                     machine or inside a trusted execution environment — raw \
                     data never leaves your device unless you explicitly opt \
                     in to a cloud mode."
                ))
                .authors(Some(vec!["BaseVault".to_string()]))
                .website(Some("https://github.com/basevault-ai/basevault"))
                .build();

            let settings_item = MenuItemBuilder::new("Settings…")
                .id("open-settings")
                .accelerator("CmdOrCtrl+,")
                .build(handle)?;

            let wizard_item = MenuItemBuilder::new("Onboarding Wizard…")
                .id("open-wizard")
                .build(handle)?;

            // Name-only "Easy Wizard" (#609). Only added when this
            // build carries the bundled key — otherwise the entry
            // would be a dead end.
            let easy_wizard_item = if bundled_tinfoil_key().is_some() {
                Some(
                    MenuItemBuilder::new("Easy Wizard…")
                        .id("open-easy-wizard")
                        .build(handle)?,
                )
            } else {
                None
            };

            let add_file_item = MenuItemBuilder::new("Add Files or Folders…")
                .id("menu-add-file")
                .build(handle)?;

            // Disabled until the frontend reports a non-empty vault (via
            // `set_export_menu_enabled`) — exporting an empty vault is a
            // no-op, so the item shouldn't invite the click.
            let export_vault_item = MenuItemBuilder::new("Export Vault…")
                .id("menu-export-vault")
                .enabled(false)
                .build(handle)?;

            let close_item = MenuItemBuilder::new("Close")
                .id("menu-close")
                .accelerator("CmdOrCtrl+W")
                .build(handle)?;

            // about_with_text forces "About BaseVault" — the predefined
            // .about() lets macOS derive the label from the executable
            // name (`basevault`, lowercase) on dev builds.
            let mut app_submenu_b = SubmenuBuilder::new(handle, "BaseVault")
                .about_with_text("About BaseVault", Some(about_metadata))
                .separator()
                .item(&settings_item)
                .item(&wizard_item);
            if let Some(easy) = &easy_wizard_item {
                app_submenu_b = app_submenu_b.item(easy);
            }
            let app_submenu = app_submenu_b
                .separator()
                .hide()
                .hide_others()
                .show_all()
                .separator()
                .quit()
                .build()?;

            // Close lives here (macOS convention puts Close in File, not
            // Window). Labeled just "Close" — the macOS File-menu
            // standard. Cmd+W closes the window, which fires
            // `CloseRequested`; the window-event handler below turns
            // that into a background so the process + in-flight runs
            // survive. This item only invokes that close path; the
            // window-vs-app lifecycle is owned entirely by the handler.
            let file_submenu = SubmenuBuilder::new(handle, "File")
                .item(&add_file_item)
                .separator()
                .item(&export_vault_item)
                .separator()
                .item(&close_item)
                .build()?;

            let edit_submenu = SubmenuBuilder::new(handle, "Edit")
                .undo()
                .redo()
                .separator()
                .cut()
                .copy()
                .paste()
                .select_all()
                .build()?;

            let window_submenu = SubmenuBuilder::new(handle, "Window")
                .minimize()
                .build()?;

            let menu = MenuBuilder::new(handle)
                .items(&[&app_submenu, &file_submenu, &edit_submenu, &window_submenu])
                .build()?;

            app.set_menu(menu)?;
            app.manage(ExportMenuItem(export_vault_item));

            // Sanctioned attestation call site #3: the periodic
            // background re-attest. Attestation runs from exactly three
            // places — app startup verify, the Settings re-check
            // control, and this hourly timer — and nowhere else; the
            // pipeline / sidecar / inference paths do not attest (per-
            // request attestation is intrinsic to the kernel's attested
            // provider they build). This is a trigger only: it reuses
            // the exact `verify_attestation` path (which spawns the
            // engine's kernel-backed `attestation_view`), reimplementing
            // no attestation logic in Rust. The thread is owned by the
            // process — it has no shutdown channel because app exit
            // tears the process down, which is precisely "stops when
            // the app closes". Provider/model resolve from config.json
            // and the key from the user dotenv, identical to the
            // startup verify.
            //
            // The fresh result is EMITTED to the webview (#926): the
            // always-on attestation indicator must reflect the hourly
            // re-check. Without the emit the UI's attestation state would
            // freeze at whatever the startup verify produced and read as
            // "stale". attestations.jsonl records every run as the audit
            // log; attestation is non-blocking, so this only refreshes
            // what the user SEES, it gates nothing.
            let attest_timer_handle = app.handle().clone();
            std::thread::spawn(move || {
                if !ATTESTATION_ENABLED {
                    return;
                }
                let interval = std::time::Duration::from_secs(3600);
                loop {
                    std::thread::sleep(interval);
                    match tauri::async_runtime::block_on(verify_attestation(
                        attest_timer_handle.clone(),
                        None,
                        None,
                        None,
                    )) {
                        Ok(r) => {
                            info!(
                                "hourly re-attest: ok={} provider={} model={}",
                                r.ok, r.provider, r.model
                            );
                            if let Err(e) =
                                attest_timer_handle.emit("attestation-updated", r)
                            {
                                warn!("hourly re-attest: emit failed: {}", e);
                            }
                        }
                        Err(e) => warn!("hourly re-attest: spawn error: {}", e),
                    }
                }
            });

            // Inert unless the harness launched us with a driver socket.
            #[cfg(debug_assertions)]
            ui_driver::start(app.handle());

            Ok(())
        })
        .on_menu_event(|app, event| {
            match event.id().as_ref() {
                "open-settings" => {
                    let _ = app.emit("open-settings", ());
                }
                "open-wizard" => {
                    let _ = app.emit("open-wizard", ());
                }
                "open-easy-wizard" => {
                    let _ = app.emit("open-easy-wizard", ());
                }
                "menu-add-file" => {
                    let _ = app.emit("menu-add-file", ());
                }
                "menu-export-vault" => {
                    let _ = app.emit("menu-export-vault", ());
                }
                "menu-close" => {
                    if let Some(w) = app.get_webview_window("main") {
                        let _ = w.close();
                    }
                }
                _ => {}
            }
        })
        .on_window_event(|window, event| {
            use tauri_plugin_window_state::{AppHandleExt, StateFlags};
            match event {
                // Don't call `api.prevent_close()`: we let the window be
                // destroyed (no lingering idle webview) and instead keep the
                // process alive in the run loop's `ExitRequested` arm. Raising
                // the flag here — before the window tears down and the
                // last-window `ExitRequested` fires — is what tells that arm
                // this exit is a backgrounding, not a quit.
                tauri::WindowEvent::CloseRequested { .. } => {
                    WINDOW_CLOSE_TRIGGERED.store(true, Ordering::SeqCst);
                    // The window-state plugin only WRITES to disk on a clean
                    // app Exit (Cmd-Q). On macOS, closing the window
                    // backgrounds the app instead of quitting, and a dev
                    // hot-reload / force-kill never fires Exit — so a manual
                    // drag-resize (only cached in-memory by the plugin) is
                    // lost, and the next launch restores the stale, smaller
                    // size. Flush geometry to disk on close so the window
                    // reopens where the user left it.
                    let _ = window.app_handle().save_window_state(StateFlags::all());
                }
                // Also persist when the window loses focus — captures the
                // final geometry even if the app is later killed with no
                // close event (the common dev / force-quit path). Blur never
                // fires mid-restore (the window is gaining focus then), so
                // this can't clobber a good saved size with a transient one.
                tauri::WindowEvent::Focused(false) => {
                    let _ = window.app_handle().save_window_state(StateFlags::all());
                }
                _ => {}
            }
        })
        .invoke_handler(dispatch_guard!(tauri::generate_handler![
            read_cmds::expand_paths,
            read_cmds::stat_paths,
            read_cmds::check_added_files,
            read_cmds::estimate_work,
            run_fast_ingest,
            run_full_ingest,
            read_cmds::staged_files_needing_ingest,
            delete_ingested_file,
            replace_prepare,
            list_replacements,
            finish_replacement,
            recheck_consolidation,
            run_pipeline_step,
            get_output,
            open_output_folder,
            setup_local,
            download_mlx_model,
            local_model_status,
            local_model_catalog,
            delete_mlx_model,
            reset_basevault,
            app_version,
            check_update,
            download_and_install_update,
            get_settings,
            save_settings,
            needs_wizard,
            read_cmds::list_runs,
            read_cmds::list_jobs,
            pause_run,
            cancel_run,
            skip_call,
            resume_run,
            delete_run,
            read_cmds::read_run_preprocessed_inputs,
            read_cmds::read_source_preprocessed_inputs,
            export_vault,
            read_cmds::vault_export_source,
            open_vault_for_run,
            reveal_in_finder,
            reveal_chats_dir,
            check_obsidian_vault,
            read_cmds::list_run_tree,
            read_cmds::list_source_tree,
            read_cmds::list_vault_inputs,
            read_cmds::list_vault_input_sections,
            read_cmds::read_run_file,
            read_cmds::read_source_file,
            read_cmds::vault_document_source,
            export_default_dir,
            pick_export_dir,
            pick_inputs,
            read_cmds::read_run_facts,
            read_cmds::read_source_facts,
            read_cmds::read_run_facts_for_topic,
            read_cmds::read_source_facts_for_topic,
            read_cmds::read_run_facts_all,
            read_cmds::read_source_facts_all,
            read_cmds::read_run_entities,
            read_cmds::read_source_entities,
            read_cmds::source_availability,
            read_cmds::read_run_entity,
            read_cmds::read_source_entity,
            read_cmds::read_run_patterns_for_topic,
            read_cmds::read_source_patterns_for_topic,
            read_cmds::read_run_patterns_all,
            read_cmds::read_source_patterns_all,
            read_cmds::read_run_insights,
            read_cmds::read_source_insights,
            read_cmds::read_run_actions,
            read_cmds::read_source_actions,
            read_cmds::read_run_llm_stats,
            reset_window_size,
            set_export_menu_enabled,
            verify_tinfoil_key,
            verify_attestation,
            ensure_engine_host,
            open_attestation_log,
            get_config,
            set_config,
            update_config,
            get_llm_cache_stats,
            wipe_llm_cache,
            bust_llm_cache_entry,
            read_llm_cache_entry,
            // dev_tracing — Settings → Development toggle
            dev_tracing_enabled,
            record_dev_trace,
            // Chatbot UI surface (issue #422)
            chatbot,
            chatbot_cancel,
            // Prewarm the local prefill cache on entering local mode (#1060)
            prewarm_local_chat,
            // Chatbot run selector (issue #507)
            read_cmds::chatbot_list_runs,
            chatbot_applied_binding,
            chatbot_select_run,
            // Chat transcript persistence (#453 — kept for back-compat;
            // migration reads the legacy path directly)
            chatbot_load_transcript,
            chatbot_save_transcript,
            // Conversation/thread picker (#565)
            chatbot_list_conversations,
            chatbot_load_conversation,
            chatbot_save_conversation,
            chatbot_new_conversation,
            chatbot_delete_conversation,
            chatbot_set_active_conversation,
            chatbot_rename_conversation,
        ]))
        .build(harness_context!(tauri::generate_context!()))
        .expect("error while building tauri application")
        .run(|app, event| {
            match event {
                tauri::RunEvent::ExitRequested { code, api, .. } => {
                    // A user window-close keeps the app + in-flight
                    // pipeline runs alive in the background. The runs are
                    // backend-driven (subprocess + Rust stdout-reader
                    // thread from `spawn_python_job`); the webview only
                    // polls for display, so destroying it does not stall
                    // progression. The Dock icon stays (default Regular
                    // activation policy, no windows required) and a Dock
                    // click recreates the window via `RunEvent::Reopen`.
                    //
                    // Everything else is a real quit: Cmd+Q / menu Quit,
                    // the updater's `app.exit` relaunch (`code` = Some),
                    // or a system logout/shutdown `terminate:`. Those
                    // SIGKILL active Python subprocesses and mark their
                    // runs "paused" so the user can resume after
                    // re-launch — without this, the subprocesses reparent
                    // to launchd and surface as ghost "cancelled" /
                    // "failed" states or duplicate same-mode runs.
                    let from_window_close =
                        WINDOW_CLOSE_TRIGGERED.swap(false, Ordering::SeqCst);
                    if exit_should_keep_alive(code, from_window_close) {
                        api.prevent_exit();
                    } else {
                        let state: tauri::State<AppState> = app.state();
                        cleanup_active_runs_on_exit(app, &state);
                    }
                }
                tauri::RunEvent::Exit => {
                    let state: tauri::State<AppState> = app.state();
                    cleanup_active_runs_on_exit(app, &state);
                }
                // Dock click on the windowless background app: rebuild
                // the main window from its config so size / min-size /
                // title stay the single source of truth in
                // tauri.conf.json (no hardcoded duplication here). The
                // window-state plugin restores the last geometry. The
                // guard skips the rebuild when a window is already up
                // (e.g. a Dock click while visible).
                #[cfg(target_os = "macos")]
                tauri::RunEvent::Reopen { .. } if app.webview_windows().is_empty() => {
                    match app.config().app.windows.first().cloned() {
                        Some(cfg) => {
                            if let Err(e) =
                                tauri::WebviewWindowBuilder::from_config(app, &cfg)
                                    .and_then(|b| b.build())
                            {
                                error!("Reopen: failed to recreate window: {}", e);
                            }
                        }
                        None => error!("Reopen: no window config to rebuild from"),
                    }
                }
                _ => {}
            }
        });
}

#[cfg(test)]
mod test_support;
