//! Read-only commands, served OFF the main thread.
//!
//! A non-async `#[tauri::command]` runs on the main thread — the same thread
//! that delivers every click and keystroke to the window. These readers walk
//! the vault, the run logs and the job ledger, and the page re-issues them
//! every 250-500 ms while any job runs; on a real-size vault one round of
//! them costs more than that interval, so a synchronous version kept the
//! main thread permanently busy and input waited for minutes. Each command
//! here hands its reader to Tauri's blocking pool and awaits it, so a slow
//! read only delays its own panel's data.
//!
//! The readers themselves stay plain functions in their modules (callable
//! from Rust and tests); only the IPC entry points live here. Command names
//! are unchanged, so the page's `invoke` calls and the dev write guard's
//! classification (`ui_driver::class_of`) are unaffected.
//!
//! Concurrency: these now run in parallel with each other and with the
//! main-thread commands. The locks they reach (the run-state derive cache,
//! the llm-stats cache, live-token state, the selected chat source) are
//! leaf locks taken briefly, never across file IO and never nested, so no
//! lock-order inversion is possible. The page keeps each read single-flight
//! (src/singleFlight.js), which bounds how many are in flight at once.

use crate::{
    chatbot_list_runs_for, estimate_work as estimate_work_on, expand_paths as expand_paths_on,
    list_jobs as list_jobs_on, list_runs as list_runs_on, run_read, stat_paths as stat_paths_on,
    check_added_files as check_added_files_on, AddCheck,
    staged_files_needing_ingest as staged_files_needing_ingest_on, vault_export_source as vault_export_source_on,
    AppState, ChatbotRunOption, FactRecord, PathSize, TreeNode, VaultInput, VaultSection, WorkEstimate,
};
use serde_json::Value;
use std::sync::atomic::{AtomicUsize, Ordering};
use tauri::Manager;

// Reads in flight right now, and the most seen at once. The page keeps
// each read single-flight, so this stays bounded by the number of distinct
// reads on screen; a new peak is logged so a pile-up shows in app.log.
static IN_FLIGHT: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

struct InFlight;
impl InFlight {
    fn enter() -> Self {
        let now = IN_FLIGHT.fetch_add(1, Ordering::SeqCst) + 1;
        if now > PEAK.fetch_max(now, Ordering::SeqCst) {
            log::info!("read_cmds: {now} reads in flight (new peak)");
        }
        InFlight
    }
}
impl Drop for InFlight {
    fn drop(&mut self) {
        IN_FLIGHT.fetch_sub(1, Ordering::SeqCst);
    }
}

/// Run a blocking read on Tauri's blocking pool and await its result.
async fn off_main<T: Send + 'static>(read: impl FnOnce() -> T + Send + 'static) -> Result<T, String> {
    let _counted = InFlight::enter();
    tauri::async_runtime::spawn_blocking(read)
        .await
        .map_err(|e| format!("read failed: {e}"))
}

// ── jobs / runs ─────────────────────────────────────────────────────────────

#[tauri::command]
pub(crate) async fn list_jobs() -> Result<Vec<Value>, String> {
    off_main(list_jobs_on).await
}

#[tauri::command]
pub(crate) async fn list_runs() -> Result<Vec<Value>, String> {
    off_main(list_runs_on).await
}

#[tauri::command]
pub(crate) async fn read_run_llm_stats(run_id: String) -> Result<Value, String> {
    off_main(move || run_read::read_run_llm_stats(run_id)).await
}

#[tauri::command]
pub(crate) async fn chatbot_list_runs(app: tauri::AppHandle) -> Result<Vec<ChatbotRunOption>, String> {
    off_main(move || chatbot_list_runs_for(&app.state::<AppState>())).await
}

#[tauri::command]
pub(crate) async fn staged_files_needing_ingest(app: tauri::AppHandle) -> Result<Vec<String>, String> {
    off_main(move || staged_files_needing_ingest_on(app)).await
}

// ── inputs ──────────────────────────────────────────────────────────────────

#[tauri::command]
pub(crate) async fn expand_paths(paths: Vec<String>) -> Result<crate::ExpandedPaths, String> {
    off_main(move || expand_paths_on(paths)).await
}

#[tauri::command]
pub(crate) async fn check_added_files(app: tauri::AppHandle, paths: Vec<String>, loaded: Vec<String>) -> Result<AddCheck, String> {
    off_main(move || check_added_files_on(app, paths, loaded)).await
}

#[tauri::command]
pub(crate) async fn stat_paths(paths: Vec<String>) -> Result<Vec<PathSize>, String> {
    off_main(move || stat_paths_on(paths)).await
}

#[tauri::command]
pub(crate) async fn estimate_work(paths: Vec<String>) -> Result<WorkEstimate, String> {
    off_main(move || estimate_work_on(paths)).await
}

#[tauri::command]
pub(crate) async fn vault_export_source() -> Result<Option<String>, String> {
    off_main(vault_export_source_on).await
}

// ── vault / run trees and inputs ────────────────────────────────────────────

#[tauri::command]
pub(crate) async fn list_run_tree(run_id: String) -> Result<Vec<TreeNode>, String> {
    off_main(move || run_read::list_run_tree(run_id)).await
}

#[tauri::command]
pub(crate) async fn list_source_tree(source: String) -> Result<Vec<TreeNode>, String> {
    off_main(move || run_read::list_source_tree(source)).await
}

#[tauri::command]
pub(crate) async fn list_vault_inputs() -> Result<Vec<VaultInput>, String> {
    off_main(run_read::list_vault_inputs).await
}

#[tauri::command]
pub(crate) async fn list_vault_input_sections(file_key: String) -> Result<Vec<VaultSection>, String> {
    off_main(move || run_read::list_vault_input_sections(file_key)).await
}

#[tauri::command]
pub(crate) async fn read_run_preprocessed_inputs(run_id: String) -> Result<Value, String> {
    off_main(move || run_read::read_run_preprocessed_inputs(run_id)).await
}

#[tauri::command]
pub(crate) async fn read_source_preprocessed_inputs(source: String) -> Result<Value, String> {
    off_main(move || run_read::read_source_preprocessed_inputs(source)).await
}

#[tauri::command]
pub(crate) async fn read_run_file(run_id: String, rel_path: String) -> Result<String, String> {
    off_main(move || run_read::read_run_file(run_id, rel_path)).await?
}

#[tauri::command]
pub(crate) async fn read_source_file(source: String, rel_path: String) -> Result<String, String> {
    off_main(move || run_read::read_source_file(source, rel_path)).await?
}

#[tauri::command]
pub(crate) async fn vault_document_source(rel_path: String) -> Result<Option<String>, String> {
    off_main(move || run_read::vault_document_source(rel_path)).await
}

// ── stage records ───────────────────────────────────────────────────────────

#[tauri::command]
pub(crate) async fn read_run_facts(run_id: String) -> Result<Vec<FactRecord>, String> {
    off_main(move || run_read::read_run_facts(run_id)).await
}

#[tauri::command]
pub(crate) async fn read_source_facts(source: String) -> Result<Vec<FactRecord>, String> {
    off_main(move || run_read::read_source_facts(source)).await
}

#[tauri::command]
pub(crate) async fn read_run_facts_for_topic(run_id: String, topic: String) -> Result<Vec<Value>, String> {
    off_main(move || run_read::read_run_facts_for_topic(run_id, topic)).await
}

#[tauri::command]
pub(crate) async fn read_source_facts_for_topic(source: String, topic: String) -> Result<Vec<Value>, String> {
    off_main(move || run_read::read_source_facts_for_topic(source, topic)).await
}

#[tauri::command]
pub(crate) async fn read_run_facts_all(run_id: String) -> Result<Value, String> {
    off_main(move || run_read::read_run_facts_all(run_id)).await
}

#[tauri::command]
pub(crate) async fn read_source_facts_all(source: String) -> Result<Value, String> {
    off_main(move || run_read::read_source_facts_all(source)).await
}

#[tauri::command]
pub(crate) async fn read_run_entities(run_id: String) -> Result<Value, String> {
    off_main(move || run_read::read_run_entities(run_id)).await
}

#[tauri::command]
pub(crate) async fn source_availability(
    source: String,
) -> Result<run_read::SourceAvailability, String> {
    off_main(move || run_read::source_availability(&source)).await
}

#[tauri::command]
pub(crate) async fn read_source_entities(source: String) -> Result<Value, String> {
    off_main(move || run_read::read_source_entities(source)).await
}

#[tauri::command]
pub(crate) async fn read_run_entity(run_id: String, entity_id: String) -> Result<Value, String> {
    off_main(move || run_read::read_run_entity(run_id, entity_id)).await
}

#[tauri::command]
pub(crate) async fn read_source_entity(source: String, entity_id: String) -> Result<Value, String> {
    off_main(move || run_read::read_source_entity(source, entity_id)).await
}

#[tauri::command]
pub(crate) async fn read_run_patterns_for_topic(run_id: String, topic: String) -> Result<Vec<Value>, String> {
    off_main(move || run_read::read_run_patterns_for_topic(run_id, topic)).await
}

#[tauri::command]
pub(crate) async fn read_source_patterns_for_topic(source: String, topic: String) -> Result<Vec<Value>, String> {
    off_main(move || run_read::read_source_patterns_for_topic(source, topic)).await
}

#[tauri::command]
pub(crate) async fn read_run_patterns_all(run_id: String) -> Result<Value, String> {
    off_main(move || run_read::read_run_patterns_all(run_id)).await
}

#[tauri::command]
pub(crate) async fn read_source_patterns_all(source: String) -> Result<Value, String> {
    off_main(move || run_read::read_source_patterns_all(source)).await
}

#[tauri::command]
pub(crate) async fn read_run_insights(run_id: String) -> Result<Value, String> {
    off_main(move || run_read::read_run_insights(run_id)).await
}

#[tauri::command]
pub(crate) async fn read_source_insights(source: String) -> Result<Value, String> {
    off_main(move || run_read::read_source_insights(source)).await
}

#[tauri::command]
pub(crate) async fn read_run_actions(run_id: String) -> Result<Value, String> {
    off_main(move || run_read::read_run_actions(run_id)).await
}

#[tauri::command]
pub(crate) async fn read_source_actions(source: String) -> Result<Value, String> {
    off_main(move || run_read::read_source_actions(source)).await
}
