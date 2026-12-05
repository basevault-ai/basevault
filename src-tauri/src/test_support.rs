#![cfg(test)]
//! Shared test helpers for the per-module test blocks.

use crate::*;

/// Tests that mutate the `HOME` env var must hold this lock — Cargo's
/// default parallel runner would otherwise stomp HOME mid-test, and
/// state_root()/jobs_root()/vault_root() all read $HOME at call time.
/// Acquired at the top of every HOME-mutating test; released on drop.
pub(crate) static HOME_ENV_LOCK: Mutex<()> = Mutex::new(());

pub(crate) fn with_home_dir<F: FnOnce(&std::path::Path)>(f: F) {
    let guard = HOME_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let tmp = tempfile::tempdir().expect("tempdir");
    let prev = std::env::var("HOME").ok();
    // SAFETY: tests are serialized on HOME_ENV_LOCK so no other test reads
    // $HOME concurrently.
    unsafe { std::env::set_var("HOME", tmp.path()) };
    f(tmp.path());
    match prev {
        Some(v) => unsafe { std::env::set_var("HOME", v) },
        None => unsafe { std::env::remove_var("HOME") },
    }
    drop(guard);
}

/// The type folder a test run lands in: the `job_type` its sidecar body
/// records, else `full-pipeline` (the whole-pipeline job tests run).
fn type_folder(body: &serde_json::Value) -> &str {
    body.get("job_type").and_then(|v| v.as_str()).unwrap_or("full-pipeline")
}

/// Helper: drop a config.json in `<jobs>/<type>/<run_id>/`.
pub(crate) fn write_config_json(
    jobs_dir: &std::path::Path,
    run_id: &str,
    body: serde_json::Value,
) -> std::path::PathBuf {
    let dir = jobs_dir.join(type_folder(&body)).join(run_id);
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join("config.json");
    std::fs::write(&p, serde_json::to_string_pretty(&body).unwrap()).unwrap();
    p
}

/// Helper: write a jsonl event log under `<jobs>/<job_type>/<run_id>/`.
pub(crate) fn write_run_jsonl(
    jobs_dir: &std::path::Path,
    job_type: &str,
    run_id: &str,
    events: &[serde_json::Value],
) -> std::path::PathBuf {
    let dir = jobs_dir.join(job_type).join(run_id);
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join("llm-calls.jsonl");
    let body = events
        .iter()
        .map(|e| serde_json::to_string(e).unwrap())
        .collect::<Vec<_>>()
        .join("\n")
        + "\n";
    std::fs::write(&p, body).unwrap();
    dir
}

/// Stage-5 terminal marker — the canonical "the entire pipeline
/// finished" signal per `vault/os/dev/technical.md` § "Pipeline
/// Stages". Tests that need to exercise the completed branch
/// materialize this file.
pub(crate) fn write_last_stage_marker(run_dir: &std::path::Path) {
    let p = run_dir
        .join("stages")
        .join(stage_layout::EMBEDDINGS)
        .join("phase_1_marker.json");
    std::fs::create_dir_all(p.parent().unwrap()).unwrap();
    std::fs::write(&p, "{}").unwrap();
}

/// Spawn `sh -c <body>` and start a background reaper thread that
/// calls `child.wait()` as soon as the child exits. Returns the pid
/// + the JoinHandle of the reaper.
///
/// The reaper matters for `is_pid_alive` correctness: until the
/// parent calls wait(), an exited-child remains a zombie and
/// `kill(pid, 0)` keeps returning 0 (alive). Production reaps the
/// pipeline subprocess from the spawn_python_job thread; this helper
/// gives tests the same shape so `stop_pid_with_grace`'s polling
/// loop sees ESRCH promptly after the child obeys SIGTERM.
///
/// Bodies that should exit promptly on SIGTERM should `exec` the
/// leaf process so the PID belongs to that process directly (not a
/// sh wrapper that may swallow forwarded signals on macOS).
pub(crate) fn spawn_sh_child_with_reaper(
    body: &str,
) -> (u32, std::thread::JoinHandle<std::process::ExitStatus>) {
    let mut child = std::process::Command::new("sh")
        .arg("-c")
        .arg(body)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
        .expect("spawn sh child");
    let pid = child.id();
    let reaper = std::thread::spawn(move || child.wait().expect("wait"));
    (pid, reaper)
}

pub(crate) fn seed_vault_run(home: &std::path::Path, run_id: &str, files: &[(&str, &str)]) {
    let jobs = home.join(".basevault").join("jobs");
    let vault_run = home.join("Documents").join("BaseVault").join(run_id);
    std::fs::create_dir_all(&vault_run).unwrap();
    for (rel, body) in files {
        let p = vault_run.join(rel);
        if let Some(parent) = p.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        std::fs::write(p, body).unwrap();
    }
    // Also drop a shadow file at the home root so an escape attempt
    // has a real target to compare against.
    std::fs::write(home.join("escape-target.md"), "secret").unwrap();
    write_config_json(
        &jobs,
        run_id,
        serde_json::json!({
            "agent": "app",
            "vault_dir": vault_run.to_string_lossy(),
        }),
    );
}

pub(crate) fn seed_stages(home: &std::path::Path, run_id: &str) -> std::path::PathBuf {
    seed_vault_run(home, run_id, &[]);
    home.join(".basevault").join("jobs")
        .join("full-pipeline").join(run_id)
        .join("stages")
}

/// Flatten the entity *leaf* nodes out of the `Entities (...)` node,
/// which now nests them one level under per-`entity_type` group
/// dirs. Tests that only care about the leaf badge/rel_path (not
/// the grouping) use this so they stay shape-agnostic.
pub(crate) fn entity_leaves(entities_node: &TreeNode) -> Vec<&TreeNode> {
    entities_node
        .children
        .iter()
        .flat_map(|type_group| type_group.children.iter())
        .collect()
}

/// Seed a vault FILE source dir (`<home>/.basevault/vault/<key>/`)
/// with a facts bucket under the given stages dir name.
pub(crate) fn seed_source_facts(home: &std::path::Path, key: &str,
                     stages_name: &str, n_facts: usize) {
    let facts = home.join(".basevault").join("vault").join(key)
        .join(stages_name).join(stage_layout::EXTRACTION).join("facts");
    std::fs::create_dir_all(&facts).unwrap();
    let lines: String = (0..n_facts)
        .map(|i| format!("{{\"summary\":\"f{}\"}}\n", i))
        .collect();
    std::fs::write(facts.join("work.jsonl"), lines).unwrap();
}

pub(crate) fn make_run(jobs: &Path, name: &str, size: usize) {
    let store = jobs
        .join(name)
        .join("stages")
        .join(stage_layout::EMBEDDINGS)
        .join("vectors.db");
    std::fs::create_dir_all(store.parent().unwrap()).unwrap();
    std::fs::write(&store, vec![b'x'; size]).unwrap();
}
