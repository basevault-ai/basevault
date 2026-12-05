//! Store-root resolvers — the single "where does data live" source for
//! the shell. Every app directory hangs off `state_root()` (`~/.basevault`)
//! or the user-configured vault root. Rust derives these from `HOME`/config
//! and exports the relevant ones to the Python sidecar as
//! `BASEVAULT_*_ROOT` env vars; the sidecar reads those overrides, the shell
//! itself does not.

use std::path::PathBuf;
use std::sync::OnceLock;

/// `~/.basevault` — Unix-convention app state dir. Jobs, run sidecars,
/// migration marker, and any future internal bookkeeping live here.
pub(crate) fn state_root() -> PathBuf {
    std::env::var("HOME")
        .map(|h| PathBuf::from(h).join(".basevault"))
        .unwrap_or_else(|_| PathBuf::from("/tmp/BaseVault-state"))
}

/// `~/.basevault/jobs/` — every job's home. Pipeline runs live in run
/// dirs under `jobs/<type>/<run-id>/` (see `PIPELINE_JOB_TYPES`); the
/// `attestation/` and `prewarm/` folders beside them hold one small
/// pretty-JSON record per job instead. `list_jobs` merges both with the
/// chat conversations (`chats/`). Passed to the sidecar as
/// `BASEVAULT_JOBS_ROOT`, so both sides resolve the same root.
///
/// Runs made before this layout (flat `~/.basevault/logs/<run>/`) are not
/// read: the single-vault app starts from a clean sheet and leaves them on
/// disk untouched.
pub(crate) fn jobs_root() -> PathBuf {
    state_root().join("jobs")
}

/// The job types that run the pipeline and so own a run dir, each under
/// its own `jobs/<type>/` folder. The folder name IS the type string a
/// run records in its config. `full-pipeline` is the whole-pipeline job
/// the eval sweeps and tests run; the app never starts one, but listing
/// it keeps one walk for every run dir. Must equal the sidecar's
/// `engine.common.store_roots.PIPELINE_JOB_TYPES` (a test below compares
/// the two).
pub(crate) const PIPELINE_JOB_TYPES: [&str; 4] =
    ["ingestion-fast", "ingestion-full", "consolidation", "full-pipeline"];

/// Whether `name` is one plain path component: not empty, not `.` or
/// `..`, no separator. Run ids and job types come in from the page and
/// from disk; only such a name may be joined under `jobs_root()`, so an id
/// can never resolve (or delete) anything outside its type folder.
pub(crate) fn is_leaf_name(name: &str) -> bool {
    !name.is_empty()
        && name != "."
        && name != ".."
        && !name.contains(['/', '\\', '\0'])
}

/// The run dir of a pipeline job: `jobs/<job_type>/<run_id>`, or `None`
/// when either part is not a plain name (see `is_leaf_name`).
pub(crate) fn run_dir_for(job_type: &str, run_id: &str) -> Option<PathBuf> {
    (is_leaf_name(job_type) && is_leaf_name(run_id))
        .then(|| jobs_root().join(job_type).join(run_id))
}

/// Every pipeline run dir, across all job type folders.
pub(crate) fn all_run_dirs() -> Vec<PathBuf> {
    let root = jobs_root();
    let mut out = Vec::new();
    for job_type in PIPELINE_JOB_TYPES {
        let Ok(entries) = std::fs::read_dir(root.join(job_type)) else { continue };
        out.extend(entries.flatten().map(|e| e.path()).filter(|p| p.is_dir()));
    }
    out
}

/// `~/.basevault/sessions/` — per-app-launch session dirs. One dir is
/// minted per Tauri-app-launch and reused for the lifetime of the
/// process (the Tauri shell + every Python subprocess it spawns).
/// Holds session-scoped artifacts: `app.log` (the Rust shell's
/// rotating log) and future session-scoped diagnostics.
/// Run-scoped logs (`llm-calls.jsonl`, `run.log`, …) stay in the run
/// dir under `~/.basevault/jobs/<type>/<run-id>/`; conversation-scoped
/// logs stay in the convo dir.
pub(crate) fn sessions_root() -> PathBuf {
    state_root().join("sessions")
}

/// Per-app-launch session dir, minted on first call and cached for
/// the lifetime of the process. Path shape:
/// `~/.basevault/sessions/<iso-z>-<short_id>/`. Passed to every
/// Python subprocess via `BASEVAULT_SESSION_DIR` so the shell + all
/// subprocesses share one session dir per launch.
static SESSION_DIR: OnceLock<PathBuf> = OnceLock::new();
pub(crate) fn session_dir() -> PathBuf {
    SESSION_DIR.get_or_init(|| {
        let name = format!("{}-{}", crate::iso_z(), crate::short_id());
        let dir = sessions_root().join(&name);
        let _ = std::fs::create_dir_all(&dir);
        dir
    }).clone()
}

/// Hard default, unaware of user config — only used inside migration
/// (which runs before any config can be trusted) and as the fallback
/// below. Consumer code should call `vault_root()`.
pub(crate) fn default_vault_root() -> PathBuf {
    std::env::var("HOME")
        .map(|h| PathBuf::from(h).join("Documents").join("BaseVault"))
        .unwrap_or_else(|_| PathBuf::from("/tmp/BaseVault"))
}

/// User-visible, Obsidian-browseable vault root. Reads
/// `obsidian_vault_path` from `~/.basevault/config.json`; falls back to
/// `~/Documents/BaseVault/` when not set. Contains a flat list of per-run
/// vault dirs (one dir per pipeline run). Honored by both Rust commands
/// and the Python runner (via the `BASEVAULT_VAULT_ROOT` env var passed
/// from `spawn_python_job`).
pub(crate) fn vault_root() -> PathBuf {
    crate::get_config()
        .get("obsidian_vault_path")
        .and_then(|v| v.as_str())
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(default_vault_root)
}

/// The `~/.basevault/vault/` state dir — per-file (`file-<key>/`) and
/// per-set (`set-<id>/`) most-recent state, each mirroring a run's
/// `stages/` layout. Distinct from `vault_root()` (the Obsidian export).
pub(crate) fn vault_state_root() -> PathBuf {
    state_root().join("vault")
}

/// Chat conversation data root — `~/.basevault/chats`. Chats are USER
/// conversation data, not run logs, so they deliberately live OUTSIDE
/// the jobs tree (`jobs_root()`). Rust uses the canonical app path and
/// passes it to the sidecar as `BASEVAULT_CHATS_ROOT`; absent an
/// override the sidecar resolves the same `~/.basevault/chats`.
pub(crate) fn chats_root() -> PathBuf {
    state_root().join("chats")
}

/// Back-compat alias for the legacy #453 single-transcript location
/// (`chats/transcript.json`). The per-conversation dirs (#565) now live
/// directly under the same root; `transcript.json` is a plain file so
/// `list_convos()` ignores it (not a dir, doesn't parse).
pub(crate) fn chats_dir() -> PathBuf {
    chats_root()
}

/// The conversation-directory root (#565): one `<ISO-Z>-<sid>/` dir
/// per thread, directly under `chats_root()`. Moved here from
/// `logs/chatbot/` — chats are user data, not run logs (human
/// call on #568).
pub(crate) fn convos_root() -> PathBuf {
    chats_root()
}

pub(crate) fn cache_root() -> PathBuf {
    state_root().join("cache")
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::test_support::*;

    #[test]
    fn cache_root_lives_under_state_root() {
        with_home_dir(|home| {
            let p = cache_root();
            assert!(p.starts_with(home), "{:?}", p);
            assert!(p.ends_with("cache"));
        });
    }

    #[test]
    fn every_pipeline_job_type_has_its_own_run_folder() {
        with_home_dir(|home| {
            let jobs = home.join(".basevault").join("jobs");
            for (i, job_type) in PIPELINE_JOB_TYPES.iter().enumerate() {
                let d = run_dir_for(job_type, &format!("2026-12-01T00-00-0{i}Z-abcd")).unwrap();
                assert_eq!(d.parent().unwrap(), jobs.join(job_type));
                std::fs::create_dir_all(&d).unwrap();
            }
            // Job records and a run left in the old flat logs/ are not run dirs.
            std::fs::create_dir_all(jobs.join("attestation").join("x")).unwrap();
            std::fs::create_dir_all(home.join(".basevault/logs/old")).unwrap();
            let mut types: Vec<String> = all_run_dirs()
                .iter()
                .map(|d| d.parent().unwrap().file_name().unwrap().to_string_lossy().into_owned())
                .collect();
            types.sort();
            let mut want: Vec<String> = PIPELINE_JOB_TYPES.iter().map(|s| s.to_string()).collect();
            want.sort();
            assert_eq!(types, want);
        });
    }

    #[test]
    fn a_run_id_that_is_not_a_plain_name_has_no_run_dir() {
        with_home_dir(|_home| {
            for bad in ["", ".", "..", "../x", "a/b", "/etc", "x\\y", "x\0y"] {
                assert_eq!(run_dir_for("ingestion-fast", bad), None, "{bad:?}");
                assert_eq!(run_dir_for(bad, "2026-12-01T00-00-00Z-abcd"), None, "{bad:?}");
            }
            assert!(run_dir_for("ingestion-fast", "2026-12-01T00-00-00Z-abcd").is_some());
        });
    }

    /// Rust and the Python sidecar must agree on every run folder: a type
    /// one side knows and the other does not is a run the other side
    /// never finds.
    #[test]
    fn pipeline_job_types_match_the_sidecar() {
        let py = include_str!("../../python/engine/common/store_roots.py");
        let line = py
            .lines()
            .find(|l| l.starts_with("PIPELINE_JOB_TYPES = ("))
            .expect("PIPELINE_JOB_TYPES in store_roots.py");
        let py_types: Vec<&str> = line
            .split('"')
            .skip(1)
            .step_by(2)
            .collect();
        assert_eq!(py_types, PIPELINE_JOB_TYPES.to_vec());
    }

    #[test]
    fn default_vault_root_lands_under_home_documents() {
        with_home_dir(|home| {
            let v = default_vault_root();
            assert_eq!(v, home.join("Documents").join("BaseVault"));
        });
    }
}
