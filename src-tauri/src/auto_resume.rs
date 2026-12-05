//! Startup auto-resume for involuntarily-interrupted ingestion jobs.
//!
//! When the app dies under a running job — a clean quit or a crash —
//! the work stops where it stopped. Consolidation recovers on its own
//! (its scheduler re-derives readiness from the dirty set), but
//! ingestion did not: a graceful close left the run `paused` behind a
//! manual Resume click, and a crash left it `failed`, which offered no
//! resume at all. This module closes that: every involuntarily-stopped
//! ingestion run re-fires on the next launch, by itself.
//!
//! Why re-running an interrupted job is safe with no new checkpoint
//! logic: a phase marker is written ONLY from a stage's `on_stage_done`
//! hook, so a stage cut off mid-flight leaves no marker and
//! `runner._resume_point` re-runs it. That is true of a SIGKILL exactly
//! as it is of a cooperative unwind. The stages that persist as they go
//! write whole units (patterns dumps a complete `<TOPIC>.json`), and
//! the one append-as-you-go stage repairs itself on re-entry
//! (`extraction._pre_extraction_preflight` truncates torn tails and
//! drops partial fact buckets before the LLM phase appends). So resume
//! is re-entrant against a crash, and this module only has to decide
//! WHICH runs to re-fire, and HOW MANY TIMES.

use crate::*;

/// How many automatic attempts a run gets before it's left alone. The
/// budget is spent only on attempts that make NO progress — see
/// [`AutoResumeLedger`] — so a large ingest that legitimately needs
/// several restarts to walk the stage ladder is never capped out,
/// while a job that dies at the same stage every launch goes quiet
/// after three and waits for a human.
pub(crate) const MAX_AUTO_RESUME_ATTEMPTS: u32 = 3;

/// Job types this pass re-fires. Consolidation is deliberately absent:
/// its own scheduler already re-derives ready sets and SUPERSEDES a
/// stale run (`cancel_active_consolidation_for_set`), so driving it
/// from here too would race that cancel-then-submit for no gain. The
/// set still gets consolidated — parity of outcome, not of mechanism.
const RESUMABLE_JOB_TYPES: [&str; 2] = ["ingestion-fast", "ingestion-full"];

/// Per-run auto-resume budget, persisted in the run dir as
/// `auto-resume.json`.
///
/// `markers` is the checkpoint signature: the number of phase markers
/// on disk at the time of the last attempt. Markers are only ever
/// written by a stage that finished, so the count is a monotonic
/// stand-in for "how far did the pipeline get". If it grew since the
/// last attempt, that attempt did real work and the budget resets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AutoResumeLedger {
    pub(crate) attempts: u32,
    pub(crate) markers: usize,
}

fn ledger_path(run_dir: &Path) -> PathBuf {
    run_dir.join("auto-resume.json")
}

pub(crate) fn read_ledger(run_dir: &Path) -> Option<AutoResumeLedger> {
    let text = std::fs::read_to_string(ledger_path(run_dir)).ok()?;
    let v: serde_json::Value = serde_json::from_str(&text).ok()?;
    Some(AutoResumeLedger {
        attempts: v.get("attempts").and_then(|a| a.as_u64()).unwrap_or(0) as u32,
        markers: v.get("markers").and_then(|m| m.as_u64()).unwrap_or(0) as usize,
    })
}

/// Atomic tmp+rename, same as `paused.flag` — a launch that dies while
/// writing this must not leave a torn budget that reads as attempt 0
/// and hands a poison job an unlimited retry.
pub(crate) fn write_ledger(run_dir: &Path, l: AutoResumeLedger) -> Result<(), String> {
    let p = ledger_path(run_dir);
    let tmp = run_dir.join("auto-resume.json.tmp");
    let body = serde_json::json!({
        "attempts": l.attempts,
        "markers": l.markers,
    })
    .to_string()
        + "\n";
    std::fs::write(&tmp, body).map_err(|e| format!("write tmp auto-resume.json: {}", e))?;
    std::fs::rename(&tmp, &p).map_err(|e| format!("rename auto-resume.json: {}", e))?;
    Ok(())
}

/// Count `stages/*/phase_*_marker.json` — the checkpoint signature.
pub(crate) fn count_phase_markers(run_dir: &Path) -> usize {
    let stages = run_dir.join("stages");
    let Ok(entries) = std::fs::read_dir(&stages) else { return 0 };
    let mut n = 0;
    for stage in entries.flatten() {
        let Ok(files) = std::fs::read_dir(stage.path()) else { continue };
        for f in files.flatten() {
            let name = f.file_name();
            let name = name.to_string_lossy();
            if name.starts_with("phase_") && name.ends_with("_marker.json") {
                n += 1;
            }
        }
    }
    n
}

/// The budget this launch would spend on `run_dir`, or None when the
/// run has exhausted it. Pure — `resume_budget` decides, the caller
/// commits the write.
pub(crate) fn next_attempt(
    prior: Option<AutoResumeLedger>,
    markers_now: usize,
) -> Option<AutoResumeLedger> {
    let attempts = match prior {
        // Progress since the last attempt → that attempt earned its
        // keep; start the budget over.
        Some(p) if markers_now > p.markers => 1,
        Some(p) => p.attempts.saturating_add(1),
        None => 1,
    };
    if attempts > MAX_AUTO_RESUME_ATTEMPTS {
        return None;
    }
    Some(AutoResumeLedger { attempts, markers: markers_now })
}

/// Should this run be auto-resumed? Fails CLOSED — every unknown is a
/// no. See `DerivedRunState::involuntary` for how the app-died signal
/// is recorded (an explicit `reason`, never inferred from prose).
pub(crate) fn is_auto_resumable(run_dir: &Path) -> bool {
    let derived = derive_run_state(run_dir);
    // Only an interruption qualifies. A user pause / cancel is intent
    // and stays put; a pipeline failure is a real failure and must not
    // be retried on every launch until someone looks at it.
    if !derived.involuntary {
        return false;
    }
    if !matches!(derived.status.as_str(), "paused" | "failed") {
        return false;
    }
    let Some(val) = read_run_state(run_dir) else { return false };
    // Only runs the APP started. A run stamped agent != "app" (a CLI, eval
    // or script run pointed at this jobs root) is hidden by `list_runs` on
    // the same field, so without this the app would resume a run it never
    // started and the user cannot even see in the runs list.
    if val.get("agent").and_then(|a| a.as_str()) != Some("app") {
        return false;
    }
    let job_type = val.get("job_type").and_then(|s| s.as_str()).unwrap_or("");
    RESUMABLE_JOB_TYPES.contains(&job_type)
}

/// Re-fire every ingestion run the app died under.
///
/// MUST run after `cleanup_orphaned_runs` — that sweep is what settles
/// crash orphans into the states this predicate reads. Ordering is
/// load-bearing, not stylistic.
///
/// Submits all eligible runs at once rather than serializing them.
/// On LOCAL the single generation lane means they interleave rather
/// than truly run in parallel, so the first job finishes later than it
/// would if we queued them — accepted deliberately (director's call:
/// parallel jobs are the direction of travel, and the consolidation
/// scheduler already fans out the same way).
pub(crate) fn auto_resume_interrupted_runs(app: &tauri::AppHandle) {
    use tauri::Manager;

    for sidecar in walk_run_configs() {
        let Some(run_dir) = sidecar.parent() else { continue };
        if !is_auto_resumable(run_dir) {
            continue;
        }
        let Some(run_id) = run_dir.file_name().and_then(|n| n.to_str()) else {
            continue;
        };

        let markers = count_phase_markers(run_dir);
        let Some(budget) = next_attempt(read_ledger(run_dir), markers) else {
            warn!(
                "auto_resume: {} exhausted its {} attempts without progress \
                 — leaving it for a human (manual Resume still works)",
                run_id, MAX_AUTO_RESUME_ATTEMPTS
            );
            continue;
        };
        // Record the attempt BEFORE submitting. A launch that crashes
        // during the resume it just started must still have spent the
        // budget — otherwise a job that reliably takes the app down
        // with it would be retried forever.
        if let Err(e) = write_ledger(run_dir, budget) {
            warn!("auto_resume: {} budget write failed ({}) — skipping", run_id, e);
            continue;
        }
        info!(
            "auto_resume: re-firing {} (attempt {}/{}, {} phase marker(s) on disk)",
            run_id, budget.attempts, MAX_AUTO_RESUME_ATTEMPTS, markers
        );
        // Reuse the user-click path verbatim — it already dispatches by
        // job_type into the right composition root and clears
        // paused.flag only on a successful submit.
        match resume_run(app.clone(), app.state::<AppState>(), run_id.to_string()) {
            Ok(_) => {}
            Err(e) => warn!("auto_resume: resume of {} failed: {}", run_id, e),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::*;

    /// Build a run dir with a job_type sidecar and a jsonl, then apply
    /// whichever terminal signal the case under test needs.
    fn run_dir_with(
        jobs: &Path,
        run_id: &str,
        job_type: &str,
        events: &[serde_json::Value],
    ) -> PathBuf {
        run_dir_for_agent(jobs, run_id, job_type, "app", events)
    }

    fn run_dir_for_agent(
        jobs: &Path,
        run_id: &str,
        job_type: &str,
        agent: &str,
        events: &[serde_json::Value],
    ) -> PathBuf {
        let dir = write_run_jsonl(jobs, job_type, run_id, events);
        std::fs::write(
            dir.join("config.json"),
            serde_json::json!({
                "job_type": job_type, "mode": "local", "inputs": [], "agent": agent,
            })
            .to_string(),
        )
        .unwrap();
        dir
    }

    fn cycle_start() -> serde_json::Value {
        serde_json::json!({"event": "cycle_start", "ts": "2026-07-22T12:00:00Z"})
    }

    // ── Budget arithmetic ────────────────────────────────────────────

    #[test]
    fn first_ever_attempt_is_one() {
        assert_eq!(
            next_attempt(None, 4),
            Some(AutoResumeLedger { attempts: 1, markers: 4 })
        );
    }

    #[test]
    fn stalled_attempt_spends_budget_then_gives_up() {
        // Same marker count every launch = the run dies at the same
        // stage. Budget drains and the run is left for a human.
        let mut prior = AutoResumeLedger { attempts: 1, markers: 4 };
        for expected in 2..=MAX_AUTO_RESUME_ATTEMPTS {
            let next = next_attempt(Some(prior), 4).expect("budget left");
            assert_eq!(next.attempts, expected);
            prior = next;
        }
        assert_eq!(
            next_attempt(Some(prior), 4),
            None,
            "a run that never advances stops being auto-resumed"
        );
    }

    #[test]
    fn progress_since_last_attempt_resets_the_budget() {
        // The case the cap must NOT punish: a big ingest that needs
        // several restarts, each one walking further up the ladder.
        let exhausted = AutoResumeLedger {
            attempts: MAX_AUTO_RESUME_ATTEMPTS,
            markers: 4,
        };
        assert_eq!(
            next_attempt(Some(exhausted), 5),
            Some(AutoResumeLedger { attempts: 1, markers: 5 }),
            "one more phase marker on disk proves the last attempt did real work"
        );
    }

    #[test]
    fn ledger_round_trips_through_disk() {
        let tmp = tempfile::tempdir().unwrap();
        let l = AutoResumeLedger { attempts: 2, markers: 7 };
        write_ledger(tmp.path(), l).unwrap();
        assert_eq!(read_ledger(tmp.path()), Some(l));
        assert!(!tmp.path().join("auto-resume.json.tmp").exists(), "tmp cleaned by rename");
    }

    #[test]
    fn missing_ledger_reads_none_not_zero() {
        let tmp = tempfile::tempdir().unwrap();
        assert_eq!(read_ledger(tmp.path()), None);
    }

    #[test]
    fn counts_markers_across_stages() {
        let tmp = tempfile::tempdir().unwrap();
        for (stage, phase) in [("00-ingestion", 1), ("00-ingestion", 2), ("03-extraction", 1)] {
            let d = tmp.path().join("stages").join(stage);
            std::fs::create_dir_all(&d).unwrap();
            std::fs::write(d.join(format!("phase_{}_marker.json", phase)), "{}").unwrap();
        }
        // A non-marker artifact in a stage dir must not inflate the count.
        std::fs::write(
            tmp.path().join("stages").join("03-extraction").join("facts.jsonl"),
            "",
        )
        .unwrap();
        assert_eq!(count_phase_markers(tmp.path()), 3);
        assert_eq!(count_phase_markers(&tmp.path().join("nope")), 0);
    }

    // ── The involuntary discriminator ────────────────────────────────

    #[test]
    fn paused_flag_reason_distinguishes_app_close_from_user_pause() {
        let tmp = tempfile::tempdir().unwrap();
        write_paused_flag(tmp.path(), true, Some("app closed mid-run")).unwrap();
        assert!(paused_flag_is_involuntary(tmp.path()));
        write_paused_flag(tmp.path(), false, None).unwrap();
        assert!(
            !paused_flag_is_involuntary(tmp.path()),
            "a user pause is intent — it must never auto-resume"
        );
    }

    #[test]
    fn legacy_prose_paused_flags_still_classify() {
        // Runs paused on disk before the body was structured. The two
        // app-close writers both led with the same clause; pause_run
        // wrote a bare "paused".
        let tmp = tempfile::tempdir().unwrap();
        for (body, expected) in [
            ("paused because the app was closed mid-run — resume to continue\n", true),
            ("paused because the app was closed while this run was active — resume to continue\n", true),
            ("paused\n", false),
        ] {
            std::fs::write(tmp.path().join("paused.flag"), body).unwrap();
            assert_eq!(paused_flag_is_involuntary(tmp.path()), expected, "body: {}", body);
        }
    }

    // ── Eligibility ──────────────────────────────────────────────────

    #[test]
    fn crashed_ingestion_is_auto_resumable_but_a_real_failure_is_not() {
        clear_derive_cache_for_tests();
        let tmp = tempfile::tempdir().unwrap();
        // The host died under it: cycle_error carries the reason.
        let crashed = run_dir_with(
            tmp.path(),
            "run-crash",
            "ingestion-full",
            &[
                cycle_start(),
                serde_json::json!({
                    "event": "cycle_error", "ts": "2026-07-22T12:05:00Z",
                    "reason": INVOLUNTARY_REASON,
                    "message": "the engine process exited while this job was running"}),
            ],
        );
        assert!(is_auto_resumable(&crashed));

        // The pipeline itself errored: no reason, so never retried.
        let broken = run_dir_with(
            tmp.path(),
            "run-broken",
            "ingestion-full",
            &[
                cycle_start(),
                serde_json::json!({
                    "event": "cycle_error", "ts": "2026-07-22T12:05:00Z",
                    "message": "job failed: model refused"}),
            ],
        );
        assert!(
            !is_auto_resumable(&broken),
            "a deterministic failure must not re-run on every launch"
        );
    }

    #[test]
    fn app_closed_pause_resumes_and_user_pause_does_not() {
        clear_derive_cache_for_tests();
        let tmp = tempfile::tempdir().unwrap();
        let dir = run_dir_with(tmp.path(), "run-paused", "ingestion-fast", &[cycle_start()]);

        write_paused_flag(&dir, true, Some("app closed")).unwrap();
        clear_derive_cache_for_tests();
        assert_eq!(derive_run_state_uncached(&dir).status, "paused");
        assert!(is_auto_resumable(&dir));

        write_paused_flag(&dir, false, None).unwrap();
        clear_derive_cache_for_tests();
        assert!(
            !is_auto_resumable(&dir),
            "the user pausing a run is an instruction to leave it alone"
        );
    }

    #[test]
    fn cancelled_and_completed_runs_are_never_resumed() {
        clear_derive_cache_for_tests();
        let tmp = tempfile::tempdir().unwrap();
        let cancelled = run_dir_with(
            tmp.path(),
            "run-cancel",
            "ingestion-full",
            &[
                cycle_start(),
                serde_json::json!({
                    "event": "cycle_cancelled", "ts": "2026-07-22T12:05:00Z",
                    "reason": "user"}),
            ],
        );
        assert!(!is_auto_resumable(&cancelled));

        let done = run_dir_with(tmp.path(), "run-done", "ingestion-full", &[cycle_start()]);
        write_last_stage_marker(&done);
        clear_derive_cache_for_tests();
        assert!(!is_auto_resumable(&done));
    }

    #[test]
    fn consolidation_is_left_to_its_own_scheduler() {
        clear_derive_cache_for_tests();
        let tmp = tempfile::tempdir().unwrap();
        let dir = run_dir_with(tmp.path(), "run-consol", "consolidation", &[cycle_start()]);
        write_paused_flag(&dir, true, Some("app closed")).unwrap();
        clear_derive_cache_for_tests();
        assert_eq!(
            derive_run_state_uncached(&dir).involuntary,
            true,
            "the interruption IS recorded — it's the job type that excludes it"
        );
        assert!(!is_auto_resumable(&dir));
    }

    #[test]
    fn hard_kill_with_host_atexit_terminator_is_resumable() {
        // What a SIGKILL of the running app ACTUALLY leaves, observed
        // live: the engine host outlives the app for a few seconds and
        // its atexit handler closes the cycle with
        // `cycle_end{reason:"atexit"}` — a terminator, but not a
        // completion — and nothing writes a paused.flag. The ladder
        // derives that closed, unfinished cycle as "paused"; with no
        // flag it is nobody's decision, so it must auto-resume.
        clear_derive_cache_for_tests();
        let tmp = tempfile::tempdir().unwrap();
        let dir = run_dir_with(
            tmp.path(),
            "run-atexit",
            "ingestion-full",
            &[
                cycle_start(),
                serde_json::json!({
                    "event": "cycle_end", "ts": "2026-07-22T12:01:00Z",
                    "reason": "atexit"}),
            ],
        );
        let s = derive_run_state_uncached(&dir);
        assert_eq!(s.status, "paused", "atexit closes the cycle without completing it");
        assert!(s.involuntary);
        assert!(is_auto_resumable(&dir));
    }

    #[test]
    fn hard_app_crash_shape_is_resumable() {
        // What a hard crash ACTUALLY leaves — confirmed by SIGKILLing a
        // live run: a cycle_start whose pid is now dead, no terminator,
        // and NO paused.flag (no sweep survived to write one). The
        // ladder derives "paused" from the dead pid. Since every
        // voluntary pause writes a flag, flagless-paused is by
        // definition nobody's decision — treating it as unknown
        // provenance would strand the commonest crash of all.
        clear_derive_cache_for_tests();
        let tmp = tempfile::tempdir().unwrap();
        let dir = run_dir_with(
            tmp.path(),
            "run-deadpid",
            "ingestion-full",
            &[serde_json::json!({
                "event": "cycle_start", "ts": "2026-07-22T12:00:00Z",
                "pid": 999_999_u64})],
        );
        let s = derive_run_state_uncached(&dir);
        assert_eq!(s.status, "paused", "dead pid, no terminator");
        assert!(s.involuntary);
        assert!(is_auto_resumable(&dir));
    }

    #[test]
    fn only_runs_the_app_started_are_resumed() {
        // A CLI / eval / script run in this jobs root stamps
        // agent != "app". Resuming one would re-fire work the user never
        // started from the app and cannot see in the runs list — `list_runs`
        // filters on the same field.
        clear_derive_cache_for_tests();
        let tmp = tempfile::tempdir().unwrap();
        for (agent, resumable) in [("app", true), ("experiment", false), ("cli", false)] {
            let dir = run_dir_for_agent(
                tmp.path(),
                &format!("run-{}", agent),
                "ingestion-full",
                agent,
                &[serde_json::json!({
                    "event": "cycle_start", "ts": "2026-07-22T12:00:00Z",
                    "pid": 999_999_u64})],
            );
            clear_derive_cache_for_tests();
            assert!(
                derive_run_state_uncached(&dir).involuntary,
                "agent={} is interrupted either way", agent
            );
            assert_eq!(
                is_auto_resumable(&dir), resumable,
                "agent={} should{} auto-resume", agent,
                if resumable { "" } else { " NOT" }
            );
        }
    }

    #[test]
    fn a_whole_pipeline_run_is_never_resumed() {
        // A full-pipeline run (an eval or test run) in exactly the
        // flagless-paused shape above must not wake up at launch — the
        // job_type filter is what holds it back.
        clear_derive_cache_for_tests();
        let tmp = tempfile::tempdir().unwrap();
        let dir = run_dir_with(
            tmp.path(),
            "run-whole",
            "full-pipeline",
            &[serde_json::json!({
                "event": "cycle_start", "ts": "2026-07-22T12:00:00Z",
                "pid": 999_999_u64})],
        );
        assert!(derive_run_state_uncached(&dir).involuntary);
        assert!(!is_auto_resumable(&dir));
    }
}
