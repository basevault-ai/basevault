use crate::*;

/// Overlay derived dynamic state from llm-calls.jsonl onto a run record.
///
/// Sets `status` / `progress` / `duration_ms` / `updated_at` from values
/// walked from the append-only event log; derivation is the source of
/// truth. When derivation returns "unknown" (no cycle markers yet), the
/// record's existing status is left alone.
pub(crate) fn overlay_derived_dynamic_fields(
    target: &mut serde_json::Value,
    run_dir: &Path,
) {
    let derived = derive_run_state(run_dir);
    let Some(obj) = target.as_object_mut() else { return };

    if derived.status != "unknown" {
        obj.insert(
            "status".into(),
            serde_json::Value::String(derived.status.clone()),
        );
    }
    // Progress: synthesize an object compatible with the JSX shape so
    // the existing run-row reads of progress.completed / .in_flight_calls
    // / .stage continue to work without changes.
    let mut prog = serde_json::Map::new();
    if let Some(stage) = &derived.progress.stage {
        prog.insert("stage".into(), serde_json::Value::String(stage.clone()));
    }
    prog.insert(
        "completed".into(),
        serde_json::Value::Number(derived.progress.completed.into()),
    );
    prog.insert(
        "in_flight_calls".into(),
        serde_json::Value::Number(derived.progress.in_flight_calls.into()),
    );
    if let Some(t) = derived.progress.total {
        prog.insert("total".into(), serde_json::Value::Number(t.into()));
    }
    if let Some(eta) = derived.progress.eta_seconds {
        if let Some(n) = serde_json::Number::from_f64(eta) {
            prog.insert("eta_seconds".into(), serde_json::Value::Number(n));
        }
    }
    if let Some(bp) = derived.progress.bar_position {
        if let Some(n) = serde_json::Number::from_f64(bp) {
            prog.insert("bar_position".into(), serde_json::Value::Number(n));
        }
    }
    // Surface the latest tick's wall-clock + per-stage timing fields
    // so the JSX can interpolate `bar_position` over elapsed time
    // between ticks. Single-call stages don't fan out begin/end events
    // — the bar would freeze on the last tick's value for the entire
    // call without the `bar_position_at` anchor + `stage_eta_seconds`
    // for client-side time extrapolation.
    if let Some(ts) = &derived.progress.bar_position_at {
        prog.insert(
            "bar_position_at".into(),
            serde_json::Value::String(ts.clone()),
        );
    }
    if let Some(seta) = derived.progress.stage_eta_seconds {
        if let Some(n) = serde_json::Number::from_f64(seta) {
            prog.insert("stage_eta_seconds".into(), serde_json::Value::Number(n));
        }
    }
    if let Some(eis) = derived.progress.elapsed_in_stage {
        if let Some(n) = serde_json::Number::from_f64(eis) {
            prog.insert("elapsed_in_stage".into(), serde_json::Value::Number(n));
        }
    }
    // Carry over any progress fields the record already carries that
    // derivation doesn't know about. Only fill missing keys;
    // derivation wins where both have data.
    if let Some(existing_prog) = obj.get("progress").and_then(|v| v.as_object()) {
        for (k, v) in existing_prog {
            prog.entry(k.clone()).or_insert_with(|| v.clone());
        }
    }
    obj.insert("progress".into(), serde_json::Value::Object(prog));

    if let Some(d) = derived.duration_ms {
        obj.insert(
            "duration_ms".into(),
            serde_json::Value::Number(d.into()),
        );
    }
    if let Some(u) = derived.updated_at {
        obj.insert("updated_at".into(), serde_json::Value::String(u));
    }
    if let Some(e) = derived.error {
        obj.insert("error".into(), serde_json::Value::String(e));
    }
    if let Some(p) = derived.pid {
        obj.insert("pid".into(), serde_json::Value::Number(p.into()));
    }
    // Surface entities-stage decisions the runner emits as
    // `entities_decision` events. Land them on run_config so the
    // JSX RunDetails component reads `run.run_config.subject_resolution`
    // / `.bundle_mode` without forking on origin.
    if derived.subject_resolution.is_some() || derived.bundle_mode.is_some() {
        let cfg_existing = obj.get("run_config").cloned();
        let mut cfg_obj = match cfg_existing {
            Some(serde_json::Value::Object(m)) => m,
            _ => serde_json::Map::new(),
        };
        if let Some(sr) = derived.subject_resolution {
            cfg_obj.insert("subject_resolution".into(), sr);
        }
        if let Some(bm) = derived.bundle_mode {
            cfg_obj.insert("bundle_mode".into(), serde_json::Value::Bool(bm));
        }
        obj.insert("run_config".into(), serde_json::Value::Object(cfg_obj));
    }
}

/// Overlay `warnings` + `llm_cache` blocks onto the run record from
/// the materialized rollup. Issue #189 — llm-stats.json is no longer
/// written, so this always materializes from llm-calls.jsonl +
/// config.json. The legacy llm-stats.json file is read only for very
/// old runs whose jsonl is missing/empty (covers the file-fallback
/// case in the issue's acceptance criteria).
///
/// Same code path running and finished — the live banner sees the
/// same numbers the post-rollup view did before #189 (leaf-aware
/// outcomes, chain-aware sampled bucketing, etc.).
pub(crate) fn overlay_rollup_warnings_and_cache(
    target: &mut serde_json::Value,
    run_dir: &Path,
) {
    // Materialize first — the canonical path. Null when the jsonl is
    // missing/empty. Shared, not copied: only two summary fields are read.
    let materialized = materialize_llm_stats_shared(run_dir);
    let legacy: serde_json::Value;
    let rollup: &serde_json::Value = if !materialized.is_null() {
        &materialized
    } else {
        // Legacy fallback: very old runs may have llm-stats.json on
        // disk without an llm-calls.jsonl (pre-#165 dump format).
        let path = run_dir.join("llm-stats.json");
        if !path.exists() { return; }
        let Ok(text) = std::fs::read_to_string(&path) else { return };
        let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) else { return };
        legacy = v;
        &legacy
    };
    let Some(obj) = target.as_object_mut() else { return };
    if let Some(w) = rollup.get("warnings") {
        obj.entry("warnings".to_string()).or_insert_with(|| w.clone());
    }
    if let Some(c) = rollup.get("llm_cache") {
        obj.entry("llm_cache".to_string()).or_insert_with(|| c.clone());
    }
}

/// List all app-owned runs under `~/.basevault/jobs/<type>/`,
/// newest-first. A dev run (script, smoke, sweep, test, ad-hoc CLI)
/// pointed at this jobs root stamps agent!="app"; the `agent == "app"`
/// filter below keeps it out of the list.
///
/// Each entry is built from:
///   1. config.json — STATIC fields.
///   2. Dynamic state derived from llm-calls.jsonl + filesystem markers
///      (status, progress, duration_ms, updated_at, error, pid).
/// Derivation is mtime-cached so this command stays cheap on the
/// 500ms refresh cadence.
pub(crate) fn list_runs() -> Vec<serde_json::Value> {
    let mut out: Vec<serde_json::Value> = Vec::new();
    for sidecar in walk_run_configs() {
        let Ok(text) = std::fs::read_to_string(&sidecar) else { continue };
        let Ok(mut val) = serde_json::from_str::<serde_json::Value>(&text) else { continue };
        let agent = val.get("agent").and_then(|a| a.as_str()).unwrap_or("");
        if agent != "app" {
            continue;
        }
        let Some(run_dir) = sidecar.parent() else { continue };
        overlay_derived_dynamic_fields(&mut val, run_dir);
        overlay_rollup_warnings_and_cache(&mut val, run_dir);
        // Augment with vault_exists so the UI can distinguish "vault ready"
        // from "vault missing (deleted in Finder)" and offer a regen action
        // on completed-but-vaultless runs.
        let vault_exists = val
            .get("vault_dir")
            .and_then(|v| v.as_str())
            .map(|s| std::path::Path::new(s).exists())
            .unwrap_or(false);
        // Perma-id fallback (Fix B): the run dir name is `<iso-z>-<id>`
        // and is the immutable record. If the sidecar JSON has no
        // usable `short_id` (a `config.json` written before the
        // provider/model pick), derive both `run_id` and `short_id`
        // from the dir leaf so the perma-id is never lost from the UI.
        let dir_leaf = run_dir
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("")
            .to_string();
        if let Some(obj) = val.as_object_mut() {
            obj.insert("vault_exists".into(), serde_json::Value::Bool(vault_exists));
            let has_run_id = obj
                .get("run_id")
                .and_then(|v| v.as_str())
                .map(|s| !s.is_empty())
                .unwrap_or(false);
            if !has_run_id && !dir_leaf.is_empty() {
                obj.insert(
                    "run_id".into(),
                    serde_json::Value::String(dir_leaf.clone()),
                );
            }
            let has_short_id = obj
                .get("short_id")
                .and_then(|v| v.as_str())
                .map(|s| !s.is_empty())
                .unwrap_or(false);
            if !has_short_id {
                if let Some(sid) = short_id_from_run_name(&dir_leaf) {
                    obj.insert("short_id".into(), serde_json::Value::String(sid));
                }
            }
        }
        out.push(val);
    }
    out.sort_by(|a, b| {
        let ak = a.get("created_at").and_then(|v| v.as_str()).unwrap_or("");
        let bk = b.get("created_at").and_then(|v| v.as_str()).unwrap_or("");
        bk.cmp(ak)
    });
    out
}

// ── The unified jobs list (#1064) ────────────────────────────────────────────
// `list_jobs` merges every job type into ONE newest-first list for the left
// panel: pipeline runs (logs/, via list_runs), chat conversations (chats/),
// and the two record-backed job types (attestation, local-cache-warmup) under
// jobs/. Each row carries `job_kind` (machine) + `job_label` (badge) so the UI
// renders one list with a per-row type tag. Existing pipeline rows are passed
// through unchanged (their rich progress UI keeps working); the other kinds
// synthesize the minimal RunRow shape (run_id/short_id/created_at/status).

/// Convert a `<YYYY-mm-ddTHH-MM-SSZ>-<short_id>` perma-id (a dir name) into a
/// colon-form ISO-8601 `created_at`, so chat/record rows sort against pipeline
/// rows (whose `created_at` uses colons). Returns None if `name` isn't a
/// perma-id (4-char short-id suffix + `T`-separated timestamp).
pub(crate) fn perma_id_created_at(name: &str) -> Option<(String, String)> {
    let (ts, short_id) = name.rsplit_once('-')?;
    if short_id.len() != 4 || !short_id.chars().all(|c| c.is_ascii_alphanumeric()) {
        return None;
    }
    let (date, time) = ts.split_once('T')?;
    Some((format!("{}T{}", date, time.replace('-', ":")), short_id.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::test_support::*;

    #[test]
    fn perma_id_created_at_converts_time_dashes_to_colons() {
        let (created, sid) = perma_id_created_at("2026-05-28T06-49-58Z-f7xv").unwrap();
        assert_eq!(created, "2026-05-28T06:49:58Z");
        assert_eq!(sid, "f7xv");
        // Non-perma-id shapes yield None (skipped, not mis-parsed).
        assert!(perma_id_created_at("not-an-id").is_none());
        assert!(perma_id_created_at("2026-05-28T06-49-58Z-toolong").is_none());
    }

    #[test]
    fn list_runs_derives_perma_id_from_dir_when_config_lacks_short_id() {
        // Fix B: a config.json written before provider/model pick has no
        // `short_id`. The dir leaf
        // `<iso-z>-<id>` is the immutable record, so the list must
        // still surface the 4-letter perma-id (and run_id) from it —
        // the id is never lost from the UI.
        with_home_dir(|home| {
            let jobs = home.join(".basevault").join("jobs");
            write_config_json(
                &jobs,
                "2026-05-17T09-00-00Z-ab3k",
                serde_json::json!({
                    "agent": "app",
                    "mode": "local",
                    "created_at": "2026-05-17T09:00:00Z",
                }),
            );
            let runs = list_runs();
            assert_eq!(runs.len(), 1);
            assert_eq!(runs[0]["short_id"], "ab3k");
            assert_eq!(runs[0]["run_id"], "2026-05-17T09-00-00Z-ab3k");
        });
    }

    #[test]
    fn list_runs_surfaces_duration_ms_for_finished_run_with_dashes_ts() {
        // Cross-layer regression pin (#261): the runs-list card's
        // total-duration value comes from `duration_ms` on the record
        // list_runs returns, which is stamped by overlay_derived_dynamic_fields
        // from the iso_delta_ms read of the on-disk cycle_start /
        // cycle_end ts. Both events use the dashes form `_iso_z()`
        // emits — so this test pins (a) that the parser still accepts
        // dashes and (b) that the materializer still surfaces the
        // derived value to the UI shape.
        clear_derive_cache_for_tests();
        with_home_dir(|home| {
            let jobs = home.join(".basevault").join("jobs");
            write_config_json(
                &jobs,
                "run-dur",
                serde_json::json!({
                    "agent": "app",
                    "mode": "tee",
                    "created_at": "2026-05-08T20:47:24Z",
                    "run_id": "run-dur",
                    "inputs": ["/tmp/a.txt"],
                }),
            );
            // On-disk cycle markers in the dashes form runner.py
            // actually writes (`_iso_z()` — filename-safe, no colons).
            let run_dir = write_run_jsonl(
                &jobs,
                "full-pipeline",
                "run-dur",
                &[
                    serde_json::json!({"event": "cycle_start", "ts": "2026-05-08T20-47-24Z"}),
                    serde_json::json!({"event": "cycle_end",   "ts": "2026-05-08T20-49-24Z"}),
                ],
            );
            // Stage-5 marker is the canonical completed signal post-#206;
            // cycle_end alone derives as paused (the runner's SIGTERM
            // handler emits cycle_end too).
            write_last_stage_marker(&run_dir);
            let runs = list_runs();
            assert_eq!(runs.len(), 1);
            // Status flipped to completed by the stage-5 marker.
            assert_eq!(runs[0]["status"], "completed");
            // 2 minutes between the dashes-form cycle_start and cycle_end.
            assert_eq!(runs[0]["duration_ms"], 120_000);
        });
    }

    #[test]
    fn list_runs_filters_to_app_agent_and_sorts_newest_first() {
        with_home_dir(|home| {
            let jobs = home.join(".basevault").join("jobs");
            write_config_json(
                &jobs,
                "run-old",
                serde_json::json!({
                    "status": "completed",
                    "agent": "app",
                    "created_at": "2026-04-29T12:00:00Z",
                    "vault_dir": "/nonexistent/path",
                }),
            );
            write_config_json(
                &jobs,
                "run-new",
                serde_json::json!({
                    "status": "completed",
                    "agent": "app",
                    "created_at": "2026-04-29T13:00:00Z",
                }),
            );
            // Experiment runs should be filtered out.
            write_config_json(
                &jobs,
                "run-experiment",
                serde_json::json!({
                    "status": "completed",
                    "agent": "experiment",
                    "created_at": "2026-04-29T14:00:00Z",
                }),
            );
            let runs = list_runs();
            // Two app-agent runs, in newest-first order.
            assert_eq!(runs.len(), 2);
            assert_eq!(runs[0]["created_at"], "2026-04-29T13:00:00Z");
            assert_eq!(runs[1]["created_at"], "2026-04-29T12:00:00Z");
            // vault_exists augmentation
            assert_eq!(runs[1]["vault_exists"], false);
        });
    }
}
