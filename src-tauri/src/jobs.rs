use crate::*;

/// Chat conversations (chats/) as job rows. A conversation dir is named with
/// the standard perma-id; that's all V1 needs for a type+state row (title is a
/// generic "Chat" for now — a transcript-derived title can follow).
pub(crate) fn list_chat_jobs() -> Vec<serde_json::Value> {
    let mut out = Vec::new();
    let root = state_root().join("chats");
    let Ok(rd) = std::fs::read_dir(&root) else { return out };
    for entry in rd.flatten() {
        if !entry.path().is_dir() {
            continue;
        }
        let name = entry.file_name().to_string_lossy().to_string();
        let Some((created, short_id)) = perma_id_created_at(&name) else { continue };
        if convo_predates_single_vault(&name) {
            continue;
        }
        out.push(serde_json::json!({
            "run_id": name,
            "short_id": short_id,
            "agent": "app",
            "created_at": created.clone(),
            "updated_at": created,
            "status": "completed",
            "job_type": "chat",
            "job_kind": "chat",
            "job_label": "Chat",
            "title": "Chat",
            "mode": "local",
            "inputs": [],
            "input_count": 0,
        }));
    }
    out
}

/// Per-job records (jobs/<subdir>/*.json) as job rows — the attestation +
/// local-cache-warmup stores written by the app-side verify path and the
/// sidecar prewarm. The record already carries id/job_type/status/created_at;
/// normalize it to the RunRow shape and tag it for the badge.
pub(crate) fn list_record_jobs(subdir: &str) -> Vec<serde_json::Value> {
    let mut out = Vec::new();
    let dir = jobs_root().join(subdir);
    let Ok(rd) = std::fs::read_dir(&dir) else { return out };
    for entry in rd.flatten() {
        let path = entry.path();
        if path.extension().and_then(|s| s.to_str()) != Some("json") {
            continue;
        }
        let Ok(text) = std::fs::read_to_string(&path) else { continue };
        let Ok(mut val) = serde_json::from_str::<serde_json::Value>(&text) else { continue };
        let id = val.get("id").and_then(|v| v.as_str()).unwrap_or("").to_string();
        let job_type = val.get("job_type").and_then(|v| v.as_str()).unwrap_or(subdir).to_string();
        let name = val.get("name").and_then(|v| v.as_str()).unwrap_or(&job_type).to_string();
        if let Some(obj) = val.as_object_mut() {
            obj.insert("run_id".into(), serde_json::Value::String(id));
            obj.insert("agent".into(), serde_json::Value::String("app".into()));
            obj.insert("job_kind".into(), serde_json::Value::String(job_type));
            obj.insert("job_label".into(), serde_json::Value::String(name.clone()));
            obj.insert("title".into(), serde_json::Value::String(name));
            obj.entry("inputs").or_insert(serde_json::json!([]));
            obj.entry("input_count").or_insert(serde_json::json!(0));
        }
        out.push(val);
    }
    out
}

/// The unified jobs list: pipeline runs + chats + attestation + prewarm,
/// merged newest-first. Backs the left "Jobs" panel (#1064).
pub(crate) fn list_jobs() -> Vec<serde_json::Value> {
    list_jobs_with(ATTESTATION_ENABLED)
}

/// `list_jobs` with the attestation switch as a parameter: while it is off,
/// attestation records stay on disk but are left out of the list.
fn list_jobs_with(attestation: bool) -> Vec<serde_json::Value> {
    let mut out: Vec<serde_json::Value> = Vec::new();
    // Pipeline runs pass through unchanged (rich progress UI intact) + a kind tag.
    for mut run in list_runs() {
        if let Some(obj) = run.as_object_mut() {
            obj.entry("job_kind").or_insert(serde_json::Value::String("pipeline".into()));
            obj.entry("job_label").or_insert(serde_json::Value::String("Pipeline".into()));
        }
        out.push(run);
    }
    out.extend(list_chat_jobs());
    if attestation {
        out.extend(list_record_jobs("attestation"));
    }
    out.extend(list_record_jobs("prewarm"));
    // Activity-first ordering: running jobs on top, then paused, then
    // everything finished (completed/failed/cancelled/… — all terminal
    // statuses rank equal); newest-first within each tier. A record
    // with no status (e.g. a chat conversation row) sorts with the
    // finished tier.
    fn status_tier(v: &serde_json::Value) -> u8 {
        match v.get("status").and_then(|s| s.as_str()).unwrap_or("") {
            "running" | "pending" => 0,
            "paused" => 1,
            _ => 2,
        }
    }
    out.sort_by(|a, b| {
        let (ta, tb) = (status_tier(a), status_tier(b));
        if ta != tb {
            return ta.cmp(&tb);
        }
        let ak = a.get("created_at").and_then(|v| v.as_str()).unwrap_or("");
        let bk = b.get("created_at").and_then(|v| v.as_str()).unwrap_or("");
        bk.cmp(ak)
    });
    out
}

pub(crate) fn record_job_path_for_id(run_id: &str) -> Option<(String, PathBuf)> {
    if !is_leaf_name(run_id) {
        return None; // never resolve (or delete) a record outside its folder
    }
    for subdir in ["attestation", "prewarm"] {
        let path = jobs_root().join(subdir).join(format!("{run_id}.json"));
        if path.is_file() {
            return Some((subdir.to_string(), path));
        }
    }
    None
}

pub(crate) fn delete_record_job(run_id: &str) -> Result<bool, String> {
    let Some((subdir, path)) = record_job_path_for_id(run_id) else {
        return Ok(false);
    };

    let text = std::fs::read_to_string(&path)
        .map_err(|e| format!("read record job {:?}: {}", path, e))?;
    let val: serde_json::Value = serde_json::from_str(&text)
        .map_err(|e| format!("parse record job {:?}: {}", path, e))?;
    let status = val.get("status").and_then(|v| v.as_str()).unwrap_or("");
    if matches!(status, "running" | "pending" | "paused") {
        let label = val
            .get("name")
            .and_then(|v| v.as_str())
            .or_else(|| val.get("job_type").and_then(|v| v.as_str()))
            .unwrap_or("record job");
        return Err(format!(
            "{} job {} is still {}; wait for it to finish, then delete it",
            label, run_id, status
        ));
    }

    std::fs::remove_file(&path)
        .map_err(|e| format!("remove record job {:?}: {}", path, e))?;
    info!("delete_run: removed record job {}/{}.json", subdir, run_id);
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::test_support::*;

    #[test]
    fn list_jobs_merges_all_kinds_newest_first_with_type_tags() {
        with_home_dir(|home| {
            clear_derive_cache_for_tests();
            let base = home.join(".basevault");
            // Pipeline run (jobs/ingestion-fast/) — oldest.
            write_config_json(
                &base.join("jobs"),
                "2026-05-01T00-00-00Z-aaaa",
                serde_json::json!({
                    "run_id": "2026-05-01T00-00-00Z-aaaa",
                    "job_type": "ingestion-fast",
                    "agent": "app",
                    "status": "completed",
                    "created_at": "2026-05-01T00:00:00Z",
                }),
            );
            // Chat conversation dir (chats/).
            let chat = base.join("chats").join("2026-05-02T00-00-00Z-bbbb");
            std::fs::create_dir_all(&chat).unwrap();
            std::fs::write(chat.join(".single-vault"), "").unwrap(); // made by this app
            // Attestation record (jobs/attestation/).
            let att = base.join("jobs").join("attestation");
            std::fs::create_dir_all(&att).unwrap();
            std::fs::write(
                att.join("2026-05-03T00-00-00Z-cccc.json"),
                r#"{"id":"2026-05-03T00-00-00Z-cccc","short_id":"cccc","job_type":"attestation","name":"Attestation","status":"failed","created_at":"2026-05-03T00:00:00Z","tasks":[]}"#,
            )
            .unwrap();
            // Prewarm record (jobs/prewarm/) — newest.
            let pw = base.join("jobs").join("prewarm");
            std::fs::create_dir_all(&pw).unwrap();
            std::fs::write(
                pw.join("2026-05-04T00-00-00Z-dddd.json"),
                r#"{"id":"2026-05-04T00-00-00Z-dddd","short_id":"dddd","job_type":"local-cache-warmup","name":"Local Cache Warmup","status":"completed","created_at":"2026-05-04T00:00:00Z","tasks":[]}"#,
            )
            .unwrap();

            let rows = list_jobs_with(true);
            let kinds: Vec<&str> = rows
                .iter()
                .map(|r| r.get("job_kind").and_then(|v| v.as_str()).unwrap_or(""))
                .collect();
            // All four job kinds surface in one list.
            for k in ["pipeline", "chat", "attestation", "local-cache-warmup"] {
                assert!(kinds.contains(&k), "missing job_kind {k}: {kinds:?}");
            }
            // Newest-first by created_at across sources: prewarm first, run last.
            assert_eq!(
                rows.first().and_then(|r| r.get("run_id")).and_then(|v| v.as_str()),
                Some("2026-05-04T00-00-00Z-dddd"),
            );
            assert_eq!(
                rows.last().and_then(|r| r.get("run_id")).and_then(|v| v.as_str()),
                Some("2026-05-01T00-00-00Z-aaaa"),
            );
            // Every row carries a non-empty type badge for the UI.
            assert!(rows
                .iter()
                .all(|r| r.get("job_label").and_then(|v| v.as_str()).is_some_and(|s| !s.is_empty())));
            // The attestation record's status/type survive normalization.
            let att_row = rows
                .iter()
                .find(|r| r.get("job_kind").and_then(|v| v.as_str()) == Some("attestation"))
                .unwrap();
            assert_eq!(att_row.get("status").and_then(|v| v.as_str()), Some("failed"));
            assert_eq!(att_row.get("job_label").and_then(|v| v.as_str()), Some("Attestation"));

            // Switch off: the attestation record leaves the list but not the
            // disk; every other kind is still listed.
            let off = list_jobs_with(false);
            let off_kinds: Vec<&str> = off
                .iter()
                .map(|r| r.get("job_kind").and_then(|v| v.as_str()).unwrap_or(""))
                .collect();
            assert_eq!(off_kinds, ["local-cache-warmup", "chat", "pipeline"]);
            assert!(att.join("2026-05-03T00-00-00Z-cccc.json").is_file());
        });
    }

    #[test]
    fn delete_record_job_removes_attestation_and_prewarm_records_only_when_terminal() {
        with_home_dir(|home| {
            let base = home.join(".basevault").join("jobs");
            let att = base.join("attestation");
            let pw = base.join("prewarm");
            let other = base.join("consolidation");
            std::fs::create_dir_all(&att).unwrap();
            std::fs::create_dir_all(&pw).unwrap();
            std::fs::create_dir_all(&other).unwrap();

            let att_id = "2026-05-03T00-00-00Z-cccc";
            let pw_id = "2026-05-04T00-00-00Z-dddd";
            let other_id = "2026-05-05T00-00-00Z-eeee";
            let att_path = att.join(format!("{att_id}.json"));
            let pw_path = pw.join(format!("{pw_id}.json"));
            let other_path = other.join(format!("{other_id}.json"));
            std::fs::write(
                &att_path,
                r#"{"id":"2026-05-03T00-00-00Z-cccc","job_type":"attestation","name":"Attestation","status":"failed"}"#,
            )
            .unwrap();
            std::fs::write(
                &pw_path,
                r#"{"id":"2026-05-04T00-00-00Z-dddd","job_type":"local-cache-warmup","name":"Local Cache Warmup","status":"completed"}"#,
            )
            .unwrap();
            std::fs::write(
                &other_path,
                r#"{"id":"2026-05-05T00-00-00Z-eeee","job_type":"consolidation","name":"Consolidation","status":"completed"}"#,
            )
            .unwrap();

            assert!(delete_record_job(att_id).unwrap());
            assert!(!att_path.exists(), "attestation record should be removed");
            assert!(delete_record_job(pw_id).unwrap());
            assert!(!pw_path.exists(), "prewarm record should be removed");
            assert!(
                !delete_record_job(other_id).unwrap(),
                "non-attestation/prewarm job stores are out of scope"
            );
            assert!(other_path.exists(), "other job kinds must be unaffected");
        });
    }

    #[test]
    fn delete_record_job_refuses_inflight_record_and_keeps_file() {
        with_home_dir(|home| {
            let dir = home.join(".basevault").join("jobs").join("prewarm");
            std::fs::create_dir_all(&dir).unwrap();
            let run_id = "2026-05-04T00-00-00Z-dddd";
            let path = dir.join(format!("{run_id}.json"));
            std::fs::write(
                &path,
                r#"{"id":"2026-05-04T00-00-00Z-dddd","job_type":"local-cache-warmup","name":"Local Cache Warmup","status":"running"}"#,
            )
            .unwrap();

            let err = delete_record_job(run_id).expect_err("running record must not be deleted");
            assert!(err.contains("still running"), "got: {err}");
            assert!(path.exists(), "in-flight record should stay on disk");
        });
    }
}
