use crate::*;

/// Delete one entry from the LLM prompt-hash cache. Used by the
/// per-call "remove from cache" button in the Details modal. Idempotent:
/// removing a key that doesn't exist returns Ok(false). Returns Ok(true)
/// when a file was actually deleted. The caller refreshes the modal's
/// `cached_now` for that row from the boolean.
///
/// `stage` is the per-call stage name written by the runner (matches
/// the cache_root subdir; non-alphanumeric chars sanitized to `_`).
/// `cache_key` is the sha256 hex digest from `llm_cache.compute_cache_key`,
/// stamped on the per-call stat record at lookup time.
/// Inner body of `bust_llm_cache_entry` — no AppHandle dep, callable
/// from tests. The Tauri-command wrapper below adds the event emit.
pub(crate) fn bust_llm_cache_entry_inner(stage: String, cache_key: String) -> Result<bool, String> {
    if cache_key.is_empty() {
        return Err("cache_key is empty".to_string());
    }
    // Mirror llm_cache._cache_path's sanitization: only [A-Za-z0-9_-]
    // survive in the bucket name. Stage is internal (set by
    // begin_stat_record) but defensive sanitization keeps the path
    // shell-safe and matches the Python writer byte-for-byte.
    let safe_bucket: String = stage
        .chars()
        .map(|ch| if ch.is_alphanumeric() || ch == '-' || ch == '_' { ch } else { '_' })
        .collect();
    // Defensive: refuse anything that could escape the cache root —
    // even though cache_key is sha256-hex in normal use, a tampered
    // run file could push '..' here. Cheap to gate.
    if cache_key.contains('/') || cache_key.contains("..") {
        return Err("invalid cache_key".to_string());
    }
    let path = cache_root().join(safe_bucket).join(format!("{}.json", cache_key));
    if !path.is_file() {
        return Ok(false);
    }
    std::fs::remove_file(&path)
        .map_err(|e| format!("remove {}: {}", path.display(), e))?;
    info!("bust_llm_cache_entry: removed {}", path.display());
    Ok(true)
}

#[tauri::command]
pub(crate) fn bust_llm_cache_entry(
    app: tauri::AppHandle,
    stage: String,
    cache_key: String,
) -> Result<bool, String> {
    let removed = bust_llm_cache_entry_inner(stage, cache_key)?;
    // Same channel as wipe_llm_cache — listeners (Run-details modal)
    // refetch and pick up the new cached_now state without polling.
    let _ = app.emit("llm-cache-changed", ());
    Ok(removed)
}

/// Read a cache entry from disk and return its contents as a
/// pretty-printed JSON envelope (response, model, request_params,
/// computed_at, prompt_first_200_chars, …).
///
/// `llm_cache.store` writes the response as a JSON-stringified JSON
/// — so the raw file's `"response"` value is one long escaped line
/// (`"{\"items\":[...]}"`). For human-readable clipboard paste we
/// parse the envelope here, re-parse `response` as JSON when it's
/// valid JSON (the common case for structured-output stages), and
/// pretty-print the whole thing. Responses that aren't JSON (rare —
/// free-form text from an unstructured prompt) fall through as the
/// original string.
///
/// The per-call cache column's copy button uses this to put the entry
/// on the clipboard for ad-hoc debugging — replaces a hand-roll of
/// `cat ~/.basevault/cache/<stage>/<hash>.json | pbcopy | jq` plus a
/// second jq pass to un-escape the response.
///
/// Mirrors `bust_llm_cache_entry`'s arg shape so a single component
/// can wire either action against the same `(stage, cache_key)` row.
#[tauri::command]
pub(crate) fn read_llm_cache_entry(stage: String, cache_key: String) -> Result<String, String> {
    if cache_key.is_empty() {
        return Err("cache_key is empty".to_string());
    }
    // Same sanitization as bust_llm_cache_entry_inner — see that fn for
    // the why (matches llm_cache._cache_path byte-for-byte; refuses
    // traversal even though sha256-hex normally can't contain '/').
    let safe_bucket: String = stage
        .chars()
        .map(|ch| if ch.is_alphanumeric() || ch == '-' || ch == '_' { ch } else { '_' })
        .collect();
    if cache_key.contains('/') || cache_key.contains("..") {
        return Err("invalid cache_key".to_string());
    }
    let path = cache_root().join(safe_bucket).join(format!("{}.json", cache_key));
    if !path.is_file() {
        return Err(format!("cache entry not found: {}", path.display()));
    }
    let raw = std::fs::read_to_string(&path)
        .map_err(|e| format!("read {}: {}", path.display(), e))?;
    let mut envelope: serde_json::Value = match serde_json::from_str(&raw) {
        Ok(v) => v,
        // Cache file isn't JSON for some reason (corrupted, partial
        // write). Return the raw bytes — better than failing the copy.
        Err(_) => return Ok(raw),
    };
    if let Some(resp) = envelope.get_mut("response") {
        if let Some(s) = resp.as_str() {
            if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(s) {
                *resp = parsed;
            }
        }
    }
    serde_json::to_string_pretty(&envelope)
        .map_err(|e| format!("serialize {}: {}", path.display(), e))
}


// ── LLM prompt-hash cache controls ──────────────────────────────────────────
//
// The pipeline writes per-(stage, prompt-hash) cache entries to
// ~/.basevault/cache/. The Settings UI exposes:
//   1. A checkbox bound to `cfg.llm_cache_enabled` (read/written via
//      get_config / set_config; the runner translates `false` into the
//      BASEVAULT_LLM_CACHE_BYPASS=1 env var for that run).
//   2. A "Wipe cache" button that calls `wipe_llm_cache()` below.
//
// The wipe path is destructive (recursive rmdir) so the UI MUST gate
// it behind a confirmation dialog. The command itself is a thin shell
// — it returns the (entries, bytes) it nuked so the UI can show a
// post-wipe toast, but it does not prompt or confirm.

#[derive(serde::Serialize)]
pub(crate) struct CacheStats {
    /// Number of cache entries (`<stage>/<hash>.json` files) on disk.
    entries: u64,
    /// Total disk usage in bytes across all entries.
    bytes: u64,
}

pub(crate) fn walk_cache_dir(root: &Path) -> CacheStats {
    let mut entries = 0u64;
    let mut bytes = 0u64;
    let Ok(stages) = std::fs::read_dir(root) else {
        return CacheStats { entries, bytes };
    };
    for stage in stages.flatten() {
        let sp = stage.path();
        if !sp.is_dir() {
            continue;
        }
        let Ok(files) = std::fs::read_dir(&sp) else { continue };
        for f in files.flatten() {
            if let Ok(meta) = f.metadata() {
                if meta.is_file() {
                    entries += 1;
                    bytes += meta.len();
                }
            }
        }
    }
    CacheStats { entries, bytes }
}

/// Inspect the LLM prompt-hash cache without modifying it. The
/// Settings UI calls this BEFORE confirming a wipe so the dialog can
/// say "Are you sure? This will delete N entries (X MB)" with real
/// numbers. Returns {entries: 0, bytes: 0} if the directory doesn't
/// exist, never errors.
#[tauri::command]
pub(crate) fn get_llm_cache_stats() -> CacheStats {
    walk_cache_dir(&cache_root())
}

/// Recursively delete `~/.basevault/cache/`. Returns the
/// (entries, bytes) count snapshotted just before deletion so the UI
/// can render a post-wipe toast without re-walking the (now empty)
/// directory. Idempotent: wiping an already-empty cache is a no-op
/// returning {0, 0}.
///
/// Caller MUST confirm with the user first — this is destructive and
/// the on-disk responses are not recoverable. Cache misses on the
/// next run trigger fresh LLM calls (cost + wall-clock).
/// Inner body of `wipe_llm_cache` — no AppHandle dep, callable from
/// tests. The Tauri-command wrapper below adds the event emit.
pub(crate) fn wipe_llm_cache_inner() -> Result<CacheStats, String> {
    let root = cache_root();
    let stats_before = walk_cache_dir(&root);
    if !root.exists() {
        return Ok(stats_before); // {0, 0}
    }
    std::fs::remove_dir_all(&root)
        .map_err(|e| format!("remove {}: {}", root.display(), e))?;
    info!(
        "wipe_llm_cache: removed {} entries ({} bytes) at {}",
        stats_before.entries,
        stats_before.bytes,
        root.display(),
    );
    Ok(stats_before)
}

#[tauri::command]
pub(crate) fn wipe_llm_cache(app: tauri::AppHandle) -> Result<CacheStats, String> {
    let stats = wipe_llm_cache_inner()?;
    // Notify any open Run-details modal so its per-call "in cache"
    // column flips yes → no without the user reopening the modal.
    // Emitted unconditionally — even on a no-op wipe (root didn't
    // exist) the modal may be holding stale `cached_now=true` from a
    // prior-session record whose backing file was wiped externally.
    let _ = app.emit("llm-cache-changed", ());
    Ok(stats)
}

/// Minimal URL-encoding — only the characters that actually matter for
/// Obsidian URL: space, &, #, %, +, ?. Not a full RFC3986 implementation.
pub(crate) fn url_encode(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        match b {
            b' ' => out.push_str("%20"),
            b'&' => out.push_str("%26"),
            b'#' => out.push_str("%23"),
            b'%' => out.push_str("%25"),
            b'+' => out.push_str("%2B"),
            b'?' => out.push_str("%3F"),
            _ => out.push(b as char),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::test_support::*;

    #[test]
    fn url_encode_handles_special_chars() {
        assert_eq!(url_encode("My Vault"), "My%20Vault");
        assert_eq!(url_encode("a&b#c%d+e?f"), "a%26b%23c%25d%2Be%3Ff");
        assert_eq!(url_encode("plain"), "plain");
    }

    #[test]
    fn get_llm_cache_stats_is_zero_on_empty() {
        with_home_dir(|_home| {
            let s = get_llm_cache_stats();
            assert_eq!(s.entries, 0);
            assert_eq!(s.bytes, 0);
        });
    }

    #[test]
    fn get_llm_cache_stats_counts_files_and_bytes_across_stages() {
        with_home_dir(|_home| {
            let root = cache_root();
            let extract = root.join("extract");
            let entities = root.join("entities");
            std::fs::create_dir_all(&extract).unwrap();
            std::fs::create_dir_all(&entities).unwrap();
            std::fs::write(extract.join("aaa.json"), "x".repeat(100)).unwrap();
            std::fs::write(extract.join("bbb.json"), "x".repeat(50)).unwrap();
            std::fs::write(entities.join("ccc.json"), "x".repeat(200)).unwrap();

            let s = get_llm_cache_stats();
            assert_eq!(s.entries, 3);
            assert_eq!(s.bytes, 350);
        });
    }

    #[test]
    fn wipe_llm_cache_removes_directory_and_returns_pre_wipe_stats() {
        with_home_dir(|_home| {
            let root = cache_root();
            let bucket = root.join("patterns");
            std::fs::create_dir_all(&bucket).unwrap();
            std::fs::write(bucket.join("hash1.json"), "abcd").unwrap();
            std::fs::write(bucket.join("hash2.json"), "efghij").unwrap();

            let stats = wipe_llm_cache_inner().expect("wipe");
            // Returned counts reflect what was on disk just before deletion.
            assert_eq!(stats.entries, 2);
            assert_eq!(stats.bytes, 10);
            assert!(!root.exists(), "cache root must be gone after wipe");
            // Idempotent: a second wipe on an empty cache returns {0, 0}
            // without erroring.
            let stats2 = wipe_llm_cache_inner().expect("wipe-empty");
            assert_eq!(stats2.entries, 0);
            assert_eq!(stats2.bytes, 0);
        });
    }

    #[test]
    fn wipe_llm_cache_on_missing_root_is_a_no_op() {
        with_home_dir(|_home| {
            assert!(!cache_root().exists());
            let stats = wipe_llm_cache_inner().expect("wipe-missing");
            assert_eq!(stats.entries, 0);
            assert_eq!(stats.bytes, 0);
        });
    }

    #[test]
    fn bust_llm_cache_entry_removes_file_when_present() {
        with_home_dir(|_home| {
            let root = cache_root();
            let bucket = root.join("patterns");
            std::fs::create_dir_all(&bucket).unwrap();
            let key = "abc123def456";
            let path = bucket.join(format!("{}.json", key));
            std::fs::write(&path, "cached body").unwrap();
            assert!(path.is_file(), "fixture must be present pre-bust");

            let removed = bust_llm_cache_entry_inner("patterns".into(), key.into())
                .expect("bust");
            assert!(removed, "should report true when a file was deleted");
            assert!(!path.exists(), "cache entry must be gone after bust");
            // Sibling entry untouched.
            let sibling = bucket.join("xyz.json");
            std::fs::write(&sibling, "untouched").unwrap();
            // Re-busting the same (now-missing) key returns Ok(false), idempotent.
            let again = bust_llm_cache_entry_inner("patterns".into(), key.into())
                .expect("bust-missing");
            assert!(!again);
            assert!(sibling.is_file(), "sibling must survive idempotent re-bust");
        });
    }

    #[test]
    fn bust_llm_cache_entry_returns_false_when_unknown() {
        with_home_dir(|_home| {
            // No cache root, no file. Idempotent → Ok(false).
            let removed =
                bust_llm_cache_entry_inner("patterns".into(), "deadbeef".into())
                    .expect("bust-missing");
            assert!(!removed);
        });
    }

    #[test]
    fn bust_llm_cache_entry_rejects_traversal_keys() {
        with_home_dir(|_home| {
            // Path-traversal in cache_key: refused before touching the FS.
            // sha256-hex never contains '..' or '/' but a tampered run file
            // could feed one through. Belt-and-braces.
            let err = bust_llm_cache_entry_inner("patterns".into(), "../../etc".into())
                .expect_err("must reject traversal");
            assert!(err.contains("invalid"), "got: {err}");
        });
    }

    #[test]
    fn bust_llm_cache_entry_rejects_empty_key() {
        with_home_dir(|_home| {
            let err = bust_llm_cache_entry_inner("patterns".into(), "".into())
                .expect_err("must reject empty key");
            assert!(err.contains("empty"), "got: {err}");
        });
    }

    #[test]
    fn read_llm_cache_entry_returns_pretty_envelope_for_free_form_response() {
        with_home_dir(|_home| {
            let root = cache_root();
            let bucket = root.join("extract");
            std::fs::create_dir_all(&bucket).unwrap();
            let key = "deadbeef";
            let body = "{\"response\":\"hello\",\"model\":\"foo\"}";
            std::fs::write(bucket.join(format!("{}.json", key)), body).unwrap();

            let got = read_llm_cache_entry("extract".into(), key.into())
                .expect("read");
            // Pretty-printed, response stays a string (not parseable
            // as JSON), envelope shape preserved.
            let parsed: serde_json::Value = serde_json::from_str(&got).unwrap();
            assert_eq!(parsed["response"], "hello");
            assert_eq!(parsed["model"], "foo");
            assert!(got.contains('\n'), "must be pretty-printed");
        });
    }

    #[test]
    fn read_llm_cache_entry_expands_json_string_response() {
        with_home_dir(|_home| {
            // The interesting case: response field is a JSON-stringified
            // JSON (the shape llm_cache.store writes for structured-output
            // stages). Expansion un-escapes it so the clipboard paste is
            // human-readable instead of one long "\"items\":[...]\\n" line.
            let root = cache_root();
            let bucket = root.join("extract");
            std::fs::create_dir_all(&bucket).unwrap();
            let key = "abc123";
            let inner = "{\"items\":[{\"x\":1}]}";
            let body = serde_json::json!({
                "response": inner,
                "model": "gpt-oss-120b",
            }).to_string();
            std::fs::write(bucket.join(format!("{}.json", key)), body).unwrap();

            let got = read_llm_cache_entry("extract".into(), key.into())
                .expect("read");
            let parsed: serde_json::Value = serde_json::from_str(&got).unwrap();
            // response is now an OBJECT, not a string.
            assert!(parsed["response"].is_object(), "response must be expanded to JSON");
            assert_eq!(parsed["response"]["items"][0]["x"], 1);
            // Original escapes (\n / \") gone from the clipboard text.
            assert!(!got.contains("\\\""), "no escaped quotes in pretty output");
        });
    }

    #[test]
    fn read_llm_cache_entry_errors_when_missing() {
        with_home_dir(|_home| {
            let err = read_llm_cache_entry("extract".into(), "nope".into())
                .expect_err("must error on missing");
            assert!(err.contains("not found"), "got: {err}");
        });
    }

    #[test]
    fn read_llm_cache_entry_rejects_traversal() {
        with_home_dir(|_home| {
            let err = read_llm_cache_entry("extract".into(), "../../etc/passwd".into())
                .expect_err("must reject traversal");
            assert!(err.contains("invalid"), "got: {err}");
        });
    }

    #[test]
    fn read_llm_cache_entry_rejects_empty_key() {
        with_home_dir(|_home| {
            let err = read_llm_cache_entry("extract".into(), "".into())
                .expect_err("must reject empty key");
            assert!(err.contains("empty"), "got: {err}");
        });
    }
}
