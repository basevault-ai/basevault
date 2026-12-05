use crate::*;

// ── User-facing app config (inputs list, UI state) ──────────────────────────
//
// Persisted at ~/.basevault/config.json so the app restarts into the same
// state the user left it in (last-loaded inputs, eventually more). Opaque
// JSON: the shape is owned by the UI, Rust just round-trips.

pub(crate) fn config_path() -> PathBuf {
    state_root().join("config.json")
}

/// Load the persisted config. Returns `{}` when the file is missing or
/// unparseable (best-effort — we don't want a corrupt config to brick the
/// app; the UI re-saves on the next change).
#[tauri::command]
pub(crate) fn get_config() -> serde_json::Value {
    let p = config_path();
    match std::fs::read_to_string(&p) {
        Ok(text) => serde_json::from_str(&text).unwrap_or_else(|e| {
            warn!("get_config: {} unparseable ({}); returning empty", p.display(), e);
            serde_json::json!({})
        }),
        Err(_) => serde_json::json!({}),
    }
}

pub(crate) fn write_config_atomic(config: &serde_json::Value) -> Result<(), String> {
    let p = config_path();
    if let Some(parent) = p.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("mkdir {:?}: {}", parent, e))?;
    }
    let pretty = serde_json::to_string_pretty(config)
        .map_err(|e| format!("serialize config: {}", e))?;
    let tmp = p.with_extension("json.tmp");
    std::fs::write(&tmp, pretty + "\n").map_err(|e| format!("write tmp: {}", e))?;
    std::fs::rename(&tmp, &p).map_err(|e| format!("rename config: {}", e))?;
    Ok(())
}

/// Save the config. Atomic write (tmp + rename). Whole-object replace —
/// callers that only want to change a subset of keys must use
/// `update_config` instead, or they race other persisters (see below).
#[tauri::command]
pub(crate) fn set_config(config: serde_json::Value) -> Result<(), String> {
    let _flock = config_flock();
    write_config_atomic(&config)
}

/// Serializes the read-merge-write cycle in `update_config` so two
/// concurrent partial writers (export prefs, import dir, inputs list,
/// run aliases) can't lost-update each other.
pub(crate) static CONFIG_WRITE_LOCK: OnceLock<Mutex<()>> = OnceLock::new();

/// Cross-process counterpart to CONFIG_WRITE_LOCK: an exclusive flock
/// on the SAME sibling lock file the Python sets store takes
/// (`config.json.lock`) for its whole-document read-merge-write of the
/// "sets" key. Without it, a background job's membership update and a
/// shell preference write interleaving is a deterministic lost update
/// (whichever writes second clobbers the other's keys). Returns the
/// held lock file — the flock releases when it drops. Best-effort on
/// open/flock failure (a broken lock file must not brick config
/// persistence), but failure is logged loudly.
pub(crate) fn config_flock() -> Option<std::fs::File> {
    use std::os::unix::io::AsRawFd;
    let p = state_root().join("config.json.lock");
    if let Some(parent) = p.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    match std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(&p)
    {
        Ok(f) => {
            let rc = unsafe { libc::flock(f.as_raw_fd(), libc::LOCK_EX) };
            if rc != 0 {
                warn!("config_flock: flock failed ({}); proceeding unlocked",
                      std::io::Error::last_os_error());
            }
            Some(f)
        }
        Err(e) => {
            warn!("config_flock: open {:?} failed: {} — proceeding unlocked", p, e);
            None
        }
    }
}

/// Atomically merge `patch`'s top-level keys into the persisted config,
/// following JSON Merge Patch (RFC 7386) at the top level: a `null`
/// patch value DELETES that key rather than storing a literal null.
///
/// Every UI persister changes only a few keys but used to express that
/// as a client-side get_config → {...existing, k} → set_config cycle.
/// Two such cycles interleaving drops the key written by whichever read
/// its snapshot first. Doing the read, shallow-merge, and atomic write
/// here under a process-wide lock makes each partial write see every
/// prior one, so independent persisters compose instead of clobbering.
///
/// Invariant the null-deletes rule depends on: no config key
/// distinguishes an explicit null from an absent key — every reader
/// (Rust, JS, pipeline) treats null and missing identically — so
/// collapsing "set to null" into "delete" is observationally
/// equivalent and lets a partial writer drop a key it owns (e.g.
/// resetting categories to the seed default) through the same path.
#[tauri::command]
pub(crate) fn update_config(patch: serde_json::Value) -> Result<(), String> {
    let patch_obj = patch
        .as_object()
        .ok_or_else(|| "update_config: patch must be a JSON object".to_string())?;
    mutate_config("update_config", |obj| {
        for (k, v) in patch_obj {
            if v.is_null() {
                obj.remove(k);
            } else {
                obj.insert(k.clone(), v.clone());
            }
        }
    })
}

/// One read-modify-write of config.json under both the in-process lock
/// and the cross-process flock the Python sets store takes, so every
/// writer (this, `update_config`, the engine's set membership) sees each
/// prior write.
fn mutate_config(
    who: &str,
    f: impl FnOnce(&mut serde_json::Map<String, serde_json::Value>),
) -> Result<(), String> {
    let _guard = CONFIG_WRITE_LOCK
        .get_or_init(|| Mutex::new(()))
        .lock()
        .map_err(|e| format!("{}: config lock poisoned: {}", who, e))?;
    // Cross-process half of the guard: serialize against the Python
    // sets store's RMW on the shared lock file.
    let _flock = config_flock();
    let p = config_path();
    let mut cur = std::fs::read_to_string(&p)
        .ok()
        .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok())
        .filter(serde_json::Value::is_object)
        .unwrap_or_else(|| serde_json::json!({}));
    f(cur.as_object_mut().expect("filtered to object above"));
    write_config_atomic(&cur)
}

/// The app config key holding the vault's file list. Must equal the
/// engine's `vault.FILE_LIST_KEY`. A release before the single vault kept
/// its list under `inputs`; that key is never read or written here, so a
/// folder from that release opens with an empty vault and its old list
/// stays on disk untouched.
pub(crate) const FILE_LIST_KEY: &str = "vault_files";

/// Add `paths` to the file list (`FILE_LIST_KEY`; appended in order,
/// existing entries untouched) BEFORE their ingestion jobs are submitted.
///
/// The engine adds a file to the vault set only if it is already in
/// the file list (sets ⊆ file list, which keeps a file deleted mid-ingest from
/// coming back). The page saves its inputs list only after the add
/// command returns, so on a many-file add the first jobs used to reach
/// that check before the save and were silently left out of the set,
/// and out of every consolidation after it.
pub(crate) fn register_inputs(paths: &[String]) -> Result<(), String> {
    mutate_config("register_inputs", |obj| {
        let mut inputs: Vec<serde_json::Value> = obj
            .get(FILE_LIST_KEY)
            .and_then(|v| v.as_array())
            .cloned()
            .unwrap_or_default();
        let mut known: std::collections::HashSet<String> =
            inputs.iter().filter_map(input_entry_path).collect();
        for p in paths {
            if known.insert(p.clone()) {
                inputs.push(serde_json::Value::String(p.clone()));
            }
        }
        obj.insert(FILE_LIST_KEY.into(), serde_json::Value::Array(inputs));
    })
}

/// A file list entry's path. Only plain strings count, as for the engine's
/// set writer and startup backfill: one registry contract for both.
fn input_entry_path(v: &serde_json::Value) -> Option<String> {
    v.as_str().map(str::to_string)
}

/// The file list's paths, in order.
pub(crate) fn registered_inputs_in_order() -> Vec<String> {
    get_config()
        .get(FILE_LIST_KEY)
        .and_then(|v| v.as_array())
        .map(|a| a.iter().filter_map(input_entry_path).collect())
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::test_support::*;

    #[test]
    fn config_path_lives_under_state_root() {
        with_home_dir(|home| {
            let p = config_path();
            assert!(p.starts_with(home), "{:?}", p);
            assert!(p.ends_with("config.json"));
        });
    }

    #[test]
    fn set_then_get_config_round_trips() {
        with_home_dir(|_home| {
            let payload = serde_json::json!({
                "subject": "Alice",
                "tee_provider": "tinfoil",
            });
            set_config(payload.clone()).expect("set_config");
            let fetched = get_config();
            assert_eq!(fetched, payload);
        });
    }

    // #485: a file import then an export must not lose import_dir. The
    // old client-side get_config → {...existing} → set_config cycle drops
    // whichever write read its snapshot first; update_config merges
    // server-side so disjoint partial writers compose.
    #[test]
    fn update_config_partial_writers_do_not_clobber_each_other() {
        with_home_dir(|_home| {
            update_config(serde_json::json!({ "import_dir": "/notes" }))
                .expect("import write");
            update_config(serde_json::json!({ "export_dir": "/desktop" }))
                .expect("export write");
            let v = get_config();
            assert_eq!(v["import_dir"], "/notes");
            assert_eq!(v["export_dir"], "/desktop");
        });
    }

    // The add path registers files BEFORE their jobs start, so the
    // engine's set write (sets ⊆ file list) never sees a file missing from
    // the registry. Appends in order, skips known paths, keeps other keys.
    #[test]
    fn register_inputs_appends_new_paths_in_order() {
        with_home_dir(|_home| {
            update_config(serde_json::json!({
                "vault_files": ["/in/a.md"], "mode": "tee"
            }))
            .expect("seed");
            register_inputs(&["/in/b.md".into(), "/in/a.md".into(), "/in/c.md".into()])
                .expect("register");
            let v = get_config();
            assert_eq!(v["vault_files"], serde_json::json!(["/in/a.md", "/in/b.md", "/in/c.md"]));
            assert_eq!(v["mode"], "tee");
        });
    }

    #[test]
    fn register_inputs_creates_the_registry_when_absent() {
        with_home_dir(|_home| {
            register_inputs(&["/in/a.md".into(), "/in/a.md".into()]).expect("register");
            assert_eq!(get_config()["vault_files"], serde_json::json!(["/in/a.md"]));
        });
    }

    // The engine reads and writes the same file list: a key one side
    // renames alone is a vault the other side sees as empty.
    #[test]
    fn file_list_key_matches_the_engine() {
        let py = include_str!("../../python/engine/vault.py");
        let want = format!("FILE_LIST_KEY = \"{FILE_LIST_KEY}\"");
        assert!(py.lines().any(|l| l.trim() == want), "vault.py lacks {want}");
    }

    // A folder from a release before the single vault holds its file list
    // under `inputs`. It is not this release's list: nothing is
    // registered from it, and adding a file leaves it untouched.
    #[test]
    fn an_old_releases_inputs_list_is_neither_read_nor_rewritten() {
        with_home_dir(|_home| {
            update_config(serde_json::json!({ "inputs": ["/old/x.md"] })).expect("seed");
            assert!(registered_inputs_in_order().is_empty());
            register_inputs(&["/in/a.md".into()]).expect("register");
            assert_eq!(registered_inputs_in_order(), ["/in/a.md"]);
            assert_eq!(get_config()["inputs"], serde_json::json!(["/old/x.md"]));
        });
    }

    // A non-string entry is not a registration (the engine's set writer
    // reads strings only): the path is added as a string so a later
    // membership write keeps it.
    #[test]
    fn register_inputs_adds_a_string_beside_a_non_string_entry() {
        with_home_dir(|_home| {
            update_config(serde_json::json!({ "vault_files": [{ "path": "/in/a.md" }] })).expect("seed");
            register_inputs(&["/in/a.md".into()]).expect("register");
            assert_eq!(registered_inputs_in_order(), ["/in/a.md"]);
            assert_eq!(get_config()["vault_files"][1], "/in/a.md");
        });
    }

    // The lock must serialize the read-merge-write cycle: concurrent
    // disjoint-key writers both survive (no lost update under contention).
    #[test]
    fn update_config_serializes_concurrent_writers() {
        with_home_dir(|_home| {
            let n = 16;
            std::thread::scope(|s| {
                for i in 0..n {
                    s.spawn(move || {
                        update_config(serde_json::json!({ format!("k{i}"): i }))
                            .expect("concurrent update_config");
                    });
                }
            });
            let v = get_config();
            for i in 0..n {
                assert_eq!(v[format!("k{i}")], i, "lost update for k{i}");
            }
        });
    }

    #[test]
    fn update_config_rejects_non_object_patch() {
        with_home_dir(|_home| {
            assert!(update_config(serde_json::json!("nope")).is_err());
        });
    }

    // #489: Settings resets `categories` to the seed default by dropping
    // the key. Expressed as a `null` patch value, it must delete only
    // that key (RFC 7386) and leave a sibling key written by another
    // partial path (e.g. runtime import_dir) untouched — the same
    // no-clobber guarantee as the insert path, for deletions.
    #[test]
    fn update_config_null_value_deletes_only_that_key() {
        with_home_dir(|_home| {
            update_config(serde_json::json!({ "categories": ["x"] }))
                .expect("seed categories");
            update_config(serde_json::json!({ "import_dir": "/notes" }))
                .expect("runtime import_dir");
            update_config(serde_json::json!({ "categories": null }))
                .expect("categories reset = delete");
            let v = get_config();
            assert!(
                v.get("categories").is_none(),
                "null patch must remove the key, not store a literal null"
            );
            assert_eq!(v["import_dir"], "/notes", "sibling key clobbered");
        });
    }

    // #489 repro at the command layer, demonstrating the bug class
    // transition. A runtime Add File persists import_dir. A Settings
    // Save then writes only the keys it owns. The old whole-object
    // set_config (a client-side {...staleSnapshot, ...fields} replace)
    // drops import_dir because the snapshot it replaced from never saw
    // the runtime write; the narrow update_config patch leaves it
    // intact. Same command surface, real config.json on disk.
    #[test]
    fn settings_save_set_config_clobbers_but_update_config_preserves_import_dir() {
        with_home_dir(|_home| {
            // Add File from directory A (runtime path, #485).
            update_config(serde_json::json!({ "import_dir": "/dir/A" }))
                .expect("runtime import_dir");

            // OLD Settings Save: whole-object replace from a snapshot
            // taken before the runtime write existed.
            let stale_snapshot = serde_json::json!({ "subject": "User" });
            set_config(serde_json::json!({
                "subject": stale_snapshot["subject"],
                "sentiment_bias": "uplifting",
            }))
            .expect("legacy whole-object save");
            assert!(
                get_config().get("import_dir").is_none(),
                "the #489 bug: whole-object set_config drops import_dir"
            );

            // NEW Settings Save on the same surface: narrow patch only.
            update_config(serde_json::json!({ "import_dir": "/dir/A" }))
                .expect("re-establish runtime import_dir");
            update_config(serde_json::json!({
                "subject": "User",
                "sentiment_bias": "uplifting",
            }))
            .expect("narrow Settings patch");
            let v = get_config();
            assert_eq!(
                v["import_dir"], "/dir/A",
                "fixed: narrow update_config patch leaves import_dir intact"
            );
            assert_eq!(v["sentiment_bias"], "uplifting", "the edit still lands");
        });
    }

    #[test]
    fn get_config_returns_empty_on_missing_file() {
        with_home_dir(|_home| {
            let v = get_config();
            assert_eq!(v, serde_json::json!({}));
        });
    }

    #[test]
    fn get_config_returns_empty_when_file_unparseable() {
        with_home_dir(|_home| {
            let p = config_path();
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(&p, "<<<not json>>>").unwrap();
            // Defensive: must NOT panic on corrupt config; UI re-saves on next change.
            let v = get_config();
            assert_eq!(v, serde_json::json!({}));
        });
    }
}
