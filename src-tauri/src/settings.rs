use crate::*;


// ── User secrets (API keys) ──────────────────────────────────────────────────
//
// The pipeline reads the TINFOIL_API_KEY from a dotenv at
// `~/Library/Application Support/BaseVault/.env` (see `engine/_dotenv.py`).
// Everything non-secret (subject, tee_provider, tee_model, obsidian_*,
// local_setup_mode) lives in `~/.basevault/config.json` and is read
// directly by Python — no env-bridge.
//
// Tauri's `app_config_dir()` would resolve to `<config_dir>/ai.basevault`
// because it appends the bundle identifier. _dotenv.py uses the literal "BaseVault"
// directory name, so we use `config_dir()` (the root) + "BaseVault" to match.

/// Resolve the BaseVault user config dir: `~/Library/Application Support/BaseVault`.
pub(crate) fn user_config_dir(app: &tauri::AppHandle) -> PathBuf {
    app.path()
        .config_dir()
        .map(|d| d.join("BaseVault"))
        .unwrap_or_else(|_| {
            let home = std::env::var("HOME").unwrap_or_default();
            PathBuf::from(home).join("Library/Application Support/BaseVault")
        })
}

/// Parse `KEY=value` lines out of a dotenv file. Ignores comments + blanks.
/// Returns the first occurrence of each key (matches python-dotenv).
pub(crate) fn parse_dotenv(path: &std::path::Path) -> std::collections::HashMap<String, String> {
    let mut out = std::collections::HashMap::new();
    let Ok(text) = std::fs::read_to_string(path) else { return out };
    for line in text.lines() {
        let line = line.trim_start();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let Some((k, v)) = line.split_once('=') else { continue };
        let k = k.trim();
        if k.is_empty() || out.contains_key(k) {
            continue;
        }
        // Strip surrounding quotes so masking / display matches what the
        // Python runtime sees. Don't attempt full shell-style unescaping.
        let v = v.trim();
        let v = v
            .strip_prefix('"').and_then(|s| s.strip_suffix('"'))
            .or_else(|| v.strip_prefix('\'').and_then(|s| s.strip_suffix('\'')))
            .unwrap_or(v);
        out.insert(k.to_string(), v.to_string());
    }
    out
}

/// Friends-and-family bundled Tinfoil key. Baked in at COMPILE TIME from
/// the `BUNDLED_TINFOIL_KEY` env var that `build.rs` resolves (release CI
/// secret > repo-root `.env` `TINFOIL_API_KEY` for local dev > empty), so a
/// dev rebuild, a release build, and a fresh clone are all keyed with no
/// per-checkout setup. NOT a tracked file — the key never enters the public
/// source tree.
///
/// WARNING: this keeps the key out of the SOURCE, not the BINARY. The value
/// is still a plaintext string in the shipped `.app` (`strings … | grep
/// '^tk_'` recovers it). Treat it as a shared, low-trust, rate-limited
/// free-tier credential — never a secret. A user-entered key always wins at
/// runtime; an empty value makes the build keyless (the Easy Wizard menu
/// entry then doesn't compile in).
pub(crate) const BUNDLED_TINFOIL_KEY: &str = env!("BUNDLED_TINFOIL_KEY");

pub(crate) fn bundled_tinfoil_key() -> Option<String> {
    let key = BUNDLED_TINFOIL_KEY.trim();
    if key.is_empty() {
        None
    } else {
        Some(key.to_string())
    }
}

/// The non-empty Tinfoil key the user entered themselves (wizard /
/// Settings), read from the user dotenv. `None` when they never set one.
pub(crate) fn user_tinfoil_key(app: &tauri::AppHandle) -> Option<String> {
    let env_file = user_config_dir(app).join(".env");
    if !env_file.exists() {
        return None;
    }
    parse_dotenv(&env_file)
        .get("TINFOIL_API_KEY")
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

/// Bundled Brave Search key for the chat web_search tool. Same
/// compile-time bake + caveats as `BUNDLED_TINFOIL_KEY` above: a
/// shared, low-trust, rate-limited free-tier credential, plaintext in
/// the shipped binary, user key wins at runtime, empty => the tool
/// fails soft until a user supplies one.
pub(crate) const BUNDLED_BRAVE_KEY: &str = env!("BUNDLED_BRAVE_KEY");

pub(crate) fn bundled_brave_key() -> Option<String> {
    let key = BUNDLED_BRAVE_KEY.trim();
    if key.is_empty() {
        None
    } else {
        Some(key.to_string())
    }
}

/// The non-empty Brave Search key the user supplied themselves in the
/// user dotenv. `None` when they never set one.
pub(crate) fn user_brave_key(app: &tauri::AppHandle) -> Option<String> {
    let env_file = user_config_dir(app).join(".env");
    if !env_file.exists() {
        return None;
    }
    parse_dotenv(&env_file)
        .get("BRAVE_SEARCH_API_KEY")
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

/// Mask a secret so only the last 4 chars are visible: `tf_•••••wxyz`.
/// Empty or very-short values are reported as `•••` to avoid leaking
/// the whole value on short test keys.
pub(crate) fn mask_key(val: &str) -> String {
    if val.is_empty() {
        return String::new();
    }
    let chars: Vec<char> = val.chars().collect();
    if chars.len() <= 4 {
        return "•".repeat(chars.len());
    }
    let tail: String = chars[chars.len() - 4..].iter().collect();
    format!("{}{}", "•".repeat(chars.len().saturating_sub(4).min(8)), tail)
}

#[derive(Serialize)]
pub(crate) struct Settings {
    tinfoil_key_masked: Option<String>,
    tinfoil_key_set: bool,
    /// True iff this build carries a bundled Tinfoil key. The frontend
    /// reads this to pick the name-only Easy Wizard as the first-run
    /// default on keyed builds — a fresh user on a keyless build still
    /// gets the regular wizard. Mirrors the menu-entry gate
    /// (`bundled_tinfoil_key().is_some()`).
    bundled_key_set: bool,
    /// `ATTESTATION_ENABLED`, so the UI hides the indicator and starts no
    /// attestation check while it is off.
    attestation_enabled: bool,
}

/// Returns the secrets state from the user dotenv. Non-secret prefs
/// (subject, obsidian, tee_provider, tee_model, …) live in
/// `config.json` — the rule is: dotenv = API keys only, config.json =
/// everything else. Frontend reads both: this for what's-on-file flags,
/// `get_config` for the rest.
#[tauri::command]
pub(crate) fn get_settings(app: tauri::AppHandle) -> Settings {
    let file = user_config_dir(&app).join(".env");
    let parsed = if file.exists() {
        parse_dotenv(&file)
    } else {
        std::collections::HashMap::new()
    };
    let tinfoil_raw = parsed
        .get("TINFOIL_API_KEY")
        .filter(|s| !s.is_empty())
        .cloned();
    let tinfoil_key_set = tinfoil_raw.is_some();
    let tinfoil_key_masked = tinfoil_raw.as_deref().map(mask_key);

    Settings {
        tinfoil_key_masked,
        tinfoil_key_set,
        bundled_key_set: bundled_tinfoil_key().is_some(),
        attestation_enabled: ATTESTATION_ENABLED,
    }
}

/// Wizard fires iff the user has never set their subject (name). The check
/// looks at config.json, which is where subject lives now. The migration
/// step in `setup` (see `migrate_subject_to_config`) copies subject out of
/// any pre-existing dotenv into config.json before this runs, so returning
/// users from the previous layout still get past the wizard gate.
#[tauri::command]
pub(crate) fn needs_wizard(_app: tauri::AppHandle) -> bool {
    let cfg = read_config_json();
    cfg.get("subject")
        .and_then(|v| v.as_str())
        .map(|s| s.trim().is_empty())
        .unwrap_or(true)
}

/// Upsert API keys into the user dotenv without touching other lines.
/// Creates the dir if missing, chmods the file to 600. Subject + UI
/// prefs live in config.json now (see `set_config`); this command
/// handles secrets only.
///
/// `tinfoil_key` uses the Some/None/Some("") semantics:
///   - `None`     → leave the line untouched.
///   - `Some("")` → remove the line entirely.
///   - `Some(v)`  → upsert `KEY=v`.
#[tauri::command]
pub(crate) fn save_settings(
    app: tauri::AppHandle,
    tinfoil_key: Option<String>,
) -> Result<(), String> {
    let dir = user_config_dir(&app);
    std::fs::create_dir_all(&dir)
        .map_err(|e| format!("create {:?}: {}", dir, e))?;
    let file = dir.join(".env");

    let existing = if file.exists() {
        std::fs::read_to_string(&file).map_err(|e| format!("read {:?}: {}", file, e))?
    } else {
        String::new()
    };

    let mut updates: Vec<(&str, Option<String>)> = Vec::new();
    if let Some(v) = tinfoil_key {
        let v = v.trim().to_string();
        if v.is_empty() {
            updates.push(("TINFOIL_API_KEY", None));
        } else {
            updates.push(("TINFOIL_API_KEY", Some(v)));
        }
    }

    let new_text = upsert_dotenv(&existing, &updates);
    std::fs::write(&file, &new_text).map_err(|e| format!("write {:?}: {}", file, e))?;

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if let Ok(meta) = std::fs::metadata(&file) {
            let mut perms = meta.permissions();
            perms.set_mode(0o600);
            let _ = std::fs::set_permissions(&file, perms);
        }
    }

    info!("save_settings: wrote {:?} ({} bytes)", file, new_text.len());
    Ok(())
}

/// Read config.json directly without going through the Tauri command
/// (callable from contexts where there's no AppHandle, like
/// `needs_wizard`). Returns an empty Map on any error.
pub(crate) fn read_config_json() -> serde_json::Map<String, serde_json::Value> {
    let p = config_path();
    let Ok(text) = std::fs::read_to_string(&p) else {
        return serde_json::Map::new();
    };
    let Ok(val) = serde_json::from_str::<serde_json::Value>(&text) else {
        return serde_json::Map::new();
    };
    val.as_object().cloned().unwrap_or_default()
}

/// One-shot migration from "subject in dotenv" to "subject in config.json".
/// Idempotent: if config.json already has a non-empty `subject`, do nothing.
/// Otherwise read BASEVAULT_SUBJECT from the dotenv and write it to config,
/// then strip the line from the dotenv (dotenv = secrets only is the new rule).
///
/// Called once at startup from the Tauri `setup` hook, before the wizard
/// gate fires. Failures are logged but never fatal — worst case the user
/// sees the wizard again and re-enters their name.
pub(crate) fn migrate_subject_to_config(app: &tauri::AppHandle) {
    let dotenv_path = user_config_dir(app).join(".env");
    if !dotenv_path.exists() {
        return;
    }

    let mut cfg = read_config_json();
    let already_in_config = cfg
        .get("subject")
        .and_then(|v| v.as_str())
        .map(|s| !s.trim().is_empty())
        .unwrap_or(false);

    let dotenv_parsed = parse_dotenv(&dotenv_path);
    let dotenv_subject = dotenv_parsed
        .get("BASEVAULT_SUBJECT")
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());

    if already_in_config {
        // Already migrated; just make sure the stale dotenv line is gone.
        if dotenv_subject.is_some() {
            if let Ok(existing) = std::fs::read_to_string(&dotenv_path) {
                let new_text = upsert_dotenv(&existing, &[("BASEVAULT_SUBJECT", None)]);
                let _ = std::fs::write(&dotenv_path, new_text);
                info!("migrate_subject_to_config: stripped stale BASEVAULT_SUBJECT from dotenv");
            }
        }
        return;
    }

    let Some(subj) = dotenv_subject else {
        return; // nothing to migrate
    };

    cfg.insert("subject".to_string(), serde_json::Value::String(subj.clone()));
    let pretty = match serde_json::to_string_pretty(&serde_json::Value::Object(cfg)) {
        Ok(s) => s,
        Err(e) => {
            warn!("migrate_subject_to_config: serialize failed: {}", e);
            return;
        }
    };
    let p = config_path();
    if let Some(parent) = p.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let tmp = p.with_extension("json.tmp");
    if std::fs::write(&tmp, pretty + "\n").is_err() {
        return;
    }
    if std::fs::rename(&tmp, &p).is_err() {
        return;
    }

    // Now strip BASEVAULT_SUBJECT from dotenv.
    if let Ok(existing) = std::fs::read_to_string(&dotenv_path) {
        let new_text = upsert_dotenv(&existing, &[("BASEVAULT_SUBJECT", None)]);
        let _ = std::fs::write(&dotenv_path, new_text);
    }
    info!("migrate_subject_to_config: copied BASEVAULT_SUBJECT to config.json + stripped from dotenv");
}

/// One-shot startup migration that retires legacy non-TEE/LOCAL routing
/// values out of `config.json`. The production binary routes user data
/// only through Mode.TEE or Mode.LOCAL; any other `mode` value would
/// hit a KeyError at the runner's mode-string lookup. We rewrite stale
/// configs to the surviving defaults so a returning user with a prior
/// build's `mode=test` (or similar) lands on TEE without an error.
///
/// Idempotent: every call is safe; no state is mutated when nothing
/// matches. Failures are logged and never fatal — worst case the user
/// sees a default mode tab on first run.
pub(crate) fn migrate_legacy_modes(_app: &tauri::AppHandle) {
    let mut cfg = read_config_json();
    let mut changed = false;
    let mut migrated: Vec<&str> = Vec::new();

    let mode = cfg
        .get("mode")
        .and_then(|v| v.as_str())
        .map(|s| s.trim().to_string());
    if let Some(m) = mode {
        let lower = m.to_lowercase();
        if lower != "local" && lower != "tee" && !m.is_empty() {
            cfg.insert("mode".into(), serde_json::Value::String("tee".into()));
            changed = true;
            migrated.push("mode→tee");
        }
    }

    let provider = cfg
        .get("tee_provider")
        .and_then(|v| v.as_str())
        .map(|s| s.trim().to_string());
    if let Some(p) = provider {
        let lower = p.to_lowercase();
        if lower != "tinfoil" && !p.is_empty() {
            cfg.insert(
                "tee_provider".into(),
                serde_json::Value::String("tinfoil".into()),
            );
            changed = true;
            migrated.push("tee_provider→tinfoil");
        }
    }

    if !changed {
        return;
    }

    let pretty = match serde_json::to_string_pretty(&serde_json::Value::Object(cfg)) {
        Ok(s) => s,
        Err(e) => {
            warn!("migrate_legacy_modes: serialize failed: {}", e);
            return;
        }
    };
    let p = config_path();
    if let Some(parent) = p.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let tmp = p.with_extension("json.tmp");
    if std::fs::write(&tmp, pretty + "\n").is_err() {
        return;
    }
    if std::fs::rename(&tmp, &p).is_err() {
        return;
    }
    info!(
        "migrate_legacy_modes: rewrote config.json ({})",
        migrated.join(", "),
    );
}

/// The TEE vision model. Mirrors `engine.models.TEE_VISION_MODEL`; keep in
/// sync (a parity test reads this constant).
const TEE_VISION_MODEL: &str = "deepseek-v4-1-flash";

/// Model ids the provider removed from its catalog → the id each stage
/// moves to. Mirrors `engine.models._RETIRED_TEE_MODELS` (Python is the
/// source of truth; a parity test reads this table). "*" = every stage not
/// named; "chat" = the chatbot model.
const RETIRED_TEE_MODELS: &[(&str, &[(&str, &str)])] = &[
    (
        "kimi-k2-6",
        &[
            ("*", "glm-5-3"),
            ("timeprop", "deepseek-v4-1-flash"),
            ("vision", TEE_VISION_MODEL),
        ],
    ),
    (
        "glm-5-2",
        &[
            ("*", "glm-5-3"),
            ("timeprop", "deepseek-v4-1-flash"),
            ("vision", TEE_VISION_MODEL),
        ],
    ),
    (
        "kimi+glm",
        &[
            ("*", "glm-5-3"),
            ("timeprop", "deepseek-v4-1-flash"),
            ("vision", TEE_VISION_MODEL),
        ],
    ),
];

#[cfg(test)]
fn is_retired(model: &str) -> bool {
    RETIRED_TEE_MODELS.iter().any(|(id, _)| *id == model)
}

/// The id a retired `model` moves to on `stage`; `None` when the id isn't
/// retired.
pub(crate) fn retired_successor(model: &str, stage: &str) -> Option<&'static str> {
    let (_, targets) = RETIRED_TEE_MODELS.iter().find(|(id, _)| *id == model)?;
    let lookup = |key: &str| targets.iter().find(|(s, _)| *s == key).map(|(_, t)| *t);
    lookup(stage).or_else(|| lookup("*"))
}

/// Rewrite every retired model id in `cfg` to its per-stage successor:
/// `stage_models.<stage>.model` (object or plain-string shorthand),
/// `chatbot.model` (stage "chat") and the legacy single `tee_model`
/// (broadcast to the text stages, so it takes the "*" target). Reasoning
/// flags are preserved. Returns one "<where>: <old>→<new>" note per change.
/// Ids outside the retired table are never touched — an unknown id keeps
/// failing loud downstream.
pub(crate) fn rewrite_retired_models(
    cfg: &mut serde_json::Map<String, serde_json::Value>,
) -> Vec<String> {
    use serde_json::Value;
    let mut notes = Vec::new();

    if let Some(Value::Object(stages)) = cfg.get_mut("stage_models") {
        for (stage, entry) in stages.iter_mut() {
            let current = match entry {
                Value::String(s) => s.trim().to_string(),
                Value::Object(o) => o
                    .get("model")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .trim()
                    .to_string(),
                _ => continue,
            };
            let Some(next) = retired_successor(&current, stage) else {
                continue;
            };
            match entry {
                // Plain-string shorthand means reasoning OFF (Python's
                // `_coerce_stage_models_entry`). Write it back in the object
                // form, which is the only form Settings hydrates — a migrated
                // shorthand would otherwise dispatch on the new id while
                // Settings shows the stage default and saves that over it.
                Value::String(_) => {
                    *entry = serde_json::json!({"model": next, "reasoning": false});
                }
                Value::Object(o) => {
                    o.insert("model".into(), Value::String(next.into()));
                }
                _ => {}
            }
            notes.push(format!("stage_models.{stage}: {current}→{next}"));
        }
    }

    if let Some(Value::Object(chat)) = cfg.get_mut("chatbot") {
        // Trimmed for the lookup, as the Python chatbot reader trims.
        let current = chat
            .get("model")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_string();
        if let Some(next) = retired_successor(&current, "chat") {
            chat.insert("model".into(), Value::String(next.into()));
            notes.push(format!("chatbot.model: {current}→{next}"));
        }
    }

    let tee_model = cfg
        .get("tee_model")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim()
        .to_string();
    if let Some(next) = retired_successor(&tee_model, "*") {
        cfg.insert("tee_model".into(), Value::String(next.into()));
        notes.push(format!("tee_model: {tee_model}→{next}"));
    }

    notes
}

/// One-shot startup migration: move every model id the provider retired to
/// its per-stage successor (see `rewrite_retired_models`) and persist, so
/// Settings shows the new model and the next run uses it. Idempotent — a
/// migrated config has no retired ids left. Failures are logged, never
/// fatal: an un-migrated retired id fails loud at run time instead.
pub(crate) fn migrate_retired_models(_app: &tauri::AppHandle) {
    let mut cfg = read_config_json();
    let notes = rewrite_retired_models(&mut cfg);
    if notes.is_empty() {
        return;
    }
    if let Err(e) = crate::config::write_config_atomic(&serde_json::Value::Object(cfg)) {
        warn!("migrate_retired_models: write failed: {}", e);
        return;
    }
    info!(
        "migrate_retired_models: rewrote config.json ({})",
        notes.join(", ")
    );
}

/// Apply a list of upserts to dotenv text. Preserves ordering, comments, and
/// untouched keys. `None` value means "delete any existing line for this key."
pub(crate) fn upsert_dotenv(existing: &str, updates: &[(&str, Option<String>)]) -> String {
    let mut touched: std::collections::HashSet<String> = std::collections::HashSet::new();
    let mut lines: Vec<String> = Vec::new();

    for line in existing.lines() {
        let trimmed = line.trim_start();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            lines.push(line.to_string());
            continue;
        }
        if let Some((k, _)) = trimmed.split_once('=') {
            let k = k.trim();
            if let Some((_, val)) = updates.iter().find(|(uk, _)| *uk == k) {
                match val {
                    Some(v) => {
                        lines.push(format!("{}={}", k, v));
                        touched.insert(k.to_string());
                    }
                    None => {
                        touched.insert(k.to_string());
                        // drop this line
                    }
                }
                continue;
            }
        }
        lines.push(line.to_string());
    }

    for (k, val) in updates {
        if touched.contains(*k) {
            continue;
        }
        if let Some(v) = val {
            lines.push(format!("{}={}", k, v));
        }
    }

    let mut out = lines.join("\n");
    if !out.ends_with('\n') {
        out.push('\n');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn obj(v: serde_json::Value) -> serde_json::Map<String, serde_json::Value> {
        v.as_object().cloned().unwrap()
    }

    #[test]
    fn retired_rewrite_is_per_stage() {
        let mut cfg = obj(serde_json::json!({
            "tee_model": "kimi-k2-6",
            "stage_models": {
                "vision":   {"model": "kimi-k2-6", "reasoning": false},
                "timeprop": {"model": "glm-5-2", "reasoning": false},
                "extract":  {"model": "kimi-k2-6", "reasoning": true},
                "entities": "glm-5-2",
                "patterns": {"model": "kimi+glm", "reasoning": false},
                "insights": {"model": "gpt-oss-120b", "reasoning": false},
            },
            "chatbot": {"model": "kimi-k2-6", "reasoning": false, "web_search": true},
        }));
        let notes = rewrite_retired_models(&mut cfg);
        let sm = cfg["stage_models"].as_object().unwrap();
        // Every text stage → glm-5-3; timeprop → deepseek; reasoning kept.
        assert_eq!(
            sm["extract"],
            serde_json::json!({"model": "glm-5-3", "reasoning": true})
        );
        // Migrated shorthand is written back as the object Settings reads.
        assert_eq!(
            sm["entities"],
            serde_json::json!({"model": "glm-5-3", "reasoning": false})
        );
        assert_eq!(sm["patterns"]["model"], "glm-5-3");
        assert_eq!(sm["timeprop"]["model"], "deepseek-v4-1-flash");
        // Current ids untouched.
        assert_eq!(sm["insights"]["model"], "gpt-oss-120b");
        // Vision can't follow the text map (glm-5-3 rejects images).
        assert_eq!(sm["vision"]["model"], "deepseek-v4-1-flash");
        assert_eq!(cfg["chatbot"]["model"], "glm-5-3");
        assert_eq!(cfg["chatbot"]["web_search"], true);
        assert_eq!(cfg["tee_model"], "glm-5-3");
        assert_eq!(notes.len(), 7, "{notes:?}");
    }

    #[test]
    fn every_retired_vision_pin_moves_to_the_image_model() {
        for old in ["kimi-k2-6", "glm-5-2", "kimi+glm"] {
            let mut cfg = obj(serde_json::json!({
                "stage_models": {"vision": {"model": old, "reasoning": false}},
            }));
            rewrite_retired_models(&mut cfg);
            assert_eq!(
                cfg["stage_models"]["vision"]["model"], TEE_VISION_MODEL,
                "{old}"
            );
            assert_ne!(TEE_VISION_MODEL, "glm-5-3"); // glm-5-3 rejects images
        }
    }

    #[test]
    fn migrated_shorthand_becomes_an_object_settings_can_read() {
        // extract's ship default is not glm-5-3, so a migrated shorthand
        // left as a string would dispatch glm-5-3 while Settings showed
        // (and on save wrote) the ship default.
        let mut cfg = obj(serde_json::json!({
            "stage_models": {"extract": "kimi-k2-6", "vision": " glm-5-2 "},
        }));
        rewrite_retired_models(&mut cfg);
        assert_eq!(
            cfg["stage_models"]["extract"],
            serde_json::json!({"model": "glm-5-3", "reasoning": false})
        );
        assert_eq!(
            cfg["stage_models"]["vision"],
            serde_json::json!({"model": TEE_VISION_MODEL, "reasoning": false})
        );
    }

    #[test]
    fn padded_chatbot_and_tee_model_ids_are_matched_trimmed() {
        let mut cfg = obj(serde_json::json!({
            "tee_model": " kimi-k2-6 ",
            "chatbot": {"model": " glm-5-2 ", "reasoning": true},
        }));
        assert_eq!(rewrite_retired_models(&mut cfg).len(), 2);
        assert_eq!(cfg["chatbot"]["model"], "glm-5-3");
        assert_eq!(cfg["chatbot"]["reasoning"], true);
        assert_eq!(cfg["tee_model"], "glm-5-3");
        // Unmatched padded values stay exactly as they were.
        let mut other = obj(serde_json::json!({"chatbot": {"model": " gpt-oss-120b "}}));
        assert!(rewrite_retired_models(&mut other).is_empty());
        assert_eq!(other["chatbot"]["model"], " gpt-oss-120b ");
    }

    #[test]
    fn retired_rewrite_is_idempotent_and_leaves_unknown_ids() {
        let mut cfg = obj(serde_json::json!({
            "stage_models": {
                "patterns": {"model": "glm-5-2", "reasoning": false},
                "actions":  {"model": "no-such-model", "reasoning": false},
            },
        }));
        assert_eq!(rewrite_retired_models(&mut cfg).len(), 1);
        assert!(rewrite_retired_models(&mut cfg).is_empty());
        // An unknown id is not ours to fix — it keeps failing loud.
        assert_eq!(cfg["stage_models"]["actions"]["model"], "no-such-model");
    }

    #[test]
    fn retired_successor_never_returns_a_retired_id() {
        for (id, targets) in RETIRED_TEE_MODELS {
            for (stage, _) in targets.iter() {
                if let Some(next) = retired_successor(id, stage) {
                    assert!(!is_retired(next), "{id}@{stage} → retired {next}");
                }
            }
        }
        assert_eq!(retired_successor("gpt-oss-120b", "extract"), None);
    }

    #[test]
    fn mask_key_hides_all_but_tail() {
        // Empty / very short keys are reported with no tail (defensive — would
        // otherwise leak the entire short value).
        assert_eq!(mask_key(""), "");
        assert_eq!(mask_key("ab"), "••");
        assert_eq!(mask_key("abcd"), "••••");
        // Longer keys: last 4 chars shown, leading bullets capped at 8.
        let masked = mask_key("tinfoil_key_abcd_wxyz");
        assert!(masked.ends_with("wxyz"));
        assert!(masked.starts_with('•'));
        assert!(!masked.contains("abcd_w"), "masked leaked too many chars");
    }

    #[test]
    fn parse_dotenv_handles_quotes_comments_and_blanks() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join(".env");
        std::fs::write(
            &p,
            "# comment line\n\nFOO=bar\nQUOTED=\"with spaces\"\nSINGLE='single'\nDUP=first\nDUP=second\n",
        )
        .unwrap();
        let parsed = parse_dotenv(&p);
        assert_eq!(parsed.get("FOO"), Some(&"bar".to_string()));
        assert_eq!(parsed.get("QUOTED"), Some(&"with spaces".to_string()));
        assert_eq!(parsed.get("SINGLE"), Some(&"single".to_string()));
        // First-occurrence wins, matching python-dotenv.
        assert_eq!(parsed.get("DUP"), Some(&"first".to_string()));
    }

    #[test]
    fn parse_dotenv_returns_empty_for_missing_file() {
        let parsed = parse_dotenv(std::path::Path::new("/nonexistent/path/.env"));
        assert!(parsed.is_empty());
    }

    #[test]
    fn upsert_dotenv_inserts_when_key_absent() {
        let out = upsert_dotenv("EXISTING=v\n", &[("NEW_KEY", Some("hello".into()))]);
        assert!(out.contains("EXISTING=v"));
        assert!(out.contains("NEW_KEY=hello"));
    }

    #[test]
    fn upsert_dotenv_replaces_existing_key_in_place() {
        let out = upsert_dotenv(
            "FOO=old\nBAR=keep\n",
            &[("FOO", Some("new".into()))],
        );
        assert!(out.contains("FOO=new"));
        assert!(!out.contains("FOO=old"));
        assert!(out.contains("BAR=keep"));
    }

    #[test]
    fn upsert_dotenv_deletes_with_none_value() {
        let out = upsert_dotenv(
            "GONE=val\nKEPT=v2\n",
            &[("GONE", None)],
        );
        assert!(!out.contains("GONE"));
        assert!(out.contains("KEPT=v2"));
    }

    #[test]
    fn upsert_dotenv_preserves_comments_and_order() {
        let existing = "# top comment\nA=1\n# inline comment\nB=2\n";
        let out = upsert_dotenv(existing, &[("B", Some("changed".into()))]);
        // Comments survive
        assert!(out.contains("# top comment"));
        assert!(out.contains("# inline comment"));
        // Order: A still comes before B
        let a_idx = out.find("A=1").unwrap();
        let b_idx = out.find("B=changed").unwrap();
        assert!(a_idx < b_idx);
    }

    #[test]
    fn upsert_dotenv_ends_with_newline() {
        let out = upsert_dotenv("", &[("K", Some("v".into()))]);
        assert!(out.ends_with('\n'));
    }
}
