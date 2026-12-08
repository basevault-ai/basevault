use crate::*;

pub(crate) fn chat_transcript_path() -> PathBuf {
    chats_dir().join("transcript.json")
}

/// Load the persisted chatbot transcript. Returns `[]` when the file is
/// missing or unparseable — best-effort, mirroring `get_config`: a
/// corrupt transcript must not brick the chat, the next save
/// overwrites it.
#[tauri::command]
pub(crate) fn chatbot_load_transcript() -> serde_json::Value {
    let p = chat_transcript_path();
    match std::fs::read_to_string(&p) {
        Ok(text) => serde_json::from_str(&text).unwrap_or_else(|e| {
            warn!(
                "chatbot_load_transcript: {} unparseable ({}); returning empty",
                p.display(),
                e
            );
            serde_json::json!([])
        }),
        Err(_) => serde_json::json!([]),
    }
}

/// Persist the chatbot transcript state — `{ open, turns }`. Atomic write
/// (tmp + rename), same pattern as `write_config_atomic`. Whole-object
/// replace: the client owns the state and re-sends it whenever it
/// settles. Shape-agnostic (a generic JSON value) so the client can
/// evolve the payload without a Rust change.
#[tauri::command]
pub(crate) fn chatbot_save_transcript(state: serde_json::Value) -> Result<(), String> {
    let p = chat_transcript_path();
    if let Some(parent) = p.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("mkdir {:?}: {}", parent, e))?;
    }
    let pretty = serde_json::to_string_pretty(&state)
        .map_err(|e| format!("serialize transcript: {}", e))?;
    let tmp = p.with_extension("json.tmp");
    std::fs::write(&tmp, pretty + "\n").map_err(|e| format!("write tmp: {}", e))?;
    std::fs::rename(&tmp, &p).map_err(|e| format!("rename transcript: {}", e))?;
    Ok(())
}

// ── Per-conversation chat threads (#565) ────────────────────────────────────
//
// Multi-conversation chat. Each conversation is a DIRECTORY directly
// under `chats_root()` (`~/.basevault/chats/`), named exactly like a
// run dir's ISO prefix plus a 4-letter perma-id (`sid`):
// `2026-05-02T13-30-11Z-frst`. Inside it:
//   - `transcript.json` — the #453 persisted `{open,turns}` shape, now
//     one per conversation (each turn keeps its own #559 pinned run).
//   - `llm-calls.jsonl` / `llm-payloads.jsonl` — that conversation's
//     OWN engine-host telemetry (host.py re-points here on the `rebind`
//     frame carrying `convo_dir`). This delivers part of #561's
//     goal (one conversation's payloads, not a shared firehose); #561's
//     content-free marker is NOT reimplemented here — the dir is shaped
//     so that marker can later sit alongside these files.
//
// Chats live OUTSIDE the logs tree (human call on #568): they are
// user conversation data, not run logs. No legacy migration — pre-#559
// chat history is being purged; any old `chats/transcript.json` or
// `logs/chatbot/` is inert and simply ignored (a loose file is not a
// dir and doesn't parse).
//
// NO index/manifest: the set of conversations IS the directory
// listing. The immutable ISO-8601-UTC creation prefix is the IDENTITY
// (unique by construction — see `create_convo`); `-<label>` after it
// is free text the user renames in place (only the dir's label
// segment moves; the prefix never does, so nothing keyed on a
// conversation breaks). Ordering is most-recently-active first, by
// each conversation's last turn `ts`; no-`ts` (legacy/empty) ones
// fall back to ISO-creation order, last. Launch opens the top of that
// ordering; there is deliberately no persisted "active conversation"
// pointer on disk.

/// Validate the fixed-width `YYYY-MM-DDTHH-MM-SSZ` (20-char) ISO-Z
/// prefix shape. This prefix is a conversation's IMMUTABLE IDENTITY:
/// rename changes only the label that follows it, never these 20
/// chars, so every reference (active-thread, by-id command, the
/// frontend's cached id) stays valid across a rename.
pub(crate) fn is_iso_z_id(s: &str) -> bool {
    let b = s.as_bytes();
    b.len() == 20
        && b[0..4].iter().all(u8::is_ascii_digit)
        && b[4] == b'-'
        && b[5..7].iter().all(u8::is_ascii_digit)
        && b[7] == b'-'
        && b[8..10].iter().all(u8::is_ascii_digit)
        && b[10] == b'T'
        && b[11..13].iter().all(u8::is_ascii_digit)
        && b[13] == b'-'
        && b[14..16].iter().all(u8::is_ascii_digit)
        && b[16] == b'-'
        && b[17..19].iter().all(u8::is_ascii_digit)
        && b[19] == b'Z'
}

/// Parse a conversation dir name `<ISO-Z>-<label>`. Returns
/// `(iso_id, label)`: the 20-char immutable ISO-Z identity prefix and
/// the human label after it. The label is now FREE TEXT (rename is in
/// scope) — anything non-empty and `/`-free; only the ISO prefix is
/// validated/keyed-on. A name that isn't `<20-char ISO>-<non-empty>`
/// is not a conversation dir and is ignored (a stray file, the
/// `.migrating-…` staging dir — byte 0 `.` ≠ digit — a future #561
/// sibling). Also the path-traversal guard for by-id commands.
pub(crate) fn parse_convo_name(name: &str) -> Option<(String, String)> {
    if name.len() < 22 || !is_iso_z_id(&name[0..20]) || name.as_bytes()[20] != b'-' {
        return None;
    }
    let label = &name[21..];
    if label.is_empty() || label.contains('/') {
        return None;
    }
    Some((name[0..20].to_string(), label.to_string()))
}

/// The `ts` (epoch-millis, #567's canonical per-turn field set at turn
/// creation) of a conversation's LAST turn — the "last activity"
/// signal the picker orders on. Best-effort: missing transcript / no
/// turns / a legacy turn with no `ts` → `None` (those conversations
/// degrade to ISO-creation order, sorted after the active ones).
/// #567 owns the field; we only consume the tail, no schema coupling.
pub(crate) fn convo_last_ts(name: &str) -> Option<i64> {
    let p = convos_root().join(name).join("transcript.json");
    let v: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(p).ok()?).ok()?;
    let turns = v.get("turns")?.as_array()?;
    turns.last()?.get("ts")?.as_i64()
}

/// A single `YYYYMMDDHHMMSS` sort key for a conversation: the last
/// turn's `ts` (#567's per-turn field) when present, ELSE the
/// immutable ISO creation prefix. One unified ordering — a brand-new
/// conversation has no messages, so its key is its creation time
/// (= "now"), which is exactly why it must sort to the TOP, not the
/// bottom (the user's "if no message, the date is the creation date"
/// rule). Reuses `iso_z_at`/`iso_digits` so last-`ts` and creation
/// time are the same fixed-width comparable form (no epoch math, no
/// dir mtime — that's unreliable).
pub(crate) fn convo_sort_key(iso: &str, last_ts: Option<i64>) -> String {
    if let Some(ms) = last_ts {
        let secs = (ms / 1000).max(0) as u64;
        if let Some(k) = iso_digits(&iso_z_at(secs)) {
            return k;
        }
    }
    iso_digits(iso).unwrap_or_default()
}

/// Conversation directories, MOST-RECENTLY-ACTIVE first (#568 human
/// call). The dir listing is the whole source of truth (no manifest).
/// Final order is `convo_sort_key` descending — last message time, or
/// creation time when there are no messages — so a just-created
/// conversation sorts FIRST.
///
/// Returns `(iso_id, sid, display_label, dir_name)` per row. `sid`
/// is the 4-letter perma-id (from `transcript.json`, the dir tail
/// for post-revert dirs); `display_label` is the derived picker
/// label `Conversation <N> · <Mon Day>` where N is the convo's
/// position in iso-ASCENDING order (stable, deterministic, no
/// persistence). Aliases are NOT folded in here — the frontend
/// renders `alias || display_label`.
pub(crate) fn list_convos() -> Vec<(String, String, String, String)> {
    let mut rows: Vec<(String, String, String, String)> = Vec::new();
    for (iso, name) in convo_dirs() {
        if convo_predates_single_vault(&name) {
            continue;
        }
        let key = convo_sort_key(&iso, convo_last_ts(&name));
        let sid = convo_short_id(&name).unwrap_or_default();
        rows.push((key, iso, sid, name));
    }
    // Positional N: rank by iso ascending (1-based), so `Conversation
    // 1` is the oldest creation. Recomputed every call — no persisted
    // counter — so the display stays consistent across renames/
    // deletes/out-of-order seeds without storing extra state.
    let mut by_iso: Vec<usize> = (0..rows.len()).collect();
    by_iso.sort_by(|&a, &b| rows[a].1.cmp(&rows[b].1));
    let mut n_for: Vec<usize> = vec![0; rows.len()];
    for (rank, &i) in by_iso.iter().enumerate() {
        n_for[i] = rank + 1;
    }
    // Final order: newest activity first; the immutable ISO id breaks
    // exact ties deterministically.
    let mut enriched: Vec<(String, String, String, String, String)> = rows
        .into_iter()
        .enumerate()
        .map(|(i, (key, iso, sid, name))| {
            let display = derive_display_label(n_for[i]);
            (key, iso, sid, display, name)
        })
        .collect();
    enriched.sort_by(|a, b| b.0.cmp(&a.0).then(b.1.cmp(&a.1)));
    enriched
        .into_iter()
        .map(|(_, iso, sid, display, name)| (iso, sid, display, name))
        .collect()
}

/// Every conversation dir under `chats/` as `(iso, name)`, the hidden
/// ones from before the single vault included.
fn convo_dirs() -> Vec<(String, String)> {
    let Ok(entries) = std::fs::read_dir(convos_root()) else { return Vec::new() };
    entries
        .flatten()
        .filter(|e| e.path().is_dir())
        .filter_map(|e| {
            let name = e.file_name().to_string_lossy().into_owned();
            parse_convo_name(&name).map(|(iso, _)| (iso, name))
        })
        .collect()
}

/// The file the single-vault app drops in every conversation dir it
/// creates or saves. A release before the single vault never wrote it.
const CURRENT_CONVO_MARKER: &str = ".single-vault";

type ConvoVerdicts =
    std::collections::HashMap<PathBuf, (Option<(u64, Option<std::time::SystemTime>)>, bool)>;

/// Whether a conversation was held before the single vault, and so is
/// hidden: never listed, opened or written, its files left untouched.
///
/// A conversation is current when its dir carries `CURRENT_CONVO_MARKER`
/// (a stat, no read), or — for one saved by this app before the marker
/// existed — when a turn is bound to a `set:` or `file:` source, which an
/// earlier release never wrote. Everything else is from that release,
/// including turns with a null or missing binding. The transcript of an
/// unmarked dir is parsed once per (size, mtime), since the jobs list
/// asks on every refresh.
pub(crate) fn convo_predates_single_vault(name: &str) -> bool {
    let dir = convos_root().join(name);
    if dir.join(CURRENT_CONVO_MARKER).exists() {
        return false;
    }
    let p = dir.join("transcript.json");
    let stamp = std::fs::metadata(&p).ok().map(|m| (m.len(), m.modified().ok()));
    static SEEN: Mutex<Option<ConvoVerdicts>> = Mutex::new(None);
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    let cache = seen.get_or_insert_with(Default::default);
    if let Some((s, hidden)) = cache.get(&p) {
        if *s == stamp {
            return *hidden;
        }
    }
    let bound_to_a_source = std::fs::read_to_string(&p)
        .ok()
        .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok())
        .and_then(|v| v.get("turns").and_then(|t| t.as_array()).cloned())
        .map(|turns| {
            turns.iter().any(|t| {
                t.get("runId")
                    .and_then(|r| r.as_str())
                    .is_some_and(|r| r.starts_with("set:") || r.starts_with("file:"))
            })
        })
        .unwrap_or(false);
    let hidden = !bound_to_a_source;
    cache.insert(p, (stamp, hidden));
    hidden
}

#[derive(serde::Serialize)]
pub(crate) struct ConvMeta {
    /// The IMMUTABLE identity = the 20-char ISO-Z creation prefix.
    /// Everything keys on this (by-id commands, active-thread, the
    /// frontend's cached id) so a rename — which changes only `label`
    /// / `name` — never breaks a reference. Citations are unaffected
    /// regardless: they key on each turn's own `runId` (its source).
    id: String,
    /// Same as `id` (the immutable ISO-Z creation prefix). The
    /// creation date stays in the on-disk name; the picker does NOT
    /// show it.
    created: String,
    /// The raw human label after the ISO prefix — free text,
    /// user-editable via rename. The default IS the 4-letter perma-id
    /// (`short_id`): the dir is `<iso>-<sid>`. Nothing keys on it.
    /// This is the on-disk substring as-is; the UI renders
    /// `display_label` instead.
    label: String,
    /// The picker-facing label: `Conversation <N>` derived at list-time
    /// from the convo's positional rank (1-based, iso ascending).
    /// Recomputed every `list_convos` call, never persisted. The date is
    /// NOT here — the picker renders it client-side in local tz (a
    /// server-formatted date would be UTC-skewed). The frontend uses
    /// `alias || display_label` for the picker title; raw `label` is for
    /// data callers, not the UI.
    display_label: String,
    /// Current on-disk dir name (`<iso>-<sid>`). Resolve it from
    /// `id` via `find_convo_dir`, never cache it as identity.
    name: String,
    /// Epoch-millis of the LAST turn's `ts` — the conversation's last
    /// activity, what the picker shows beside the label (the frontend
    /// formats it; falls back to the creation date when `null`, i.e.
    /// the conversation has no messages yet).
    last_ts: Option<i64>,
    /// The 4-letter perma-id (#574) = the conversation's NAME (the dir
    /// is `<iso>-<short_id>`), also persisted in `transcript.json`,
    /// minted once and permanent — the run scheme extended to chats.
    /// The picker shows `#<short_id>` on the subline always, and uses
    /// it as the title when there's no alias.
    short_id: String,
    /// Cosmetic, user-set rename (run-style). Empty = none → the
    /// picker titles the row with `#<short_id>`. Persisted in
    /// `transcript.json`; the dir/id NEVER move on rename, so it's
    /// rename-proof by construction.
    alias: String,
}

pub(crate) fn convo_meta(name: &str) -> ConvMeta {
    let (id, label) = parse_convo_name(name)
        .unwrap_or_else(|| (name.to_string(), String::new()));
    // Singleton lookup: read `display_label` from the same list_convos
    // pass the picker sees, so a fresh-mint / post-delete convo's
    // ConvMeta carries the up-to-date positional N. Fallback to a
    // standalone derivation (N=1) when the dir isn't enumerable yet
    // (a race during create, or a non-existent name).
    let display_label = list_convos()
        .into_iter()
        .find(|(iso, _, _, _)| iso == &id)
        .map(|(_, _, d, _)| d)
        .unwrap_or_else(|| derive_display_label(1));
    ConvMeta {
        created: id.clone(),
        id,
        label,
        display_label,
        last_ts: convo_last_ts(name),
        short_id: convo_short_id(name).unwrap_or_default(),
        alias: convo_alias(name),
        name: name.to_string(),
    }
}

/// Resolve an immutable ISO-Z id to its CURRENT on-disk dir name. The
/// id never changes; the dir name does (rename), so every by-id
/// command goes through here. The creation guarantee that ISO
/// prefixes are unique (see `create_convo`) makes this unambiguous.
pub(crate) fn find_convo_dir(id: &str) -> Option<String> {
    if !is_iso_z_id(id) {
        return None;
    }
    list_convos()
        .into_iter()
        .find(|(iso, _, _, _)| iso == id)
        .map(|(_, _, _, name)| name)
}


/// One raw string field from a conversation's `transcript.json`
/// (best-effort: missing/corrupt/absent → `None`).
pub(crate) fn convo_transcript_str(name: &str, key: &str) -> Option<String> {
    let p = convos_root().join(name).join("transcript.json");
    let v: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(p).ok()?).ok()?;
    v.get(key)?.as_str().map(str::to_string)
}

/// A conversation's 4-letter perma-id. The dir name (`<iso>-<short_id>`, the
/// run scheme extended to chats per #574) is the canonical, immutable source —
/// the same id the dir label and the jobs panel (`perma_id_created_at`) already
/// surface. It's also mirrored into `transcript.json` so it's content-greppable
/// and survives a manual dir-label edit.
///
/// Prefer the dir tail over the transcript field so a legacy convo whose two
/// ids desynced — minted separately before the mint-once fix, e.g. dir `…-97ku`
/// with `short_id: "tzt2"` — still shows ONE consistent id across the picker,
/// the dir, and the jobs panel; the next transcript save re-stamps the field to
/// match. Falls back to the field only when the dir tail isn't a parseable
/// perma-id (a legacy/manual dir), and `None` when neither is.
pub(crate) fn convo_short_id(name: &str) -> Option<String> {
    short_id_from_run_name(name)
        .or_else(|| short_id_from_run_name(&convo_transcript_str(name, "short_id")?))
}

/// A conversation's cosmetic alias (run-style rename): a user-facing
/// label persisted in `transcript.json`. Empty/absent → no alias, the
/// picker shows the 4-letter id. The id (the dir name) NEVER changes
/// on rename — only this alias does, so it's rename-proof by
/// construction.
pub(crate) fn convo_alias(name: &str) -> String {
    convo_transcript_str(name, "alias").unwrap_or_default()
}

/// Atomic per-conversation transcript write (tmp + rename, the #453
/// pattern). The client owns the `{open,turns}` shape (schema-agnostic
/// here); we additionally stamp the immutable identity (`cid` = the ISO
/// prefix = stable id, `created`, `label`) INTO the file, plus the
/// 4-letter perma-id (`short_id`) — the chat extension of the run-id
/// scheme (#574). The perma-id is MINTED ONCE: if `transcript.json`
/// already carries a valid one it's preserved verbatim (this fn runs
/// on every save, so reading-then-carrying is what makes it
/// never-regenerated — the same write-once guarantee a run's
/// `config.json` has). Rename only moves the dir label, never touches
/// `transcript.json`, so the perma-id is rename-proof.
pub(crate) fn write_convo_transcript(name: &str, state: &serde_json::Value) -> Result<(), String> {
    let dir = convos_root().join(name);
    std::fs::create_dir_all(&dir).map_err(|e| format!("mkdir {:?}: {}", dir, e))?;
    let created = name.get(0..20).unwrap_or(name).to_string();
    let label = name.get(21..).unwrap_or("").to_string();
    let mut obj = match state {
        serde_json::Value::Object(m) => m.clone(),
        _ => serde_json::Map::new(),
    };
    // Mint-once perma-id. Precedence: an existing on-disk short_id
    // ALWAYS wins (never regenerated); else a valid one explicitly
    // seeded in the incoming state (create_convo passes the id it put
    // in the dir name so both agree); else a fresh mint (a legacy dir
    // written before #574). This fn runs on every save, so the
    // read-then-carry is what makes it permanent.
    let short_id = convo_short_id(name)
        .or_else(|| {
            obj.get("short_id")
                .and_then(|v| v.as_str())
                .and_then(short_id_from_run_name)
        })
        .unwrap_or_else(short_id);
    // Cosmetic alias (run-style rename), presence-based: if the
    // incoming state carries an `alias` key the caller is setting it
    // (the rename path — `""` deliberately CLEARS it); if the key is
    // absent the caller is a plain save ({open,turns}) and the prior
    // alias is preserved verbatim.
    let alias = match obj.get("alias").and_then(|v| v.as_str()) {
        Some(a) => a.to_string(),
        None => convo_alias(name),
    };
    obj.insert("cid".into(), serde_json::Value::String(created.clone()));
    obj.insert("created".into(), serde_json::Value::String(created));
    obj.insert("label".into(), serde_json::Value::String(label));
    obj.insert("short_id".into(), serde_json::Value::String(short_id));
    obj.insert("alias".into(), serde_json::Value::String(alias));
    let p = dir.join("transcript.json");
    let pretty = serde_json::to_string_pretty(&serde_json::Value::Object(obj))
        .map_err(|e| format!("serialize transcript: {}", e))?;
    let tmp = p.with_extension("json.tmp");
    std::fs::write(&tmp, pretty + "\n").map_err(|e| format!("write tmp: {}", e))?;
    std::fs::rename(&tmp, &p).map_err(|e| format!("rename transcript: {}", e))?;
    std::fs::write(dir.join(CURRENT_CONVO_MARKER), "")
        .map_err(|e| format!("write convo marker: {}", e))?;
    Ok(())
}

/// Sanitize a user-supplied rename into a filesystem-safe dir-label:
/// trim, strip path separators / NUL / leading-or-trailing dots
/// (a leading `.` would make a hidden dir that `list_convos` skips),
/// cap length. `None` if nothing usable remains (caller rejects — a
/// label must be non-empty so the dir name still parses as
/// `<iso>-<label>`).
pub(crate) fn sanitize_label(raw: &str) -> Option<String> {
    let cleaned: String = raw
        .trim()
        .chars()
        .map(|c| if c == '/' || c == '\\' || c == '\0' { '-' } else { c })
        .collect();
    let cleaned = cleaned.trim().trim_matches('.').trim();
    if cleaned.is_empty() {
        return None;
    }
    Some(cleaned.chars().take(80).collect::<String>().trim().to_string())
        .filter(|s| !s.is_empty())
}

/// Derived picker label for an unrenamed conversation: `Conversation
/// <N>` where N is the convo's positional rank by ISO ascending
/// (1-based) across the chats dir. Recomputed every `list_convos` call
/// — nothing persisted; an alias (when set) takes precedence at render
/// time.
///
/// The creation date is deliberately NOT baked in here. Slicing the
/// month/day straight out of the UTC ISO prefix server-side gave every
/// non-UTC user a date in the wrong tz — a convo created 00:00–04:00 UTC
/// showed tomorrow's date for a NYC (UTC−4) user, disagreeing with the
/// client-rendered local `convoLastDate`. The picker renders the
/// conversation's date client-side in local tz via the shared
/// `prettyDateTime`/`prettyDate`, so the label carries only the ordinal.
pub(crate) fn derive_display_label(n: usize) -> String {
    format!("Conversation {n}")
}

/// Mint a fresh empty conversation dir, returning its name. The
/// default human-visible label is the 4-letter perma-id (`sid`),
/// matching the run-dir convention: the dir is `<iso-z>-<sid>` and
/// the picker shows `#<sid>` when there's no alias. The same id is
/// also seeded into the transcript (`short_id`) — that's the
/// IMMUTABLE identity retrieval + #561 diagnostics resolve on
/// (#574/#576), independent of the dir name, so a rename never moves
/// it. The ISO-Z prefix is the unique key everything resolves on, so
/// it must not collide: `iso_z()` is second-resolution, so advance to
/// the next free second until the prefix is unused (preserves the
/// locked `YYYY-MM-DDTHH-MM-SSZ` format, keeps chronological order,
/// no index).
pub(crate) fn create_convo() -> String {
    let mut secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    // Every dir counts, hidden ones too: a new id never reuses one.
    let taken: std::collections::HashSet<String> =
        convo_dirs().into_iter().map(|(iso, _)| iso).collect();
    let mut iso = iso_z_at(secs);
    while taken.contains(&iso) {
        secs += 1;
        iso = iso_z_at(secs);
    }
    let sid = short_id();
    let name = format!("{iso}-{sid}");
    let _ = write_convo_transcript(
        &name,
        &serde_json::json!({ "open": true, "turns": [], "short_id": sid }),
    );
    name
}

/// Restore a reopened conversation's source: a hand pick as the pick;
/// any other source clears the pick, so the chat is on the default
/// ("Vault - everything"). No source and `run_picked` false (its last turn
/// was answered unpicked before the vault had a source) clears it too.
/// No source otherwise (a scope-only call) leaves the pick. Returns
/// whether it changed.
pub(crate) fn restore_source(state: &AppState, run_id: Option<String>, run_picked: bool) -> bool {
    let run = run_id
        .map(|r| r.trim().to_string())
        .filter(|s| !s.is_empty());
    if run.is_none() && run_picked {
        return false;
    }
    let pick = run.filter(|_| run_picked);
    let mut sel = state.chatbot_selected_run.lock().unwrap();
    let changed = *sel != pick;
    *sel = pick;
    changed
}

/// Make `name` the active conversation so the engine host scopes its
/// telemetry to that dir (and, if `run_id` is given, bind that corpus —
/// the gate-1 Q1 default: a switched-into thread points "talking about"
/// at its most-recent turn's pinned run, freely changeable after;
/// `None`/empty leaves the binding). A run that was never picked by hand
/// (`run_picked` false) is not restored: the conversation opens on the
/// default, "Vault - everything".
///
/// An IN-PLACE rebind (#1177): with a live host, a real change sends
/// one `rebind` frame carrying the new `convo_dir` (+ the corpus fields
/// when the run selection changed) — the host re-points its telemetry
/// streams and store binding in place, so the warm model + cache and
/// every hosted job survive the switch. With no live process (a cold
/// session — e.g. set on mount before the panel is ever used) just the
/// state is updated: the lazy spawn on the first message reads it, so
/// telemetry is scoped from turn one WITHOUT forcing a background
/// process at every app launch (preserving the #506 lazy lifecycle).
pub(crate) fn set_active_convo_and_rebind(
    app: &tauri::AppHandle,
    state: &AppState,
    id: &str,
    run_id: Option<String>,
    run_picked: bool,
) -> Result<(), String> {
    let cur_convo = state.chatbot_active_convo.lock().unwrap().clone();
    let run_changed = restore_source(state, run_id, run_picked);
    // Is the live host ALREADY scoped to exactly this convo + run? Then
    // there is nothing to re-scope — skip even the frame. Only a real
    // change (different convo, or a different run) needs the re-scope.
    let unchanged = cur_convo.as_deref() == Some(id) && !run_changed;
    {
        // Store the IMMUTABLE ISO id, never the dir name — so the
        // active thread survives a rename. Resolved to the current dir
        // via find_convo_dir at frame-build/spawn time.
        let mut g = state.chatbot_active_convo.lock().unwrap();
        *g = Some(id.to_string());
    }
    let proc_alive = {
        let g = state.engine_host.lock().unwrap();
        g.as_ref().is_some_and(|p| is_pid_alive(p.pid))
    };
    if !proc_alive {
        // Cold: the next message's lazy spawn will read the new state.
        return Ok(());
    }
    if unchanged {
        // Live host already serves this convo+run — nothing to send.
        info!("active-conversation re-asserted unchanged — no rebind needed");
        return Ok(());
    }
    // A turn streaming in the OLD conversation is stopped in process —
    // same contract as Stop (UI keeps whatever partial arrived).
    if send_chat_cancel(state) {
        let _ = app.emit(
            "chatbot-event",
            serde_json::json!({ "event": "chatbot_stopped" }),
        );
    }
    info!("conversation switch: in-place rebind (host + jobs keep running)");
    // The corpus fields ride along only when the selection actually
    // changed — a convo-only switch must leave the binding untouched
    // (`None`/empty leaves the binding, per the command contract).
    let mut frame = if run_changed {
        corpus_rebind_frame(state)
    } else {
        serde_json::json!({ "kind": "rebind" })
    };
    if let Some(name) = find_convo_dir(id) {
        let cdir = convos_root().join(&name);
        let _ = std::fs::create_dir_all(&cdir);
        frame["convo_dir"] =
            serde_json::json!(cdir.to_string_lossy().into_owned());
    }
    write_frame_to_chatbot(state, &frame)
        .map_err(|e| format!("convo rebind write failed: {}", e))
}

/// The conversation list, most-recently-active first. Guarantees at
/// least one conversation exists (a fresh install / empty `chats/`
/// gets a `<iso>-<sid>` dir minted lazily) so the chat surface is
/// never threadless. Each meta's `id` is the immutable ISO-Z prefix; the
/// frontend keys on that and pretty-prints `created`. No legacy
/// migration: pre-thread chat data is not relocated (human call —
/// pre-#559 history is being purged; any old `chats/transcript.json`
/// or `logs/chatbot/` is inert and ignored).
#[tauri::command]
pub(crate) fn chatbot_list_conversations() -> Vec<ConvMeta> {
    let mut convos = list_convos();
    if convos.is_empty() {
        let name = create_convo();
        if let Some((iso, _)) = parse_convo_name(&name) {
            let sid = convo_short_id(&name).unwrap_or_default();
            let display = derive_display_label(1);
            convos.push((iso, sid, display, name));
        }
    }
    convos.iter().map(|(_, _, _, name)| convo_meta(name)).collect()
}

/// Load one conversation's transcript by its immutable ISO-Z id.
/// Best-effort, mirroring `chatbot_load_transcript`: an unknown id /
/// missing / corrupt file reads back as `[]` so the chat can't be
/// bricked; the next save overwrites it.
#[tauri::command]
pub(crate) fn chatbot_load_conversation(id: String) -> serde_json::Value {
    let Some(name) = find_convo_dir(&id) else {
        return serde_json::json!([]);
    };
    let p = convos_root().join(&name).join("transcript.json");
    match std::fs::read_to_string(&p) {
        Ok(text) => serde_json::from_str(&text).unwrap_or_else(|e| {
            warn!(
                "chatbot_load_conversation: {} unparseable ({}); returning empty",
                p.display(),
                e
            );
            serde_json::json!([])
        }),
        Err(_) => serde_json::json!([]),
    }
}

/// Persist one conversation's `{open,turns}` by its immutable ISO-Z
/// id (resolved to the current dir — rename-safe; the id is also the
/// path-traversal guard, only a valid ISO-Z prefix resolves).
#[tauri::command]
pub(crate) fn chatbot_save_conversation(
    id: String,
    state: serde_json::Value,
) -> Result<(), String> {
    let name = find_convo_dir(&id)
        .ok_or_else(|| format!("unknown conversation id: {id}"))?;
    write_convo_transcript(&name, &state)
}

/// Start a fresh empty conversation, make it active (telemetry
/// retargets to its dir), and return its meta. The prior conversation
/// is untouched and stays selectable.
#[tauri::command]
pub(crate) fn chatbot_new_conversation(
    app: tauri::AppHandle,
    state: State<'_, AppState>,
) -> Result<ConvMeta, String> {
    let name = create_convo();
    let meta = convo_meta(&name);
    set_active_convo_and_rebind(&app, &state, &meta.id, None, true)?;
    Ok(meta)
}

/// Delete a conversation's whole dir (transcript + its telemetry) by
/// immutable id. Falls back to the most-recently-active remaining
/// conversation; if none remain a fresh empty one is created so the
/// chat is never threadless. Returns the now-active conversation's
/// meta. Gated behind the app's single existing confirm modal on the
/// client (no new modal here).
#[tauri::command]
pub(crate) fn chatbot_delete_conversation(
    app: tauri::AppHandle,
    state: State<'_, AppState>,
    id: String,
) -> Result<ConvMeta, String> {
    if let Some(name) = find_convo_dir(&id) {
        let _ = std::fs::remove_dir_all(convos_root().join(&name));
    }
    // Cascade the conversation's rows out of the vault vector DB
    // (file_id=chat:<id>, #1181) so a deleted chat leaves no orphan
    // vectors. Best-effort: the transcript dir is already gone and a
    // failed cascade must never block creating the next active convo.
    // Keyed by the immutable 20-char ISO-Z id — the same cid the
    // after-response ingest wrote under.
    if let (Ok(py_bin), Ok(py_root)) =
        (crate::pipeline::python_bin(&app), crate::pipeline::python_root_dir(&app))
    {
        match std::process::Command::new(&py_bin)
            .arg("-m")
            .arg("engine.runner")
            .arg("--delete-chat")
            .arg(&id)
            .current_dir(&py_root)
            .env("BASEVAULT_AGENT", "app")
            .env("BASEVAULT_SESSION_DIR", session_dir())
            .output()
        {
            Ok(out) if out.status.success() => info!(
                "chat delete cascade: {} -> {}",
                id,
                String::from_utf8_lossy(&out.stdout).trim()
            ),
            Ok(out) => warn!(
                "chat delete cascade: exit {:?}: {}",
                out.status.code(),
                String::from_utf8_lossy(&out.stderr)
            ),
            Err(e) => warn!("chat delete cascade: spawn failed: {}", e),
        }
    }
    let convos = list_convos();
    let active_name = convos
        .first()
        .map(|(_, _, _, name)| name.clone())
        .unwrap_or_else(create_convo);
    let meta = convo_meta(&active_name);
    set_active_convo_and_rebind(&app, &state, &meta.id, None, true)?;
    Ok(meta)
}

/// Switch the active conversation by immutable id (telemetry retargets
/// to its dir). `run_id` is the gate-1 Q1 default — point "talking
/// about" at the thread's most-recent turn's pinned run; `None` leaves
/// the binding. `run_picked` false restores it as the default instead
/// of a pick (see `restore_source`).
#[tauri::command]
pub(crate) fn chatbot_set_active_conversation(
    app: tauri::AppHandle,
    state: State<'_, AppState>,
    id: String,
    run_id: Option<String>,
    run_picked: Option<bool>,
) -> Result<(), String> {
    if !is_iso_z_id(&id) {
        return Err(format!("not a conversation id: {id}"));
    }
    // Absent = a pick, as before turns recorded how their source was chosen.
    set_active_convo_and_rebind(&app, &state, &id, run_id, run_picked.unwrap_or(true))
}

/// Rename a conversation — a COSMETIC ALIAS only (run-style). The
/// conversation is named by its 4-letter perma-id and the dir
/// (`<iso>-<short_id>`) NEVER moves; rename just writes a user-facing
/// `alias` into `transcript.json`. So the id, every by-id ref,
/// active-thread, citations (keyed on each turn's own `runId`) and
/// the perma-id itself are untouched by construction — rename-proof.
/// An empty / whitespace-only label CLEARS the alias (the picker then
/// shows `#<short_id>` again). Returns the updated meta.
#[tauri::command]
pub(crate) fn chatbot_rename_conversation(
    id: String,
    label: String,
) -> Result<ConvMeta, String> {
    let name = find_convo_dir(&id)
        .ok_or_else(|| format!("unknown conversation id: {id}"))?;
    // Empty → clear the alias (no error — clearing is a valid action;
    // the id is always a usable name, so a conversation is never
    // nameless).
    let alias = sanitize_label(&label).unwrap_or_default();
    // Preserve {open,turns} — load the current transcript, inject the
    // alias, re-persist via the single writer (which keeps short_id /
    // identity stamped and atomic).
    let p = convos_root().join(&name).join("transcript.json");
    let mut state: serde_json::Value = std::fs::read_to_string(&p)
        .ok()
        .and_then(|t| serde_json::from_str(&t).ok())
        .filter(serde_json::Value::is_object)
        .unwrap_or_else(|| serde_json::json!({ "open": true, "turns": [] }));
    if let Some(o) = state.as_object_mut() {
        o.insert("alias".into(), serde_json::Value::String(alias));
    }
    write_convo_transcript(&name, &state)?;
    Ok(convo_meta(&name))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::*;

    #[test]
    fn chat_transcript_path_lives_under_state_root_not_cache() {
        with_home_dir(|home| {
            let p = chat_transcript_path();
            assert!(p.starts_with(home), "{:?}", p);
            assert!(p.ends_with("transcript.json"));
            // Must NOT live under the cache dir — the cache is wiped
            // routinely; the conversation must survive that.
            assert!(
                !p.starts_with(cache_root()),
                "transcript must not live under the cache root: {:?}",
                p
            );
            assert!(p.starts_with(chats_dir()), "{:?}", p);
        });
    }

    #[test]
    fn save_then_load_transcript_round_trips() {
        with_home_dir(|_home| {
            // Missing file → empty array (a fresh install, or a never-
            // used chat). Must not error. The client treats a bare []
            // as { open:false, turns:[] }.
            assert_eq!(chatbot_load_transcript(), serde_json::json!([]));

            // Real payload is the whole { open, turns } state,
            // including an in-flight (streaming, partial answer) turn —
            // the store is shape-agnostic and round-trips it verbatim.
            let state = serde_json::json!({
                "open": true,
                "turns": [
                    { "id": 1, "q": "my name is alex", "a": "Hi Alex.",
                      "status": "done", "resources": null },
                    { "id": 2, "q": "what's my name", "a": "You're Al",
                      "status": "streaming", "resources": null },
                ],
            });
            chatbot_save_transcript(state.clone()).expect("save");
            assert_eq!(chatbot_load_transcript(), state);
        });
    }

    #[test]
    fn load_transcript_tolerates_a_corrupt_file() {
        with_home_dir(|_home| {
            let p = chat_transcript_path();
            std::fs::create_dir_all(p.parent().unwrap()).expect("mkdir");
            std::fs::write(&p, "{ not json").expect("write garbage");
            // A corrupt transcript must not brick the chat — it reads
            // back as empty, and the next save overwrites it.
            assert_eq!(chatbot_load_transcript(), serde_json::json!([]));
        });
    }

    #[test]
    fn parse_convo_name_iso_prefix_identity_with_free_text_label() {
        // <20-char ISO-Z>-<label>; label is FREE TEXT (rename in
        // scope) — only the ISO prefix is the identity.
        assert_eq!(
            parse_convo_name("2026-05-02T13-30-11Z-conversation-1"),
            Some((
                "2026-05-02T13-30-11Z".to_string(),
                "conversation-1".to_string()
            )),
        );
        assert_eq!(
            parse_convo_name("2026-05-02T13-30-11Z-Tax notes 2026"),
            Some((
                "2026-05-02T13-30-11Z".to_string(),
                "Tax notes 2026".to_string()
            )),
        );
        // Renamed labels (non-`conversation-N`) still parse — the id
        // is the prefix, not the label.
        assert_eq!(
            parse_convo_name("2026-05-02T13-30-11Z-conversation-x")
                .map(|(i, _)| i),
            Some("2026-05-02T13-30-11Z".to_string()),
        );
        // Not conversations: path traversal, a stray #453 transcript
        // file, any dot-prefixed dir, missing/empty label, colon
        // (non-dir-safe) ISO.
        for bad in [
            "..",
            "transcript.json",
            ".hidden-dir",
            "2026-05-02T13-30-11Z",            // no label
            "2026-05-02T13-30-11Z-",           // empty label
            "2026-05-02T13:30:11Z-conversation-1", // colons
            "../2026-05-02T13-30-11Z-x",
        ] {
            assert!(parse_convo_name(bad).is_none(), "should reject: {bad}");
        }
    }

    #[test]
    fn convo_sort_key_uses_last_ts_else_creation() {
        // No messages → key is the creation ISO digits.
        assert_eq!(
            convo_sort_key("2026-05-02T13-30-11Z", None),
            "20260502133011"
        );
        // A last message → key is that instant (UTC, fixed-width),
        // independent of the (here much older) creation prefix.
        let k = convo_sort_key("2020-01-01T00-00-00Z", Some(2_000_000_000_000));
        assert!(k.starts_with("2033"), "key was {k}");
        assert!(
            k > convo_sort_key("2020-01-01T00-00-00Z", None),
            "a later last-message must outrank the creation key"
        );
    }

    #[test]
    fn list_convos_unified_order_new_empty_convo_is_not_dumped_last() {
        with_home_dir(|_home| {
            let base = convos_root();
            let mk = |name: &str, ts: Option<i64>| {
                let dir = base.join(name);
                std::fs::create_dir_all(&dir).unwrap();
                // A conversation this app made (see CURRENT_CONVO_MARKER).
                std::fs::write(dir.join(CURRENT_CONVO_MARKER), "").unwrap();
                let turns = match ts {
                    Some(t) => serde_json::json!([{ "id": 1, "ts": t }]),
                    None => serde_json::json!([]), // brand-new, no messages
                };
                std::fs::write(
                    dir.join("transcript.json"),
                    serde_json::to_string(
                        &serde_json::json!({ "turns": turns }),
                    )
                    .unwrap(),
                )
                .unwrap();
            };
            // c1: ancient creation but a very recent last message.
            mk("2020-01-01T00-00-00Z-conversation-1", Some(2_000_000_000_000));
            // c2: freshly created, NO messages — its key is its
            // creation time, so it must sort by that (the user bug:
            // a new conversation must NOT fall to the bottom).
            mk("2031-01-01T00-00-00Z-conversation-2", None);
            // c3: created recently-ish but its last message is ancient.
            mk("2030-01-01T00-00-00Z-conversation-3", Some(100));
            // Stray #453 file + non-convo dir: ignored.
            std::fs::write(base.join("transcript.json"), "{}").unwrap();
            std::fs::create_dir_all(base.join("not-a-convo")).unwrap();
            let got: Vec<String> =
                list_convos().into_iter().map(|(_, _, _, n)| n).collect();
            assert_eq!(
                got,
                vec![
                    // c1 last-msg ≈2033 (recent activity wins)…
                    "2020-01-01T00-00-00Z-conversation-1",
                    // c2 no messages → ordered by creation (2031),
                    // ABOVE c3 whose last message is ancient (1970).
                    "2031-01-01T00-00-00Z-conversation-2",
                    "2030-01-01T00-00-00Z-conversation-3",
                ],
            );
        });
    }

    #[test]
    fn a_conversation_from_before_the_single_vault_is_never_listed_or_touched() {
        with_home_dir(|_home| {
            let base = convos_root();
            let mk = |name: &str, turns: serde_json::Value, marked: bool| {
                let dir = base.join(name);
                std::fs::create_dir_all(&dir).unwrap();
                let body = serde_json::json!({ "turns": turns }).to_string();
                std::fs::write(dir.join("transcript.json"), &body).unwrap();
                if marked {
                    std::fs::write(dir.join(CURRENT_CONVO_MARKER), "").unwrap();
                }
                body
            };
            // An earlier release: a turn pinned to a bare run id, an unbound
            // completion (`runId: null`), a stopped turn with no key at all,
            // and an empty conversation. None carries the marker.
            let old = [
                ("2026-06-01T00-00-00Z-bare", serde_json::json!([
                    { "id": 1, "ts": 1, "runId": "2026-06-01T00-00-00Z-abcd" }])),
                ("2026-06-01T00-00-01Z-null", serde_json::json!([
                    { "id": 1, "ts": 1, "runId": null }])),
                ("2026-06-01T00-00-02Z-nokey", serde_json::json!([{ "id": 1, "ts": 1 }])),
                ("2026-06-01T00-00-03Z-empt", serde_json::json!([])),
            ];
            let bodies: Vec<(String, String)> = old
                .iter()
                .map(|(n, t)| (n.to_string(), mk(n, t.clone(), false)))
                .collect();
            // This app: marked conversations, bound or not, and an unmarked
            // one saved before the marker existed but bound to the vault.
            mk("2026-12-01T00-00-00Z-setc", serde_json::json!([
                { "id": 1, "ts": 2, "runId": "set:vault" }]), false);
            mk("2026-12-01T00-00-01Z-filc", serde_json::json!([
                { "id": 1, "ts": 3, "runId": "file:file-a.md" }]), true);
            mk("2026-12-01T00-00-02Z-newc", serde_json::json!([]), true);
            mk("2026-12-01T00-00-03Z-unbd", serde_json::json!([
                { "id": 1, "ts": 4, "runId": null }]), true);

            let mut got: Vec<String> =
                list_convos().into_iter().map(|(_, _, _, n)| n).collect();
            got.sort();
            assert_eq!(got, vec![
                "2026-12-01T00-00-00Z-setc",
                "2026-12-01T00-00-01Z-filc",
                "2026-12-01T00-00-02Z-newc",
                "2026-12-01T00-00-03Z-unbd",
            ]);
            let jobs = list_chat_jobs();
            for (name, body) in &bodies {
                let id = &name[..20];
                assert!(find_convo_dir(id).is_none(), "{name} resolvable");
                assert!(chatbot_save_conversation(id.to_string(), serde_json::json!({"turns": []})).is_err());
                assert!(!jobs.iter().any(|j| j["run_id"] == name.as_str()), "{name} in jobs");
                // Hidden, not removed: byte-identical, and never marked.
                let dir = base.join(name);
                assert_eq!(&std::fs::read_to_string(dir.join("transcript.json")).unwrap(), body);
                assert!(!dir.join(CURRENT_CONVO_MARKER).exists());
            }
        });
    }

    #[test]
    fn every_conversation_this_app_creates_or_saves_is_marked_current() {
        with_home_dir(|_home| {
            let name = create_convo();
            assert!(convos_root().join(&name).join(CURRENT_CONVO_MARKER).exists());
            assert!(!convo_predates_single_vault(&name));
        });
    }

    #[test]
    fn a_folder_holding_only_old_conversations_opens_on_a_fresh_one() {
        with_home_dir(|_home| {
            let dir = convos_root().join("2026-06-01T00-00-00Z-oldc");
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(
                dir.join("transcript.json"),
                r#"{"turns":[{"id":1,"runId":"2026-06-01T00-00-00Z-abcd"}]}"#,
            )
            .unwrap();
            let convos = chatbot_list_conversations();
            assert_eq!(convos.len(), 1);
            assert_ne!(convos[0].name, "2026-06-01T00-00-00Z-oldc");
            assert!(dir.join("transcript.json").exists());
        });
    }

    #[test]
    fn save_then_load_by_iso_id_round_trips_and_stamps_identity() {
        with_home_dir(|_home| {
            // create_convo makes the dir; everything is addressed by
            // the immutable ISO prefix, never the dir name.
            let name = create_convo();
            let id = parse_convo_name(&name).unwrap().0;
            let state = serde_json::json!({
                "open": true,
                "turns": [
                    { "id": 1, "q": "hi", "a": "hello", "ts": 42,
                      "status": "done", "resources": null,
                      "runId": "set:vault" },
                ],
            });
            chatbot_save_conversation(id.clone(), state.clone())
                .expect("save");
            let back = chatbot_load_conversation(id.clone());
            assert_eq!(back["open"], serde_json::json!(true));
            // #559 per-turn pinned run round-trips verbatim.
            assert_eq!(
                back["turns"][0]["runId"],
                serde_json::json!("set:vault")
            );
            // Immutable identity stamped in; cid == the ISO prefix.
            assert_eq!(back["cid"], serde_json::json!(id));
            // The label IS the 4-letter perma-id (the dir is
            // `<iso>-<sid>`); the same id is the persisted transcript
            // `short_id` — minted once, no second random mint.
            let lbl = back["label"].as_str().unwrap();
            let sid = back["short_id"].as_str().unwrap();
            assert_eq!(sid.len(), 4, "perma-id is the 4-letter id: {sid}");
            assert_eq!(lbl, sid, "default label IS the perma-id");
            assert_eq!(name, format!("{id}-{sid}"));
            // Unknown id → [] on load, Err on save (path-traversal /
            // junk can't resolve a dir).
            assert_eq!(
                chatbot_load_conversation("../evil".into()),
                serde_json::json!([])
            );
            assert!(chatbot_save_conversation(
                "../evil".into(),
                serde_json::json!({})
            )
            .is_err());
        });
    }

    #[test]
    fn rename_is_a_cosmetic_alias_dir_and_id_never_move() {
        // The dir is named by its 4-letter perma-id (`<iso>-<sid>`);
        // the same id is also persisted in transcript.json. A rename
        // is a cosmetic alias — the dir/id never move, refs hold.
        with_home_dir(|_home| {
            let name = create_convo();
            let id = parse_convo_name(&name).unwrap().0;
            let sid = convo_short_id(&name).unwrap();
            assert_eq!(
                name,
                format!("{id}-{sid}"),
                "dir is `<iso>-<sid>`"
            );
            assert_eq!(sid.len(), 4, "perma-id still minted into transcript");
            chatbot_save_conversation(
                id.clone(),
                serde_json::json!({ "open": true,
                    "turns": [{ "id": 1, "runId": "file:file-a.md" }] }),
            )
            .unwrap();
            let meta = chatbot_rename_conversation(
                id.clone(),
                "  Tax/notes.  ".into(), // exercises sanitization
            )
            .expect("rename");
            assert_eq!(meta.id, id, "ISO id immutable across rename");
            assert_eq!(meta.short_id, sid, "perma-id immutable across rename");
            assert_eq!(meta.alias, "Tax-notes"); // `/` → `-`, dots trimmed
            assert_eq!(meta.name, name, "dir name NEVER moves on rename");
            assert!(find_convo_dir(&id).is_some());
            // Refs + turns survive (load by the unchanged id).
            let back = chatbot_load_conversation(id.clone());
            assert_eq!(back["turns"][0]["runId"], serde_json::json!("file:file-a.md"));
            // Empty / whitespace-only CLEARS the alias (not an error —
            // the id is always a usable name).
            let cleared = chatbot_rename_conversation(id.clone(), "   ".into())
                .expect("empty clears, not errors");
            assert_eq!(cleared.alias, "");
            assert_eq!(cleared.short_id, sid);
            assert_eq!(cleared.name, name);
        });
    }

    #[test]
    fn convo_perma_id_minted_once_is_stable() {
        // #574/#576: the 4-letter perma-id is minted once at create,
        // used as the dir label (`<iso>-<sid>`), also persisted in
        // transcript.json, surfaces in ConvMeta, and is preserved
        // across a save and an alias rename. No double-mint.
        with_home_dir(|_home| {
            let name = create_convo();
            let id = parse_convo_name(&name).unwrap().0;
            let minted = convo_short_id(&name).expect("minted at create");
            assert_eq!(minted.len(), 4, "4-letter perma-id");
            assert!(
                minted.bytes().all(|b| b"abcdefghjkmnpqrstuvwxyz23456789"
                    .contains(&b)),
                "mint alphabet"
            );
            // The dir label IS the perma-id; create_convo must not
            // double-mint (transcript short_id == label).
            assert_eq!(name, format!("{id}-{minted}"));
            assert_eq!(convo_meta(&name).short_id, minted);
            // A save (whole {open,turns}, no short_id) PRESERVES it.
            chatbot_save_conversation(
                id.clone(),
                serde_json::json!({ "open": true,
                    "turns": [{ "id": 1, "ts": 1700000000000_i64 }] }),
            )
            .unwrap();
            assert_eq!(
                convo_short_id(&find_convo_dir(&id).unwrap()).as_deref(),
                Some(minted.as_str()),
                "perma-id stable across save"
            );
            // An alias rename leaves the perma-id (and dir) untouched.
            let meta = chatbot_rename_conversation(id.clone(), "My Taxes".into())
                .expect("rename");
            assert_eq!(meta.short_id, minted, "perma-id stable across rename");
            assert_eq!(meta.alias, "My Taxes");
            assert_eq!(meta.name, name, "dir unchanged by alias rename");
        });
    }

    #[test]
    fn create_convo_guarantees_a_unique_iso_prefix() {
        with_home_dir(|_home| {
            // Two conversations minted back-to-back (same wall second)
            // must still get DISTINCT ISO prefixes — the prefix is the
            // identity, so a collision would be a data-safety bug.
            let a = create_convo();
            let b = create_convo();
            let ia = parse_convo_name(&a).unwrap().0;
            let ib = parse_convo_name(&b).unwrap().0;
            assert_ne!(ia, ib, "ISO prefixes must be unique: {ia} vs {ib}");
            assert_eq!(list_convos().len(), 2);
        });
    }

    #[test]
    fn default_dir_label_is_the_4_letter_perma_id() {
        // DISK invariant: the dir is `<iso>-<sid>` and the same 4-letter
        // perma-id is in `transcript.json` as `short_id`. The picker
        // uses `display_label` for rendering, NOT the dir tail — that
        // split lives in `display_label_is_derived_at_list_time`.
        with_home_dir(|_home| {
            let name = create_convo();
            let (_iso, label) = parse_convo_name(&name).unwrap();
            assert_eq!(label.len(), 4, "label is the 4-letter perma-id: {label}");
            assert!(
                label.bytes().all(|b| b"abcdefghjkmnpqrstuvwxyz23456789"
                    .contains(&b)),
                "label uses the perma-id mint alphabet: {label}"
            );
            let sid = convo_short_id(&name).expect("perma-id in transcript");
            assert_eq!(sid, label, "transcript short_id == dir label");
            assert_eq!(convo_meta(&name).alias, "", "no alias by default");
        });
    }

    #[test]
    fn legacy_desynced_convo_shows_the_dir_perma_id_not_the_stale_field() {
        // A convo minted before the mint-once fix can carry two independent
        // short-ids: the dir tail (`…-97ku`, also the jobs-panel id) and a
        // separately-minted `short_id` field (`tzt2`). The picker must show the
        // dir's canonical perma-id, not the stale field, so it agrees with the
        // dir and the jobs panel. The next save heals the field.
        with_home_dir(|_home| {
            let name = "2026-05-20T00-00-00Z-97ku";
            let dir = convos_root().join(name);
            std::fs::create_dir_all(&dir).unwrap();
                // A conversation this app made (see CURRENT_CONVO_MARKER).
                std::fs::write(dir.join(CURRENT_CONVO_MARKER), "").unwrap();
            std::fs::write(
                dir.join("transcript.json"),
                serde_json::to_string(&serde_json::json!({
                    "open": false, "turns": [],
                    "short_id": "tzt2", "label": "97ku",
                }))
                .unwrap(),
            )
            .unwrap();

            assert_eq!(convo_short_id(name).as_deref(), Some("97ku"),
                "picker uses the dir tail, not the stale transcript field");
            assert_eq!(convo_meta(name).short_id, "97ku");
            let (_, sid, _, listed) = list_convos().into_iter()
                .find(|(_, _, _, n)| n == name)
                .expect("desynced convo is still listed");
            assert_eq!(sid, "97ku", "list row carries the dir perma-id");
            assert_eq!(listed, name);

            // A plain save re-stamps the transcript field to the dir id.
            let id = parse_convo_name(name).unwrap().0;
            chatbot_save_conversation(
                id, serde_json::json!({ "open": true, "turns": [] }),
            )
            .unwrap();
            assert_eq!(convo_transcript_str(name, "short_id").as_deref(),
                Some("97ku"), "next save heals the field to the dir id");
        });
    }

    #[test]
    fn display_label_is_derived_at_list_time() {
        // UI invariant: the picker-facing `display_label` is
        // `Conversation <N>`, derived from the positional rank (NOT the
        // dir tail). The dir name stays `<iso>-<sid>` regardless — the
        // disk/display split. The date is intentionally absent: the
        // picker renders it client-side in local tz (a server-formatted
        // date would be UTC, skewing every non-UTC user — same bug class
        // as the run-label fix).
        with_home_dir(|_home| {
            let name = create_convo();
            let meta = convo_meta(&name);
            // Sole convo: N=1, no embedded date.
            assert_eq!(
                meta.display_label, "Conversation 1",
                "single convo gets `Conversation 1`, no baked date"
            );
            assert!(
                !meta.display_label.contains('·'),
                "no server-formatted date segment in the label"
            );
            // The dir tail is still the 4-letter perma-id, untouched
            // by the display derivation.
            assert_eq!(meta.label.len(), 4, "dir label remains the perma-id");
        });
    }

    #[test]
    fn display_label_positional_n_is_iso_ascending() {
        // Seed three convos out-of-order on disk; the display_label N
        // assignment must rank by iso ASCENDING (1-based), regardless
        // of last-activity order, so `Conversation 1` is always the
        // OLDEST creation. Mixed dir-tail shapes (legacy descriptive +
        // new perma-id) parse the same way.
        with_home_dir(|_home| {
            let base = convos_root();
            let mk = |name: &str, last_ts: Option<i64>| {
                let dir = base.join(name);
                std::fs::create_dir_all(&dir).unwrap();
                // A conversation this app made (see CURRENT_CONVO_MARKER).
                std::fs::write(dir.join(CURRENT_CONVO_MARKER), "").unwrap();
                let turns = match last_ts {
                    Some(t) => serde_json::json!([{ "id": 1, "ts": t }]),
                    None => serde_json::json!([]),
                };
                std::fs::write(
                    dir.join("transcript.json"),
                    serde_json::to_string(
                        &serde_json::json!({ "turns": turns,
                                             "short_id": "abcd" }),
                    )
                    .unwrap(),
                )
                .unwrap();
            };
            // c-old: ancient creation, recent last-activity (sorts FIRST
            // by activity) but N=1 by iso ascending. Legacy descriptive
            // dir tail — still ranks by iso, not by tail.
            mk("2024-01-15T00-00-00Z-conversation-7-jan-15",
               Some(2_000_000_000_000));
            // c-mid: middle iso, no messages.
            mk("2025-06-30T00-00-00Z-mvfe", None);
            // c-new: newest iso, ancient last-activity (sorts LAST by
            // activity) but N=3 by iso ascending.
            mk("2026-05-21T13-39-32Z-44vu", Some(100));
            let got = list_convos();
            // Final order: c-old (recent activity) → c-mid (creation
            // ≥ c-new's ancient activity) → c-new.
            let names: Vec<&str> = got.iter().map(|(_, _, _, n)| n.as_str()).collect();
            assert_eq!(
                names,
                vec![
                    "2024-01-15T00-00-00Z-conversation-7-jan-15",
                    "2025-06-30T00-00-00Z-mvfe",
                    "2026-05-21T13-39-32Z-44vu",
                ],
            );
            // display_label N tracks ISO ascending, NOT this final
            // order. c-old's iso is the smallest → N=1. No baked date
            // (rendered client-side in local tz).
            let labels: Vec<&str> = got.iter().map(|(_, _, d, _)| d.as_str()).collect();
            assert_eq!(
                labels,
                vec![
                    "Conversation 1", // c-old, smallest iso
                    "Conversation 2", // c-mid
                    "Conversation 3", // c-new, largest iso
                ],
            );
        });
    }
}
