use crate::*;

/// Reveal a path in the OS file manager. Used by the export success
/// modal's "Show in Finder" — `path` is the destination directory the
/// export was written into. macOS opens it in Finder; Linux uses
/// xdg-open (no file-selection equivalent, so we open the dir itself).
#[tauri::command]
pub(crate) fn reveal_in_finder(path: String) -> Result<(), String> {
    let p = PathBuf::from(&path);
    if !p.exists() {
        return Err(format!("path does not exist: {}", path));
    }
    #[cfg(target_os = "macos")]
    let cmd = "open";
    #[cfg(not(target_os = "macos"))]
    let cmd = "xdg-open";
    std::process::Command::new(cmd)
        .arg(&p)
        .spawn()
        .map_err(|e| format!("{} {:?}: {}", cmd, p, e))?;
    Ok(())
}

/// Reveal the chat-conversation data root (`~/.basevault/chats`) in the
/// OS file browser. Backs the Settings → cache section "Open Chats"
/// button. Creates the directory first when absent: a fresh install has
/// no conversations yet, and the underlying [`reveal_in_finder`] errors
/// on a missing path.
#[tauri::command]
pub(crate) fn reveal_chats_dir() -> Result<(), String> {
    let p = chats_root();
    std::fs::create_dir_all(&p)
        .map_err(|e| format!("create_dir_all {:?}: {}", p, e))?;
    reveal_in_finder(p.to_string_lossy().into_owned())
}

/// Return the last `n` lines of `s`, joined by newlines.
pub(crate) fn tail_lines(s: &str, n: usize) -> String {
    let lines: Vec<&str> = s.lines().collect();
    let start = lines.len().saturating_sub(n);
    lines[start..].join("\n")
}

/// Rewrite `/Users/<name>/` and `/home/<name>/` prefixes to `~/` so
/// surfaced tracebacks (UI <details>, audit log) don't leak usernames.
/// Mirrors the Python-side `_USER_HOME_PATH_RE` in engine/retry.py
/// so traces produced on either side of the bridge sanitize the same
/// way. Stdlib-only — no regex dep — by scanning for the two known
/// prefixes and consuming up to the next path separator.
pub(crate) fn sanitize_home_paths(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let rest = &s[i..];
        let prefix_len = if rest.starts_with("/Users/") {
            Some(7)
        } else if rest.starts_with("/home/") {
            Some(6)
        } else {
            None
        };
        if let Some(plen) = prefix_len {
            let after = &rest[plen..];
            if let Some(slash) = after.find('/') {
                let name = &after[..slash];
                // Username can't be empty or contain whitespace.
                if !name.is_empty() && !name.chars().any(char::is_whitespace) {
                    out.push_str("~/");
                    i += plen + slash + 1;
                    continue;
                }
            }
        }
        // Push one char and advance by its UTF-8 byte length.
        let ch = s[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

// ── Existing commands ────────────────────────────────────────────────────────

/// Stub — kept for backwards compat during transition.
#[tauri::command]
pub(crate) fn run_pipeline_step(
    step: String,
    inputs: Vec<String>,
    mode: String,
    state: State<AppState>,
) -> StepResult {
    let _ = (step, inputs, mode, state);
    StepResult { error: None }
}

#[tauri::command]
pub(crate) fn get_output(state: State<AppState>) -> String {
    state
        .output
        .lock()
        .unwrap()
        .clone()
        .unwrap_or_default()
}

#[tauri::command]
pub(crate) fn open_output_folder(path: String) {
    info!("open_output_folder: {}", path);
    let _ = std::process::Command::new("open").arg(&path).spawn();
}

#[cfg(test)]
mod tests {
    use super::*;



    #[test]
    fn tail_lines_returns_last_n() {
        assert_eq!(tail_lines("a\nb\nc\nd\ne", 3), "c\nd\ne");
        assert_eq!(tail_lines("only-one", 5), "only-one");
        assert_eq!(tail_lines("", 5), "");
    }

    #[test]
    fn sanitize_home_paths_rewrites_users_and_home_prefixes() {
        // Plain Mac home → "~/".
        assert_eq!(
            sanitize_home_paths("at /Users/alice/code/x.py line 12"),
            "at ~/code/x.py line 12",
        );
        // Linux home → "~/".
        assert_eq!(
            sanitize_home_paths("File \"/home/bob/src/m.py\""),
            "File \"~/src/m.py\"",
        );
        // Multiple occurrences across a multi-line traceback.
        let tb = "  File \"/Users/alice/a.py\", line 1\n  File \"/Users/alice/b.py\", line 2";
        assert_eq!(
            sanitize_home_paths(tb),
            "  File \"~/a.py\", line 1\n  File \"~/b.py\", line 2",
        );
        // Non-home paths are left alone.
        assert_eq!(
            sanitize_home_paths("/opt/homebrew/lib/python3.11/site-packages/x.py"),
            "/opt/homebrew/lib/python3.11/site-packages/x.py",
        );
        // Empty input is a no-op.
        assert_eq!(sanitize_home_paths(""), "");
    }
}
