use std::path::Path;

fn main() {
    // Bundled Tinfoil key (friends-and-family, zero-setup). Resolved at
    // COMPILE TIME, in priority order, and handed to the crate via rustc-env
    // so lib.rs reads it with env!(). NOT a tracked file — the key never
    // enters the public source tree. Empty => keyless build.
    //   1. BUNDLED_TINFOIL_KEY env  (release CI, from the GH Actions secret)
    //   2. ../.env  (repo-root dotenv — same file evals use), key TINFOIL_API_KEY
    //   3. empty
    //
    // NOTE: this keeps the key out of the SOURCE, not the shipped binary —
    // it stays strings-extractable from the .app. It is a shared low-trust
    // free-tier credential, not a secret. See lib.rs::BUNDLED_TINFOIL_KEY.
    let key = std::env::var("BUNDLED_TINFOIL_KEY")
        .ok()
        .filter(|k| !k.trim().is_empty())
        .or_else(|| read_dotenv_key(Path::new("../.env"), "TINFOIL_API_KEY"))
        .unwrap_or_default();
    println!("cargo:rustc-env=BUNDLED_TINFOIL_KEY={}", key.trim());
    println!("cargo:rerun-if-env-changed=BUNDLED_TINFOIL_KEY");
    println!("cargo:rerun-if-changed=../.env");

    // Bundled Brave Search key for the chat web_search tool. Same
    // resolution + caveats as the Tinfoil key above (shared low-trust
    // free-tier credential; strings-extractable from the binary; a
    // user-supplied key always wins at runtime; empty => the tool
    // fails soft until a user provides one).
    //   1. BRAVE_SEARCH_API_KEY env  (release CI, from the GH Actions secret)
    //   2. ../.env, key BRAVE_SEARCH_API_KEY
    //   3. empty
    let brave = std::env::var("BRAVE_SEARCH_API_KEY")
        .ok()
        .filter(|k| !k.trim().is_empty())
        .or_else(|| read_dotenv_key(Path::new("../.env"), "BRAVE_SEARCH_API_KEY"))
        .unwrap_or_default();
    println!("cargo:rustc-env=BUNDLED_BRAVE_KEY={}", brave.trim());
    println!("cargo:rerun-if-env-changed=BRAVE_SEARCH_API_KEY");

    // tauri-build copies every bundle resource, including the ~1.1 GB Python
    // runtime, into <target>/<profile>/ each time this script runs.
    // std::fs::copy makes an APFS clone (no extra disk) only when the
    // destination does not exist; copying over the previous copy writes all
    // of it again, so each worktree ends up holding a real 1.1 GB per profile.
    // Deleting the previous copy first keeps it a clone, and is also faster
    // than the full rewrite. tauri-build recopies the whole tree right after,
    // so the copy is always complete when the build finishes. The profile
    // dir is derived the same way tauri-build derives it (OUT_DIR, 3 up).
    // macOS hosts only: elsewhere there is no clone to keep. Caveat: an
    // unpackaged release binary run straight from target/release reads this
    // dir as its resources, so don't rebuild that profile while it runs.
    if cfg!(target_os = "macos") {
        let out_dir = std::path::PathBuf::from(std::env::var("OUT_DIR").unwrap());
        if let Some(profile_dir) = out_dir.ancestors().nth(3) {
            let res_python = profile_dir.join("python");
            if let Err(e) = std::fs::remove_dir_all(&res_python) {
                if e.kind() != std::io::ErrorKind::NotFound {
                    println!(
                        "cargo:warning=could not clear {} ({e}); its copy stays a full copy",
                        res_python.display()
                    );
                }
            }
        }
    }

    tauri_build::build()
}

/// Minimal `KEY=value` reader for a dotenv file. Returns the first match,
/// trimmed, with surrounding quotes stripped. None if file/key absent.
fn read_dotenv_key(path: &Path, name: &str) -> Option<String> {
    let body = std::fs::read_to_string(path).ok()?;
    for line in body.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some((k, v)) = line.split_once('=') {
            if k.trim() == name {
                let v = v.trim().trim_matches('"').trim_matches('\'').trim();
                if !v.is_empty() {
                    return Some(v.to_string());
                }
            }
        }
    }
    None
}
