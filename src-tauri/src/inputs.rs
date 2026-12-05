use crate::*;

pub(crate) const HIDDEN: &str = "Hidden file or folder";
pub(crate) const LINK: &str = "Link to another location";
pub(crate) const UNREADABLE: &str = "Could not be read";

/// A path a folder walk left out, and why: shown in the "ignored" pop-up.
/// `kind` is the entry's own type ("folder", "file" or "link"), never a
/// link target's.
#[derive(Serialize, Clone, Debug, PartialEq)]
pub(crate) struct SkippedPath {
    pub(crate) path: String,
    pub(crate) reason: &'static str,
    pub(crate) kind: &'static str,
}

/// What a drop expands to: the files to stage, and what the folder walk
/// left out.
#[derive(Serialize, Clone, Debug, Default)]
pub(crate) struct ExpandedPaths {
    pub(crate) files: Vec<String>,
    pub(crate) skipped: Vec<SkippedPath>,
}

impl ExpandedPaths {
    fn skip(&mut self, path: &std::path::Path, reason: &'static str, kind: &'static str) {
        let path = path.to_string_lossy().into_owned();
        // Overlapping drops (a folder and a folder inside it) meet the
        // same entry twice: one row.
        if !self.skipped.iter().any(|s| s.path == path) {
            self.skipped.push(SkippedPath { path, reason, kind });
        }
    }
}

/// Collect the files under a dropped folder, in sorted order. Only
/// entries BELOW the dropped folder are checked, so a folder that itself
/// lives under a hidden directory, or is itself a link, still loads.
/// - An entry whose name starts with `.` (a tool's config, a trash, a
///   repository) is skipped; a hidden folder is one row, not its files.
/// - A link (file or folder) is never followed, not even to label it: it
///   is skipped wherever it points, so a link out of the folder or a link
///   loop adds nothing.
/// - A folder or entry that cannot be read is listed as such, so a
///   partial walk never passes for a complete one.
fn collect_files(dir: &std::path::Path, out: &mut ExpandedPaths) {
    let entries = match std::fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(_) => return out.skip(dir, UNREADABLE, "folder"),
    };
    let mut ok = Vec::new();
    for entry in entries {
        match entry {
            Ok(e) => ok.push(e),
            // An entry error carries no name: report the folder once.
            Err(_) => out.skip(dir, UNREADABLE, "folder"),
        }
    }
    ok.sort_by_key(|e| e.path());
    for entry in ok {
        let path = entry.path();
        // The entry's own type: a link reports as a link, not its target.
        let Ok(ft) = entry.file_type() else {
            out.skip(&path, UNREADABLE, "file");
            continue;
        };
        let kind = if ft.is_symlink() { "link" } else if ft.is_dir() { "folder" } else { "file" };
        if entry.file_name().to_string_lossy().starts_with('.') {
            out.skip(&path, HIDDEN, kind);
        } else if ft.is_symlink() {
            out.skip(&path, LINK, kind);
        } else if ft.is_dir() {
            collect_files(&path, out);
        } else if ft.is_file() {
            if let Some(s) = path.to_str() {
                out.files.push(s.to_string());
            }
        }
    }
}

/// Expand a mixed list of file and directory paths into a flat list of
/// files (folders walked in sorted order), plus what the walk skipped.
/// A path dropped directly is kept as is: only folder contents are filtered.
pub(crate) fn expand_paths(paths: Vec<String>) -> ExpandedPaths {
    info!("expand_paths: {} inputs", paths.len());
    let mut out = ExpandedPaths::default();
    for path_str in paths {
        let path = std::path::Path::new(&path_str);
        // One metadata read per dropped item, following a dropped link (the
        // person chose it). A failure is reported, never taken as "empty".
        match std::fs::metadata(path) {
            Ok(m) if m.is_file() => out.files.push(path_str),
            Ok(m) if m.is_dir() => collect_files(path, &mut out),
            Ok(_) => {}
            Err(_) => {
                let kind = match std::fs::symlink_metadata(path) {
                    Ok(m) if m.file_type().is_symlink() => "link",
                    Ok(m) if m.is_dir() => "folder",
                    _ => "file",
                };
                out.skip(path, UNREADABLE, kind);
            }
        }
    }
    info!("expand_paths: expanded to {} files, {} skipped", out.files.len(), out.skipped.len());
    out
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub(crate) struct PathSize {
    path: String,
    size_bytes: u64,
    /// Whether the path resolves to a readable regular file right now.
    /// `false` for a missing/unreadable path OR a directory. Distinct from
    /// `size_bytes == 0`, which an empty-but-present file also produces —
    /// the UI needs the unambiguous flag to mark a source as MISSING (red)
    /// vs merely empty.
    exists: bool,
}

/// Stat a list of files, returning `{path, size_bytes, exists}` per input.
/// A missing or unreadable path collapses to `size_bytes: 0, exists: false`
/// rather than erroring — the staging UI calls this for every path the user
/// picks and a single bad entry shouldn't blank the whole list. Directories
/// also map to `exists: false` here; callers should pre-expand via
/// `expand_paths`. The `exists` flag lets the vault tree surface a
/// dead-input "source missing" state without pruning the row.
pub(crate) fn stat_paths(paths: Vec<String>) -> Vec<PathSize> {
    paths
        .into_iter()
        .map(|p| {
            let meta = std::fs::metadata(&p).ok().filter(|m| m.is_file());
            let size = meta.as_ref().map(|m| m.len()).unwrap_or(0);
            PathSize { path: p, size_bytes: size, exists: meta.is_some() }
        })
        .collect()
}

// ── Work estimation ──────────────────────────────────────────────────────────

#[derive(Serialize, Deserialize, Clone)]
pub(crate) struct WorkEstimate {
    total_bytes: u64,
    file_count: usize,
    est_llm_calls: u64,
    stages: Vec<StageEstimate>,
}

#[derive(Serialize, Deserialize, Clone)]
pub(crate) struct StageEstimate {
    name: String,
    calls: u64,
}

/// Estimate total LLM calls from file sizes.
///
/// Per file (B bytes):
///   segmenter:         ceil(B / 6000)           — one call per 6KB chunk
///   section_segmenter: ceil(B / 48000)           — windowed, ~16 candidates per call
///   summarizer:        1 + ceil(B / 3000)        — 1 doc + 1 per ~3KB section
///   metadata:          2                          — extraction + review
///   content_extractor: ceil(B / 768)             — one call per chunk (stride=768)
pub(crate) fn estimate_work(paths: Vec<String>) -> WorkEstimate {
    info!("estimate_work: {} paths", paths.len());
    let mut total_bytes: u64 = 0;
    let file_count = paths.len();

    let mut seg_calls: u64 = 0;
    let mut sec_calls: u64 = 0;
    let mut sum_calls: u64 = 0;
    let mut meta_calls: u64 = 0;
    let mut ext_calls: u64 = 0;

    const IMAGE_EXTS: &[&str] = &[
        "jpg", "jpeg", "png", "heic", "heif", "bmp", "tiff", "webp", "gif",
    ];
    const LARGE_PDF_THRESHOLD: u64 = 1024 * 1024; // 1 MB

    for path_str in &paths {
        let b = std::fs::metadata(path_str)
            .map(|m| m.len())
            .unwrap_or(0);
        total_bytes += b;

        let ext = std::path::Path::new(path_str)
            .extension()
            .and_then(|s| s.to_str())
            .map(|s| s.to_lowercase())
            .unwrap_or_default();

        // Images: file bytes don't map to text bytes — vision transcribes into a
        // small blob. Flat estimate per image.
        if IMAGE_EXTS.contains(&ext.as_str()) {
            seg_calls += 1;
            sec_calls += 1;
            sum_calls += 2;
            meta_calls += 2;
            ext_calls += 1;
            continue;
        }

        // Large PDFs: likely scanned/image-heavy, minimal extractable text.
        // Flat small estimate; the re-estimate step will correct this after parsing.
        if ext == "pdf" && b >= LARGE_PDF_THRESHOLD {
            seg_calls += 1;
            sec_calls += 1;
            sum_calls += 2;
            meta_calls += 2;
            ext_calls += 1;
            continue;
        }

        // Zips: rough 3x decompression ratio for text content. The estimator
        // doesn't actually unzip — option 3 (trust re-estimate) is deferred.
        let effective_bytes = if ext == "zip" { b * 3 } else { b };

        // Text-based files (and small PDFs): size-proportional estimates
        // segmenter: 1 LLM call per 16KB of content
        seg_calls += (effective_bytes / 16000).max(1);
        // section_segmenter: windowed, ~16 candidates per call, ~3KB per candidate
        sec_calls += (effective_bytes / 48000).max(1);
        // summarizer: 1 doc summary + 1 per section (~3KB each)
        let est_sections = (effective_bytes / 3000).max(1);
        sum_calls += 1 + est_sections;
        // metadata: 2 calls per document (extraction + review)
        meta_calls += 2;
        // content_extractor: 1 call per chunk, stride = 3072 bytes
        ext_calls += (effective_bytes / 3072).max(1);
    }

    let stages = vec![
        StageEstimate { name: "segment".into(), calls: seg_calls },
        StageEstimate { name: "section_segment".into(), calls: sec_calls },
        StageEstimate { name: "summarize".into(), calls: sum_calls },
        StageEstimate { name: "metadata".into(), calls: meta_calls },
        StageEstimate { name: "extract".into(), calls: ext_calls },
    ];

    let est_llm_calls = seg_calls + sec_calls + sum_calls + meta_calls + ext_calls;

    info!(
        "estimate_work: {} files, {} bytes, ~{} LLM calls",
        file_count, total_bytes, est_llm_calls
    );
    WorkEstimate {
        total_bytes,
        file_count,
        est_llm_calls,
        stages,
    }
}

#[cfg(test)]
mod tests {
    use super::*;



    #[test]
    fn expand_paths_recurses_into_directories() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        std::fs::write(dir.join("a.txt"), "a").unwrap();
        std::fs::write(dir.join("b.txt"), "b").unwrap();
        let nested = dir.join("nested");
        std::fs::create_dir(&nested).unwrap();
        std::fs::write(nested.join("c.txt"), "c").unwrap();
        let expanded = expand_paths(vec![dir.to_string_lossy().into_owned()]).files;
        assert_eq!(expanded.len(), 3);
        assert!(expanded.iter().any(|p| p.ends_with("a.txt")));
        assert!(expanded.iter().any(|p| p.ends_with("b.txt")));
        assert!(expanded.iter().any(|p| p.ends_with("c.txt")));
    }

    #[test]
    fn expand_paths_passes_through_files_unchanged() {
        let tmp = tempfile::tempdir().unwrap();
        let f = tmp.path().join("only.txt");
        std::fs::write(&f, "x").unwrap();
        let expanded = expand_paths(vec![f.to_string_lossy().into_owned()]).files;
        assert_eq!(expanded.len(), 1);
        assert_eq!(expanded[0], f.to_string_lossy());
    }

    fn touch(p: &std::path::Path) {
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, "x").unwrap();
    }

    fn names(paths: &[String], root: &std::path::Path) -> Vec<String> {
        paths
            .iter()
            .map(|p| std::path::Path::new(p).strip_prefix(root).unwrap().to_string_lossy().into_owned())
            .collect()
    }

    #[test]
    fn folder_walk_skips_hidden_entries_below_the_dropped_folder() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("notes");
        touch(&root.join("a.md"));
        touch(&root.join("sub/b.txt"));
        touch(&root.join(".git/config"));
        touch(&root.join("sub/.cache/c.md"));
        touch(&root.join("sub/.DS_Store"));

        let out = expand_paths(vec![root.to_string_lossy().into_owned()]);
        assert_eq!(names(&out.files, &root), ["a.md", "sub/b.txt"]);
        // A hidden folder is one row, never its contents.
        let skipped: Vec<_> = out.skipped.iter().map(|s| (names(&[s.path.clone()], &root)[0].clone(), s.reason)).collect();
        assert_eq!(out.skipped.iter().map(|s| s.kind).collect::<Vec<_>>(), ["folder", "file", "folder"]);
        assert_eq!(
            skipped,
            [(".git".to_string(), HIDDEN), ("sub/.DS_Store".to_string(), HIDDEN), ("sub/.cache".to_string(), HIDDEN)]
        );
    }

    #[test]
    fn folder_under_a_hidden_directory_still_loads() {
        // The rule is relative to the dropped folder: its own location
        // (here inside `.hidden-home`) is never checked.
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join(".hidden-home").join("Vault");
        touch(&root.join("note.md"));
        touch(&root.join(".trash/old.md"));

        let out = expand_paths(vec![root.to_string_lossy().into_owned()]);
        assert_eq!(names(&out.files, &root), ["note.md"]);
        assert_eq!(out.skipped.len(), 1);
    }

    #[test]
    fn folder_walk_never_follows_links() {
        // Links below the dropped folder are skipped whether they point
        // outside it or back up into it (a loop): one row each, nothing
        // from their targets.
        let tmp = tempfile::tempdir().unwrap();
        let outside = tmp.path().join("outside");
        touch(&outside.join("secret.md"));
        let root = tmp.path().join("notes");
        touch(&root.join("a.md"));
        std::os::unix::fs::symlink(&outside, root.join("out-dir")).unwrap();
        std::os::unix::fs::symlink(outside.join("secret.md"), root.join("out-file.md")).unwrap();
        std::os::unix::fs::symlink(&root, root.join("loop")).unwrap();

        let out = expand_paths(vec![root.to_string_lossy().into_owned()]);
        assert_eq!(names(&out.files, &root), ["a.md"]);
        let skipped: Vec<_> = out
            .skipped
            .iter()
            .map(|s| (names(&[s.path.clone()], &root)[0].clone(), s.reason, s.kind))
            .collect();
        assert_eq!(
            skipped,
            [
                ("loop".to_string(), LINK, "link"),
                ("out-dir".to_string(), LINK, "link"),
                ("out-file.md".to_string(), LINK, "link"),
            ]
        );
    }

    #[test]
    fn a_link_to_an_unavailable_target_is_listed_without_touching_it() {
        // The walk never resolves a link, so a dangling one is still just a link.
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("notes");
        touch(&root.join("a.md"));
        std::os::unix::fs::symlink(tmp.path().join("gone"), root.join("dangling")).unwrap();
        let out = expand_paths(vec![root.to_string_lossy().into_owned()]);
        assert_eq!(out.skipped.len(), 1);
        assert_eq!((out.skipped[0].reason, out.skipped[0].kind), (LINK, "link"));
    }

    #[test]
    fn an_unreadable_folder_is_reported_not_dropped_silently() {
        use std::os::unix::fs::PermissionsExt;
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("notes");
        touch(&root.join("a.md"));
        touch(&root.join("locked/b.md"));
        let locked = root.join("locked");
        std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o000)).unwrap();
        let out = expand_paths(vec![root.to_string_lossy().into_owned()]);
        // Whole drop unreadable: the root itself is reported.
        let out_root = expand_paths(vec![locked.to_string_lossy().into_owned()]);
        std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o755)).unwrap();

        assert_eq!(names(&out.files, &root), ["a.md"]);
        assert_eq!(out.skipped, [SkippedPath {
            path: locked.to_string_lossy().into_owned(), reason: UNREADABLE, kind: "folder",
        }]);
        assert!(out_root.files.is_empty());
        assert_eq!(out_root.skipped.len(), 1);
        assert_eq!(out_root.skipped[0].reason, UNREADABLE);
    }

    #[test]
    fn a_dropped_item_whose_metadata_cannot_be_read_is_reported() {
        // The dropped folder sits under a parent with search permission
        // removed: its own metadata fails. Alone or beside a readable file,
        // the failure is a row, never an empty result.
        use std::os::unix::fs::PermissionsExt;
        let tmp = tempfile::tempdir().unwrap();
        let parent = tmp.path().join("closed");
        let notes = parent.join("notes");
        touch(&notes.join("a.md"));
        let readable = tmp.path().join("ok.md");
        touch(&readable);
        std::fs::set_permissions(&parent, std::fs::Permissions::from_mode(0o000)).unwrap();
        let alone = expand_paths(vec![notes.to_string_lossy().into_owned()]);
        let mixed = expand_paths(vec![
            notes.to_string_lossy().into_owned(),
            readable.to_string_lossy().into_owned(),
        ]);
        std::fs::set_permissions(&parent, std::fs::Permissions::from_mode(0o755)).unwrap();

        assert!(alone.files.is_empty());
        assert_eq!(alone.skipped.len(), 1);
        assert_eq!(alone.skipped[0].reason, UNREADABLE);
        assert_eq!(mixed.files, [readable.to_string_lossy().into_owned()]);
        assert_eq!(mixed.skipped.len(), 1);
        assert_eq!(mixed.skipped[0].reason, UNREADABLE);
    }

    #[test]
    fn overlapping_drops_list_a_skipped_entry_once() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("notes");
        touch(&root.join("sub/.git/config"));
        let out = expand_paths(vec![
            root.to_string_lossy().into_owned(),
            root.join("sub").to_string_lossy().into_owned(),
        ]);
        assert_eq!(out.skipped.len(), 1);
    }

    #[test]
    fn a_dropped_link_is_followed_as_chosen() {
        // The item the person dropped may itself be a link: they chose it.
        let tmp = tempfile::tempdir().unwrap();
        let real = tmp.path().join("real");
        touch(&real.join("a.md"));
        let link = tmp.path().join("chosen");
        std::os::unix::fs::symlink(&real, &link).unwrap();
        let out = expand_paths(vec![link.to_string_lossy().into_owned()]);
        assert_eq!(names(&out.files, &link), ["a.md"]);
    }

    #[test]
    fn stat_paths_returns_byte_lengths_for_existing_files() {
        let tmp = tempfile::tempdir().unwrap();
        let small = tmp.path().join("small.txt");
        let bigger = tmp.path().join("bigger.bin");
        std::fs::write(&small, b"hello").unwrap();
        std::fs::write(&bigger, vec![0u8; 4096]).unwrap();
        let out = stat_paths(vec![
            small.to_string_lossy().into_owned(),
            bigger.to_string_lossy().into_owned(),
        ]);
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].size_bytes, 5);
        assert_eq!(out[1].size_bytes, 4096);
        // Present files report exists:true (even a 0-byte file would).
        assert!(out[0].exists);
        assert!(out[1].exists);
        // Path strings round-trip in input order — the staging UI maps
        // result-by-index back to its inputs list.
        assert_eq!(out[0].path, small.to_string_lossy());
        assert_eq!(out[1].path, bigger.to_string_lossy());
    }

    #[test]
    fn stat_paths_empty_file_exists_true_size_zero() {
        // An empty-but-present file: size 0 yet exists:true — the flag the
        // UI needs to tell "empty" apart from "source missing".
        let tmp = tempfile::tempdir().unwrap();
        let empty = tmp.path().join("empty.txt");
        std::fs::write(&empty, b"").unwrap();
        let out = stat_paths(vec![empty.to_string_lossy().into_owned()]);
        assert_eq!(out[0].size_bytes, 0);
        assert!(out[0].exists);
    }

    #[test]
    fn stat_paths_returns_zero_for_missing_paths_without_erroring() {
        let tmp = tempfile::tempdir().unwrap();
        let ghost = tmp.path().join("does-not-exist.txt");
        let out = stat_paths(vec![ghost.to_string_lossy().into_owned()]);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].size_bytes, 0);
        assert!(!out[0].exists);
        assert_eq!(out[0].path, ghost.to_string_lossy());
    }

    #[test]
    fn stat_paths_handles_mix_of_present_and_missing() {
        let tmp = tempfile::tempdir().unwrap();
        let real = tmp.path().join("real.txt");
        let ghost = tmp.path().join("nope.txt");
        std::fs::write(&real, vec![b'x'; 100]).unwrap();
        let out = stat_paths(vec![
            real.to_string_lossy().into_owned(),
            ghost.to_string_lossy().into_owned(),
        ]);
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].size_bytes, 100);
        assert!(out[0].exists);
        assert_eq!(out[1].size_bytes, 0);
        assert!(!out[1].exists);
    }

    #[test]
    fn stat_paths_returns_zero_for_directory_entries() {
        // Directories aren't valid input files; the picker shouldn't
        // surface them, but the helper must not return the dir entry's
        // size as if it were a file size.
        let tmp = tempfile::tempdir().unwrap();
        let out = stat_paths(vec![tmp.path().to_string_lossy().into_owned()]);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].size_bytes, 0);
        // A directory is not a valid file source → exists:false (so the UI
        // would mark it missing, not treat it as a real input).
        assert!(!out[0].exists);
    }

    #[test]
    fn estimate_work_handles_image_files_with_flat_estimate() {
        let tmp = tempfile::tempdir().unwrap();
        let img = tmp.path().join("photo.jpg");
        // Image file content size is irrelevant — flat 5-call estimate.
        std::fs::write(&img, vec![0u8; 1_000_000]).unwrap();
        let est = estimate_work(vec![img.to_string_lossy().into_owned()]);
        assert_eq!(est.file_count, 1);
        // Sum: 1+1+2+2+1 = 7 calls per image.
        assert_eq!(est.est_llm_calls, 7);
    }

    #[test]
    fn estimate_work_scales_with_text_file_size() {
        let tmp = tempfile::tempdir().unwrap();
        let small = tmp.path().join("small.txt");
        let big = tmp.path().join("big.txt");
        std::fs::write(&small, vec![b'a'; 1_000]).unwrap();
        std::fs::write(&big, vec![b'a'; 100_000]).unwrap();
        let est_small = estimate_work(vec![small.to_string_lossy().into_owned()]);
        let est_big = estimate_work(vec![big.to_string_lossy().into_owned()]);
        assert!(
            est_big.est_llm_calls > est_small.est_llm_calls,
            "bigger file should estimate more calls: small={} big={}",
            est_small.est_llm_calls, est_big.est_llm_calls
        );
    }
}
