
/// UTC timestamp formatted as `YYYY-MM-DDTHH-MM-SSZ` (colons replaced with
/// dashes so it's safe as a directory name).
pub(crate) fn iso_z() -> String {
    iso_z_at(now_secs())
}

/// Same dir-safe `YYYY-MM-DDTHH-MM-SSZ` format as [`iso_z`], but for an
/// explicit Unix-seconds instant rather than "now". The single source
/// for the run-dir/conversation-dir timestamp shape is [`format_utc`] —
/// callers must never hand-roll it. Used by `create_convo` to advance to
/// the next free second when a same-second conversation id collision
/// would otherwise occur.
pub(crate) fn iso_z_at(secs: u64) -> String {
    format_utc(secs, '-')
}

/// `YYYY-MM-DDTHH:MM:SSZ` (colons intact) for an explicit Unix-seconds
/// instant — the ISO-8601 shape used inside JSON fields.
pub(crate) fn iso_z_full_at(secs: u64) -> String {
    format_utc(secs, ':')
}

fn now_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Format Unix seconds as UTC `YYYY-MM-DDTHH<sep>MM<sep>SSZ`, in process.
/// These helpers run once per run or conversation inside list and
/// startup walks; spawning `date` for each one cost seconds per launch
/// on a real-size history. Civil-from-days is Howard Hinnant's algorithm
/// (public domain), the inverse of the parser in `run_state::iso_to_ms`.
fn format_utc(secs: u64, sep: char) -> String {
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}{sep}{:02}{sep}{:02}Z",
        rem / 3_600,
        rem % 3_600 / 60,
        rem % 60
    )
}

/// 4-char alphanumeric run id for human reference (logs, vault dir,
/// UI). Matches the alphabet used in the Python side so any tooling
/// that filters runs by short_id can do so consistently. Char set
/// is lowercase letters + digits, minus visually ambiguous 0/1/i/l/o
/// (~9.4M combinations, collision risk negligible at user volumes).
pub(crate) fn short_id() -> String {
    const ALPHABET: &[u8] = b"abcdefghjkmnpqrstuvwxyz23456789";
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};
    // Wall-clock nanos ALONE collided in the wild: two auto_chain
    // completion handlers (two per-file fasts finishing in the same
    // host event batch) minted the same id in the same instant, so the
    // second full-ingest submission was silently swallowed as a
    // duplicate of the first and its file never got a full ingest. Mix
    // a process-global mint counter into the seed so concurrent /
    // same-tick mints always start from distinct seeds. Still not
    // security-grade — just a human-friendly identifier.
    static MINTS: AtomicU64 = AtomicU64::new(0);
    let n = MINTS.fetch_add(1, Ordering::Relaxed);
    let mut seed = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.subsec_nanos() as u64 ^ (d.as_secs() << 32))
        .unwrap_or(0xdead_beef)
        ^ n.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let mut out = String::with_capacity(4);
    for _ in 0..4 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let idx = ((seed >> 32) as usize) % ALPHABET.len();
        out.push(ALPHABET[idx] as char);
    }
    out
}

/// Extract the 4-letter perma-id from a run dir name shaped like
/// `<iso-z>-<short_id>` (the segment after the last `-`). The dir name
/// is the immutable record of last resort: the suffix IS the id the
/// shells minted, so even a run whose `config.json` was never written
/// (killed before provider/model pick) or that has no `short_id` field
/// still surfaces its perma-id. Returns `None`
/// when the suffix isn't exactly 4 chars from the mint alphabet
/// (mirrors Python's `_short_id_from_run_name`); same alphabet as
/// `short_id()`.
pub(crate) fn short_id_from_run_name(name: &str) -> Option<String> {
    const ALPHABET: &[u8] = b"abcdefghjkmnpqrstuvwxyz23456789";
    let suffix = name.rsplit('-').next().unwrap_or("");
    if suffix.len() == 4 && suffix.bytes().all(|b| ALPHABET.contains(&b)) {
        Some(suffix.to_string())
    } else {
        None
    }
}

/// UTC timestamp with colons intact — for ISO-8601 timestamp fields inside JSON.
pub(crate) fn iso_z_full() -> String {
    iso_z_full_at(now_secs())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn iso_z_has_safe_dir_shape() {
        let s = iso_z();
        // YYYY-MM-DDTHH-MM-SSZ — 20 chars, dashes-only separators.
        assert_eq!(s.len(), 20, "unexpected len for {:?}", s);
        assert!(s.ends_with('Z'));
        assert!(!s.contains(':'), "iso_z must not contain colons (dir-name safe)");
    }

    #[test]
    fn utc_formatting_matches_date() {
        // `date -u -r` is the reference these helpers replaced: epoch,
        // leap days (2000 is a leap year, 2100 is not), month and year
        // edges, and a spread of ordinary instants.
        let mut secs: Vec<u64> = vec![
            0, 59, 86_399, 86_400, 951_782_400, 951_868_799, 951_868_800,
            978_307_199, 1_709_164_800, 1_735_689_599, 1_796_151_244, 4_107_456_000,
            4_107_542_399, 4_107_542_400, 4_133_980_799,
        ];
        secs.extend((0..40u64).map(|i| 1_000_000_000 + i * 97_654_321));
        for s in secs {
            let date = |fmt: &str| {
                let out = std::process::Command::new("date")
                    .args(["-u", "-r", &s.to_string(), fmt])
                    .output()
                    .expect("date runs");
                String::from_utf8(out.stdout).unwrap().trim().to_string()
            };
            assert_eq!(iso_z_at(s), date("+%Y-%m-%dT%H-%M-%SZ"), "iso_z_at({s})");
            assert_eq!(iso_z_full_at(s), date("+%Y-%m-%dT%H:%M:%SZ"), "iso_z_full_at({s})");
        }
    }

    #[test]
    fn utc_formatting_does_not_spawn_a_process() {
        // List and startup walks format one timestamp per run or
        // conversation. Spawning `date` for each took ~2 ms apiece —
        // seconds of main-thread time at launch on a real-size history.
        // 20k in-process formats take a few ms; 20k spawns take ~40 s.
        let t = std::time::Instant::now();
        for i in 0..20_000u64 {
            let _ = iso_z_at(1_700_000_000 + i);
            let _ = iso_z_full_at(1_700_000_000 + i);
        }
        assert!(t.elapsed() < std::time::Duration::from_secs(2), "took {:?}", t.elapsed());
    }

    #[test]
    fn iso_z_full_keeps_colons() {
        let s = iso_z_full();
        assert!(s.ends_with('Z'));
        assert!(s.contains(':'), "iso_z_full keeps colons for ISO-8601 fields");
    }

    #[test]
    fn short_id_is_four_chars_from_alphabet() {
        const ALPHABET: &str = "abcdefghjkmnpqrstuvwxyz23456789";
        for _ in 0..50 {
            let id = short_id();
            assert_eq!(id.len(), 4, "{:?}", id);
            for c in id.chars() {
                assert!(ALPHABET.contains(c), "char {:?} not in alphabet", c);
            }
        }
    }

    #[test]
    fn short_id_concurrent_mints_are_distinct() {
        // Regression: the seed was wall-clock-only, so two auto_chain
        // completion handlers minting in the same instant produced the
        // SAME run id — the second full-ingest submission was swallowed
        // as a duplicate and its file never got a full ingest. The mint
        // counter must make simultaneous mints diverge: barrier-sync 4
        // threads to mint at the same instant, exactly the production
        // shape that collided.
        use std::sync::{Arc, Barrier};
        let barrier = Arc::new(Barrier::new(4));
        let handles: Vec<_> = (0..4)
            .map(|_| {
                let b = Arc::clone(&barrier);
                std::thread::spawn(move || {
                    b.wait();
                    short_id()
                })
            })
            .collect();
        let ids: Vec<String> =
            handles.into_iter().map(|h| h.join().unwrap()).collect();
        let distinct: std::collections::HashSet<&String> = ids.iter().collect();
        assert_eq!(distinct.len(), ids.len(), "collided: {:?}", ids);
    }

    #[test]
    fn short_id_from_run_name_extracts_only_a_valid_4_letter_suffix() {
        // Canonical `<iso-z>-<short_id>` → the trailing 4-char id.
        assert_eq!(
            short_id_from_run_name("2026-05-17T09-00-00Z-ab3k").as_deref(),
            Some("ab3k")
        );
        // Mint alphabet excludes 0/1/i/l/o — a suffix using one of
        // those isn't a minted id, so don't fabricate one.
        assert_eq!(short_id_from_run_name("2026-05-17T09-00-00Z-ab1k"), None);
        // Wrong length / non-canonical names yield nothing.
        assert_eq!(short_id_from_run_name("2026-05-17T09-00-00Z-abc"), None);
        assert_eq!(short_id_from_run_name("run-merge"), None);
    }
}
