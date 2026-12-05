//! Opt-in timing instrumentation gated by the `dev_tracing` config
//! flag (Settings → Development). Off by default; flipping the toggle
//! in Settings is the only knob. Trace output goes through
//! `info!()`/`debug!()` so markers land in the launch's
//! ~/.basevault/sessions/<launch>/app.log on a normal Finder launch — no
//! CLI relaunch needed. The first emit per layer becomes that layer's
//! t=0; `wall=<unix_seconds.ms>` on every line lets the frontend / Rust
//! / Python timelines be merged after the run via:
//!
//! ```text
//! grep '\[LAUNCH_TRACE\]' ~/.basevault/sessions/<launch>/app.log | sort -k4
//! ```
//!
//! Marker prefix is `[LAUNCH_TRACE]` regardless of which kind of trace;
//! future timing markers reuse the same gate and prefix so one grep
//! recovers everything.

use std::sync::OnceLock;
use std::time::Instant;

use log::{debug, info};
use crate::*;

pub(crate) fn dev_tracing_on() -> bool {
    get_config()
        .get("dev_tracing")
        .and_then(|v| v.as_bool())
        .unwrap_or(false)
}

static DEV_TRACING_T0: OnceLock<Instant> = OnceLock::new();
pub(crate) fn ltrace_rust(step: &str) {
    if !dev_tracing_on() { return; }
    let t0 = *DEV_TRACING_T0.get_or_init(Instant::now);
    let t = t0.elapsed().as_secs_f64();
    let wall = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0);
    info!("[LAUNCH_TRACE] {} t={:.3} wall={:.3}", step, t, wall);
}

#[tauri::command]
pub(crate) fn dev_tracing_enabled() -> bool { dev_tracing_on() }

/// High-frequency frontend markers that fire on every poll/coalesce
/// tick and carry no state transition: the per-event driver heartbeat,
/// the coalescer's already-armed no-op, and the redundant per-tick
/// refresh/received pair. On a long run these alone were ~83% of the
/// `[LAUNCH_TRACE]` volume. They are relayed at `debug!` so a
/// default-config log (plugin filter is `LevelFilter::Info`) keeps
/// only the state-transition + launch-path skeleton, while raising the
/// log level to Debug brings them back — demote, not delete. The
/// state-transition markers (`scheduleruns_armed`/`fired`, run
/// lifecycle, `click`, listener registration) stay at INFO.
const LTRACE_DEBUG_MARKERS: &[&str] = &[
    "pipeline_progress_event",
    "scheduleruns_skipped_pending",
    "refreshruns_fired",
    "runs_received",
];

/// True when a relayed `[LAUNCH_TRACE]` line's marker token is a
/// per-tick heartbeat that should relay at `debug!` rather than
/// `info!`. A non-prefixed or unrecognized line is never demoted.
fn ltrace_is_demoted(line: &str) -> bool {
    line.strip_prefix("[LAUNCH_TRACE] ")
        .and_then(|rest| rest.split_whitespace().next())
        .is_some_and(|marker| LTRACE_DEBUG_MARKERS.contains(&marker))
}

/// Frontend ships a fully-formed `[LAUNCH_TRACE] <marker> …` line; we
/// relay to the same log sink so the .app log captures it next to Rust
/// + Python markers. The marker token (first word after the prefix)
/// selects the level: per-tick heartbeats go to `debug!`, everything
/// else stays `info!` (see `LTRACE_DEBUG_MARKERS`).
#[tauri::command]
pub(crate) fn record_dev_trace(line: String) {
    if !dev_tracing_on() { return; }
    if ltrace_is_demoted(&line) {
        debug!("{}", line);
    } else {
        info!("{}", line);
    }
}

#[cfg(test)]
mod tests {
    use super::*;



    #[test]
    fn ltrace_demotes_only_the_four_per_tick_heartbeats() {
        // The bounded WS-2 demote set — exactly these four relay at
        // debug!; everything else (state-transition skeleton +
        // launch-path) stays info!.
        for m in [
            "pipeline_progress_event",
            "scheduleruns_skipped_pending",
            "refreshruns_fired",
            "runs_received",
        ] {
            assert!(
                ltrace_is_demoted(&format!("[LAUNCH_TRACE] {m} t=1.2 wall=3.4")),
                "{m} should demote",
            );
        }
        for m in [
            "scheduleruns_armed",
            "scheduleruns_fired",
            "scheduleruns_fired_hovering",
            "click",
            "row_clicked",
            "row_first_status_completed",
            "pipeline_progress_listener_registering",
            "run_entry",
            "bufreader_first_line",
        ] {
            assert!(
                !ltrace_is_demoted(&format!("[LAUNCH_TRACE] {m} t=1.2 wall=3.4")),
                "{m} must stay at info",
            );
        }
        // Non-prefixed / malformed lines are never demoted.
        assert!(!ltrace_is_demoted("refreshruns_fired (no prefix)"));
        assert!(!ltrace_is_demoted("[LAUNCH_TRACE] "));
        assert!(!ltrace_is_demoted(""));
    }
}
