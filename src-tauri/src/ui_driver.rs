//! Dev-only UI driver: lets the dev-test harness drive the real webview of a
//! debug build the way a person would — native mouse/keyboard events handed
//! to this app's own window, page state read back by running JS in it.
//!
//! Compiled only with `debug_assertions` (the `mod` line in lib.rs is gated),
//! so release builds never contain it. `scripts/trust_gates.py` checks that
//! gating, and the release flows run `scripts/assert_no_ui_driver.sh` on the
//! shipped binary, which fails if `MARKER` is present.
//!
//! Inert unless the harness launches the app with `BASEVAULT_UI_DRIVER_*`
//! set: a plain `tauri dev` never listens and never guards.
//!
//! Why in-process events rather than OS-level input: posting events to the
//! system needs an Accessibility grant and moves the real cursor; handing an
//! `NSEvent` to our own `NSWindow` needs no grant, and WebKit treats it like
//! real input (the page sees `isTrusted` events with real hit-testing).
//!
//! WRITE GUARD. A harness session runs against the user's real data, so
//! every app command is classified (`class_of`) and, once the harness arms
//! the guard, any command that writes is rejected at dispatch unless the
//! session allowed its class. It lives in the invoke handler (`guard`), not
//! in the page: Tauri defines `window.__TAURI_INTERNALS__.invoke` as
//! non-writable, so a page-side wrapper silently never installs. Unknown
//! commands are denied. `GUARD_PROBE` is denied whenever armed, which lets
//! the harness prove the guard is on the dispatch path before it acts.
//! Plugin commands (`plugin:…`) are dispatched by their plugins, not this
//! handler: in a session without `external`, the opener plugin and the
//! dialog plugin's file pickers are denied (`external_plugin`,
//! `dialog_plugin`), and confirm / ask / message dialogs only ever take an
//! answer the harness scripted (`Dialogs`). The harness never
//! supplies code: page reads are a fixed set of DOM queries (`read_script`).
//!
//! Protocol: one JSON object per line in, one JSON reply per line out —
//! `{"ok":true,"value":…}` or `{"ok":false,"error":"…"}`. Every request
//! carries the session token. Coordinates are CSS px in the page viewport;
//! callers also pass `vh` (`innerHeight`) so the title-bar band overlapping
//! the top of the webview can be accounted for.
use std::io::{BufRead, BufReader, Write};
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use block2::RcBlock;
use objc2::rc::Retained;
use objc2::runtime::AnyObject;
use objc2::MainThreadMarker;
use objc2_app_kit::{
    NSApplication, NSBitmapImageFileType, NSBitmapImageRep, NSEvent, NSEventMask, NSEventModifierFlags,
    NSEventType, NSImage, NSScreen, NSWindow,
};
use objc2_core_graphics::{CGEvent, CGScrollEventUnit};
use objc2_foundation::{NSDictionary, NSError, NSPoint, NSProcessInfo, NSString};
use objc2_web_kit::{WKContentWorld, WKWebView};
use serde_json::{json, Value};
use tauri::ipc::Invoke;
use tauri::{AppHandle, Emitter, EventTarget, Manager, Runtime};

/// Release-gating marker: present in every debug binary (returned by `ping`),
/// absent from release binaries. `scripts/assert_no_ui_driver.sh` greps the
/// shipped binary for exactly this string.
pub(crate) const MARKER: &str = "basevault-dev-ui-driver";

/// Prefix of every guard rejection; the harness matches on it.
pub(crate) const DENIED: &str = "ui-driver guard denied";

/// Not a real command: denied whenever the guard is armed. The harness
/// invokes it from the page after arming; anything but a guard denial
/// (e.g. "command not found") means the guard is not on the dispatch path.
pub(crate) const GUARD_PROBE: &str = "ui_driver_guard_probe";

const ENV_SOCKET: &str = "BASEVAULT_UI_DRIVER_SOCKET";
const ENV_TOKEN: &str = "BASEVAULT_UI_DRIVER_TOKEN";
const ENV_SHOTS: &str = "BASEVAULT_UI_DRIVER_SHOTS";
const ENV_ALLOW: &str = "BASEVAULT_UI_DRIVER_ALLOW";

/// Every op runs on the main thread and replies through a channel. A busy
/// app (e.g. a large vault consolidating) can hold the main thread for tens
/// of seconds; a person's input would queue just the same, so wait it out
/// up to this long and report a longer freeze as such.
const OP_TIMEOUT: Duration = Duration::from_secs(120);

// ── write guard ─────────────────────────────────────────────────────────

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Class {
    /// Reads, or the app's own housekeeping (consolidation recheck, engine
    /// host lifecycle, attestation, dev traces): never blocked.
    Free,
    Chat,
    Files,
    Settings,
    Destructive,
    /// Opens another app or a native panel the harness can't see or drive.
    External,
    /// Opens a native file or folder picker: only a person can answer one,
    /// so no `--allow` lets a harness step through (see `picker_denied`).
    PersonOnly,
    Probe,
}

impl Class {
    fn name(self) -> &'static str {
        match self {
            Class::Free => "free",
            Class::Chat => "chat",
            Class::Files => "files",
            Class::Settings => "settings",
            Class::Destructive => "destructive",
            Class::External => "external",
            Class::PersonOnly => PERSON_ONLY,
            Class::Probe => "probe",
        }
    }
    fn parse(s: &str) -> Option<Class> {
        [Class::Chat, Class::Files, Class::Settings, Class::Destructive, Class::External]
            .into_iter()
            .find(|c| c.name() == s)
    }
}

/// Every command registered in lib.rs's `generate_handler!` must appear
/// here (a test parses lib.rs to enforce it). `None` = unclassified, which
/// the armed guard denies.
pub(crate) fn class_of(cmd: &str) -> Option<Class> {
    use Class::*;
    Some(match cmd {
        // reads
        "expand_paths" | "stat_paths" | "check_added_files" | "estimate_work" | "staged_files_needing_ingest"
        | "get_output" | "local_model_status" | "local_model_catalog" | "app_version"
        | "check_update" | "get_settings" | "needs_wizard" | "list_runs" | "list_jobs"
        | "read_run_preprocessed_inputs" | "read_source_preprocessed_inputs"
        | "vault_export_source" | "check_obsidian_vault" | "list_run_tree"
        | "list_source_tree" | "list_vault_inputs" | "list_vault_input_sections"
        | "read_run_file" | "read_source_file" | "vault_document_source" | "export_default_dir" | "read_run_facts"
        | "read_source_facts" | "read_run_facts_for_topic" | "read_source_facts_for_topic"
        | "read_run_facts_all" | "read_source_facts_all" | "read_run_entities"
        | "read_source_entities" | "read_run_entity" | "read_source_entity" | "source_availability"
        | "read_run_patterns_for_topic" | "read_source_patterns_for_topic"
        | "read_run_patterns_all" | "read_source_patterns_all" | "read_run_insights"
        | "read_source_insights" | "read_run_actions" | "read_source_actions"
        | "read_run_llm_stats" | "get_config" | "get_llm_cache_stats"
        | "read_llm_cache_entry" | "dev_tracing_enabled" | "chatbot_list_runs"
        | "chatbot_load_transcript" | "chatbot_list_conversations"
        | "chatbot_load_conversation" | "chatbot_applied_binding" | "list_replacements" => Free,
        // the app's own housekeeping (agreed launch/background behavior)
        "recheck_consolidation" | "ensure_engine_host" | "prewarm_local_chat"
        | "record_dev_trace" | "verify_attestation" | "set_export_menu_enabled" => Free,
        "chatbot" | "chatbot_cancel" | "chatbot_save_transcript" | "chatbot_save_conversation"
        | "chatbot_new_conversation" | "chatbot_rename_conversation"
        | "chatbot_set_active_conversation" | "chatbot_select_run" => Chat,
        // Ordinary in-app deletes are regular app flow: classed with what
        // they act on (a conversation is chat; an input file or run is files).
        "chatbot_delete_conversation" => Chat,
        "run_fast_ingest" | "run_full_ingest" | "run_pipeline_step" | "resume_run"
        | "pause_run" | "cancel_run" | "skip_call" | "export_vault" | "delete_ingested_file"
        | "delete_run" => Files,
        // A replace the user asked for: carrying the old file's state, and
        // removing the old file once its successor has fully ingested.
        "replace_prepare" | "finish_replacement" => Files,
        "save_settings" | "set_config" | "update_config" | "setup_local"
        | "download_mlx_model" | "verify_tinfoil_key" | "reset_window_size" => Settings,
        // Whole-store wipes (the harness implies this class on an isolated
        // fixture, never on the real folder).
        "delete_mlx_model" | "reset_basevault" | "wipe_llm_cache" | "bust_llm_cache_entry" => Destructive,
        // Acts outside the data folder (opens something, or replaces the app).
        "open_output_folder" | "open_vault_for_run" | "reveal_in_finder"
        | "reveal_chats_dir" | "open_attestation_log" | "download_and_install_update" => External,
        "pick_export_dir" | "pick_inputs" => PersonOnly,
        GUARD_PROBE => Probe,
        _ => return None,
    })
}

pub(crate) struct Guard {
    armed: AtomicBool,
    allow: Vec<Class>,
    denied: Mutex<Vec<Value>>,
    inputs: Arc<Inputs>,
}

impl Guard {
    pub(crate) fn new(allow: Vec<Class>) -> Self {
        Self::with(allow, inputs())
    }
    fn with(allow: Vec<Class>, inputs: Arc<Inputs>) -> Self {
        Guard { armed: AtomicBool::new(false), allow, denied: Mutex::new(Vec::new()), inputs }
    }
    pub(crate) fn arm(&self) {
        self.armed.store(true, Ordering::SeqCst);
    }
    /// `Some(reason)` if `cmd` must be rejected.
    pub(crate) fn check(&self, cmd: &str) -> Option<String> {
        self.check_call(cmd, &Value::Null)
    }

    /// Like `check`, with the call's arguments: an `update_config` patch is
    /// classed by what it would change (see `update_config_class`).
    pub(crate) fn check_call(&self, cmd: &str, args: &Value) -> Option<String> {
        if !self.armed.load(Ordering::SeqCst) {
            return None; // launch window: the app's own startup runs as normal
        }
        let class = match cmd {
            "update_config" => Some(update_config_class(&args["patch"])),
            _ => class_of(cmd),
        };
        let ok = match class {
            Some(Class::Probe) => false,
            // The guard is about what the harness drives: the person's own
            // actions (their input came last) run as in a normal app.
            _ if self.inputs.owner() == Owner::Person => true,
            Some(Class::Free) => true,
            None | Some(Class::PersonOnly) => false,
            Some(c) => self.allow.contains(&c),
        };
        if ok {
            return None;
        }
        let cname = class.map(Class::name).unwrap_or("unclassified");
        log::warn!("{MARKER}: denied {cmd} ({cname})");
        self.push_denied(cmd, cname);
        if class == Some(Class::PersonOnly) {
            return Some(picker_denied(cmd));
        }
        Some(format!("{DENIED}: {cmd} ({cname} writes not allowed in this harness session)"))
    }
    fn record(&self, cmd: &str, class: Class) {
        self.push_denied(cmd, class.name());
    }

    fn push_denied(&self, cmd: &str, cname: &str) {
        if let Ok(mut d) = self.denied.lock() {
            d.push(json!({"cmd": cmd, "class": cname, "seq": next_seq()}));
        }
    }
    /// The denials the harness hasn't acknowledged (`ack` = the highest
    /// `seq` it has recorded). Reading never drops a record, so a reply
    /// lost on the way can't erase one; acknowledging does.
    fn denied_since(&self, ack: u64) -> Vec<Value> {
        let Ok(mut d) = self.denied.lock() else { return Vec::new() };
        d.retain(|r| r["seq"].as_u64().unwrap_or(0) > ack);
        d.clone()
    }
    #[cfg(test)]
    fn take_denied(&self) -> Vec<Value> {
        let all = self.denied_since(0);
        self.denied_since(u64::MAX);
        all.into_iter().map(|mut r| { r.as_object_mut().unwrap().remove("seq"); r }).collect()
    }
}

/// Orders the records the harness reads (denials, dialogs) for `ack`.
fn next_seq() -> u64 {
    static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    SEQ.fetch_add(1, Ordering::SeqCst) + 1
}

// ── whose action: the person's or the harness's ─────────────────────────

/// Who gave the app's latest input. The harness's input is handed straight
/// to the window (`NSWindow::sendEvent`); a person's clicks and keys come
/// through the app's event loop, where `watch_person` sees them and the
/// harness's never pass. Whatever the app does next (a dialog, a picker, a
/// guarded command) is that owner's: the guard and the scripted dialogs
/// apply to the harness only. Before any input, the owner is the harness
/// (guarded, as the app's startup and background work always were).
#[derive(Default)]
pub(crate) struct Inputs {
    last: std::sync::atomic::AtomicU8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Owner {
    Person,
    Harness,
}

const BY_PERSON: u8 = 1;
const BY_HARNESS: u8 = 2;

impl Inputs {
    fn person(&self) {
        self.last.store(BY_PERSON, Ordering::SeqCst);
    }
    fn harness(&self) {
        self.last.store(BY_HARNESS, Ordering::SeqCst);
    }
    pub(crate) fn owner(&self) -> Owner {
        if self.last.load(Ordering::SeqCst) == BY_PERSON { Owner::Person } else { Owner::Harness }
    }
    fn describe(&self) -> Value {
        match self.last.load(Ordering::SeqCst) {
            BY_PERSON => json!("person"),
            BY_HARNESS => json!("harness"),
            _ => Value::Null,
        }
    }
}

static INPUTS: OnceLock<Arc<Inputs>> = OnceLock::new();

fn inputs() -> Arc<Inputs> {
    INPUTS.get_or_init(Default::default).clone()
}

/// Notes each click and key press a person makes in the app. A local event
/// monitor sees only events the app's event loop dispatches, which the
/// harness's own input (sent straight to the window) never goes through.
fn watch_person(mtm: MainThreadMarker) {
    let _ = mtm;
    let mask = NSEventMask::LeftMouseDown | NSEventMask::RightMouseDown | NSEventMask::OtherMouseDown
        | NSEventMask::KeyDown;
    let inputs = inputs();
    let block = RcBlock::new(move |ev: std::ptr::NonNull<NSEvent>| -> *mut NSEvent {
        inputs.person();
        ev.as_ptr()
    });
    match unsafe { NSEvent::addLocalMonitorForEventsMatchingMask_handler(mask, &block) } {
        // Kept for the app's lifetime.
        Some(monitor) => std::mem::forget(monitor),
        None => fail("couldn't watch for the person's input".into()),
    }
}

static GUARD: OnceLock<Arc<Guard>> = OnceLock::new();

/// Wraps the app's invoke handler. Without a harness session (no guard
/// installed) it is a pass-through.
pub(crate) fn guard<R: Runtime>(
    inner: impl Fn(Invoke<R>) -> bool + Send + Sync + 'static,
) -> impl Fn(Invoke<R>) -> bool + Send + Sync + 'static {
    guard_with(|| GUARD.get().cloned(), inner)
}

/// `update_config` is one generic patch command; its class is what the patch
/// carries. A patch of only the file list and the folder files were last
/// added from is part of adding or removing a file (`files`), so adding a
/// file needs one permission. Anything else, or a patch that can't be read,
/// is `settings`. Classed by its keys alone (never by comparing values with
/// the saved config, which another writer could change before this write).
const FILES_CONFIG_KEYS: [&str; 2] = [crate::FILE_LIST_KEY, "import_dir"];

fn update_config_class(patch: &Value) -> Class {
    match patch.as_object() {
        Some(p) if !p.is_empty() && p.keys().all(|k| FILES_CONFIG_KEYS.contains(&k.as_str())) => Class::Files,
        _ => Class::Settings,
    }
}

pub(crate) fn guard_with<R: Runtime>(
    current: impl Fn() -> Option<Arc<Guard>> + Send + Sync + 'static,
    inner: impl Fn(Invoke<R>) -> bool + Send + Sync + 'static,
) -> impl Fn(Invoke<R>) -> bool + Send + Sync + 'static {
    move |invoke: Invoke<R>| {
        if let Some(g) = current() {
            let args = match invoke.message.payload() {
                tauri::ipc::InvokeBody::Json(v) => v.clone(),
                _ => Value::Null,
            };
            if let Some(reason) = g.check_call(invoke.message.command(), &args) {
                invoke.resolver.reject(reason);
                return true;
            }
        }
        inner(invoke)
    }
}

// ── session + socket ────────────────────────────────────────────────────

struct Session {
    token: String,
    shots: PathBuf,
    guard: Arc<Guard>,
}

fn fail(msg: String) -> ! {
    // Fail loud: the harness launched us expecting a working driver.
    log::error!("{MARKER}: {msg}");
    eprintln!("{MARKER}: {msg}");
    std::process::exit(78);
}

pub(crate) fn start(app: &AppHandle) {
    let Ok(path) = std::env::var(ENV_SOCKET) else {
        return;
    };
    let token = std::env::var(ENV_TOKEN).unwrap_or_default();
    if token.len() < 16 {
        fail(format!("{ENV_TOKEN} missing or too short"));
    }
    let shots = std::env::var(ENV_SHOTS).map(PathBuf::from).unwrap_or_default();
    match std::fs::symlink_metadata(&shots) {
        Ok(m) if m.is_dir() && shots.is_absolute() => {}
        _ => fail(format!("{ENV_SHOTS} must be an existing absolute directory, not a symlink: {shots:?}")),
    }
    let mut allow = Vec::new();
    for s in std::env::var(ENV_ALLOW).unwrap_or_default().split(',').filter(|s| !s.is_empty()) {
        allow.push(Class::parse(s).unwrap_or_else(|| fail(format!("unknown write class {s:?}"))));
    }
    let guard = Arc::new(Guard::new(allow));
    if GUARD.set(guard.clone()).is_err() {
        fail("guard already installed".into());
    }
    match MainThreadMarker::new() {
        Some(mtm) => watch_person(mtm),
        None => {
            if let Err(e) = app.run_on_main_thread(|| watch_person(MainThreadMarker::new().expect("main thread"))) {
                fail(format!("couldn't watch for the person's input: {e}"));
            }
        }
    }
    // Never unlink an existing path: the harness names a fresh per-session
    // socket, so anything already there belongs to someone else.
    let listener = UnixListener::bind(&path).unwrap_or_else(|e| fail(format!("bind {path}: {e}")));
    let _ = std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600));
    log::info!("{MARKER}: listening on {path}");
    let session = Arc::new(Session { token, shots, guard });
    let app = app.clone();
    std::thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            let (app, session) = (app.clone(), session.clone());
            std::thread::spawn(move || serve(app, session, stream));
        }
    });
}

fn serve(app: AppHandle, session: Arc<Session>, stream: UnixStream) {
    let Ok(mut out) = stream.try_clone() else { return };
    for line in BufReader::new(stream).lines() {
        let Ok(line) = line else { break };
        let reply = match serde_json::from_str::<Value>(&line) {
            Ok(req) if req["token"].as_str() != Some(session.token.as_str()) => {
                json!({"ok": false, "error": "bad session token"})
            }
            Ok(req) => {
                LAST_QUEUED_MS.with(|c| c.set(None));
                let mut reply = match dispatch(&app, &session, &req) {
                    Ok(v) => json!({"ok": true, "value": v}),
                    Err(e) => json!({"ok": false, "error": e}),
                };
                // How long the op waited for the main thread before it ran
                // (absent if it never ran there).
                if let Some(ms) = LAST_QUEUED_MS.with(|c| c.get()) {
                    reply["queued_ms"] = json!(ms);
                }
                reply
            }
            Err(e) => json!({"ok": false, "error": format!("bad json: {e}")}),
        };
        if writeln!(out, "{reply}").is_err() {
            break;
        }
    }
}

type Reply = Result<Value, String>;

fn f(req: &Value, k: &str) -> f64 {
    req[k].as_f64().unwrap_or(0.0)
}

fn dispatch(app: &AppHandle, session: &Session, req: &Value) -> Reply {
    let op = req["op"].as_str().unwrap_or("");
    let armed = session.guard.armed.load(Ordering::SeqCst);
    match op {
        "ping" => {
            // `build`: the harness's build tag, baked in only when the harness
            // built this binary for isolated runs (None for any other build).
            return Ok(json!({"marker": MARKER, "pid": std::process::id(), "token": session.token,
                             "armed": armed, "build": option_env!("BASEVAULT_HARNESS_BUILD")}))
        }
        "arm" => {
            session.guard.arm();
            let allow: Vec<_> = session.guard.allow.iter().map(|c| c.name()).collect();
            return Ok(json!({"armed": true, "allow": allow}));
        }
        "denied" => return Ok(json!(session.guard.denied_since(req["ack"].as_u64().unwrap_or(0)))),
        "dialogs" => return Ok(dialogs().take(req["clear"].as_str(), req["ack"].as_u64().unwrap_or(0))),
        "quit" => {
            // Same path as Cmd-Q: lets the app run its normal exit handling.
            app.exit(0);
            return Ok(json!({}));
        }
        "snapshot" => {
            let path = shot_path(session, req["name"].as_str().unwrap_or(""))?;
            return on_main_async(app, req.clone(), move |wk, _req, tx| unsafe { snapshot(wk, path, tx) });
        }
        "ready" => {
            // Fixed page-readiness check (no caller-supplied JS, so it can't
            // invoke anything): usable before the guard is armed.
            let js = "return document.readyState === 'complete' && \
                      !!(document.querySelector('#root') || {}).childElementCount \
                      && !!window.__TAURI_INTERNALS__";
            return on_main_async(app, req.clone(), move |wk, _req, tx| unsafe { eval(wk, js, "null", true, tx) });
        }
        "probe" => {
            if !armed {
                return Err("probe: guard not armed yet".into());
            }
            // Fixed page-world script: invokes the probe command through the
            // page's normal IPC path, exactly as UI code would.
            let js = format!(
                "try {{ await window.__TAURI_INTERNALS__.invoke({GUARD_PROBE:?}); return {{reached: true}}; }} \
                 catch (e) {{ return {{error: String((e && e.message) || e)}}; }}"
            );
            return on_main_async(app, req.clone(), move |wk, _req, tx| unsafe { eval(wk, &js, "null", true, tx) });
        }
        "window" => {}
        // Everything below can lead to a command: only once the guard is armed.
        _ if !armed => return Err(format!("{op}: guard not armed yet")),
        _ => {}
    }
    match op {
        // A dialog answer travels with the input it is for (click, key,
        // typing, drop) and is armed only once that input starts.
        _ if !req["dialog"].is_null() && !matches!(op, "click" | "type" | "key" | "drop") => {
            Err(format!("{op}: can't carry a dialog answer"))
        }
        "drop" => {
            if !session.guard.allow.contains(&Class::Files) {
                return Err(format!("{DENIED}: drop adds files (files writes not allowed in this harness session)"));
            }
            let script = DialogScript::from_req(req)?;
            // A real Finder drag can't be produced in-process; deliver the
            // event the drag would end in, so the app's own drop handler runs.
            let paths: Vec<String> = req["paths"]
                .as_array()
                .map(|a| a.iter().filter_map(|p| p.as_str().map(String::from)).collect())
                .unwrap_or_default();
            if paths.is_empty() {
                return Err("drop: no paths".into());
            }
            let payload = json!({"paths": paths, "position": {"x": f(req, "x"), "y": f(req, "y")}});
            // On the main thread like every other input, so its ownership and
            // answer can't interleave with another input's.
            let n = paths.len();
            let target = app.clone();
            on_main(app, req.clone(), move |_wk, _win, _req| {
                with_answer(&script, || {
                    target.emit_to(EventTarget::Webview { label: "main".into() }, "tauri://drag-drop", payload)
                        .map(|_| json!({"dropped": n}))
                        .map_err(|e| e.to_string())
                })
            })
        }
        "click" => {
            let script = DialogScript::from_req(req)?;
            // No activation: the session's webview accepts the first click
            // on a background window (see configure_context).
            on_main(app, req.clone(), move |wk, win, req| with_answer(&script, || unsafe { click(wk, win, &req) }))
        }
        "hover" | "scroll" | "type" | "key" | "window" => {
            let script = DialogScript::from_req(req)?;
            on_main(app, req.clone(), move |wk, win, req| unsafe {
                match req["op"].as_str().unwrap_or("") {
                    "hover" => with_answer(&script, || hover(wk, win, &req)),
                    "scroll" => with_answer(&script, || scroll(wk, win, &req)),
                    "type" => with_answer(&script, || type_text(win, req["text"].as_str().unwrap_or(""))),
                    "key" => with_answer(&script, || key(win, &req)),
                    _ => Ok(window_state(wk, win)).map(|mut v| {
                        v["last_input"] = inputs().describe();
                        v
                    }),
                }
            })
        }
        "read" => {
            let kind = req["kind"].as_str().unwrap_or("");
            let script = read_script(kind).ok_or_else(|| format!("read: unknown kind {kind:?}"))?;
            let args = req["args"].to_string();
            on_main_async(app, req.clone(), move |wk, _req, tx| unsafe { eval(wk, &script, &args, false, tx) })
        }
        other => Err(format!("unknown op {other:?}")),
    }
}

/// The only page reads the harness can do: fixed DOM queries, run in the
/// isolated client world, parameterised by data (`args`). They never click,
/// focus, scroll or mutate anything — the harness scrolls with native events.
const READ_PRELUDE: &str = r##"
const a = JSON.parse(args);
const visible = (el) => { const r = el.getBoundingClientRect(); const s = getComputedStyle(el);
  return r.width > 0 && r.height > 0 && s.visibility !== "hidden" && s.display !== "none"; };
const label = (el) => [el.innerText, el.getAttribute("aria-label"), el.getAttribute("placeholder"),
  el.getAttribute("title"), el.value].filter((v) => typeof v === "string").map((v) => v.trim());
const desc = (el) => `<${el.tagName.toLowerCase()}${el.id ? "#" + el.id : ""}> ${JSON.stringify(
  (el.innerText || el.getAttribute("aria-label") || el.getAttribute("placeholder") || "").trim().slice(0, 60))}`;
function find() {
  let found;
  if (a.selector) {
    found = [...document.querySelectorAll(a.selector)].filter(visible);
  } else {
    const want = String(a.text || "").trim();
    const hit = (el) => label(el).some((t) => a.contains ? t.includes(want) : t === want);
    const all = [...document.body.querySelectorAll("*")].filter((el) => hit(el) && visible(el));
    found = all.filter((el) => !all.some((o) => o !== el && el.contains(o)));
  }
  const what = JSON.stringify(a.selector || a.text);
  if (!found.length) return { error: `no visible element matches ${what}` };
  if (found.length > 1 && a.nth == null)
    return { error: `${found.length} elements match ${what}; pass --nth: ` + found.slice(0, 5).map(desc).join(", ") };
  const el = found[a.nth || 0];
  return el ? { el } : { error: `--nth ${a.nth} out of range (${found.length} matches)` };
}
"##;

fn read_script(kind: &str) -> Option<String> {
    let body = match kind {
        "find" => r##"
const f = find(); if (f.error) return { error: f.error };
const el = f.el, b = el.getBoundingClientRect();
const x = b.left + b.width / 2, y = b.top + b.height / 2;
const inView = b.top >= 0 && b.left >= 0 && b.bottom <= innerHeight && b.right <= innerWidth;
if (a.forClick && inView) {
  if (el.disabled || el.getAttribute("aria-disabled") === "true") return { error: `${desc(el)} is disabled` };
  const top = document.elementFromPoint(x, y);
  if (!top || !(top === el || el.contains(top) || top.contains(el)))
    return { error: `${desc(el)} is covered by ${top ? desc(top) : "nothing"}` };
}
const tagged = el.closest("[data-testid]");
return { x, y, vh: innerHeight, vw: innerWidth, top: b.top, bottom: b.bottom, inView, desc: desc(el),
         origin: tagged ? tagged.getAttribute("data-testid") : null };"##,
        "inspect" => r##"
const f = find(); if (f.error) return { error: f.error };
const el = f.el;
return { desc: desc(el), disabled: !!el.disabled, value: el.value ?? null,
         text: (el.innerText || "").slice(0, 2000), focused: document.activeElement === el };"##,
        "text" => r##"
if (a.selector) { const e = document.querySelector(a.selector); return e ? e.innerText : null; }
return document.body.innerText;"##,
        "texts" => r##"return [...document.querySelectorAll(a.selector)].map((e) => e.innerText);"##,
        "count" => r##"return document.querySelectorAll(a.selector).length;"##,
        "attrs" => r##"return [...document.querySelectorAll(a.selector)].map((e) => e.getAttribute(String(a.name)));"##,
        "viewport" => r##"return { w: innerWidth, h: innerHeight, origin: location.origin };"##,
        _ => return None,
    };
    Some(format!("{READ_PRELUDE}\n{body}"))
}

// ── plugin-backed external actions ──────────────────────────────────────

/// Plugin commands are dispatched by their plugins, not by `guard`. In a
/// harness session the opener plugin (opening URLs, Finder) is wrapped: an
/// opening the person asked for goes through as in a normal app; one the
/// harness drove needs `external`, else it is rejected and recorded like any
/// other blocked write. Outside a harness session it is the plain plugin.
pub(crate) fn opener_plugin<R: Runtime, P: tauri::plugin::Plugin<R> + 'static>(
    real: P,
) -> Box<dyn tauri::plugin::Plugin<R>> {
    if std::env::var(ENV_SOCKET).is_err() {
        return Box::new(real);
    }
    Box::new(Attributed { inner: real, external: external_allowed(), inputs: inputs() })
}

fn external_allowed() -> bool {
    std::env::var(ENV_ALLOW).unwrap_or_default().split(',').any(|c| c == Class::External.name())
}

/// A plugin whose commands go through for the person, and for the harness
/// only with `external`.
struct Attributed<P> {
    inner: P,
    external: bool,
    inputs: Arc<Inputs>,
}

fn deny_external<R: Runtime>(plugin: &str, invoke: Invoke<R>) -> bool {
    let cmd = format!("plugin:{plugin}|{}", invoke.message.command());
    let reason = format!("{DENIED}: {cmd} (external actions not allowed in this harness session)");
    log::warn!("{MARKER}: denied {cmd} (external)");
    if let Some(g) = GUARD.get() {
        g.record(&cmd, Class::External);
    }
    invoke.resolver.reject(reason);
    true
}

/// A native file picker the harness drove: only a person can answer one, so
/// it never opens and the step fails at once.
fn deny_picker<R: Runtime>(plugin: &str, invoke: Invoke<R>) -> bool {
    let cmd = format!("plugin:{plugin}|{}", invoke.message.command());
    log::warn!("{MARKER}: denied {cmd} (person-only)");
    if let Some(g) = GUARD.get() {
        g.push_denied(&cmd, PERSON_ONLY);
    }
    invoke.resolver.reject(picker_denied(&cmd));
    true
}

/// Denial class of an action only a person can complete (a file picker).
pub(crate) const PERSON_ONLY: &str = "person-only";

/// Why a harness step's file or folder picker never opened. One place for
/// the plugin's pickers and the app's own picker commands.
pub(crate) fn picker_denied(cmd: &str) -> String {
    format!("{DENIED}: {cmd} opens a native file or folder picker, which only a person can answer; \
             to add files from a step, use `drop`")
}

impl<R: Runtime, P: tauri::plugin::Plugin<R>> tauri::plugin::Plugin<R> for Attributed<P> {
    fn name(&self) -> &'static str {
        self.inner.name()
    }
    fn initialize(&mut self, app: &AppHandle<R>, config: Value) -> Result<(), Box<dyn std::error::Error>> {
        self.inner.initialize(app, config)
    }
    fn initialization_script(&self) -> Option<String> {
        // The real plugin's script (main frame only, the default) — its type
        // isn't nameable outside tauri, so it is passed through as text.
        self.inner.initialization_script_2().map(|s| s.script)
    }
    fn window_created(&mut self, window: tauri::Window<R>) {
        self.inner.window_created(window)
    }
    fn webview_created(&mut self, webview: tauri::Webview<R>) {
        self.inner.webview_created(webview)
    }
    fn on_navigation(&mut self, webview: &tauri::Webview<R>, url: &tauri::Url) -> bool {
        self.inner.on_navigation(webview, url)
    }
    fn on_page_load(&mut self, webview: &tauri::Webview<R>, payload: &tauri::webview::PageLoadPayload<'_>) {
        self.inner.on_page_load(webview, payload)
    }
    fn on_event(&mut self, app: &AppHandle<R>, event: &tauri::RunEvent) {
        self.inner.on_event(app, event)
    }
    fn extend_api(&mut self, invoke: Invoke<R>) -> bool {
        if self.external || self.inputs.owner() == Owner::Person {
            return self.inner.extend_api(invoke);
        }
        deny_external(self.name(), invoke)
    }
}

// ── scripted dialogs ────────────────────────────────────────────────────

/// The harness can't reach a native panel (it would sit outside the app's
/// window), so in a harness session the app's confirm / ask / message
/// dialogs never open one: each takes the answer the harness sent with the
/// input that opened it (the `dialog` field of a click, key, typing or drop,
/// usable from when that input ran until it expires or any other input
/// runs) and is recorded with that answer's id (`dialogs` op). A dialog with no live answer, or not the one the answer
/// expected, is declined — the action behind it doesn't run — and recorded
/// as an error the harness fails the step on, as is an answer that expires
/// unused. Nothing is ever accepted unless scripted.
///
/// Answering is not a write: whatever the page does after an accept is a
/// backend command the write guard checks under its own class.
#[derive(Default)]
pub(crate) struct Dialogs {
    state: Mutex<DialogState>,
}

#[derive(Default)]
struct DialogState {
    pending: Option<Answer>,
    shown: Vec<Value>,
}

/// A scripted answer as the harness sends it, attached to one input op.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct DialogScript {
    /// Chosen by the harness; ties every record about this answer to it.
    id: String,
    accept: bool,
    /// Must appear in the dialog's title or message, else it is declined.
    expect: Option<String>,
    /// The data-testid of the control the input clicked. A dialog the app
    /// tags with the control that asked must carry this one, else it is
    /// declined: which click a dialog came from is otherwise unknowable once
    /// the page's handler has awaited anything.
    origin: Option<String>,
    /// How long after its input runs the answer stays usable.
    wait: Duration,
}

/// Longest an answer may stay usable after its input runs.
const DIALOG_WAIT_MAX: Duration = Duration::from_secs(60);

impl DialogScript {
    /// The `dialog` field of an input op, if any.
    fn from_req(req: &Value) -> Result<Option<DialogScript>, String> {
        let d = &req["dialog"];
        if d.is_null() {
            return Ok(None);
        }
        let id = d["id"].as_str().filter(|s| (1..=64).contains(&s.len())).ok_or("dialog: `id` missing")?;
        let accept = d["accept"].as_bool().ok_or("dialog: `accept` must be true or false")?;
        if accept && req["op"].as_str() != Some("click") {
            // The control a click hits is what binds an accept to its dialog;
            // a key, typing or drop has none.
            return Err("dialog: an accept rides only on a click".into());
        }
        let expect = d["expect"].as_str().filter(|s| !s.is_empty()).map(String::from);
        let origin = d["origin"].as_str().filter(|s| !s.is_empty()).map(String::from);
        if accept && (expect.is_none() || origin.is_none()) {
            // An accept is bound to the control its click hit (the app tags
            // its dialogs with the control that asked) and to the dialog's text.
            return Err("dialog: an accept must ride on a click on a tagged control and name text from its \
                        dialog (`origin`, `expect`)".into());
        }
        let wait = Duration::from_millis(d["wait_ms"].as_u64().ok_or("dialog: `wait_ms` missing")?);
        if wait.is_zero() || wait > DIALOG_WAIT_MAX {
            return Err(format!("dialog: `wait_ms` must be between 1 and {}", DIALOG_WAIT_MAX.as_millis()));
        }
        Ok(Some(DialogScript { id: id.into(), accept, expect, origin, wait }))
    }
}

struct Answer {
    script: DialogScript,
    expires: Instant,
}

impl Dialogs {
    /// Called as any input (click, key, typing, drop, hover, scroll) starts
    /// to run, with the answer it carries. A live answer belongs to the
    /// input that armed it: any other input running first spends it, so its
    /// dialog can't be answered by it. A retry of the same input (same id)
    /// keeps it.
    fn input_runs(&self, carried: Option<&DialogScript>) {
        let Ok(mut s) = self.state.lock() else { return };
        s.expire();
        if s.pending.as_ref().is_some_and(|a| Some(&a.script.id) != carried.map(|c| &c.id)) {
            s.spend("another input ran before its dialog opened");
        }
    }

    /// Makes `script` the answer for the next dialog, usable for
    /// `script.wait`. Called only once its input has run, so an input that
    /// never ran (or a lookup that failed before sending one) arms nothing.
    fn arm(&self, script: &DialogScript) {
        let Ok(mut s) = self.state.lock() else { return };
        if s.pending.as_ref().is_some_and(|a| a.script.id != script.id) {
            s.spend("another input brought its own answer");
        }
        s.pending = Some(Answer { script: script.clone(), expires: Instant::now() + script.wait });
    }

    /// Answers one dialog the page opened (`origin`: the control the page
    /// says asked, if it tags it): the live answer, else decline.
    fn answer(&self, kind: &str, title: &str, message: &str, origin: Option<&str>) -> bool {
        let Ok(mut s) = self.state.lock() else { return false };
        s.expire();
        // A live answer whose `expect` this dialog doesn't contain: the
        // dialog is declined and the answer is spent with it (fail closed).
        let used = s.pending.take().map(|a| a.script);
        let (accept, error) = match &used {
            None => (false, Some("no answer was scripted for it".to_string())),
            Some(DialogScript { origin: Some(o), .. }) if origin != Some(o.as_str()) => (false, Some(format!(
                "the scripted answer was for a dialog from {o:?}; this one came from {}",
                origin.map(|x| format!("{x:?}")).unwrap_or_else(|| "a control the app doesn't name".into())
            ))),
            Some(DialogScript { expect: Some(e), .. }) if !title.contains(e.as_str()) && !message.contains(e.as_str()) => {
                (false, Some(format!("the scripted answer expected a dialog containing {e:?}")))
            }
            Some(a) => (a.accept, None),
        };
        log::info!("{MARKER}: {kind} dialog {title:?} answered {}", if accept { "accept" } else { "decline" });
        let mut rec = json!({"kind": kind, "title": title, "message": message, "origin": origin,
                             "answer": if accept { "accept" } else { "decline" },
                             "answer_id": used.as_ref().map(|a| a.id.clone())});
        if let Some(e) = error {
            rec["error"] = json!(e);
        }
        s.record(rec);
        accept
    }

    /// A dialog the person opened: shown to them for real, and recorded.
    fn shown_to_person(&self, kind: &str, title: &str, message: &str, origin: Option<&str>) {
        if let Ok(mut s) = self.state.lock() {
            s.record(json!({"kind": kind, "title": title, "message": message, "origin": origin, "answer": "person"}));
        }
    }

    /// `{pending, shown}`: the id of the live answer (or null), and the
    /// dialogs answered (or answers spent unused) that the harness hasn't
    /// acknowledged (`ack` = the highest `seq` it has recorded; reading
    /// never drops a record). `clear` spends the live answer only if it is
    /// that one.
    fn take(&self, clear: Option<&str>, ack: u64) -> Value {
        let Ok(mut s) = self.state.lock() else { return json!({"pending": null, "shown": []}) };
        s.expire();
        if let Some(id) = clear {
            s.spend_id(id, "the harness stopped waiting for its dialog");
        }
        s.shown.retain(|r| r["seq"].as_u64().unwrap_or(0) > ack);
        let pending = s.pending.as_ref().map(|a| a.script.id.clone());
        json!({"pending": pending, "shown": s.shown})
    }

    /// Spends answer `id` as unused if it is the live one, recording `why`.
    fn spend_id(&self, id: &str, why: &str) {
        if let Ok(mut s) = self.state.lock() {
            s.spend_id(id, why);
        }
    }
}

impl DialogState {
    fn record(&mut self, mut rec: Value) {
        rec["seq"] = json!(next_seq());
        self.shown.push(rec);
    }

    fn spend(&mut self, why: &str) {
        if let Some(a) = self.pending.take() {
            self.record(unused(&a.script, why));
        }
    }

    fn spend_id(&mut self, id: &str, why: &str) {
        if self.pending.as_ref().is_some_and(|a| a.script.id == id) {
            self.spend(why);
        }
    }

    fn expire(&mut self) {
        if self.pending.as_ref().is_some_and(|a| Instant::now() >= a.expires) {
            let a = self.pending.take().unwrap();
            let why = format!("no dialog opened within {:.0}s of its input", a.script.wait.as_secs_f64());
            self.record(unused(&a.script, &why));
        }
    }
}

fn unused(script: &DialogScript, why: &str) -> Value {
    json!({"kind": "unused", "expect": script.expect, "answer_id": script.id,
           "answer": if script.accept { "accept" } else { "decline" },
           "error": format!("the scripted answer wasn't used: {why}")})
}

/// Runs one input on the main thread with the answer it carries: any other
/// live answer is spent as it starts, and its own is armed once it went
/// through. The page's dialog call reaches the plugin through the main
/// thread too, so only after this returns: arming here is in time, and a
/// failed input never leaves an answer behind.
fn with_answer(script: &Option<DialogScript>, input: impl FnOnce() -> Reply) -> Reply {
    inputs().harness();
    dialogs().input_runs(script.as_ref());
    let r = input();
    if let (Some(d), Ok(_)) = (script, &r) {
        dialogs().arm(d);
    }
    r
}

static DIALOGS: OnceLock<Arc<Dialogs>> = OnceLock::new();

fn dialogs() -> Arc<Dialogs> {
    DIALOGS.get_or_init(Default::default).clone()
}

/// The dialog plugin for this launch: the real one outside a harness
/// session. Inside one, the real one wrapped: what the person opens (their
/// input came last) is the real dialog or file picker, as in a normal app;
/// what the harness drove takes a scripted answer (confirm / ask / message,
/// see `Dialogs`) or, for a file picker, fails at once.
pub(crate) fn dialog_plugin<R: Runtime, P: tauri::plugin::Plugin<R> + 'static>(
    real: P,
) -> Box<dyn tauri::plugin::Plugin<R>> {
    if std::env::var(ENV_SOCKET).is_err() {
        return Box::new(real);
    }
    Box::new(ScriptedDialogs { inner: real, dialogs: dialogs(), inputs: inputs() })
}

/// Delegates everything to the real plugin (its state, and the init script
/// that routes `window.alert` / `window.confirm` through it) except the
/// commands it answers itself.
struct ScriptedDialogs<P> {
    inner: P,
    dialogs: Arc<Dialogs>,
    inputs: Arc<Inputs>,
}

/// A drag from Finder reaches the app as a native window event; the
/// harness's `drop` only emits the page event and never raises one.
fn is_native_drop(event: &tauri::RunEvent) -> bool {
    use tauri::{RunEvent, WebviewEvent, WindowEvent};
    match event {
        RunEvent::WindowEvent { event: WindowEvent::DragDrop(e), .. } => drag_brings_files(e),
        RunEvent::WebviewEvent { event: WebviewEvent::DragDrop(e), .. } => drag_brings_files(e),
        _ => false,
    }
}

fn drag_brings_files(e: &tauri::DragDropEvent) -> bool {
    matches!(e, tauri::DragDropEvent::Enter { .. } | tauri::DragDropEvent::Drop { .. })
}

impl<R: Runtime, P: tauri::plugin::Plugin<R>> tauri::plugin::Plugin<R> for ScriptedDialogs<P> {
    fn name(&self) -> &'static str {
        self.inner.name()
    }
    fn initialize(&mut self, app: &AppHandle<R>, config: Value) -> Result<(), Box<dyn std::error::Error>> {
        self.inner.initialize(app, config)
    }
    fn initialization_script(&self) -> Option<String> {
        // The real plugin's script (main frame only, the default) — its type
        // isn't nameable outside tauri, so it is passed through as text.
        self.inner.initialization_script_2().map(|s| s.script)
    }
    fn window_created(&mut self, window: tauri::Window<R>) {
        self.inner.window_created(window)
    }
    fn webview_created(&mut self, webview: tauri::Webview<R>) {
        self.inner.webview_created(webview)
    }
    fn on_navigation(&mut self, webview: &tauri::Webview<R>, url: &tauri::Url) -> bool {
        self.inner.on_navigation(webview, url)
    }
    fn on_page_load(&mut self, webview: &tauri::Webview<R>, payload: &tauri::webview::PageLoadPayload<'_>) {
        self.inner.on_page_load(webview, payload)
    }
    fn on_event(&mut self, app: &AppHandle<R>, event: &tauri::RunEvent) {
        if is_native_drop(event) {
            self.inputs.person(); // a person dragging files in from Finder
        }
        self.inner.on_event(app, event)
    }
    fn extend_api(&mut self, invoke: Invoke<R>) -> bool {
        let kind = invoke.message.command().to_string();
        let person = self.inputs.owner() == Owner::Person;
        if !matches!(kind.as_str(), "confirm" | "ask" | "message") {
            // File pickers (and anything else the plugin grows).
            return if person { self.inner.extend_api(invoke) } else { deny_picker(self.name(), invoke) };
        }
        let args = match invoke.message.payload() {
            tauri::ipc::InvokeBody::Json(v) => v.clone(),
            _ => Value::Null,
        };
        let text = |k: &str| args[k].as_str().unwrap_or("").to_string();
        if person {
            self.dialogs.shown_to_person(&kind, &text("title"), &text("message"), args["origin"].as_str());
            return self.inner.extend_api(invoke);
        }
        let accept = self.dialogs.answer(&kind, &text("title"), &text("message"), args["origin"].as_str());
        if kind == "message" {
            // The plugin's result names the button pressed.
            invoke.resolver.resolve(if accept { "Ok" } else { "Cancel" });
        } else {
            invoke.resolver.resolve(accept);
        }
        true
    }
}

/// In a harness session the main window takes the first click while it is
/// in the background (Tauri's per-window `acceptFirstMouse`). Without it a
/// click on an inactive window only activates it, and the harness would have
/// to activate the app first — which macOS refuses from a background process
/// while the person is using another app (and which steals their focus).
/// Applied to the app's config before it is built; debug builds with a
/// harness session only, so ordinary launches keep the shipped behavior.
pub(crate) fn configure_context<R: Runtime>(ctx: &mut tauri::Context<R>) {
    if std::env::var(ENV_SOCKET).is_err() {
        return;
    }
    let main = ctx.config_mut().app.windows.iter_mut().find(|w| w.label == "main");
    match main {
        Some(w) => w.accept_first_mouse = true,
        None => fail("no main window in the app config to configure".into()),
    }
}

/// Screenshots go only into the directory the harness named at launch, by
/// name: the caller can't choose a path, and an existing file or symlink is
/// never written through.
fn shot_path(session: &Session, name: &str) -> Result<PathBuf, String> {
    let ok = !name.is_empty()
        && name.len() <= 80
        && name.chars().all(|c| c.is_ascii_alphanumeric() || "._-".contains(c))
        && !name.starts_with('.');
    if !ok {
        return Err(format!("snapshot: bad name {name:?} (letters, digits, . _ - only)"));
    }
    Ok(session.shots.join(format!("{name}.png")))
}

/// Error prefixes the harness matches on.
pub(crate) const EXPIRED: &str = "expired, not executed";
pub(crate) const UNKNOWN: &str = "outcome unknown";

const QUEUED: u8 = 0;
const STARTED: u8 = 1;
const ABANDONED: u8 = 2;

thread_local! {
    /// How long the last main-thread op waited before it started (ms), for
    /// the reply on this connection's thread.
    static LAST_QUEUED_MS: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

/// Per-request deadlines: the op must START within `start_ms` (a click on
/// coordinates computed earlier must not land late on a changed page) and
/// finish within `total_ms`.
fn deadlines(req: &Value) -> (Duration, Duration) {
    let ms = |k: &str, d: u64| Duration::from_millis(req[k].as_u64().unwrap_or(d).min(300_000));
    let start = ms("start_ms", 30_000);
    (start, ms("total_ms", OP_TIMEOUT.as_millis() as u64).max(start))
}

/// Post `work` through `post` (onto the main thread) and wait for its reply
/// within the deadlines. Work that hasn't started by `start_by` is abandoned
/// and is guaranteed never to run; work that started but didn't reply by
/// `total` has an unknown outcome. Generic over `post` so the state machine
/// is testable without a window.
fn run_with_deadlines<A: 'static>(
    post: impl FnOnce(Box<dyn FnOnce(A) + Send>) -> Result<(), String>,
    start_by: Duration,
    total: Duration,
    work: impl FnOnce(A, mpsc::Sender<Reply>) + Send + 'static,
) -> (Reply, Option<u64>) {
    let (tx, rx) = mpsc::channel::<Reply>();
    let state = Arc::new(std::sync::atomic::AtomicU8::new(QUEUED));
    let queued_ms = Arc::new(std::sync::atomic::AtomicU64::new(u64::MAX));
    let sent_at = Instant::now();
    let (st, q) = (state.clone(), queued_ms.clone());
    let posted = post(Box::new(move |arg: A| {
        // The deadline is absolute and checked HERE, where the work would
        // run: late work never starts, whether or not the waiter has noticed.
        if sent_at.elapsed() > start_by {
            let _ = st.compare_exchange(QUEUED, ABANDONED, Ordering::SeqCst, Ordering::SeqCst);
            return;
        }
        if st.compare_exchange(QUEUED, STARTED, Ordering::SeqCst, Ordering::SeqCst).is_err() {
            return; // abandoned by the waiter: never run
        }
        q.store(sent_at.elapsed().as_millis() as u64, Ordering::SeqCst);
        work(arg, tx)
    }));
    if let Err(e) = posted {
        return (Err(e), None);
    }
    let queued = |q: &std::sync::atomic::AtomicU64| {
        let v = q.load(Ordering::SeqCst);
        (v != u64::MAX).then_some(v)
    };
    // The total budget is end to end: a reply observed after it is not a
    // success, it's a late completion whose effect the caller didn't wait for.
    let on_time = |r: Reply| -> Reply {
        if sent_at.elapsed() > total {
            return Err(format!("{UNKNOWN}: it finished after its {}ms budget", total.as_millis()));
        }
        r
    };
    if let Ok(r) = rx.recv_timeout(start_by.saturating_sub(sent_at.elapsed())) {
        return (on_time(r), queued(&queued_ms));
    }
    // Not started yet (QUEUED → ABANDONED) or already given up by the work
    // itself (ABANDONED): either way it will never run.
    if state.compare_exchange(QUEUED, ABANDONED, Ordering::SeqCst, Ordering::SeqCst).is_ok()
        || state.load(Ordering::SeqCst) == ABANDONED
    {
        return (
            Err(format!("{EXPIRED}: the app's main thread didn't pick it up within {:.1}s (busy or frozen)",
                        start_by.as_secs_f64())),
            None,
        );
    }
    match rx.recv_timeout(total.saturating_sub(sent_at.elapsed())) {
        Ok(r) => (on_time(r), queued(&queued_ms)),
        Err(_) => (
            Err(format!("{UNKNOWN}: it started but didn't finish within {}s", total.as_secs())),
            queued(&queued_ms),
        ),
    }
}

/// Run `f` on the main thread with the webview + window; wait for its reply.
fn on_main(
    app: &AppHandle,
    req: Value,
    f: impl FnOnce(&WKWebView, &NSWindow, Value) -> Reply + Send + 'static,
) -> Reply {
    on_main_async(app, req, move |wk, req, tx| {
        let win = wk.window();
        let r = match win {
            Some(win) => f(wk, &win, req),
            None => Err("webview has no window".into()),
        };
        let _ = tx.send(r);
    })
}

/// Like `on_main`, for WebKit calls that reply through a completion block.
fn on_main_async(
    app: &AppHandle,
    req: Value,
    f: impl FnOnce(&WKWebView, Value, mpsc::Sender<Reply>) + Send + 'static,
) -> Reply {
    let wv = app.get_webview_window("main").ok_or("no main window")?;
    let (start_by, total) = deadlines(&req);
    let (reply, queued) = run_with_deadlines(
        move |job: Box<dyn FnOnce(usize) + Send>| {
            // Runs on the main thread; hands the webview pointer to the job.
            wv.with_webview(move |pw| job(pw.inner() as usize)).map_err(|e| e.to_string())
        },
        start_by,
        total,
        move |ptr: usize, tx| {
            let wk: &WKWebView = unsafe { &*(ptr as *const WKWebView) };
            f(wk, req, tx)
        },
    );
    LAST_QUEUED_MS.with(|c| c.set(queued));
    reply
}

/// CSS viewport point → window coordinates. The webview's top `inset` points
/// sit under the title bar (`innerHeight` is shorter than the view by that
/// band), so CSS y=0 is `inset` points below the view's top edge.
unsafe fn to_window(wk: &WKWebView, req: &Value) -> Result<NSPoint, String> {
    let vh = f(req, "vh");
    if vh <= 0.0 {
        return Err("missing vh (innerHeight)".into());
    }
    let inset = (wk.frame().size.height - vh).max(0.0);
    // WKWebView is flipped (y grows downward); convertPoint handles the flip.
    Ok(wk.convertPoint_toView(NSPoint::new(f(req, "x"), f(req, "y") + inset), None))
}

fn now() -> f64 {
    NSProcessInfo::processInfo().systemUptime()
}

unsafe fn mouse(win: &NSWindow, t: NSEventType, loc: NSPoint, clicks: isize) -> Result<(), String> {
    let ev = NSEvent::mouseEventWithType_location_modifierFlags_timestamp_windowNumber_context_eventNumber_clickCount_pressure(
        t, loc, NSEventModifierFlags::empty(), now(), win.windowNumber(), None, 0, clicks, 1.0,
    )
    .ok_or("NSEvent mouse: nil")?;
    win.sendEvent(&ev);
    Ok(())
}

/// A left click, or with `"button": "right"` a right click. The page must
/// handle the right click's `contextmenu`: where it doesn't, WebKit opens
/// its own menu, which holds the app until a person dismisses it.
unsafe fn click(wk: &WKWebView, win: &NSWindow, req: &Value) -> Reply {
    let loc = to_window(wk, req)?;
    let count = req["count"].as_i64().unwrap_or(1).clamp(1, 3) as isize;
    let (down, up) = match req["button"].as_str() {
        Some("right") => (NSEventType::RightMouseDown, NSEventType::RightMouseUp),
        _ => (NSEventType::LeftMouseDown, NSEventType::LeftMouseUp),
    };
    mouse(win, NSEventType::MouseMoved, loc, 0)?;
    for n in 1..=count {
        mouse(win, down, loc, n)?;
        mouse(win, up, loc, n)?;
    }
    Ok(json!({"window": [loc.x, loc.y]}))
}

unsafe fn hover(wk: &WKWebView, win: &NSWindow, req: &Value) -> Reply {
    // Observed: while the window isn't key (the app is in the background)
    // the page never sees pointer movement, whether the event goes through
    // the window or straight to the webview. Fail loudly rather than no-op.
    if !win.isKeyWindow() {
        return Err("the app is in the background, where the page doesn't see pointer movement; \
                    hover only works while the app window is frontmost".into());
    }
    let loc = to_window(wk, req)?;
    mouse(win, NSEventType::MouseMoved, loc, 0)?;
    Ok(json!({"window": [loc.x, loc.y]}))
}

unsafe fn scroll(wk: &WKWebView, win: &NSWindow, req: &Value) -> Reply {
    // NSEvent has no public scroll-wheel constructor; build a CGEvent and
    // wrap it. Its location is global (top-left origin), so convert from the
    // window's bottom-left Cocoa space via the primary screen's height.
    let loc = to_window(wk, req)?;
    let screen_pt = win.convertPointToScreen(loc);
    let mtm = MainThreadMarker::new().ok_or("not on main thread")?;
    let primary_h = NSScreen::screens(mtm).firstObject().map(|s| s.frame().size.height).ok_or("no screen")?;
    let cg = CGEvent::new_scroll_wheel_event2(
        None,
        CGScrollEventUnit::Pixel,
        2,
        -(f(req, "dy") as i32), // CSS: +dy scrolls content up (wheel moves down)
        -(f(req, "dx") as i32),
        0,
    )
    .ok_or("CGEvent scroll: nil")?;
    CGEvent::set_location(
        Some(&cg),
        objc2_core_foundation::CGPoint::new(screen_pt.x, primary_h - screen_pt.y),
    );
    let ev = NSEvent::eventWithCGEvent(&cg).ok_or("NSEvent from CGEvent: nil")?;
    win.sendEvent(&ev);
    Ok(json!({"window": [loc.x, loc.y]}))
}

unsafe fn key_event(win: &NSWindow, chars: &str, code: u16, mods: NSEventModifierFlags) -> Result<(), String> {
    let c = NSString::from_str(chars);
    for t in [NSEventType::KeyDown, NSEventType::KeyUp] {
        let ev = NSEvent::keyEventWithType_location_modifierFlags_timestamp_windowNumber_context_characters_charactersIgnoringModifiers_isARepeat_keyCode(
            t, NSPoint::new(0.0, 0.0), mods, now(), win.windowNumber(), None, &c, &c, false, code,
        )
        .ok_or("NSEvent key: nil")?;
        // Command shortcuts are menu key equivalents; offer them to the menu
        // first, as AppKit does for a real keypress.
        if t == NSEventType::KeyDown && mods.contains(NSEventModifierFlags::Command) {
            let mtm = MainThreadMarker::new().ok_or("not on main thread")?;
            if let Some(menu) = NSApplication::sharedApplication(mtm).mainMenu() {
                if menu.performKeyEquivalent(&ev) {
                    return Ok(());
                }
            }
        }
        win.sendEvent(&ev);
    }
    Ok(())
}

unsafe fn type_text(win: &NSWindow, text: &str) -> Reply {
    for ch in text.chars() {
        // Newlines go through `key Enter` so a scenario never sends by accident.
        if ch == '\n' || ch == '\r' {
            return Err("type: text contains a newline; use the key op for Enter".into());
        }
        key_event(win, &ch.to_string(), 0, NSEventModifierFlags::empty())?;
    }
    Ok(json!({"typed": text.chars().count()}))
}

unsafe fn key(win: &NSWindow, req: &Value) -> Reply {
    let name = req["key"].as_str().unwrap_or("");
    // (characters, macOS virtual key code)
    let (chars, code): (String, u16) = match name {
        "Enter" => ("\r".into(), 36),
        "Tab" => ("\t".into(), 48),
        "Escape" => ("\u{1b}".into(), 53),
        "Backspace" => ("\u{7f}".into(), 51),
        "ArrowLeft" => ("\u{f702}".into(), 123),
        "ArrowRight" => ("\u{f703}".into(), 124),
        "ArrowDown" => ("\u{f701}".into(), 125),
        "ArrowUp" => ("\u{f700}".into(), 126),
        s if s.chars().count() == 1 => (s.to_string(), 0),
        _ => return Err(format!("unknown key {name:?}")),
    };
    let mut mods = NSEventModifierFlags::empty();
    for m in req["mods"].as_array().into_iter().flatten().filter_map(|m| m.as_str()) {
        mods |= match m {
            "cmd" => NSEventModifierFlags::Command,
            "shift" => NSEventModifierFlags::Shift,
            "alt" => NSEventModifierFlags::Option,
            "ctrl" => NSEventModifierFlags::Control,
            _ => return Err(format!("unknown modifier {m:?}")),
        };
    }
    key_event(win, &chars, code, mods)?;
    Ok(json!({"key": name}))
}

unsafe fn window_state(wk: &WKWebView, win: &NSWindow) -> Value {
    let mtm = MainThreadMarker::new();
    let active = mtm.map(|m| NSApplication::sharedApplication(m).isActive());
    let fr = wk.frame();
    json!({"key": win.isKeyWindow(), "app_active": active,
           "view": [fr.size.width, fr.size.height]})
}

/// Runs one of the driver's FIXED scripts. `page_world`: the page's own JS
/// world (sees Tauri's IPC) — only the readiness check and the guard probe.
/// Everything else runs in WebKit's isolated client world, which hides the
/// page's globals; the read scripts there only query the DOM. No caller ever
/// supplies code: `args_json` is bound to `args` as a string.
unsafe fn eval(wk: &WKWebView, body: &str, args_json: &str, page_world: bool, tx: mpsc::Sender<Reply>) {
    // `body` is an async function body; its return value crosses back as one
    // JSON string so every result has a single, typed shape.
    let wrapped = format!("return JSON.stringify(await (async () => {{ {body} }})() ?? null);");
    let block = RcBlock::new(move |res: *mut AnyObject, err: *mut NSError| {
        let r = if !err.is_null() {
            let e = &*err;
            let detail = e
                .userInfo()
                .objectForKey(&NSString::from_str("WKJavaScriptExceptionMessage"))
                .map(|m| format!("{:?}", m))
                .unwrap_or_default();
            Err(format!("js: {} {}", e.localizedDescription(), detail))
        } else if res.is_null() {
            Ok(Value::Null)
        } else {
            let s: &NSString = &*(res as *const NSString);
            serde_json::from_str(&s.to_string()).map_err(|e| e.to_string())
        };
        let _ = tx.send(r);
    });
    let Some(mtm) = MainThreadMarker::new() else { return };
    // Arguments cross as one JSON string bound to `args` — data, never code.
    let key = NSString::from_str("args");
    let val = NSString::from_str(args_json);
    let val_obj: &AnyObject = val.as_ref();
    let args: Retained<NSDictionary<NSString, AnyObject>> = NSDictionary::from_slices(&[&*key], &[val_obj]);
    let world = if page_world {
        WKContentWorld::pageWorld(mtm)
    } else {
        WKContentWorld::defaultClientWorld(mtm)
    };
    wk.callAsyncJavaScript_arguments_inFrame_inContentWorld_completionHandler(
        &NSString::from_str(&wrapped),
        Some(&args),
        None,
        &world,
        Some(&block),
    );
}

unsafe fn snapshot(wk: &WKWebView, path: PathBuf, tx: mpsc::Sender<Reply>) {
    // WKWebView renders its own pixels: no Screen Recording grant, and the
    // image can only ever contain this app's page.
    let block = RcBlock::new(move |img: *mut NSImage, err: *mut NSError| {
        let r = (|| {
            if !err.is_null() {
                return Err((*err).localizedDescription().to_string());
            }
            let img = img.as_ref().ok_or("snapshot: nil image")?;
            let tiff = img.TIFFRepresentation().ok_or("snapshot: no TIFF")?;
            let rep = NSBitmapImageRep::imageRepWithData(&tiff).ok_or("snapshot: no bitmap")?;
            let png = rep
                .representationUsingType_properties(NSBitmapImageFileType::PNG, &NSDictionary::new())
                .ok_or("snapshot: PNG encode failed")?;
            // create_new + O_NOFOLLOW: never overwrite, never follow a symlink.
            let mut f = std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .custom_flags(libc::O_NOFOLLOW)
                .open(&path)
                .map_err(|e| format!("snapshot: {}: {e}", path.display()))?;
            f.write_all(&png.to_vec()).map_err(|e| e.to_string())?;
            Ok(json!({"path": path}))
        })();
        let _ = tx.send(r);
    });
    wk.takeSnapshotWithConfiguration_completionHandler(None, &block);
}

#[cfg(test)]
mod tests {
    use super::*;
    use tauri::ipc::{CallbackFn, InvokeBody};
    use tauri::test::{get_ipc_response, mock_builder, mock_context, noop_assets, MockRuntime, INVOKE_KEY};
    use tauri::webview::InvokeRequest;

    // Stand-ins named like a real write command and a real read command.
    #[tauri::command]
    fn update_config() -> String {
        "wrote".into()
    }
    #[tauri::command]
    fn get_config() -> String {
        "read".into()
    }

    fn webview(g: Option<Arc<Guard>>) -> (tauri::App<MockRuntime>, tauri::WebviewWindow<MockRuntime>) {
        let app = mock_builder()
            .invoke_handler(guard_with(move || g.clone(), tauri::generate_handler![update_config, get_config]))
            .build(mock_context(noop_assets()))
            .expect("mock app");
        let w = tauri::WebviewWindowBuilder::new(&app, "main", Default::default()).build().expect("webview");
        (app, w)
    }

    /// Goes through Tauri's real IPC dispatch, exactly like a page `invoke`.
    fn call(w: &tauri::WebviewWindow<MockRuntime>, cmd: &str) -> Result<String, String> {
        get_ipc_response(
            w,
            InvokeRequest {
                cmd: cmd.into(),
                callback: CallbackFn(0),
                error: CallbackFn(1),
                url: "tauri://localhost".parse().unwrap(),
                body: InvokeBody::default(),
                headers: Default::default(),
                invoke_key: INVOKE_KEY.to_string(),
            },
        )
        .map(|b| b.deserialize::<String>().unwrap())
        .map_err(|e| e.as_str().map(String::from).unwrap_or_else(|| e.to_string()))
    }

    fn armed(allow: Vec<Class>) -> Arc<Guard> {
        let g = Arc::new(Guard::new(allow));
        g.arm();
        g
    }

    #[test]
    fn armed_guard_rejects_a_write_at_dispatch() {
        let g = armed(vec![]);
        let (_app, w) = webview(Some(g.clone()));
        let err = call(&w, "update_config").expect_err("write must be rejected");
        assert!(err.starts_with(DENIED), "{err}");
        assert_eq!(call(&w, "get_config").as_deref(), Ok("read"));
        assert_eq!(g.take_denied(), vec![json!({"cmd": "update_config", "class": "settings"})]);
    }

    #[test]
    fn allowed_class_passes() {
        let (_app, w) = webview(Some(armed(vec![Class::Settings])));
        assert_eq!(call(&w, "update_config").as_deref(), Ok("wrote"));
    }

    #[test]
    fn probe_and_unknown_commands_are_denied_even_with_every_class_allowed() {
        let all = vec![Class::Chat, Class::Files, Class::Settings, Class::Destructive, Class::External];
        let (_app, w) = webview(Some(armed(all)));
        assert!(call(&w, GUARD_PROBE).unwrap_err().starts_with(DENIED));
        assert!(call(&w, "some_future_command").unwrap_err().starts_with(DENIED));
    }

    #[test]
    fn unarmed_guard_and_no_session_pass_everything() {
        let (_a1, w1) = webview(Some(Arc::new(Guard::new(vec![]))));
        assert_eq!(call(&w1, "update_config").as_deref(), Ok("wrote"));
        let (_a2, w2) = webview(None);
        assert_eq!(call(&w2, "update_config").as_deref(), Ok("wrote"));
        // Without the guard the probe reaches dispatch and is simply unknown:
        // the harness must treat that as "guard missing" and refuse to run.
        assert!(!call(&w2, GUARD_PROBE).unwrap_err().starts_with(DENIED));
    }

    #[test]
    fn every_registered_command_is_classified() {
        let lib = include_str!("lib.rs");
        let start = lib.find("tauri::generate_handler![").expect("handler list") + "tauri::generate_handler![".len();
        let body = &lib[start..start + lib[start..].find(']').unwrap()];
        let cmds: Vec<&str> = body
            .lines()
            .map(|l| l.split("//").next().unwrap().trim().trim_end_matches(','))
            .filter(|l| !l.is_empty())
            // A path registration (`read_cmds::list_jobs`) is invoked, and
            // guarded, under its last segment.
            .map(|l| l.rsplit("::").next().unwrap())
            .collect();
        assert!(cmds.len() > 50, "parsed too few commands: {cmds:?}");
        let missing: Vec<_> = cmds.iter().filter(|c| class_of(c).is_none()).collect();
        assert!(missing.is_empty(), "classify these in ui_driver::class_of: {missing:?}");
    }

    #[test]
    fn opening_a_link_goes_through_for_the_person_and_needs_external_for_the_harness() {
        // The app's REAL generated context, so the call passes the same
        // build-time permissions (capabilities/default.json: opener:default)
        // as production before reaching the plugin registered as "opener".
        let opener = |external: bool, inputs: Arc<Inputs>| {
            let inner = tauri::plugin::Builder::<MockRuntime, ()>::new("opener")
                .invoke_handler(|invoke| {
                    invoke.resolver.resolve("opened");
                    true
                })
                .build();
            let app = mock_builder()
                .plugin(Attributed { inner, external, inputs })
                .build(tauri::generate_context!(test = true))
                .expect("mock app");
            let w = tauri::WebviewWindowBuilder::new(&app, "main", Default::default()).build().expect("webview");
            (app, w)
        };
        let harness = Arc::new(Inputs::default());
        let (_a1, w1) = opener(false, harness.clone());
        let err = call(&w1, "plugin:opener|open_url").expect_err("the harness's needs external");
        assert!(err.starts_with(DENIED) && err.contains("plugin:opener|open_url"), "{err}");
        harness.person(); // the person clicked the link
        assert_eq!(call(&w1, "plugin:opener|open_url").as_deref(), Ok("opened"));
        let (_a2, w2) = opener(true, Arc::new(Inputs::default()));
        assert_eq!(call(&w2, "plugin:opener|open_url").as_deref(), Ok("opened"));
    }

    #[test]
    fn the_persons_own_actions_pass_the_guard_but_never_the_probe() {
        let inputs = Arc::new(Inputs::default());
        let g = Arc::new(Guard::with(vec![], inputs.clone()));
        g.arm();
        assert!(g.check("reset_basevault").is_some(), "no input yet: the harness's, guarded");
        inputs.person();
        for cmd in ["reset_basevault", "update_config", "chatbot_delete_conversation", "some_future_command"] {
            assert_eq!(g.check(cmd), None, "{cmd}: the person's own action");
        }
        assert!(g.check(GUARD_PROBE).is_some());
        inputs.harness(); // a harness step came after
        assert!(g.check("update_config").is_some());
        assert_eq!(g.take_denied().len(), 3);
    }

    #[test]
    fn an_update_config_patch_is_classed_by_its_keys() {
        assert_eq!(update_config_class(&json!({"vault_files": ["a.md", "b.md"]})), Class::Files);
        assert_eq!(update_config_class(&json!({"import_dir": "/somewhere"})), Class::Files);
        // Any other key makes it a settings write, even beside the inputs.
        assert_eq!(update_config_class(&json!({"vault_files": ["a.md"], "mode": "tee"})), Class::Settings);
        assert_eq!(update_config_class(&json!({"mode": "tee"})), Class::Settings);
        assert_eq!(update_config_class(&json!({})), Class::Settings);
        assert_eq!(update_config_class(&Value::Null), Class::Settings);
        let g = Guard::with(vec![Class::Files], Arc::new(Inputs::default()));
        g.arm();
        assert_eq!(g.check_call("update_config", &json!({"patch": {"vault_files": ["b.md"]}})), None);
        assert!(g.check_call("update_config", &json!({"patch": {"vault_files": [], "mode": "local"}})).unwrap().contains("settings"));
    }

    #[test]
    fn ordinary_deletes_class_with_what_they_act_on_and_wipes_stay_destructive() {
        assert_eq!(class_of("chatbot_delete_conversation"), Some(Class::Chat));
        assert_eq!(class_of("delete_ingested_file"), Some(Class::Files));
        assert_eq!(class_of("delete_run"), Some(Class::Files));
        for wipe in ["reset_basevault", "wipe_llm_cache", "delete_mlx_model", "bust_llm_cache_entry"] {
            assert_eq!(class_of(wipe), Some(Class::Destructive), "{wipe}");
        }
        assert_eq!(class_of("download_and_install_update"), Some(Class::External));
    }

    #[test]
    fn a_picker_command_is_the_persons_only_whatever_is_allowed() {
        assert!(Class::parse("person-only").is_none(), "no --allow grants it");
        for cmd in ["pick_export_dir", "pick_inputs"] {
            let all = vec![Class::Chat, Class::Files, Class::Settings, Class::Destructive, Class::External];
            let inputs = Arc::new(Inputs::default());
            let g = Guard::with(all, inputs.clone());
            g.arm();
            assert_eq!(class_of(cmd), Some(Class::PersonOnly), "{cmd}");
            let err = g.check(cmd).expect("the harness's: denied");
            assert!(err.contains("only a person can answer") && err.contains("use `drop`"), "{err}");
            assert_eq!(g.take_denied(), vec![json!({"cmd": cmd, "class": "person-only"})]);
            inputs.person();
            assert_eq!(g.check(cmd), None, "{cmd}");
        }
    }

    #[test]
    fn page_reads_are_a_fixed_set_with_no_code_input() {
        for k in ["find", "inspect", "text", "texts", "count", "attrs", "viewport"] {
            let js = read_script(k).unwrap();
            assert!(js.contains("JSON.parse(args)"), "{k} must take data-only args");
            for forbidden in ["__TAURI", "invoke", ".click(", "dispatchEvent", "scrollIntoView", "focus("] {
                assert!(!js.contains(forbidden), "{k} read script contains {forbidden}");
            }
        }
        assert!(read_script("eval").is_none());
    }

    // ── deadlines ────────────────────────────────────────────────────
    use std::sync::atomic::AtomicBool as Flag;

    fn executor(delay: Duration) -> impl FnOnce(Box<dyn FnOnce(()) + Send>) -> Result<(), String> {
        move |job| {
            std::thread::spawn(move || {
                std::thread::sleep(delay);
                job(())
            });
            Ok(())
        }
    }

    #[test]
    fn work_that_starts_in_time_replies() {
        let (r, queued) = run_with_deadlines(executor(Duration::ZERO), Duration::from_secs(2),
                                             Duration::from_secs(2), |_, tx| { let _ = tx.send(Ok(json!(1))); });
        assert_eq!(r, Ok(json!(1)));
        assert!(queued.is_some());
    }

    #[test]
    fn work_that_misses_its_start_deadline_never_runs() {
        let ran = Arc::new(Flag::new(false));
        let r2 = ran.clone();
        let (r, _) = run_with_deadlines(executor(Duration::from_millis(300)), Duration::from_millis(100),
                                        Duration::from_secs(2), move |_, tx| {
                                            r2.store(true, Ordering::SeqCst);
                                            let _ = tx.send(Ok(json!(1)));
                                        });
        assert!(r.unwrap_err().starts_with(EXPIRED));
        std::thread::sleep(Duration::from_millis(500)); // the main thread frees up later...
        assert!(!ran.load(Ordering::SeqCst), "expired input ran after the harness gave up on it");
    }

    #[test]
    fn work_reaching_the_main_thread_late_never_runs_even_before_the_waiter_looks() {
        // The post itself is slow (the main thread picks the work up 50 ms
        // late, before the waiter has even started waiting).
        let ran = Arc::new(Flag::new(false));
        let r2 = ran.clone();
        let (r, _) = run_with_deadlines(
            |job: Box<dyn FnOnce(()) + Send>| {
                std::thread::sleep(Duration::from_millis(50));
                job(());
                Ok(())
            },
            Duration::from_millis(5),
            Duration::from_secs(1),
            move |_, tx| {
                r2.store(true, Ordering::SeqCst);
                let _ = tx.send(Ok(json!(1)));
            },
        );
        assert!(r.unwrap_err().starts_with(EXPIRED));
        assert!(!ran.load(Ordering::SeqCst), "work started after its deadline");
    }

    #[test]
    fn a_reply_after_the_total_budget_is_not_a_success() {
        // Started on time, but the reply only lands after the 10 ms budget
        // (the waiter itself was late to look).
        let (r, _) = run_with_deadlines(
            |job: Box<dyn FnOnce(()) + Send>| {
                job(());
                std::thread::sleep(Duration::from_millis(50));
                Ok(())
            },
            Duration::from_millis(10),
            Duration::from_millis(10),
            |_, tx| { let _ = tx.send(Ok(json!(1))); },
        );
        assert!(r.unwrap_err().starts_with(UNKNOWN));
    }

    #[test]
    fn work_that_started_but_overran_has_an_unknown_outcome() {
        let (r, queued) = run_with_deadlines(executor(Duration::ZERO), Duration::from_millis(100),
                                             Duration::from_millis(200), |_, tx| {
                                                 std::thread::sleep(Duration::from_millis(400));
                                                 let _ = tx.send(Ok(json!(1)));
                                             });
        assert!(r.unwrap_err().starts_with(UNKNOWN));
        assert!(queued.is_some());
    }

    #[test]
    fn shot_names_cannot_escape_the_directory() {
        let s = Session { token: "t".into(), shots: PathBuf::from("/x/shots"), guard: Arc::new(Guard::new(vec![])) };
        assert_eq!(shot_path(&s, "final").unwrap(), PathBuf::from("/x/shots/final.png"));
        for bad in ["../up", "a/b", "", ".hidden", "/abs", "x y"] {
            assert!(shot_path(&s, bad).is_err(), "{bad:?} accepted");
        }
    }

    // ── scripted dialogs ──

    #[tauri::command]
    fn reset_basevault() -> String {
        "wiped".into()
    }

    /// An app with the scripted dialog plugin (around the REAL dialog plugin,
    /// or `inner`) and the armed guard, built from the app's real generated
    /// context so calls pass the same capabilities as production.
    fn dialog_app<P: tauri::plugin::Plugin<MockRuntime> + 'static>(
        inner: P,
        inputs: Arc<Inputs>,
        g: Arc<Guard>,
    ) -> (tauri::App<MockRuntime>, tauri::WebviewWindow<MockRuntime>, Arc<Dialogs>) {
        let d = Arc::new(Dialogs::default());
        let app = mock_builder()
            .plugin(ScriptedDialogs { inner, dialogs: d.clone(), inputs })
            .invoke_handler(guard_with(move || Some(g.clone()), tauri::generate_handler![reset_basevault]))
            .build(tauri::generate_context!(test = true))
            .expect("mock app");
        let w = tauri::WebviewWindowBuilder::new(&app, "main", Default::default()).build().expect("webview");
        (app, w, d)
    }

    /// Harness-owned: no input from the person.
    fn real_dialogs(g: Arc<Guard>) -> (tauri::App<MockRuntime>, tauri::WebviewWindow<MockRuntime>, Arc<Dialogs>) {
        dialog_app(tauri_plugin_dialog::init(), Arc::new(Inputs::default()), g)
    }

    fn call_json(w: &tauri::WebviewWindow<MockRuntime>, cmd: &str, body: Value) -> Result<Value, String> {
        get_ipc_response(
            w,
            InvokeRequest {
                cmd: cmd.into(),
                callback: CallbackFn(0),
                error: CallbackFn(1),
                url: "tauri://localhost".parse().unwrap(),
                body: InvokeBody::Json(body),
                headers: Default::default(),
                invoke_key: INVOKE_KEY.to_string(),
            },
        )
        .map(|b| b.deserialize::<Value>().unwrap())
        .map_err(|e| e.as_str().map(String::from).unwrap_or_else(|| e.to_string()))
    }

    /// What the page sends for `confirm("…", { title })`.
    fn confirm(w: &tauri::WebviewWindow<MockRuntime>, cmd: &str) -> Result<Value, String> {
        let body = json!({"title": "Remove all data?", "message": "Remove ALL BaseVault data?"});
        call_json(w, &format!("plugin:dialog|{cmd}"), body)
    }

    #[test]
    fn a_scripted_answer_answers_the_next_dialog_once_and_is_recorded() {
        let (_app, w, d) = real_dialogs(armed(vec![]));
        d.arm(&script(true, Some("Remove all")));
        assert_eq!(confirm(&w, "confirm"), Ok(json!(true)));
        let t = drain(&d, None);
        assert_eq!(t["pending"], Value::Null);
        assert_eq!(
            t["shown"],
            json!([{"kind": "confirm", "title": "Remove all data?", "message": "Remove ALL BaseVault data?",
                    "origin": null, "answer": "accept", "answer_id": "a1"}])
        );
        // Used up: the next dialog has no answer.
        assert_eq!(confirm(&w, "confirm"), Ok(json!(false)));
    }

    #[test]
    fn decline_answers_false_without_an_error() {
        let (_app, w, d) = real_dialogs(armed(vec![]));
        d.arm(&script(false, None));
        assert_eq!(confirm(&w, "ask"), Ok(json!(false)));
        let rec = &drain(&d, None)["shown"][0];
        assert_eq!((rec["kind"].as_str(), rec["answer"].as_str()), (Some("ask"), Some("decline")));
        assert!(rec.get("error").is_none(), "{rec}");
    }

    #[test]
    fn an_unscripted_dialog_is_declined_at_once_and_recorded_as_an_error() {
        // Even with every class allowed: nothing is accepted unless scripted.
        let all = vec![Class::Chat, Class::Files, Class::Settings, Class::Destructive, Class::External];
        let (_app, w, d) = real_dialogs(armed(all));
        for cmd in ["confirm", "ask"] {
            assert_eq!(confirm(&w, cmd), Ok(json!(false)));
        }
        let shown = drain(&d, None)["shown"].clone();
        assert_eq!(shown.as_array().unwrap().len(), 2);
        for rec in shown.as_array().unwrap() {
            assert_eq!(rec["answer"], "decline");
            assert!(rec["error"].as_str().unwrap().contains("no answer was scripted"), "{rec}");
        }
    }

    #[test]
    fn a_dialog_the_live_answer_doesnt_expect_is_declined_and_spends_it() {
        let (_app, w, d) = real_dialogs(armed(vec![]));
        d.arm(&script(true, Some("Reset models")));
        assert_eq!(confirm(&w, "confirm"), Ok(json!(false)));
        let t = drain(&d, None);
        assert_eq!(t["pending"], Value::Null, "spent: nothing left to accept a later dialog");
        assert_eq!(t["shown"][0]["answer_id"], "a1");
        assert!(t["shown"][0]["error"].as_str().unwrap().contains("Reset models"));
    }

    #[test]
    fn a_message_dialog_reports_the_button_pressed() {
        let (_app, w, d) = real_dialogs(armed(vec![]));
        d.arm(&script(true, None));
        assert_eq!(call_json(&w, "plugin:dialog|message", json!({"message": "Export had errors"})), Ok(json!("Ok")));
        assert_eq!(drain(&d, None)["shown"][0]["kind"], "message");
    }

    /// Reads what the harness would, then acknowledges it, like the harness
    /// does; `seq` is left out so records compare by content.
    fn drain(d: &Dialogs, clear: Option<&str>) -> Value {
        let mut v = d.take(clear, 0);
        let last = v["shown"].as_array().unwrap().iter().filter_map(|r| r["seq"].as_u64()).max().unwrap_or(0);
        d.take(None, last);
        for r in v["shown"].as_array_mut().unwrap() {
            r.as_object_mut().unwrap().remove("seq");
        }
        v
    }

    #[test]
    fn a_native_drag_from_finder_is_the_persons_input() {
        use tauri::{DragDropEvent, PhysicalPosition};
        let at = PhysicalPosition::new(1.0, 1.0);
        assert!(drag_brings_files(&DragDropEvent::Enter { paths: vec!["/x.md".into()], position: at }));
        assert!(drag_brings_files(&DragDropEvent::Drop { paths: vec!["/x.md".into()], position: at }));
        assert!(!drag_brings_files(&DragDropEvent::Over { position: at }));
        assert!(!drag_brings_files(&DragDropEvent::Leave));
        assert!(!is_native_drop(&tauri::RunEvent::Ready));
    }

    #[test]
    fn an_earlier_inputs_dialog_spends_a_later_answer_it_doesnt_match() {
        // A ran without an answer and its handler is slow; B arms an accept
        // naming its dialog; A's (different) dialog arrives first.
        let d = Dialogs::default();
        d.input_runs(None); // A
        let b = DialogScript { id: "b".into(), ..script(true, Some("Wipe LLM prompt cache?")) };
        d.input_runs(Some(&b));
        d.arm(&b);
        assert!(!d.answer("confirm", "Remove all data?", "", None));
        // B's own dialog then finds no answer: declined, a second failure.
        assert!(!d.answer("confirm", "Wipe LLM prompt cache?", "", None));
        let recs = drain(&d, None)["shown"].clone();
        assert!(recs[0]["error"].as_str().unwrap().contains("expected a dialog containing"), "{recs}");
        assert!(recs[1]["error"].as_str().unwrap().contains("no answer was scripted"), "{recs}");
    }

    #[test]
    fn a_tagged_dialog_from_another_control_never_takes_the_answer_even_with_the_same_text() {
        // The review's case: A (a click on Remove all data, no answer) has a
        // slow handler; B clicks Wipe cache with an accept whose `expect`
        // A's dialog also contains; A's dialog arrives first; B opens none.
        let d = Dialogs::default();
        d.input_runs(None); // A
        let b = DialogScript {
            id: "b".into(),
            origin: Some("wipe-cache-button".into()),
            ..script(true, Some("data"))
        };
        d.input_runs(Some(&b));
        d.arm(&b);
        assert!(!d.answer("confirm", "Remove all data?", "Remove ALL BaseVault data?", Some("remove-all-data")));
        let rec = &drain(&d, None)["shown"][0];
        assert_eq!(rec["answer_id"], "b", "B's answer is spent on it, as a failure: B's step can't pass");
        assert!(rec["error"].as_str().unwrap().contains("was for a dialog from \"wipe-cache-button\""), "{rec}");
        // The dialog B's click really opens is accepted.
        d.arm(&b);
        assert!(d.answer("confirm", "Wipe LLM prompt cache?", "5 entries of data", Some("wipe-cache-button")));
    }

    #[test]
    fn a_tagged_answer_never_takes_an_untagged_dialog() {
        let d = Dialogs::default();
        d.arm(&DialogScript { origin: Some("wipe-cache-button".into()), ..script(true, Some("Export")) });
        assert!(!d.answer("message", "", "Export had errors", None));
        assert!(drain(&d, None)["shown"][0]["error"].as_str().unwrap().contains("doesn't name"));
    }

    #[test]
    fn the_page_tags_the_dialog_and_the_answer_must_match_it() {
        let (_app, w, d) = real_dialogs(armed(vec![]));
        d.arm(&DialogScript { origin: Some("remove-all-data".into()), ..script(true, Some("Remove all")) });
        let body = json!({"title": "Remove all data?", "message": "Remove ALL BaseVault data?", "origin": "remove-all-data"});
        assert_eq!(call_json(&w, "plugin:dialog|confirm", body), Ok(json!(true)));
        assert_eq!(drain(&d, None)["shown"][0]["origin"], "remove-all-data");
    }

    #[test]
    fn records_stay_until_acknowledged_so_a_lost_reply_loses_nothing() {
        let d = Dialogs::default();
        assert!(!d.answer("confirm", "Remove all data?", "", None)); // unscripted: a failure record
        let first = d.take(None, 0);
        let again = d.take(None, 0); // the first reply was lost: the same record comes back
        assert_eq!(first["shown"], again["shown"]);
        let seq = again["shown"][0]["seq"].as_u64().unwrap();
        assert_eq!(d.take(None, seq)["shown"], json!([]), "acknowledged: gone");
        let g = Guard::with(vec![], Arc::new(Inputs::default()));
        g.arm();
        g.check("reset_basevault");
        assert_eq!(g.denied_since(0), g.denied_since(0));
        let seq = g.denied_since(0)[0]["seq"].as_u64().unwrap();
        assert!(g.denied_since(seq).is_empty());
    }

    fn script(accept: bool, expect: Option<&str>) -> DialogScript {
        DialogScript { id: "a1".into(), accept, expect: expect.map(String::from), origin: None, wait: Duration::from_secs(10) }
    }

    #[test]
    fn an_answer_expires_unused_and_then_answers_nothing() {
        let d = Dialogs::default();
        d.arm(&DialogScript { wait: Duration::from_millis(1), ..script(true, Some("Remove all")) });
        std::thread::sleep(Duration::from_millis(5));
        assert!(!d.answer("confirm", "Remove all data?", "Remove ALL BaseVault data?", None), "expired: declined");
        let shown = drain(&d, None)["shown"].clone();
        assert_eq!(shown[0]["kind"], "unused");
        assert!(shown[0]["error"].as_str().unwrap().contains("no dialog opened within"), "{shown}");
        assert!(shown[1]["error"].as_str().unwrap().contains("no answer was scripted"), "{shown}");
    }

    #[test]
    fn clear_spends_only_its_own_answer_and_a_newer_answer_spends_the_old_one() {
        let d = Dialogs::default();
        d.arm(&script(true, None));
        assert_eq!(drain(&d, None)["pending"], json!("a1"));
        assert_eq!(drain(&d, Some("b2"))["pending"], json!("a1"), "another client's clear leaves it");
        d.arm(&DialogScript { id: "b2".into(), ..script(false, None) });
        let t = drain(&d, Some("b2"));
        assert_eq!(t["pending"], Value::Null);
        let recs = t["shown"].as_array().unwrap();
        assert_eq!((recs[0]["answer_id"].as_str(), recs[1]["answer_id"].as_str()), (Some("a1"), Some("b2")));
        assert!(recs[0]["error"].as_str().unwrap().contains("another input brought its own answer"));
        assert!(recs[1]["error"].as_str().unwrap().contains("stopped waiting"));
    }

    #[test]
    fn another_input_running_first_spends_the_answer_so_its_dialog_cant_use_it() {
        let d = Dialogs::default();
        d.arm(&script(true, Some("Remove all"))); // input A ran with its answer
        d.input_runs(None); // input B, carrying none, runs before A's dialog
        assert!(!d.answer("confirm", "Remove all data?", "Remove ALL BaseVault data?", None), "B's dialog: declined");
        let recs = drain(&d, None)["shown"].clone();
        assert!(recs[0]["error"].as_str().unwrap().contains("another input ran before its dialog"), "{recs}");
        assert_eq!(recs[1]["answer_id"], Value::Null);
        assert!(recs[1]["error"].as_str().unwrap().contains("no answer was scripted"), "{recs}");
        // A retry of the same input (same id) keeps its answer.
        d.arm(&script(true, None));
        d.input_runs(Some(&script(true, None)));
        assert_eq!(drain(&d, None)["pending"], json!("a1"));
    }

    #[test]
    fn a_dialog_answer_rides_only_on_a_well_formed_input_request() {
        assert_eq!(DialogScript::from_req(&json!({"op": "click"})), Ok(None));
        let ok = json!({"op": "click", "dialog": {"id": "a1", "accept": true, "expect": "Reset", "origin": "r",
                                                  "wait_ms": 10000}});
        assert_eq!(DialogScript::from_req(&ok), Ok(Some(DialogScript { origin: Some("r".into()), ..script(true, Some("Reset")) })));
        let decline = json!({"op": "key", "dialog": {"id": "a1", "accept": false, "wait_ms": 10000}});
        assert!(DialogScript::from_req(&decline).unwrap().is_some(), "a decline needs neither");
        // A fully tagged accept is still refused on anything but a click.
        for op in ["key", "type", "drop", "hover", "scroll"] {
            let req = json!({"op": op, "dialog": {"id": "a1", "accept": true, "expect": "Reset", "origin": "r",
                                                  "wait_ms": 10000}});
            assert!(DialogScript::from_req(&req).unwrap_err().contains("only on a click"), "{op}");
        }
        for bad in [json!({"id": "a1", "accept": "yes", "wait_ms": 1}), json!({"id": "a1", "accept": true}),
                    json!({"accept": true, "wait_ms": 1}), json!({"id": "a1", "accept": true, "wait_ms": 0}),
                    json!({"id": "a1", "accept": true, "wait_ms": 600000}),
                    json!({"id": "a1", "accept": true, "wait_ms": 1000}), // an accept without `expect`
                    json!({"id": "a1", "accept": true, "expect": "x", "wait_ms": 1000})] { // nor `origin`
            assert!(DialogScript::from_req(&json!({"op": "click", "dialog": bad})).is_err(), "{bad}");
        }
        // The process-wide answers with_answer arms; no other test uses them.
        assert!(with_answer(&Some(script(true, None)), || Err("covered".into())).is_err());
        assert_eq!(drain(&dialogs(), None)["pending"], Value::Null, "a failed input arms nothing");
        assert!(with_answer(&Some(script(true, None)), || Ok(json!({}))).is_ok());
        assert_eq!(drain(&dialogs(), None)["pending"], json!("a1"));
        assert!(with_answer(&None, || Ok(json!({}))).is_ok());
        assert_eq!(drain(&dialogs(), None)["pending"], Value::Null, "an unrelated input spent it");
    }

    #[test]
    fn accepting_does_not_get_past_the_write_guard() {
        // Remove all data: the accepted confirm is followed by a destructive
        // command, which a session without `destructive` still denies.
        let g = armed(vec![]);
        let (_app, w, d) = real_dialogs(g.clone());
        d.arm(&script(true, None));
        assert_eq!(confirm(&w, "confirm"), Ok(json!(true)));
        let err = call(&w, "reset_basevault").expect_err("destructive write must be rejected");
        assert!(err.starts_with(DENIED), "{err}");
        assert_eq!(g.take_denied(), vec![json!({"cmd": "reset_basevault", "class": "destructive"})]);
    }

    #[test]
    fn the_wrapper_keeps_the_script_that_routes_alert_and_confirm_through_the_plugin() {
        use tauri::plugin::Plugin;
        let w = ScriptedDialogs {
            inner: tauri_plugin_dialog::init::<MockRuntime>(),
            dialogs: Arc::new(Dialogs::default()),
            inputs: Arc::new(Inputs::default()),
        };
        let script = w.initialization_script().expect("init script");
        assert!(script.contains("window.alert") && script.contains("plugin:dialog|confirm"), "{script}");
    }

    /// The plugin as the real one answers: "real <command>".
    fn real_plugin() -> tauri::plugin::TauriPlugin<MockRuntime> {
        tauri::plugin::Builder::<MockRuntime, ()>::new("dialog")
            .invoke_handler(|invoke| {
                let cmd = invoke.message.command().to_string();
                invoke.resolver.resolve(format!("real {cmd}"));
                true
            })
            .build()
    }

    #[test]
    fn a_file_picker_the_harness_drove_never_opens_and_the_persons_does() {
        let inputs = Arc::new(Inputs::default());
        let all = vec![Class::Chat, Class::Files, Class::Settings, Class::Destructive, Class::External];
        let (_app, w, _) = dialog_app(real_plugin(), inputs.clone(), armed(all));
        inputs.harness();
        let err = call_json(&w, "plugin:dialog|open", json!({"options": {}})).expect_err("even with every class");
        assert!(err.starts_with(DENIED) && err.contains("use `drop`"), "{err}");
        inputs.person(); // the person clicked Add File
        assert_eq!(call_json(&w, "plugin:dialog|open", json!({"options": {}})), Ok(json!("real open")));
        assert_eq!(call_json(&w, "plugin:dialog|save", json!({"options": {}})), Ok(json!("real save")));
    }

    #[test]
    fn a_confirm_the_person_raised_is_the_real_dialog_and_is_recorded() {
        let inputs = Arc::new(Inputs::default());
        let (_app, w, d) = dialog_app(real_plugin(), inputs.clone(), armed(vec![]));
        inputs.person();
        assert_eq!(confirm(&w, "confirm"), Ok(json!("real confirm")));
        let rec = &drain(&d, None)["shown"][0];
        assert_eq!((rec["answer"].as_str(), rec.get("error")), (Some("person"), None));
        inputs.harness(); // the same click by a harness step: scripted rules
        assert_eq!(confirm(&w, "confirm"), Ok(json!(false)));
        assert!(drain(&d, None)["shown"][0]["error"].as_str().unwrap().contains("no answer was scripted"));
    }
}
