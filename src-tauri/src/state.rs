use crate::*;

#[derive(Default)]
pub(crate) struct AppState {
    pub(crate) output: Mutex<Option<String>>,
    /// At most one pipeline subprocess per mode is active at a time (so
    /// Local + TEE + Test can run side-by-side for observability, but two
    /// runs in the same mode fight over resources — Ollama slot, rate
    /// limits, etc.). Keyed by run_id so pause_run / cancel_run can look
    /// up directly.
    pub(crate) active_runs: Arc<Mutex<std::collections::HashMap<String, ActiveRun>>>,
    /// The persistent engine host's I/O handle. The host is spawned
    /// ONCE per app session and NEVER killed by the shell (#1177): it
    /// hosts every pipeline job alongside chat on one resident model,
    /// so every state change — chat Stop, corpus rebind, conversation
    /// switch — is an in-process frame on the kept-open stdin, not a
    /// process operation. `chatbot` writes one newline-framed request
    /// here per turn; a single long-lived reader thread drains stdout
    /// for the process's whole lifetime. Cleared only on an unexpected
    /// process death (then transparently re-spawned on the next
    /// message).
    pub(crate) engine_host: Arc<Mutex<Option<EngineHost>>>,
    /// Serialises "is there a live host? no → spawn one". Distinct from
    /// `engine_host`, which is only held long enough to read or store the
    /// handle — a spawn takes far too long to hold that lock across, and
    /// every writer of it (including the reader thread) would block.
    ///
    /// Without this, two callers that both observe "no live host" both
    /// spawn, and the second overwrites the first's handle — leaving an
    /// orphaned Python host holding a loaded model. Startup is exactly
    /// when that happens: the startup auto-resume pass submits a job from
    /// its own thread at the same moment the frontend fires
    /// `prewarm_local_chat`.
    ///
    /// LOCK ORDER: acquire this BEFORE `engine_host`, never the reverse.
    pub(crate) engine_host_spawn: Arc<Mutex<()>>,
    /// The `turn_id` of the chat turn currently streaming, if any (one
    /// at a time by UX contract — Send becomes Stop while streaming).
    /// Set when the `chatbot` command writes a turn frame; cleared by
    /// the reader thread on that turn's `chatbot_done`/`chatbot_error`,
    /// or taken by `send_chat_cancel` (the in-process Stop). Replaces
    /// the process-level inflight token the #457 SIGKILL path used —
    /// Stop still actually terminates generation, but via the turn's
    /// cooperative CancelToken inside the host (the kernel
    /// CancellationManager aborts the live TEE stream / mlx
    /// generation), never by killing the shared job host.
    pub(crate) chatbot_active_turn: Arc<Mutex<Option<u64>>>,
    /// The run_id the user explicitly picked in the chat run selector
    /// (#507), or `None` for "use the most-recent-non-empty default".
    /// Changing it sends the host a `rebind` frame bound to the new
    /// source (in place — the warm model + cache survive). A selection
    /// that goes stale (run deleted, store emptied, OR aged out of the
    /// top-10 active list the dropdown renders) silently degrades to
    /// the default at resolve time — `resolve_chatbot_binding` anchors
    /// on the same list `chatbot_list_runs` returns, so the UI's bound
    /// highlight always matches the real binding.
    pub(crate) chatbot_selected_run: Arc<Mutex<Option<String>>>,
    /// The source a conversation was reopened on when that source was
    /// never picked by hand. It is the default (not a pick) until
    /// consolidation writes the vault's pages; from then on the vault is.
    pub(crate) chatbot_reopened_run: Arc<Mutex<Option<String>>>,
    /// The active conversation's IMMUTABLE ISO-Z id (e.g.
    /// `2026-05-02T13-30-11Z`), not the dir name — so it survives a
    /// rename; resolved to the current dir under `chats_root()` via
    /// `find_convo_dir`. `None` before the first list. Drives which
    /// conversation dir the host writes its `llm-*.jsonl` telemetry
    /// into: changing it sends a `rebind` frame carrying the new
    /// `convo_dir` (the host re-points its telemetry streams in
    /// place). NOT persisted — launch always opens the most-recently-
    /// active conversation (no active pointer on disk; the dir listing
    /// IS the source of truth).
    pub(crate) chatbot_active_convo: Arc<Mutex<Option<String>>>,
    /// Process-global monotonic turn counter. Each `chatbot` request
    /// gets the next value as its `turn_id`, echoed on every host
    /// event. Lives in AppState (NOT per-`EngineHost`) so it does NOT
    /// reset if the host ever re-spawns after an unexpected death —
    /// the counter stays strictly increasing, so a stale event from a
    /// pre-respawn generation can never share a `turn_id` with a
    /// post-respawn one. The client fences on the returned id and
    /// drops mismatches.
    pub(crate) chatbot_turn_seq: Arc<AtomicU64>,
}

/// What an engine host last announced it serves.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct AppliedBinding {
    /// Its source token; `None` = an unbound host.
    pub(crate) run: Option<String>,
    /// The highest corpus-rebind `req` this host has acknowledged.
    pub(crate) acked_req: u64,
}

/// I/O handle for the persistent engine host — the ONE long-lived
/// process of the live app (chat + every hosted job, one resident
/// model). Never killed by the shell; see `AppState.engine_host`.
pub(crate) struct EngineHost {
    /// The process this handle drives — used to detect a stale handle
    /// (the process died unexpectedly) before writing the next turn.
    pub(crate) pid: u32,
    /// Kept-open stdin; each turn writes one newline-framed JSON
    /// request line. Never closed between turns (closing it is the
    /// shutdown signal: the host's request loop sees EOF and exits).
    pub(crate) stdin: std::process::ChildStdin,
    /// Request number of the last corpus `rebind` frame actually written
    /// to THIS host's stdin. Assigned and advanced under the
    /// `engine_host` lock, only on a successful write, so the numbers are
    /// in pipe order. The host handles rebinds in the order it reads them,
    /// so acknowledging `k` means every earlier one was handled too.
    pub(crate) sent_req: u64,
    /// What this host last announced in `chatbot_bound` (recorded by its
    /// own stdout reader, under the same lock, only while it is still the
    /// installed host). A chat source pick is only a request; this is
    /// what a send would really hit.
    pub(crate) applied: Option<AppliedBinding>,
}

impl EngineHost {
    pub(crate) fn new(pid: u32, stdin: std::process::ChildStdin) -> Self {
        EngineHost { pid, stdin, sent_req: 0, applied: None }
    }
}

pub(crate) struct ActiveRun {
    pub(crate) run_id: String,
    /// The engine-host pid the job frame was written to — every job runs
    /// on a thread inside the shared host (#1177 folded the last
    /// dedicated job subprocess, the startup sweep, into it). NEVER
    /// killed on behalf of this run — it only scopes the stdout-reader's
    /// EOF orphan sweep to the jobs owned by the process that actually
    /// died (a job submitted to a replacement host after an unexpected
    /// death must not be swept by the previous process's EOF).
    pub(crate) host_pid: Option<u32>,
    pub(crate) mode: String,
    /// The user-chosen terminal status recorded by pause_run/cancel_run
    /// (and the app-exit cleanup) BEFORE the cooperative cancel settles:
    /// the eventual cancelled `job_done` lands here instead of the
    /// failure branch, so a user pause can't race to "failed".
    pub(crate) terminal_override: Option<String>,
    /// Set by the app-exit cleanup only: this run is winding down
    /// because the APP is going away, not because the user stopped it.
    /// Both settle to the same "paused" status, so without this bit the
    /// cooperative `job_done` that lands after the exit sweep would
    /// rewrite its marker as a user pause — and the run would never
    /// auto-resume on the next launch. Travels with the entry so
    /// whichever path settles the run last still knows which it was.
    pub(crate) involuntary: bool,
}
