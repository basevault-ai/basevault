import {
  useCallback,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  useSyncExternalStore,
} from "react";
import { createPortal } from "react-dom";
import { open as openDialog } from "@tauri-apps/plugin-dialog";
import { openUrl } from "@tauri-apps/plugin-opener";
import { invoke } from "@tauri-apps/api/core";
import { invokeRead } from "./singleFlight";
import { useLiveResult } from "./useLiveResult";
import { listen } from "@tauri-apps/api/event";
import { getCurrentWebview } from "@tauri-apps/api/webview";
import Wizard from "./Wizard";
import Settings from "./Settings";
import AttestationPanel from "./AttestationPanel";
import { CopyButton, copyToClipboard } from "./CopyButton";
import { TracebackDetails } from "./ErrorWithTrace";
import { prettyDateTime } from "./dateFormat";
import ChatbotHelper from "./ChatbotHelper";
import baseVaultLogo from "./assets/basevault-logo.svg";
import {
  FactsView,
  EntityView,
  PatternsView,
  InsightsView,
  ActionsView,
  factDisplayOrder,
  insightNumber,
  titleCaseSlug,
} from "./RunViews";
import {
  renderVaultFiles,
} from "./obsidianRenderer";
import { providerDisplayName, modelDisplayName } from "./teeProviders";
import {
  validateInputs, ACCEPTED_FAMILIES, MAX_FILE_SIZE_TEXT,
} from "./validateInputs";
import { exampleQuestions } from "./firstQuestions";
import { localModeUsable } from "./localUsable";
import { displayFileId, setVaultInputs } from "./fileNames";
import "./App.css";

// ── DEV TRACING ──────────────────────────────────────────────────────────
// Opt-in timing instrumentation gated by the `dev_tracing` config flag
// (Settings → Development). `record_dev_trace` ships the line to Rust's
// info! sink so the .app log captures it alongside Rust + Python markers
// — toggle the setting, click Run, grep app.log. The first emit per
// layer becomes that layer's t=0; `wall` is unix epoch seconds for
// cross-layer correlation.
//
// Gating: the flag starts ON and is flipped to the real `dev_tracing`
// setting the instant config resolves (`setDevTracingEnabled`, called from
// the config-load paths). Starting ON is deliberate — a false default
// would drop any markers emitted before the initial config invoke
// resolves. Starting ON captures that early window; flipping OFF once
// config lands stops the steady state.
//
// This replaced "always fire the IPC, gate only in Rust." That paid one
// `ipc://record_dev_trace` round-trip PER marker regardless of the flag,
// on the assumption the cost was negligible "at coarse boundaries." Under
// the live-refresh loop those boundaries (coalesce fire, refresh entry/
// exit, listener fire) recur many times a second, so an off-by-default
// feature was paying a full IPC round-trip on every marker — pure idle
// overhead for users who never turned tracing on. Gating at the JS
// boundary drops that to zero when the setting is off.
let _DEV_TRACING_T0_MS = 0;
let _DEV_TRACING_ENABLED = true;
// Set from the config-load paths so a stale/off setting stops the IPC at
// the JS boundary instead of paying a round-trip Rust then discards.
function setDevTracingEnabled(on) {
  _DEV_TRACING_ENABLED = !!on;
}
function ltrace(step) {
  if (!_DEV_TRACING_ENABLED) return;
  const now = performance.now();
  if (_DEV_TRACING_T0_MS === 0) _DEV_TRACING_T0_MS = now;
  const t = ((now - _DEV_TRACING_T0_MS) / 1000).toFixed(3);
  const wall = (Date.now() / 1000).toFixed(3);
  const line = `[LAUNCH_TRACE] ${step} t=${t} wall=${wall}`;
  invoke("record_dev_trace", { line }).catch(() => {});
}
// ── /DEV TRACING ─────────────────────────────────────────────────────────

// Mode metadata.
const MODE_META = {
  local: {
    label: "Local",
    trust: "🔒 Nothing leaves your machine. All processing is local.",
  },
  tee: {
    label: "Private Cloud",
    trust: "🔒 Private Cloud — your files' text and images are sent encrypted to an attested secure enclave and processed there.",
  },
};

const CONFIG_PERSISTED_KEYS = ["vault_files", "mode"];

// Privacy slider stops, left → right = increasingly raw / less private.
// One tick per pipeline level; `name` is the label drawn above the tick.
// `level` is the renderer's privacyLevel (rightmost-included). Actions +
// Insights are the fixed floor: both always exported, the handle cannot
// rest below Insights. `raw` is weighted — it requires an explicit
// acknowledgement. Counts come from the run(s) being exported.
const PRIVACY_SLIDER = [
  { level: "actions", name: "Actions", countKey: "actions", noun: "action", floor: true },
  { level: "insights", name: "Insights", countKey: "insights", noun: "insight", floor: true },
  { level: "patterns", name: "Patterns", countKey: "patterns", noun: "pattern" },
  { level: "entities", name: "Entities", countKey: "entities", noun: "entity", nounPlural: "entities" },
  { level: "facts", name: "Facts", countKey: "facts", noun: "fact" },
  { level: "raw", name: "Raw Inputs", countKey: "rawDocs", noun: "source document", raw: true },
];
// Handle cannot rest below "Insights" (idx 1): Actions + Insights is the
// minimum coherent shareable unit, always included.
const PRIVACY_FLOOR_INDEX = 1;

const STAGE_LABELS = {
  init: "Initializing pipeline",
  // `preflight` covers the run-head wait while the runner pre-warms
  // attestation (cold Sigstore TUF fetch is ~30s on first use of a
  // model) plus the ~320ms heavy-import block before that. Surfaced
  // immediately after run.json hits disk so the run row + elapsed
  // ticker render within ~100ms of the click instead of waiting for
  // imports + attestation to finish (which left the button feeling
  // frozen for 2-7s). Phrased as "Verifying inference environment"
  // rather than "TEE attestation" because the same stage covers the
  // whole pre-LLM-call setup; the attestation surface modal still
  // says "TEE attestation" specifically.
  preflight: "Verifying inference environment",
  ingest: "Ingesting inputs",
  // `split` (formerly its own bar label) is Phase 1 of Stage 1
  // (Extraction) per the pipeline-stages spec — the runner now
  // transitions straight to "extract" when the splitter starts, so
  // this entry is unreached but kept as a graceful fallback for
  // older runs replayed in the UI.
  split: "Extracting facts",
  metadata: "Extracting metadata",
  // `vision` runs during ingestion — image LLM calls (describe_image)
  // landed via #121 and are now part of PIPELINE_STAGES. Surface a
  // friendly label so the run-row progress line and Details modal
  // don't show the bare stage id.
  vision: "Transcribing images",
  // `timeprop` (Stage 2, full ingest only) propagates date context
  // across a source's splits before extraction. Announced by
  // `acquire_full_documents` (it's the full job's FIRST phase, so no
  // prior stage's on_stage_done boundary exists to name it). Label
  // verbatim from Settings' VISIBLE_STAGES entry (teeProviders.js).
  timeprop: "Time propagation",
  extract: "Extracting facts",
  vault_export: "Writing vault",
  entities: "Resolving entities",
  entities_dedupe: "Deduplicating entities",
  patterns: "Detecting patterns",
  insights: "Synthesizing insights",
  actions: "Prioritizing actions",
  embeddings: "Generating embeddings",
  done: "Done",
};

const STATUS_LABELS = {
  running: "Running",
  paused: "Paused",
  cancelled: "Cancelled",
  failed: "Failed",
  completed: "Completed",
};

// Default split widths in pixels — runs left, tree middle, markdown
// the rest. 320px each on the two left columns gives the runs pane
// room for two-line metadata (status + mode + ETA) AND the file tree
// enough room for nested provenance file names. Markdown pane gets
// the rest (~800px on the 1440px default window).
// Jobs collapsed by default. On the 1280 ship-default window the tree is
// 280 and the two draggable splitters take 8px, so a 496px chat leaves the
// content pane 496px too — content and chat come up equal.
const DEFAULT_SPLIT = { runs: 240, tree: 320, chat: 496 };

// How long to wait for the runner to commit its new status (paused
// or running) on disk before we give up polling. Real transitions
// usually settle in under a second; the budget is loose so a slow
// Python startup on a cold filesystem doesn't strand the UI.
const PAUSE_RESUME_POLL_TIMEOUT_MS = 8000;
const PAUSE_RESUME_POLL_INTERVAL_MS = 250;

// Mirror a value with a debounce so an effect that depends on it
// doesn't fire on every keystroke. Used by the cmd+F search to
// throttle DOM walks on large input files.
function useDebouncedValue(value, delayMs) {
  const [debounced, setDebounced] = useState(value);
  useEffect(() => {
    if (debounced === value) return;
    const id = setTimeout(() => setDebounced(value), delayMs);
    return () => clearTimeout(id);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [value, delayMs]);
  return debounced;
}

// Cmd+F match cap. Long input files (e.g. 4 MiB raw text) can produce
// hundreds of thousands of regex matches for a single-character query;
// without a cap, downstream Range allocation, Highlight construction,
// and CSS paint stall the main thread for seconds and the spread-form
// `new Highlight(...ranges)` constructor risks exceeding the JS engine
// argument-count limit. 5000 is large enough that real find-in-document
// usage is unaffected and matches the conventional browser/editor
// behaviour of stopping after the first N hits.
export const MAX_SEARCH_MATCHES = 5000;

// Map a text-content offset back to the index of the (sorted, contiguous)
// segment that contains it. Segments are produced by walking text nodes
// in document order and concatenating their content, so they are sorted
// by `start` AND contiguous (`segments[i].start === segments[i-1].end`).
// Regex matches arrive in increasing-offset order, so the caller can
// thread a single `fromIndex` cursor across matches and the total work
// is O(M + S) instead of O(M·S). Returns -1 when the offset is past the
// end of the segments array.
export function findSegmentForward(segments, offset, fromIndex = 0) {
  let i = fromIndex < 0 ? 0 : fromIndex;
  while (i < segments.length && segments[i].end <= offset) i += 1;
  if (i >= segments.length) return -1;
  return i;
}

function basename(p) {
  if (!p) return "";
  const segs = p.split("/");
  return segs[segs.length - 1] || p;
}

// POSIX parent directory of an absolute path (BaseVault is Mac/Linux
// only). Returns "" when there's no parent to speak of so callers can
// fall back to the OS default.
function dirname(p) {
  if (!p) return "";
  const i = p.lastIndexOf("/");
  return i > 0 ? p.slice(0, i) : "";
}

// User-facing filename: basename minus a trailing `.md`. The pipeline
// normalizes every ingested input to a `.md` file on disk, so showing
// the extension is noise — all four UI surfaces that render a path
// (staging, RunDetails inputs, run row title, markdown pane title)
// route through here. Non-`.md` extensions are preserved (e.g. an
// `.txt` original that hasn't been ingested yet).
function displayBasename(p) {
  const b = basename(p);
  return b.endsWith(".md") ? b.slice(0, -3) : b;
}

function runTitle(run) {
  // The specific ingestion/consolidation tag lives in `job_type`
  // (`job_kind` is the coarse machine kind — "pipeline" for every run).
  const type = run?.job_type;
  // Consolidation jobs have no input files (they roll up the set), so
  // name them by what they do rather than "No inputs".
  if (type === "consolidation") return "Vault Consolidation";
  if (!run?.inputs?.length) return "No inputs";
  const first = displayBasename(run.inputs[0]);
  const label =
    run.inputs.length === 1
      ? first
      : `${first} +${run.inputs.length - 1} more`;
  // Ingestion jobs are per file — tag the row with the ingestion depth
  // (fast = vision + embeddings; full = extract → synthesis) so the two
  // passes over the same file are distinguishable in the jobs list.
  if (type === "ingestion-fast") return `${label} · fast`;
  if (type === "ingestion-full") return `${label} · full`;
  return label;
}

function formatDuration(ms) {
  if (ms === null || ms === undefined) return "—";
  const s = Math.round(ms / 1000);
  if (s < 60) return `${s}s`;
  const m = Math.floor(s / 60);
  const r = s % 60;
  return r ? `${m}m${r}s` : `${m}m`;
}

// Compact byte-size formatter for input lists (staging + RunDetails).
// Two tiers only — kb / mb — switching at 1024×1024 bytes. No GB tier
// (corpora over 1gb render as `1024mb+` and that's fine, they're
// pathological in this app's use case). One decimal digit when the
// integer part is a single digit (e.g. `1.0kb`, `4.2kb`, `1.4mb`);
// otherwise integer-rounded (`10kb`, `105kb`, `51mb`). 0 bytes is the
// only special case — renders as `0kb` (not `0.0kb`).
//
// Branch order matters at the 9.95-rounded boundary: round to one
// decimal FIRST, then test `< 10`. A raw 9.97 has int part 9 (would
// trigger the decimal branch) but rounds to 10.0 — the int branch is
// the right rendering ("10kb") so callers don't see "10.0kb".
export function formatSizeShort(bytes) {
  if (!Number.isFinite(bytes) || bytes <= 0) return "0kb";
  const KB = 1024;
  const MB = 1024 * 1024;
  if (bytes < MB) {
    const v = bytes / KB;
    const rounded1 = Math.round(v * 10) / 10;
    if (rounded1 < 10) return `${rounded1.toFixed(1)}kb`;
    return `${Math.round(v)}kb`;
  }
  const v = bytes / MB;
  const rounded1 = Math.round(v * 10) / 10;
  if (rounded1 < 10) return `${rounded1.toFixed(1)}mb`;
  return `${Math.round(v)}mb`;
}

// Render the time-based ETA for the progress bar's secondary label
// ("~2m 30s remaining"). Bucketed: "<5s remaining", "Xs", "Xm Ys",
// "Xh Ym".
//
// QUANTIZE-THEN-SPLIT, not split-then-quantize. Round 3 had a
// rollover bug where 356s rendered as "5min 60s": flooring 356/60
// gave 5 minutes, then rounding the 56s remainder to a 10s grid
// produced 60s — printed as "5m 60s" instead of rolling over to
// "6m". The fix is to quantize the total to the grid FIRST, then
// split into h/m/s — that way the remainder is always < grid_size
// and rollover is structurally impossible.
//
// Grid step picked from the raw seconds magnitude: 5s under a
// minute, 10s under an hour, 60s above.
export function formatEta(seconds) {
  if (seconds === null || seconds === undefined) return null;
  if (!Number.isFinite(seconds) || seconds < 0) return null;
  if (seconds < 5) return "<5s remaining";
  let step;
  if (seconds < 60) step = 5;
  else if (seconds < 3600) step = 10;
  else step = 60;
  const q = Math.round(seconds / step) * step;
  if (q < 60) return `~${q}s remaining`;
  if (q < 3600) {
    const m = Math.floor(q / 60);
    const r = q - m * 60;
    return r ? `~${m}m ${r}s remaining` : `~${m}m remaining`;
  }
  const h = Math.floor(q / 3600);
  const m = Math.floor((q - h * 3600) / 60);
  return m ? `~${h}h ${m}m remaining` : `~${h}h remaining`;
}

// Shown in place of "~Xs remaining" once a running job's estimate has run
// out: its last tick's time remaining has elapsed (a long call, a stall),
// or the tick priced nothing because the work went past its plan.
export const ETA_PAST_LABEL = "taking longer than estimated";

// A running job's time remaining, counted down from the tick that carried
// it (`bar_position_at` is that tick's time). The engine re-estimates only
// when a call completes, so between ticks the estimate would otherwise
// stand still. Paused jobs, and ticks without a time, keep the estimate as
// sent. Null when there is no estimate.
export function liveEtaSeconds(run, nowMs) {
  const eta = run?.progress?.eta_seconds;
  if (!Number.isFinite(eta)) return null;
  if (run.status !== "running") return eta;
  const at = Date.parse(run.progress?.bar_position_at ?? "");
  if (!Number.isFinite(at)) return eta;
  return eta - Math.max(0, nowMs - at) / 1000;
}

// Run list / run header timestamps go through the ONE shared
// formatter (same as chats + attestation) — see dateFormat.js.
function formatDate(iso) {
  return prettyDateTime(iso);
}

// Every app startup re-attests, and each attempt writes a new attestation
// job record; when the target enclave is down that's a `failed` record on
// every launch + hourly, and nothing prunes them — they pile into the
// hundreds. A stale-attestation backlog is pure noise — the only
// attestation that matters is the latest good one. Collapse the backlog
// in the UX: keep every
// attestation row up to and INCLUDING the most-recent successful one, drop
// the older ones. The list arrives newest-first, so once we've passed a
// `completed` attestation, every further attestation row is older → dropped.
// Non-attestation rows (pipeline / chat / prewarm) pass through untouched.
function pruneStaleAttestations(list) {
  if (!Array.isArray(list)) return [];
  let seenGoodAttestation = false;
  return list.filter((row) => {
    if (row?.job_kind !== "attestation") return true;
    if (seenGoodAttestation) return false;
    if (row?.status === "completed") seenGoodAttestation = true;
    return true;
  });
}

// Live elapsed-time formatter for in-flight runs (issue #159). Distinct
// from formatEta on purpose: ETA is bucketed/quantized to avoid jitter
// on a noisy estimate, but elapsed is an exact fact and should tick
// each second. Distinct from formatDuration too — that one is the
// compact "30s" / "5m30s" form used for finished-run summaries; this
// one matches the "8m 23s" / "1h 12m 42s" shape the brief calls for.
//
// Seconds are always shown once we cross an hour ("5h 18m 42s", never
// "5h 18m" or a raw "286m29s") — past 1h the user needs the seconds
// digit visibly ticking to read the run as alive rather than stuck
// (issue #586).
export function fmtElapsed(ms) {
  if (ms === null || ms === undefined || !Number.isFinite(ms)) return null;
  const s = Math.max(0, Math.floor(ms / 1000));
  if (s < 60) return `${s}s`;
  if (s < 3600) {
    const m = Math.floor(s / 60);
    const r = s - m * 60;
    return r ? `${m}m ${r}s` : `${m}m`;
  }
  const h = Math.floor(s / 3600);
  const m = Math.floor((s - h * 3600) / 60);
  const r = s - h * 3600 - m * 60;
  return `${h}h ${m}m ${r}s`;
}

// Resolve a run's elapsed-time-in-ms. Both running and non-running
// states display the backend's `duration_ms`, which is active runtime
// across all cycles (`derive_run_state` sums closed (cycle_start,
// terminator) pairs and extends by `(now - latest_open_start)` while
// running). Pause windows are excluded by construction — the gap
// between a pause's terminator and the next resume's cycle_start sits
// outside any open accumulator slot.
//
// Fallback: a fresh run that hasn't emitted its first cycle_start yet
// has no backend duration_ms. Tick from `created_at` against `nowMs`
// (the 1Hz wallclock ticker) so the display isn't blank during the
// pre-cycle_start startup window. Once cycle_start lands the next
// list_runs poll switches to the backend value automatically.
export function liveElapsedMs(run, nowMs) {
  if (!run) return null;
  if (Number.isFinite(run.duration_ms)) return run.duration_ms;
  if (run.status === "running") {
    const t = Date.parse(run.created_at);
    if (!Number.isFinite(t)) return null;
    return Math.max(0, nowMs - t);
  }
  return null;
}

// Shared 1Hz wallclock backing the live "elapsed" labels (issue #159).
//
// This lives in a module-level external store, subscribed via
// useSyncExternalStore, NOT in a hook on the top-level <App> — on
// purpose. The previous `useElapsedNow` held the 1Hz `setNow`
// state on <App>, so every tick re-rendered the ENTIRE ~7k-line
// application tree for as long as ANY run read "running". A stuck
// record-job (e.g. an orphaned local-cache-warmup with a null
// duration_ms and a days-old created_at) keeps `hasRunningRuns` true
// forever, so that whole-app re-render ran unbounded at idle and grew
// the WebKit renderer's native memory ~47 MB/min until WebContent hit
// its ~8 GB phys_footprint cap and was killed — the post-lock /
// display-sleep greyout. Confining the tick to a shared store means
// only the components that actually read the clock (useNowMs) re-render
// each second — a handful of elapsed <span>s — instead of the whole
// app. Measured flat (jobs left stuck) after the change; the leak was
// the re-render surface, not the IPC poll or the progress animation.
//
// Independent of the pipeline-progress event coalescer (progressTick):
// progressTick fires on per-call returns (gaps of minutes), this one
// fires on each second of wallclock so the user sees the run is alive.
const nowStore = (() => {
  let now = Date.now();
  const listeners = new Set();
  let timer = null;
  return {
    subscribe(cb) {
      listeners.add(cb);
      // Re-snapshot on (re)subscribe so a newly-live row reads the
      // current wallclock immediately rather than a value frozen at
      // module load — the same fresh-on-activation the old
      // `useElapsedNow` gave via `setNow(Date.now())`. useSyncExternalStore
      // re-reads getSnapshot right after subscribing, so this fresh value
      // renders without waiting for the first interval tick.
      now = Date.now();
      // Mount the interval lazily on the first subscriber and tear it
      // down when the last one leaves, so an idle UI (no live run) runs
      // no timer — the same gating the old `active` flag gave.
      if (timer === null) {
        timer = setInterval(() => {
          now = Date.now();
          listeners.forEach((l) => l());
        }, 1000);
      }
      return () => {
        listeners.delete(cb);
        if (listeners.size === 0 && timer !== null) {
          clearInterval(timer);
          timer = null;
        }
      };
    },
    getSnapshot: () => now,
  };
})();
// Stable no-op backing for inactive callers so useSyncExternalStore
// neither subscribes nor keeps the interval alive.
const noopSubscribe = () => () => {};
const frozenSnapshot = () => 0;

// Read the shared 1Hz wall-clock, but ONLY when `active` — i.e. when
// this component genuinely needs a live-ticking elapsed (a running run
// that has not yet stamped a backend duration_ms). Inactive callers
// don't subscribe, don't re-render on tick, and don't keep the interval
// alive.
export function useNowMs(active) {
  return useSyncExternalStore(
    active ? nowStore.subscribe : noopSubscribe,
    active ? nowStore.getSnapshot : frozenSnapshot,
  );
}

// Track the user's prefers-reduced-motion preference. Used to drop
// the .is-running class from the progress fill so the barber-pole
// animation is suppressed at the JSX level, not just via a CSS @media
// fallback — the brief calls for class-omission so a11y audits and
// the dedicated unit test can both assert on it directly.
export function usePrefersReducedMotion() {
  const [reduced, setReduced] = useState(() => {
    if (typeof window === "undefined" || !window.matchMedia) return false;
    try {
      return window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    } catch {
      return false;
    }
  });
  useEffect(() => {
    if (typeof window === "undefined" || !window.matchMedia) return undefined;
    const mq = window.matchMedia("(prefers-reduced-motion: reduce)");
    const onChange = (e) => setReduced(e.matches);
    if (mq.addEventListener) mq.addEventListener("change", onChange);
    else if (mq.addListener) mq.addListener(onChange);
    return () => {
      if (mq.removeEventListener) mq.removeEventListener("change", onChange);
      else if (mq.removeListener) mq.removeListener(onChange);
    };
  }, []);
  return reduced;
}

// Map a click-target relPath onto its on-disk shape under a run dir.
// Stage 0 unconditionally appends `.md` to every preprocessed source
// regardless of original extension, so `0-inputs/README.md` (a fact
// or wikilink target carrying the original filename) lives on disk
// as `0-inputs/README.md.md`. A naive "append .md if missing" guard
// fixes `notes.txt` → `notes.txt.md` but leaves `README.md` pointing
// at a nonexistent file — the user-visible bug. For non-`0-inputs/`
// stages the filename already matches disk, so we only append when
// missing (e.g. `1-facts/work` → `1-facts/work.md`).
export function normalizeNavRelPath(relPath) {
  if (!relPath) return relPath;
  if (relPath.startsWith("0-inputs/")) return `${relPath}.md`;
  return relPath.endsWith(".md") ? relPath : `${relPath}.md`;
}

// The vault file source that owns the document `0-inputs/<name>.md`. A
// file's own view (a `file:` source or its `new:` overlay) owns its
// documents: the read stays exactly that source, even when the document is
// gone, so a click there never opens another file's document, and a quote
// from the overlay's facts reads the overlay's version (its offsets are the
// overlay's). From anywhere else
// the backend finds the one file dir that holds the document (a journal
// split by year or a history split by month keeps every document in the
// uploaded file's dir, so the name doesn't say which); with no answer,
// the source named after the document.
function vaultDocumentSource(relPath, from) {
  const m = /^0-inputs\/(.+)\.md$/.exec(relPath || "");
  if (!m) return Promise.resolve(null);
  if (/^(?:new:)?file:./.test(from || "")) return Promise.resolve(from);
  return invokeRead("vault_document_source", { relPath })
    .catch(() => null)
    .then((source) => (typeof source === "string" && source) || `file:file-${m[1]}`);
}

// The citation kinds whose page rows carry their item's id (the
// resource's `<kind>_id`).
const ITEM_ID_KINDS = new Set(["fact", "pattern", "insight", "action"]);

// A plain run id, as opposed to a set:, file: or new: source.
function isRunSource(runId) {
  return !/^(set|file|new):/.test(runId);
}

// Parse a chatbot citation ({kind, record_id}) into the deterministic
// part of its run-view target: the file relPath plus, for a chunk, its
// offset anchor. record_id formats are minted by the embeddings stage.
//
// fact / pattern / insight / action come back with anchor "" (the page
// head): record_id's index counts the engine's list, not the page's, so
// only the item's id (resolveCitation's `itemId`) names a row. fact /
// pattern carry `topic` for the page and its label. relPath is left
// un-normalized — handleMarkdownNavigate runs normalizeNavRelPath.
// Returns null for an unknown kind / malformed id so the click no-ops
// rather than jumping somewhere wrong.
export function resourceNavTarget(kind, recordId) {
  if (!kind || !recordId) return null;
  if (kind === "chunk") {
    const at = recordId.lastIndexOf("@");
    if (at < 0) return null;
    const relPath = `0-inputs/${recordId.slice(0, at)}`;
    // The chunk's start char-offset into the source file IS recoverable
    // from the record_id (`<file_id>@<char_offset>`, minted by the
    // embeddings stage). Prior code dropped it and returned anchor "",
    // so a chunk citation opened the source file at the top instead of
    // the grounded passage. Emit the same `offset-<N>` anchor scheme
    // the input view already uses for fact-evidence back-links, and
    // carry the raw offset so the input view can mark + highlight the
    // passage (it has no fact-evidence mark at an arbitrary chunk
    // offset on its own).
    const off = Number(recordId.slice(at + 1));
    if (!Number.isInteger(off) || off < 0) {
      return { relPath, anchor: "" };
    }
    return { relPath, anchor: `offset-${off}`, chunkOffset: off };
  }
  if (kind === "document") {
    // A document record IS a whole source file; its record_id is the
    // file_id, so it maps to the same `0-inputs/<file>` target a chunk
    // does — but with no offset, so clicking a document citation opens
    // the file at the top (no passage to highlight).
    return { relPath: `0-inputs/${recordId}`, anchor: "" };
  }
  if (kind === "fact" || kind === "pattern") {
    const sep = recordId.lastIndexOf(":");
    if (sep < 0) return null;
    const topic = recordId.slice(0, sep);
    const idx = Number(recordId.slice(sep + 1));
    if (!topic || !Number.isInteger(idx)) return null;
    const dir = kind === "fact" ? "1-facts" : "3-patterns";
    return { relPath: `${dir}/${topic}`, anchor: "", topic };
  }
  if (kind === "insight") {
    const sep = recordId.lastIndexOf(":");
    if (sep < 0) return null;
    const idx = Number(recordId.slice(sep + 1));
    if (!Number.isInteger(idx)) return null;
    return { relPath: "4-insights", anchor: "" };
  }
  if (kind === "action") {
    const idx = Number(recordId);
    if (!Number.isInteger(idx)) return null;
    return { relPath: "5-actions", anchor: "" };
  }
  if (kind === "entity") {
    return { relPath: `2-entities/${recordId}`, anchor: "" };
  }
  return null;
}

// The two top-level run-tree nodes that are FILES yet expand to reveal
// their items (each insight / each action renders as a nested entry).
// Named once here so the open-by-default seed, the expandable check,
// the per-item headings builder, and the file-view dispatch can't
// drift apart.
const INSIGHTS_FILE = "4-insights.md";
const ACTIONS_FILE = "5-actions.md";
const EXPANDABLE_TREE_FILES = [INSIGHTS_FILE, ACTIONS_FILE];

// Run-tree nodes eligible for default-open behaviour: every top-level
// dir except `0-inputs` (the source files the user just queued — they
// already know what's there), plus the expandable insights/actions
// files. The `2-entities` parent defaults open like facts/patterns so
// the per-`entity_type` breakdown + counts are visible without a click
// (#603); the type groups *themselves* stay closed — the user clicks a
// type to see its entities, exactly as they click a fact topic.
// `4-insights.md` / `5-actions.md` are top-level FILES, not dirs, but
// they expand to their items, so seed them open too — insights and
// actions are then visible on run-select without a click, matching the
// stage dirs. Returns `{ all, toOpen }`: `all` (incl. `0-inputs`) seeds
// `seenTopDirsRef` so the refresh path won't re-open a node the user
// explicitly closed; `toOpen` is `all` minus `0-inputs`.
function treeDefaultDirs(tree) {
  // Keys must match what TreeNode checks openDirs against: the minted
  // `state_key` (rel_path only as a fallback for old-shape nodes) — a
  // "(new)" twin root keyed `new:<rel_path>` would otherwise miss
  // default/refresh auto-open. The 0-inputs exclusion filters on the
  // NODE (rel_path), before mapping to keys, so `new:0-inputs` is
  // excluded too.
  const keyOf = (n) => n.state_key || n.rel_path;
  const nodes = [
    ...tree.filter((n) => n.is_dir),
    ...tree.filter(
      (n) => !n.is_dir && EXPANDABLE_TREE_FILES.includes(n.rel_path),
    ),
  ];
  return {
    all: nodes.map(keyOf),
    toOpen: nodes.filter((n) => n.rel_path !== "0-inputs").map(keyOf),
  };
}

// Ancestor dir stateKeys on the path to the tree node whose rel_path ===
// targetRelPath, found by walking actual parent/child links — NOT string
// prefixes. Entity leaves keep rel_path `2-entities/<stem>.md` but nest
// under a synthetic `2-entities/__type__/<TYPE>` group whose rel_path is
// not a prefix of the leaf's, so a prefix walk would miss it. Opening
// these keys reveals a navigated-to record (fact/entity/pattern/…) in the
// tree even when its group was collapsed. Returns [] if not found.
function ancestorKeysForTarget(nodes, targetRelPath) {
  if (!targetRelPath) return [];
  const keyOf = (n) => n.state_key || n.rel_path;
  let found = null;
  const walk = (node, ancestors) => {
    if (!node.is_dir && node.rel_path === targetRelPath) {
      found = ancestors;
      return true;
    }
    if (node.is_dir) {
      const next = [...ancestors, keyOf(node)];
      for (const c of node.children || []) {
        if (walk(c, next)) return true;
      }
    }
    return false;
  };
  for (const n of nodes || []) {
    if (walk(n, [])) break;
  }
  return found || [];
}

// Run-view data is immutable per (run, kind, topic); cache fetches so a
// turn citing several entries in one topic hits the backend once.
const _citationDataCache = new Map();
function _citationData(runId, key, fetcher) {
  const ck = `${runId} ${key}`;
  if (!_citationDataCache.has(ck)) {
    // Evict on failure so a transient backend error doesn't stick a
    // rejected promise for the rest of the session; re-throw so the
    // caller still degrades to the file-level target.
    _citationDataCache.set(
      ck,
      fetcher().catch((e) => { _citationDataCache.delete(ck); throw e; }),
    );
  }
  return _citationDataCache.get(ck);
}

// Resolve a citation to its real navigation anchor + a human label.
// A fact, pattern, insight or action is labelled with the number and
// title its page shows (`Finance fact 12 · …`, `Insight 5 · …`), found
// by id in the list the page reads, numbered by the page's own helpers.
// Every failure path (run not loaded, fetch
// error, unknown kind, item not found) degrades to the deterministic
// file-level target with a record_id label, so a citation is legible
// and never lands blank.
//
// A fact, pattern, insight or action citation that carries its item's
// id (`itemId`) lands on the row with that id: each page marks its rows
// with their items' ids, and the scroll looks the anchor up there.
// Without an id it opens the page at its head. The record_id's index is
// never used: it counts the engine's list and can name another row.
export async function resolveCitation(runId, kind, recordId, invoke, itemId) {
  const base = resourceNavTarget(kind, recordId);
  if (!base) return null;
  const out = {
    relPath: base.relPath,
    anchor: base.anchor,
    label: `${kind} · ${displayFileId(recordId)}`,
  };
  // Carry the chunk's source char-offset through so the input view can
  // anchor + highlight the grounded passage (set by resourceNavTarget's
  // chunk branch; absent for every other kind).
  if (base.chunkOffset != null) out.chunkOffset = base.chunkOffset;
  if (itemId && ITEM_ID_KINDS.has(kind)) out.anchor = itemId;
  // An id-less item has nothing to find its number and title by.
  if (ITEM_ID_KINDS.has(kind) && !itemId) return out;
  if (!runId) return out;
  // A run's stage data never changes; a set's or file's does at each
  // ingestion and consolidation, so its labels read it fresh.
  const read = (key, cmd, args) => (isRunSource(runId)
    ? _citationData(runId, key, () => invoke(cmd, { source: runId, ...args }))
    : invoke(cmd, { source: runId, ...args }));
  const indexOfId = (list) => (Array.isArray(list)
    ? list.findIndex((x) => x?.id === itemId) : -1);
  try {
    if (kind === "fact") {
      const list = await read(`fact:${base.topic}`, "read_source_facts_for_topic",
        { topic: base.topic });
      // The first row on the page with this id: where the scroll lands.
      const order = Array.isArray(list) ? factDisplayOrder(list) : [];
      const pos = order.findIndex((i) => list[i]?.id === itemId);
      if (pos >= 0) {
        out.label = `${titleCaseSlug(base.topic)} fact ${pos + 1} · ${
          list[order[pos]].summary || recordId}`;
      }
    } else if (kind === "pattern") {
      const list = await read(`pattern:${base.topic}`, "read_source_patterns_for_topic",
        { topic: base.topic });
      const i = indexOfId(list);
      if (i >= 0) {
        out.label = `${titleCaseSlug(base.topic)} pattern ${i + 1} · ${
          list[i].name || list[i].description || recordId}`;
      }
    } else if (kind === "insight") {
      const ins = await read("insights", "read_source_insights", {});
      const cross = ins?.cross_domain || [];
      for (const [scope, list] of [["cross_domain", cross], ["critical", ins?.critical]]) {
        const i = indexOfId(list);
        if (i >= 0) {
          out.label = `Insight ${insightNumber(scope, i, cross.length)} · ${
            list[i].name || list[i].description || recordId}`;
          break;
        }
      }
    } else if (kind === "action") {
      const act = await read("actions", "read_source_actions", {});
      const i = indexOfId(act?.actions);
      if (i >= 0) {
        out.label = `Action ${i + 1} · ${act.actions[i].recommendation || recordId}`;
      }
    } else if (kind === "entity") {
      if (!isRunSource(runId)) return out;
      const ents = await _citationData(
        runId, "entities", () => invoke("read_run_entities", { runId }),
      );
      // read_run_entities returns {subject, entities[], relations[]} —
      // the canonical record carries `canonical_name`.
      const ent = Array.isArray(ents?.entities)
        ? ents.entities.find((e) => e?.canonical_id === recordId) : null;
      out.label = `entity · ${ent?.canonical_name || recordId}`;
    } else if (kind === "chunk" && isRunSource(runId)) {
      out.label = `chunk · ${displayFileId(base.relPath.replace(/^0-inputs\//, ""))}`;
    }
  } catch {
    // Keep the deterministic file-level target + record_id label.
  }
  return out;
}

export default function App() {
  const [mode, setMode] = useState("local");
  const [inputs, setInputs] = useState([]);
  // Bumped once a Remove's cascade has finished (see the chat's
  // availability read).
  const [removals, setRemovals] = useState(0);
  // Mirrors `inputs` for callbacks that need the current list without
  // re-creating per change (stageCandidates) — lets duplicate / new
  // detection run as a pure pre-state read instead of a side effect
  // inside the setInputs updater.
  const inputsRef = useRef(inputs);
  useEffect(() => {
    inputsRef.current = inputs;
  }, [inputs]);
  const [selectedInputs, setSelectedInputs] = useState(() => new Set());
  // The just-added input paths (computed against prior state, so it's
  // exactly the genuinely-new rows — re-adds of an existing path don't
  // count). StagingPane reads this on each `inputsHighlightTick` bump
  // to scroll the list to the new rows and flag them with the shared
  // transient-highlight. A ref (not state) because it's read at
  // effect-fire time, not rendered.
  const newlyAddedInputsRef = useRef([]);
  // Accumulates every path added this session (not cleared) — the durable
  // "was this added now vs loaded from a populated vault" signal the
  // first-file content auto-open gates on.
  const sessionAddedInputsRef = useRef(new Set());
  const [inputsHighlightTick, setInputsHighlightTick] = useState(0);
  // Per-path size cache for the staging list, keyed by absolute path.
  // Populated by stat_paths() after pickInputs / drag-drop, consumed
  // by StagingPane to render `<basename> · <kb|mb>` next to each row.
  // Missing entries render no size (the row still shows the basename).
  const [inputSizes, setInputSizes] = useState({});
  // Paths whose source file is gone/unreadable right now (stat_paths
  // exists:false). Existence-checked at startup + on every panel refresh;
  // a dead input is KEPT in the list and marked red (never pruned), with
  // a Relocate action offered on the row.
  const [missingInputs, setMissingInputs] = useState(() => new Set());

  const [runs, setRuns] = useState([]);
  // The live 1Hz elapsed-time clock (issue #159) is no longer held here
  // on <App>: each row / modal that shows a ticking elapsed subscribes
  // to the shared `nowStore` via useNowMs() itself, so a tick re-renders
  // only those leaves and not the whole app. See nowStore.
  const prefersReducedMotion = usePrefersReducedMotion();
  // User-editable display aliases for runs. Keyed by run_id → string.
  // Persisted to config.run_aliases. The canonical short_id stays
  // unchanged; the alias is purely cosmetic.
  const [runAliases, setRunAliases] = useState({});
  // Resolve a run's user-visible NAME the same way the runs pane does:
  // the rename when one is set, else the 4-letter short_id. Shared with
  // the chat run selector so it labels runs identically (no second copy
  // of the rename rule, no dir-name re-parse). Empty string when the
  // run isn't in the current list and carries no short_id.
  const runShortById = useMemo(() => {
    const m = {};
    for (const r of runs) if (r.run_id) m[r.run_id] = r.short_id || "";
    return m;
  }, [runs]);
  const resolveRunName = useCallback(
    (runId) => runAliases[runId] || runShortById[runId] || "",
    [runAliases, runShortById],
  );
  // Finder-style multi-select for runs:
  //   - selectedRunIds : the set of currently-selected runs (any count)
  //   - currentRunId   : the last-clicked run, drives the right-pane
  //                      content view even when many are selected
  //   - runAnchorIndex : index of the last simple-click; shift+click
  //                      extends from this anchor to the clicked row
  const [selectedRunIds, setSelectedRunIds] = useState(() => new Set());
  const [currentRunId, setCurrentRunId] = useState(null);
  const [runAnchorIndex, setRunAnchorIndex] = useState(null);
  // Ref to the runs-list <ul> for row lookups.
  const runsListRef = useRef(null);

  const [wizardOpen, setWizardOpen] = useState(null);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [confirmDialog, setConfirmDialog] = useState(null);
  // Run-details modal (issue #104). One open at a time; stores the
  // run_id whose per-call stats are being viewed, or null.
  const [detailsModalRunId, setDetailsModalRunId] = useState(null);
  // Rejected-files modal (issue #156). Holds the most recent batch of
  // rejected paths from validateInputs (picker / folder / drop). null
  // when no modal is open. Cleared on close; replaced when the next
  // staging action produces rejections.
  const [rejectedFiles, setRejectedFiles] = useState(null);
  // Privacy Level export gate. `privacyModal` holds the resolved vault
  // export source + per-level counts while the modal is open;
  // `successModal` holds the destination path of a finished export for
  // the Day-One-style confirmation. `exportDir` + `privacyLevel` are
  // session-stable, persisted into the global app config.
  const [privacyModal, setPrivacyModal] = useState(null);
  const [successModal, setSuccessModal] = useState(null);
  const [exportDir, setExportDir] = useState(null);
  // Directory of the most recent successful import, persisted into the
  // global app config under its own key. Kept distinct from exportDir
  // so an export between two imports doesn't move where the next
  // Add-file / Add-folder dialog opens.
  const [importDir, setImportDir] = useState(null);
  const [privacyLevel, setPrivacyLevel] = useState("insights");
  // True while a drag of file(s) is hovering the window. Drives the
  // drop-zone overlay. Tauri's webview swallows the OS drag events
  // before the browser sees them, so we can't rely on React's
  // onDragOver/onDrop on the root element — the truth comes from
  // getCurrentWebview().onDragDropEvent below.
  const [isDragOver, setIsDragOver] = useState(false);

  // Run-view tree + markdown preview state.
  const [runTree, setRunTree] = useState([]);
  const [openDirs, setOpenDirs] = useState(() => new Set());
  // Tracks which top-level dirs we've already auto-opened (or
  // explicitly skipped, in entities' case). Lets the tree-refresh
  // path open NEW dirs as they materialize during an in-flight run
  // without re-opening dirs the user explicitly closed. Reset on
  // selectedRun change.
  const seenTopDirsRef = useRef(new Set());
  // Selected file: { runId, relPath } in run-view, or null.
  const [selectedFile, setSelectedFile] = useState(null);
  const [fileContent, setFileContent] = useState("");
  const [fileError, setFileError] = useState(null);
  // Bumped on every pipeline-progress burst. Per-stage view components
  // (FactsView, EntityView, …) take this as a prop and re-fetch their
  // structured data when it changes — so a file held open during an
  // in-flight stage updates as new data lands on disk. The 0-inputs
  // branch still goes through fileContent + read_run_file.
  const [refreshTick, setRefreshTick] = useState(0);
  // Mirror selectedFile into a ref so the pipeline-progress-driven
  // file refresh can re-read the right path without depending on a
  // closure snapshot. Updated below in a useEffect.
  const selectedFileRef = useRef(selectedFile);
  useEffect(() => {
    selectedFileRef.current = selectedFile;
  }, [selectedFile]);
  // Per-run facts cache. Keyed by run_id; the value is the flat list
  // returned from read_run_facts (each entry = {id, topic, item_type,
  // summary, evidence:[{file_path, file_offset, file_length}]}). Used
  // to overlay clickable <mark> elements on raw inputs (0-inputs/*).
  // Empty array means the run has no fact data on disk yet (early in
  // the pipeline, or intermediate/ was deleted) — the input view
  // gracefully degrades to plain text.
  const [runFacts, setRunFacts] = useState({});

  // Browser-style nav history for the markdown pane. Tracks the
  // sequence of files the user has opened in this session. Tree
  // clicks + wiki-link clicks push to history via navigateToFile;
  // the Back/Forward buttons in the markdown pane don't push — they
  // step the index and update selectedFile directly, bypassing the
  // history-push path so they can't create duplicate entries.
  const [fileHistory, setFileHistory] = useState([]);
  const [fileHistoryIdx, setFileHistoryIdx] = useState(-1);
  // navigateToFile: route every "open this file" through here so
  // history is the only entry point that updates selectedFile (apart
  // from the run-switch reset below). Truncates forward history if
  // the user navigates after going Back — same model as a browser.
  const navigateToFile = useCallback((file) => {
    setFileHistory((prev) => {
      const truncated = prev.slice(0, fileHistoryIdx + 1);
      // De-dupe on file+anchor: re-clicking the same anchor in the
      // same file shouldn't create a history entry, but jumping to a
      // different anchor in the same file IS a navigation step worth
      // recording (so back goes back to the previous fact).
      const last = truncated[truncated.length - 1];
      if (
        last &&
        last.runId === file.runId &&
        last.relPath === file.relPath &&
        (last.anchor || "") === (file.anchor || "")
      ) {
        return truncated;
      }
      const next = [...truncated, file];
      setFileHistoryIdx(next.length - 1);
      return next;
    });
    setSelectedFile(file);
  }, [fileHistoryIdx]);
  const fileNavBack = useCallback(() => {
    if (fileHistoryIdx <= 0) return;
    setFileHistoryIdx((i) => i - 1);
    setSelectedFile(fileHistory[fileHistoryIdx - 1]);
  }, [fileHistory, fileHistoryIdx]);
  const fileNavForward = useCallback(() => {
    if (fileHistoryIdx >= fileHistory.length - 1) return;
    setFileHistoryIdx((i) => i + 1);
    setSelectedFile(fileHistory[fileHistoryIdx + 1]);
  }, [fileHistory, fileHistoryIdx]);

  const [envFlags, setEnvFlags] = useState({
    tinfoil_key_set: false,
    tee_key_set: false,
    // Default-off: Local is unavailable until refreshEnv confirms the
    // backend is actually usable (downloaded model + supported OS for MLX).
    local_usable: false,
    local_disabled_reason: null,
  });

  const [pausingRunId, setPausingRunId] = useState(null);
  const [resumingRunId, setResumingRunId] = useState(null);
  const [configLoaded, setConfigLoaded] = useState(false);

  // The Rust-side attestation switch, read from get_settings at launch. Off,
  // there is no indicator and no attestation check from the UI.
  const [attestationEnabled, setAttestationEnabled] = useState(false);
  const [attestation, setAttestation] = useState(null);
  // Tracked separately from `attestation` so a Recheck doesn't unmount
  // the previous result's chain — the modal stays the same size while
  // verify_attestation is in flight; AttestationPanel just hides the
  // chain content via visibility:hidden.
  const [attestationChecking, setAttestationChecking] = useState(false);
  // Top-right attestation modal — opens on click + auto-opens on a
  // fresh ok→fail transition (per brief: "modal opens automatically
  // on red"). The auto-open only fires once per fail; the user can
  // close it without it bouncing back.
  const [attModalOpen, setAttModalOpen] = useState(false);
  const lastAttOkRef = useRef(null);

  // Shared JS entrypoint for sanctioned attestation call sites #1
  // (app-startup verify) and #2 (Settings re-check button) — both
  // invoke the one `verify_attestation` command. Site #3 (the hourly
  // background re-attest) lives Rust-side and reuses the same command
  // path. Attestation runs from exactly these three places and nowhere
  // else; do not add other invocations of `verify_attestation`.
  const refreshAttestation = useCallback(async () => {
    setAttestationChecking(true);
    try {
      const r = await invoke("verify_attestation");
      setAttestation(r);
    } catch (e) {
      // An IPC-transport rejection means the verify couldn't even run — a
      // not-ready/transport problem, not a proven-bad enclave. Mark it
      // `transient` so the badge shows the soft ⏳ "verifying… (retrying)"
      // state and the auto-recheck effect recovers it, instead of the
      // hard-red else branch that used to stick on a cold-start blip (#1135).
      // (The common host-not-ready case returns Ok(transient) from Rust and
      // lands on the success path above; this covers a genuine throw.)
      setAttestation({
        provider: "",
        model: "",
        ok: false,
        fingerprint: null,
        error: String(e?.message || e),
        ts: 0,
        transient: true,
      });
    } finally {
      setAttestationChecking(false);
    }
  }, []);

  // Attestation IS a job — every verify persists a record under
  // jobs/attestation/, so the last result survives a restart (it's right
  // there in the jobs list). The badge used to ignore that: it started at
  // `null` and re-ran a *live* verify on every launch, so a launch-time
  // enclave blip flashed "failed" even seconds after a success. Seed the
  // badge from the most-recent persisted attestation job instead, so a
  // restart reflects the last real result immediately. The live re-check in
  // bootstrap still runs and remains the source of truth — the functional
  // update below refuses to clobber a result that already landed.
  const seedAttestationFromLastJob = useCallback(async () => {
    try {
      const jobs = await invokeRead("list_jobs");
      const last = (Array.isArray(jobs) ? jobs : []).find(
        (j) => j?.job_kind === "attestation",
      );
      if (!last) return;
      setAttestation((prev) => {
        if (prev !== null) return prev; // live result already won
        return {
          provider: "",
          model: "",
          ok: last.status === "completed",
          fingerprint: null,
          error: last.error || null,
          ts: 0,
          seeded: true,
        };
      });
    } catch {
      // Best-effort; the live verify is authoritative.
    }
  }, []);

  const refreshEnv = useCallback(async () => {
    try {
      const [s, cfg, localStat] = await Promise.all([
        // Defend every leg so an IPC-transport rejection can't reject the
        // whole Promise.all and skip setDevTracingEnabled below (which
        // would leave the gate default-ON and re-arm the record_dev_trace
        // IPC spam this change exists to stop). get_settings returns null
        // (not {}) on failure: an empty settings object would read
        // teeKeySet=false and stickily demote a TEE user to Local, so the
        // key/mode-fallback block below is skipped entirely when s is null.
        invoke("get_settings").catch(() => null),
        invoke("get_config").catch(() => ({})),
        invoke("local_model_status").catch(() => null),
      ]);
      // Resolve the dev-tracing gate as soon as config lands (see ltrace):
      // OFF stops the per-marker IPC at the JS boundary.
      setDevTracingEnabled(
        cfg && typeof cfg === "object" ? !!cfg.dev_tracing : false,
      );
      const localMode =
        cfg && typeof cfg === "object" ? cfg.local_setup_mode || null : null;
      const backend = String(
        (cfg && typeof cfg === "object" && cfg.local_backend) || "mlx",
      )
        .trim()
        .toLowerCase();
      const osSupported = !!localStat?.os_supported;
      const localUsable = localModeUsable({
        setupMode: localMode,
        backend,
        modelDownloaded: !!localStat?.downloaded,
        osSupported,
      });
      // Why Local is greyed out, computed where the backend + status are in
      // hand. The OS floor only applies to the bundled MLX path; Ollama and
      // the other reasons point the user to Settings to finish setup.
      const localDisabledReason = localUsable
        ? null
        : backend !== "ollama" && !osSupported
        ? "On-device model isn't available on this system."
        : "Set up a local model in Settings to enable Local mode.";
      // Private Cloud is available when EITHER the user entered their own
      // Tinfoil key OR the build carries a bundled one — mirrors the Rust
      // effective-key precedence (user key first, bundled fallback). Without
      // the bundled half, a keyed build with no user key wrongly shows
      // Private Cloud "(disabled)" and the fallback below kicks the user off
      // tee, even though inference would work.
      // Only derive key flags + mode fallback when settings actually
      // loaded. On a get_settings failure (s === null) leave envFlags and
      // mode untouched — running this on empty settings reads
      // teeKeySet=false and would stickily kick a TEE user to Local on a
      // transient blip (the fallback only moves down, never restores).
      if (s) {
        const teeKeySet = !!s.tinfoil_key_set || !!s.bundled_key_set;
        setEnvFlags({
          tinfoil_key_set: !!s.tinfoil_key_set,
          tee_key_set: teeKeySet,
          local_usable: localUsable,
          local_disabled_reason: localDisabledReason,
        });
        const localAvailable = localUsable;
        const desired = mode;
        let fallback = null;
        if (desired === "tee" && !teeKeySet) fallback = "local";
        else if (desired === "local" && !localAvailable) fallback = "tee";
        if (fallback) {
          if (fallback === "local" && !localAvailable) {
            fallback = teeKeySet ? "tee" : null;
          } else if (fallback === "tee" && !teeKeySet) {
            fallback = null;
          }
          if (fallback) setMode(fallback);
        }
      }
    } catch (e) {
      console.error("get_settings failed:", e);
    }
  }, [mode]);

  // Suspends refreshRuns for the duration of a click on the runs pane.
  // Without this, the 500ms poll + per-LLM-call pipeline-progress
  // event re-render RunRow's children mid-click; mousedown lands on a
  // span that gets detached before mouseup, and the browser drops the
  // click. Scoped to the active mousedown→mouseup window only — idle
  // hover does NOT suspend refreshes (an earlier mouseEnter/Leave
  // shape held this flag for the entire time the cursor sat in the
  // pane, which froze the run row's progress bar for fast cached
  // runs where the user naturally hovered the pane to watch the new
  // row tick).
  const hoveringRunsRef = useRef(false);

  const refreshRuns = useCallback(async () => {
    ltrace("refreshruns_fired");
    try {
      // The left panel lists ALL jobs (#1064) — pipeline runs, chat turns,
      // cache-warmups, attestations — merged newest-first by list_jobs.
      // Pipeline rows come through unchanged (rich progress intact); other
      // kinds carry a `job_kind`/`job_label` for the row's type badge.
      const list = await invokeRead("list_jobs");
      ltrace("runs_received");
      setRuns(pruneStaleAttestations(list));
    } catch (e) {
      console.error("list_jobs failed:", e);
    }
  }, []);

  // Finder-style row click. Modifier semantics:
  //   plain click  : select only this; reset anchor to this row
  //   cmd/ctrl     : toggle this row in the existing selection;
  //                  move anchor to this row
  //   shift        : range-select from runAnchorIndex to this row,
  //                  UNIONED with the existing selection (Finder
  //                  preserves cmd-click picks when you then
  //                  shift-click; clobbering them was a bug)
  // currentRunId always tracks the *last clicked* row, even on cmd-
  // click that deselects — that way the right-pane content view
  // follows what the user just touched.
  const handleSelectRun = useCallback(
    (run, index, e) => {
      // dev_tracing: marks the moment JS processes the row click.
      // Pair with `row_rendered` to distinguish "click event arrived
      // promptly" from "JS thread blocked, click queued for seconds."
      // If row_clicked lands within ms of the user's click, the JS
      // thread is responsive and any perceived freeze is downstream
      // (Rust invokes, Tauri runtime, native compositor); if it
      // lands seconds late, the WebView itself was contended.
      ltrace("row_clicked");
      const shift = !!e?.shiftKey;
      const cmd = !!(e?.metaKey || e?.ctrlKey);
      if (shift && runAnchorIndex !== null) {
        const start = Math.min(runAnchorIndex, index);
        const end = Math.max(runAnchorIndex, index);
        setSelectedRunIds((prev) => {
          // Union prior selection with the range. Finder behavior:
          // a cmd-click pick at row 1 + shift-click at row 5 should
          // yield {1, 2, 3, 4, 5} — not {2, 3, 4, 5} as the previous
          // shape produced. The anchor stays put for further shift-
          // click extension.
          const next = new Set(prev);
          for (let i = start; i <= end; i++) {
            const r = runs[i];
            if (r) next.add(r.run_id);
          }
          return next;
        });
      } else if (cmd) {
        setSelectedRunIds((prev) => {
          const next = new Set(prev);
          if (next.has(run.run_id)) next.delete(run.run_id);
          else next.add(run.run_id);
          return next;
        });
        setRunAnchorIndex(index);
      } else {
        // Plain click. If this row is already the SOLE selection,
        // toggle off → back to staging mode (user feedback: clicking
        // the lone selected run should release it). Cmd+click is
        // still the way to add/remove from a multi-row selection.
        if (
          selectedRunIds.size === 1 &&
          selectedRunIds.has(run.run_id)
        ) {
          setSelectedRunIds(new Set());
          setCurrentRunId(null);
          setRunAnchorIndex(null);
          return;
        }
        setSelectedRunIds(new Set([run.run_id]));
        setRunAnchorIndex(index);
      }
      setCurrentRunId(run.run_id);
    },
    [runs, runAnchorIndex, selectedRunIds]
  );

  // Cmd+A / Ctrl+A: select every visible run. Skipped when focus is
  // anywhere a user might be typing — INPUT/TEXTAREA/SELECT or a
  // contenteditable subtree (e.g. the rename-run inline editor below,
  // or a future search box). Without the contenteditable check we'd
  // hijack cmd+A in any rich-text field that's added later.
  useEffect(() => {
    function onKey(e) {
      if (!(e.metaKey || e.ctrlKey)) return;
      if (e.key !== "a" && e.key !== "A") return;
      const el = document.activeElement;
      if (el) {
        const tag = el.tagName;
        if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
        if (el.isContentEditable) return;
      }
      if (runs.length === 0) return;
      e.preventDefault();
      setSelectedRunIds(new Set(runs.map((r) => r.run_id)));
      setCurrentRunId(runs[runs.length - 1].run_id);
      setRunAnchorIndex(runs.length - 1);
    }
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [runs]);

  // Rename the display label of a run. Empty / whitespace-only input
  // clears the alias (back to "Run #shortId"). Persists immediately
  // to config.run_aliases — re-using the same merge-then-set_config
  // pattern as the inputs/mode persistence effect.
  const renameRun = useCallback((runId, label) => {
    const trimmed = (label || "").trim();
    setRunAliases((prev) => {
      const next = { ...prev };
      if (trimmed) next[runId] = trimmed;
      else delete next[runId];
      invoke("update_config", { patch: { run_aliases: next } }).catch((e) =>
        console.error("update_config (run_aliases):", e)
      );
      return next;
    });
  }, []);

  function clearRunSelection() {
    setSelectedRunIds(new Set());
    setCurrentRunId(null);
    setRunAnchorIndex(null);
  }

  // The "current" run drives the middle/right pane content. Derived
  // from currentRunId so it auto-resolves when runs refreshes (e.g. a
  // poll tick picks up freshly-derived state from llm-calls.jsonl).
  // When the current run is deleted from disk, the lookup returns
  // null and the panes fall back to staging mode.
  const selectedRun = useMemo(
    () => (currentRunId ? runs.find((r) => r.run_id === currentRunId) || null : null),
    [currentRunId, runs]
  );

  // When the run's vault has exactly one file under 0-inputs/, every
  // evidence span on every fact references it (the pipeline tends to
  // emit a canonical "input.txt" or similar in evidence file_path,
  // independent of the user's filename on disk). Pre-compute the
  // sole-input rel path so InputFileView can use it as a fallback
  // match — without this, the strict file_path equality fails on
  // single-file runs with non-canonical input names.
  const soleInputFile = useMemo(() => {
    const inputsDir = (runTree || []).find(
      (n) => n.is_dir && n.rel_path === "0-inputs",
    );
    if (!inputsDir) return null;
    const files = (inputsDir.children || []).filter((c) => !c.is_dir);
    return files.length === 1 ? files[0].rel_path : null;
  }, [runTree]);

  // Wiki-link + fact-source navigation: every "open this file" click
  // on a fact's source quote, a provenance tree leaf, or an inline
  // wikilink lands here with the user-facing filename. The pipeline
  // writes Stage 0 output as `<name>.md` for ALL files (e.g.
  // `barbellion-disappointed-man.txt.md`, `README.md.md`) but the
  // click target carries the original name. `normalizeNavRelPath`
  // maps it onto the on-disk shape. The anchor (with `^` already
  // stripped by splitWikiTarget) flows through to the right pane,
  // which scrolls to the matching element after the file renders.
  const navSeqRef = useRef(0);
  // Any navigation — a file opened from the tree, Back/Forward, a run
  // switch — supersedes a document lookup still in flight, so its late
  // answer never reopens the earlier target. A layout effect, so the bump
  // lands in the same commit as the navigation, before any later answer.
  useLayoutEffect(() => {
    navSeqRef.current += 1;
  }, [selectedFile, currentRunId, selectedRunIds]);
  const handleMarkdownNavigate = useCallback(
    ({ runId, relPath, anchor, chunkOffset, chunkLen, citation }) => {
      if (!runId || !relPath) return;
      const normalized = normalizeNavRelPath(relPath);
      const go = (navRunId) => {
        // Source-addressed targets — a vault `set:`/`file:`/`new:` source —
        // are NOT rows in `runs`; they render in place (the vault view /
        // overlay), so they must NOT go through the run-selection switch.
        // Only a cross-RUN hop (a chat citation into a DIFFERENT actual run)
        // needs the runs lookup + selection change. Without this guard,
        // EVERY wikilink in the vault view (runId "set:vault") failed the
        // `runs.find` and dead-ended here — links "from anywhere to
        // anywhere" silently no-op'd.
        const isSourceAddressed =
          navRunId.startsWith("set:") ||
          navRunId.startsWith("file:") ||
          navRunId.startsWith("new:");
        if (!isSourceAddressed && selectedRun?.run_id !== navRunId) {
          const target = runs.find((r) => r.run_id === navRunId);
          if (!target) return; // run isn't loaded; nothing to navigate to
          setSelectedRunIds(new Set([navRunId]));
          setCurrentRunId(navRunId);
        }
        navigateToFile({
          runId: navRunId,
          relPath: normalized,
          anchor: anchor || "",
          // Each link or citation click is its own request: clicking the
          // same target again re-runs the scroll to it (history still
          // de-dupes on file + anchor).
          navRequest: seq,
          // Only chunk citations carry this; it tells the input view to
          // mark + highlight the grounded passage at this source offset.
          ...(chunkOffset != null ? { chunkOffset } : {}),
          // The chunk's raw char length, when the embeddings run
          // persisted it: lets the input view highlight the whole chunk
          // span instead of approximating to the paragraph end.
          ...(chunkLen != null ? { chunkLen } : {}),
          // Opened from a chat citation: a missing document reads as a
          // citation the vault no longer holds, not as an error.
          ...(citation ? { citation: true } : {}),
        });
      };
      // Retarget a document target (`0-inputs/<file>`) reached from a
      // vault source (the consolidated `set:`, a `file:`, or a `new:`
      // overlay) to the per-file source that holds the document.
      // Documents are stored per file in the vault, and BOTH the vault
      // input row's selection AND the doc's fact highlights key off that
      // per-file source — so a wikilink/citation from the consolidated
      // Insights/Facts to a raw file would open the doc but leave its
      // input row un-selected + un-highlighted. A run source keeps the
      // run (its view has no vault input rows). The lookup is async: a
      // newer navigation of any kind supersedes it (`navSeqRef`).
      const seq = ++navSeqRef.current;
      const fromVaultSource =
        runId.startsWith("set:") ||
        runId.startsWith("file:") ||
        runId.startsWith("new:");
      if (fromVaultSource && normalized.startsWith("0-inputs/")) {
        vaultDocumentSource(normalized, runId).then((source) => {
          if (seq === navSeqRef.current) go(source || runId);
        });
        return;
      }
      go(runId);
    },
    [runs, selectedRun, navigateToFile]
  );

  // External URL clicks: `<a target="_blank">` does nothing inside a
  // Tauri webview (no system browser handoff). Route through the
  // opener plugin instead. Anchor (`#…`) clicks are NOT routed here —
  // those scroll within the rendered document via heading slug ids.
  const handleOpenUrl = useCallback((url) => {
    openUrl(url).catch((e) => console.error("openUrl:", e));
  }, []);

  // Initial bootstrap.
  useEffect(() => {
    refreshEnv();
    refreshRuns();
    // Seed the badge from the last persisted attestation job first (it's a
    // job — the result is on disk), so the badge is correct at launch instead
    // of flashing null → live-check.
    // Only when the attestation switch is on.
    const attestationOn = invoke("get_settings")
      .then((s) => !!s?.attestation_enabled)
      .catch(() => false);
    attestationOn.then((on) => {
      setAttestationEnabled(on);
      if (on) seedAttestationFromLastJob();
    });
    // Gate the launch verify on the host being spawned (#1135, fix A): the
    // first verify_attestation otherwise races its OWN cold sidecar spawn and
    // loses ("host exited before attestation completed" → red). Spawn one
    // canonical warm host up front, then verify — so verify reuses it instead
    // of racing. The verify would trigger this same spawn internally, so this
    // adds no new process; it just does it once, first. Best-effort: on
    // failure we still fire the verify, whose transient classification + auto-
    // recheck (fix B) recover the badge. Sanctioned attestation call site #1.
    invoke("ensure_engine_host")
      .catch(() => {})
      .finally(() => attestationOn.then((on) => on && refreshAttestation()));
    // First-run gate + config/settings, resolved together so the
    // wizard variant is known before it opens. On a build that carries
    // a bundled Tinfoil key, a fresh user gets the name-only Easy
    // Wizard (so onboarding never looks cloud-shaped); keyless builds
    // fall back to the regular key-asking wizard. Resolving these in
    // one pass also avoids briefly opening the regular wizard before
    // the bundled-key flag arrives.
    Promise.all([
      invoke("needs_wizard").catch(() => false),
      invoke("get_config").catch(() => ({})),
      invoke("get_settings").catch(() => ({})),
    ])
      .then(([needsWiz, cfg, s]) => {
        setWizardOpen(
          needsWiz ? { firstRun: true, easy: !!s?.bundled_key_set } : false
        );
        const cfgSafe = cfg && typeof cfg === "object" ? cfg : {};
        // The vault's file list. A folder from a release before the
        // single vault keeps its old list under `inputs`; it is never
        // read here, so that folder opens with an empty vault.
        if (Array.isArray(cfgSafe.vault_files)) {
          setInputs(cfgSafe.vault_files);
          fetchSizesFor(cfgSafe.vault_files);
        }
        if (cfgSafe.run_aliases && typeof cfgSafe.run_aliases === "object") {
          setRunAliases(cfgSafe.run_aliases);
        }
        // Restore persisted pane widths, merged over the defaults so a
        // partial/legacy record keeps sane values for any missing pane.
        if (cfgSafe.split_widths && typeof cfgSafe.split_widths === "object") {
          setSplitWidths((prev) => ({ ...prev, ...cfgSafe.split_widths }));
        }
        if (typeof cfgSafe.export_dir === "string" && cfgSafe.export_dir) {
          setExportDir(cfgSafe.export_dir);
        }
        if (typeof cfgSafe.import_dir === "string" && cfgSafe.import_dir) {
          setImportDir(cfgSafe.import_dir);
        }
        if (PRIVACY_SLIDER.some((s) => s.level === cfgSafe.privacy_level)) {
          setPrivacyLevel(cfgSafe.privacy_level);
        }
        if (typeof cfgSafe.mode === "string" && MODE_META[cfgSafe.mode]) {
          setMode(cfgSafe.mode);
          fireStartupBackfill(cfgSafe.mode);
        } else {
          const hasTee = !!s?.tinfoil_key_set || !!s?.bundled_key_set;
          if (hasTee) setMode("tee");
          fireStartupBackfill(hasTee ? "tee" : "local");
        }
      })
      .catch((e) => {
        console.error("bootstrap:", e);
        setWizardOpen(false);
      })
      .finally(() => setConfigLoaded(true));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // The file list and mode persist as separate narrow patches: adding a file
  // writes only the file list, never a copy of the mode read earlier.
  useEffect(() => {
    if (!configLoaded) return;
    let cancelled = false;
    invoke("update_config", { patch: { vault_files: inputs } }).catch((e) => {
      if (!cancelled) console.error("update_config (vault_files):", e);
    });
    return () => {
      cancelled = true;
    };
  }, [inputs, configLoaded]);

  useEffect(() => {
    if (!configLoaded) return;
    let cancelled = false;
    invoke("update_config", { patch: { mode } }).catch((e) => {
      if (!cancelled) console.error("update_config (mode):", e);
    });
    return () => {
      cancelled = true;
    };
  }, [mode, configLoaded]);

  // Prewarm the local prefill cache when the user ENTERS local mode OR
  // launches the app already in local mode (#1060). Both are the same intent
  // signal — about to chat locally — and this one effect covers both: it
  // fires on the transition into local AND on startup once config hydrates to
  // `mode === "local"` (configLoaded flips false→true). Depends on
  // `[mode, configLoaded]` only (NOT inputs), so it does not re-fire on every
  // edit while already local. `prewarm_local_chat` eagerly ENSURES a warm
  // sidecar exists (spawns one if none is live) so the ~model-load+preamble-
  // prefill overlaps the user's compose time instead of landing on their
  // first message — the sidecar is otherwise lazy-spawned at first-message
  // time, too late to prewarm ahead. Best-effort; the sidecar self-gates on
  // LOCAL+mlx, so correctness does not hinge on ordering vs the config write
  // above. Fires after that write so the spawned sidecar reads mode=local.
  // Fire ONCE per entry into local mode. `prewarmedRef` dedupes the
  // StrictMode double-invoke of this effect (dev mounts effects twice) so two
  // `prewarm_local_chat` calls can't race the ~ms spawn window and orphan a
  // second sidecar holding the model. Re-armed when mode leaves local, so a
  // later re-entry warms again.
  const prewarmedRef = useRef(false);
  useEffect(() => {
    if (!configLoaded) return;
    if (mode !== "local") {
      prewarmedRef.current = false;
      return;
    }
    if (prewarmedRef.current) return;
    prewarmedRef.current = true;
    invoke("prewarm_local_chat").catch((e) => {
      console.error("prewarm_local_chat:", e);
    });
  }, [mode, configLoaded]);

  useEffect(() => {
    // ci-allow:listen-guard — handler only flips a boolean modal flag;
    // a StrictMode double-subscribe double-sets the same idempotent
    // state, with no doubled-append risk like a streaming listener.
    let unlisten;
    listen("open-settings", () => setSettingsOpen(true)).then((u) => {
      unlisten = u;
    });
    return () => unlisten?.();
  }, []);

  useEffect(() => {
    // ci-allow:listen-guard — handler only flips idempotent modal
    // flags; a StrictMode double-subscribe is benign here (no streaming
    // append).
    let unlisten;
    listen("open-wizard", () => {
      setSettingsOpen(false);
      setWizardOpen({ firstRun: false });
    }).then((u) => {
      unlisten = u;
    });
    return () => unlisten?.();
  }, []);

  useEffect(() => {
    // Name-only Easy Wizard (issue #609). Same idempotent-modal-flag
    // pattern as open-wizard; the menu entry only exists on a build
    // with a bundled key, so this fires only where the flow is viable.
    // ci-allow:listen-guard
    let unlisten;
    listen("open-easy-wizard", () => {
      setSettingsOpen(false);
      setWizardOpen({ firstRun: false, easy: true });
    }).then((u) => {
      unlisten = u;
    });
    return () => unlisten?.();
  }, []);

  useEffect(() => {
    // Hourly background re-attest push (#926). The Rust timer re-runs
    // attestation every hour and emits the fresh result; without this
    // the indicator would freeze at the startup verify and read as
    // "stale". Idempotent state set — a StrictMode double-subscribe just
    // re-sets the same object. ci-allow:listen-guard
    let unlisten;
    listen("attestation-updated", (event) => {
      if (event?.payload) setAttestation(event.payload);
    }).then((u) => {
      unlisten = u;
    });
    return () => unlisten?.();
  }, []);

  // Auto-open the attestation modal on the first ok→fail transition.
  // Tracking the previous ok-state via a ref (not state) keeps the
  // open-once semantic from regressing on mode switches that re-fetch
  // the same fail.
  useEffect(() => {
    if (attestation === null) return;
    // A seeded badge (last session's persisted result) must neither arm
    // nor trigger the modal. Otherwise seeding to ok:true and then the live
    // check returning ok:false — the exact launch-time enclave blip — would
    // auto-pop the modal on every startup. Leave lastAttOkRef untouched for
    // seeded values so the arming edge only ever comes from a real result.
    if (attestation.seeded) return;
    // A transient failure must neither open the modal NOR disarm the
    // arming edge: return before touching lastAttOkRef so a real prior ok
    // stays armed for the eventual hard (non-transient) failure the bounded
    // recheck escalates to. Updating the ref on the transient would drop
    // prev true→false and swallow that genuine auto-open.
    if (attestation.transient) return;
    const prev = lastAttOkRef.current;
    const now = !!attestation.ok;
    if (prev === true && !now) setAttModalOpen(true);
    lastAttOkRef.current = now;
  }, [attestation]);

  // Bounded auto-recheck on a transient (recoverable) attestation
  // result. The Python side already retried the sigstore TUF-race
  // under a cross-process lock; by the time it returns `transient`
  // the racing sibling process is gone, so a short-delayed fresh
  // verify almost always recovers. Capped (and never auto-rechecks a
  // real ✗ failure) so a genuine prolonged outage doesn't spin.
  const attTransientRetriesRef = useRef(0);
  useEffect(() => {
    if (attestation === null) return;
    if (attestation.ok || !attestation.transient) {
      attTransientRetriesRef.current = 0;
      return;
    }
    if (attTransientRetriesRef.current >= 3) return;
    const n = (attTransientRetriesRef.current += 1);
    const t = setTimeout(refreshAttestation, 1500 * n);
    return () => clearTimeout(t);
  }, [attestation, refreshAttestation]);

  // Only live PIPELINE runs drive the refresh loop. `runs` comes from
  // list_jobs, which merges record-backed jobs (prewarm/local-cache-warmup,
  // attestation, chat) whose status is a STATIC field written by the job
  // itself. When such a job's process dies before finalizing, its record is
  // stuck at "running" forever (no liveness reconciliation) — and counting
  // it here pinned `hasActive` true, keeping the 500ms poll running at idle
  // and driving the WebKit native-memory climb behind the post-lock greyout
  // (#1115). The loop exists to track live pipeline runs; a warmup or
  // attestation job finishing changes neither the runs tree nor the vault,
  // so scope hasActive to job_kind === "pipeline".
  const activeModes = new Set(
    runs
      .filter((r) => r.status === "running" && r.job_kind === "pipeline")
      .map((r) => r.mode)
      .filter(Boolean),
  );
  const hasActive = activeModes.size > 0;
  // While any run is active, poll the runs list on a fixed cadence so
  // status/progress stays live even through a quiet stretch with no
  // pipeline-progress events. The poll funnels through the SAME
  // coalescer as the event path (`scheduleRefreshersRef.current.runs`)
  // instead of calling `refreshRuns()` directly. The shared single
  // in-flight timer then dedupes a poll tick against an event burst,
  // so `list_runs` fires at most once per coalescing window no matter
  // how many sources asked. Calling `refreshRuns()` directly here was
  // the defect: the poll and the event coalescer issued independent,
  // uncoordinated `list_runs` round-trips on every tick (~2/s of poll
  // refreshes stacked on top of the event-driven ones), each a full
  // Rust round-trip + runs-pane re-render. Hover-skip is enforced
  // inside the coalescer's timer at fire-time, so it's dropped here.
  useEffect(() => {
    if (!hasActive) return;
    const id = setInterval(() => {
      scheduleRefreshersRef.current.runs();
      // The default vault pane live-refreshes off refreshTick, which
      // only the file refresher bumps. A hosted job's pipeline-progress
      // events don't reliably reach the frontend, so without a poll-side
      // bump the vault sat frozen mid-job — its per-stage-published
      // records only appeared on a manual remount (select another run +
      // back). Funnel through the same coalescer so it stays one fetch
      // per window.
      scheduleRefreshersRef.current.file();
    }, 500);
    return () => clearInterval(id);
  }, [hasActive]);

  // Coalesce pipeline-progress events. The runner fires one event per
  // JSON pipeline line (LLM-call boundary, stage transition, live-token
  // heartbeat); with parallel batches in flight that can be 10+/sec.
  // Each event without throttling re-fetches list_runs, the run tree,
  // and re-renders every RunRow — which made the app feel frozen
  // during long runs. Throttle approach: a single in-flight timer per
  // refresher; subsequent events (and poll ticks — see above) while
  // the timer is queued are dropped. One coalesced refresh per window
  // serves every source.
  const treeRefreshTimerRef = useRef(null);
  const runsRefreshTimerRef = useRef(null);
  const factsRefreshTimerRef = useRef(null);
  const fileRefreshTimerRef = useRef(null);
  // Hold a stable ref to the currently-selected run_id so the timer
  // body can re-check at fire-time instead of relying on whatever
  // run was selected when the closure was scheduled. Without this,
  // a pipeline-progress event for run A schedules a refresh, the
  // user switches to run B before the 500ms timer fires, the timer
  // fires against A's run_id, and the result clobbers B's tree.
  const selectedRunIdRef = useRef(selectedRun?.run_id ?? null);
  useEffect(() => {
    selectedRunIdRef.current = selectedRun?.run_id ?? null;
  }, [selectedRun?.run_id]);
  const scheduleTreeRefresh = useCallback(() => {
    if (treeRefreshTimerRef.current) return;
    treeRefreshTimerRef.current = setTimeout(() => {
      treeRefreshTimerRef.current = null;
      const runId = selectedRunIdRef.current;
      if (!runId) return;
      invokeRead("list_run_tree", { runId })
        .then((t) => {
          // Re-check at resolve-time: if the user switched runs while
          // the fetch was in flight, drop the stale result.
          if (selectedRunIdRef.current !== runId) return;
          const tree = Array.isArray(t) ? t : [];
          setRunTree(tree);
          // Auto-open any NEWLY-APPEARED top-level dir. On in-flight
          // runs the tree gains 1-facts, 3-patterns, the 2-entities
          // parent, etc. as each stage materializes; without this
          // they'd render collapsed because only the initial-select
          // effect seeded openDirs. (Type groups nested under
          // 2-entities are NOT auto-opened — they default closed like
          // fact topics; treeDefaultDirs only walks top-level dirs.)
          // `seenTopDirsRef` tracks which dirs we've already
          // auto-handled, so a dir the user explicitly closes after
          // auto-open stays closed across refreshes.
          const seen = seenTopDirsRef.current;
          const { all, toOpen: openable } = treeDefaultDirs(tree);
          const newlyArrived = all.filter((r) => !seen.has(r));
          if (newlyArrived.length > 0) {
            for (const r of newlyArrived) seen.add(r);
            const openableSet = new Set(openable);
            const toOpen = newlyArrived.filter((r) => openableSet.has(r));
            if (toOpen.length > 0) {
              setOpenDirs((prev) => {
                const next = new Set(prev);
                for (const r of toOpen) next.add(r);
                return next;
              });
            }
          }
        })
        .catch(() => {});
    }, 500);
  }, []);
  const scheduleRunsRefresh = useCallback(() => {
    if (runsRefreshTimerRef.current) {
      ltrace("scheduleruns_skipped_pending");
      return;
    }
    ltrace("scheduleruns_armed");
    runsRefreshTimerRef.current = setTimeout(() => {
      runsRefreshTimerRef.current = null;
      ltrace(
        hoveringRunsRef.current
          ? "scheduleruns_fired_hovering"
          : "scheduleruns_fired",
      );
      if (!hoveringRunsRef.current) refreshRuns();
    }, 250);
  }, [refreshRuns]);
  // Re-fetch runFacts for the in-flight run on each pipeline-progress
  // burst. read_run_facts now reads the per-topic JSONL bucket files
  // directly (in-flight + canonical), so this lights up InputFileView
  // marks as new facts arrive during extract.
  const scheduleFactsRefresh = useCallback(() => {
    if (factsRefreshTimerRef.current) return;
    factsRefreshTimerRef.current = setTimeout(() => {
      factsRefreshTimerRef.current = null;
      const runId = selectedRunIdRef.current;
      if (!runId) return;
      invokeRead("read_run_facts", { runId })
        .then((facts) => {
          if (selectedRunIdRef.current !== runId) return;
          setRunFacts((prev) => ({
            ...prev,
            [runId]: Array.isArray(facts) ? facts : [],
          }));
        })
        .catch(() => {});
    }, 500);
  }, []);
  // Refresh the open file on each pipeline-progress burst. Stage views
  // (FactsView, EntityView, …) react to refreshTick by re-fetching
  // their structured data from per-stage Tauri commands. Raw inputs
  // still flow through read_run_file → fileContent.
  const scheduleFileRefresh = useCallback(() => {
    if (fileRefreshTimerRef.current) return;
    fileRefreshTimerRef.current = setTimeout(() => {
      fileRefreshTimerRef.current = null;
      // Bump on EVERY progress burst, before any selection guard: stage
      // views AND the default vault view (VaultPane, which has no
      // selectedRun/file) consume refreshTick to re-fetch. Gating this
      // on a selected file is what left the vault view frozen while a
      // job wrote intermediate results.
      setRefreshTick((t) => t + 1);
      const file = selectedFileRef.current;
      if (!file) return;
      if (!/^0-inputs\//.test(file.relPath)) return;
      // `file.runId` is a browse source token (run_id / set:/file:);
      // read_source_file resolves all three, so an open VAULT doc
      // live-refreshes like a run doc (read_run_file errored + no-op'd
      // on set:/file: sources — reviewer follow-up).
      invokeRead("read_source_file", {
        source: file.runId,
        relPath: file.relPath,
      })
        .then((text) => {
          // Drop stale results if the user clicked away mid-fetch.
          const live = selectedFileRef.current;
          if (!live || live.runId !== file.runId || live.relPath !== file.relPath) {
            return;
          }
          setFileContent(typeof text === "string" ? text : "");
        })
        .catch(() => {});
    }, 500);
  }, []);
  useEffect(() => () => {
    if (treeRefreshTimerRef.current) {
      clearTimeout(treeRefreshTimerRef.current);
      treeRefreshTimerRef.current = null;
    }
    if (runsRefreshTimerRef.current) {
      clearTimeout(runsRefreshTimerRef.current);
      runsRefreshTimerRef.current = null;
    }
    if (factsRefreshTimerRef.current) {
      clearTimeout(factsRefreshTimerRef.current);
      factsRefreshTimerRef.current = null;
    }
    if (fileRefreshTimerRef.current) {
      clearTimeout(fileRefreshTimerRef.current);
      fileRefreshTimerRef.current = null;
    }
  }, []);

  // Stable handler for `pipeline-progress` so the listen() registration
  // only happens once at mount. Earlier this effect listed
  // `scheduleTreeRefresh` in its deps; every time selectedRun changed,
  // the schedule callback was re-created, this effect re-ran, the old
  // listener was torn down and a new one registered. listen() is async,
  // so during the gap the user could miss progress events for the
  // newly-selected in-flight run — symptom: "live updates not
  // consistently appearing." Reading through refs sidesteps the race.
  const scheduleRefreshersRef = useRef({
    runs: scheduleRunsRefresh,
    tree: scheduleTreeRefresh,
    facts: scheduleFactsRefresh,
    file: scheduleFileRefresh,
  });
  useEffect(() => {
    scheduleRefreshersRef.current = {
      runs: scheduleRunsRefresh,
      tree: scheduleTreeRefresh,
      facts: scheduleFactsRefresh,
      file: scheduleFileRefresh,
    };
  }, [scheduleRunsRefresh, scheduleTreeRefresh, scheduleFactsRefresh, scheduleFileRefresh]);
  useEffect(() => {
    let unlisten;
    let cancelled = false;
    ltrace("pipeline_progress_listener_registering");
    listen("pipeline-progress", () => {
      ltrace("pipeline_progress_event");
      // All refreshers go through their own timer-coalesce; no
      // direct invoke fires from the event handler itself.
      scheduleRefreshersRef.current.runs();
      scheduleRefreshersRef.current.tree();
      scheduleRefreshersRef.current.facts();
      scheduleRefreshersRef.current.file();
    }).then((u) => {
      ltrace("pipeline_progress_listener_registered");
      if (cancelled) {
        u?.();
      } else {
        unlisten = u;
      }
    });
    return () => {
      cancelled = true;
      unlisten?.();
    };
  }, []);

  // Reset middle + right pane state on every selectedRun change so
  // the previous run's tree, file-tree expansion, selected file, and
  // back/forward history can't bleed into the new run's view. Keyed
  // on `selectedRun?.run_id` (not the object reference) so unrelated
  // re-renders that produce a fresh `selectedRun` object via
  // `useMemo` don't re-fire. Cancels any pending tree-refresh timer
  // queued against the prior run before kicking off the fresh fetch.
  //
  // Must be useLayoutEffect, not useEffect. The reset state writes
  // need to land BEFORE the browser paints the click-induced render;
  // a useEffect runs post-paint, so the run-switch click commits a
  // frame where selectedRun = B but selectedFile, runTree, and
  // fileContent still reference run A. On real Tauri (WKWebView with
  // unbatched paint cadence) that frame is observable as A's tree +
  // A's markdown body bleeding into the new run's panes — exactly
  // the "Never run A's tree, even briefly" / "Never auto-renders run
  // A's previously-selected file" wording in the issue. Vitest's
  // act() wrapper masks this because it flushes effects inside
  // fireEvent / userEvent.click, so behavioural tests pass under
  // either timing.
  useLayoutEffect(() => {
    if (treeRefreshTimerRef.current) {
      clearTimeout(treeRefreshTimerRef.current);
      treeRefreshTimerRef.current = null;
    }
    setRunTree([]);
    setOpenDirs(new Set());
    seenTopDirsRef.current = new Set();
    // Anti-bleed (issue #83): a manual run-switch must drop the prior
    // run's open file. But a chat citation into a DIFFERENT (bound)
    // run switches the selected run AND sets `selectedFile` to a
    // target that already belongs to the run we're switching TO, in
    // the same commit — that file is the intended destination, not
    // stale bleed. Clearing it there is the cross-run "file lands
    // empty" defect. Only drop the file when it belongs to a
    // different run than the one now selected; a genuine manual
    // switch still clears (its file points at the OLD run).
    if (selectedFile && selectedFile.runId !== selectedRun?.run_id) {
      setSelectedFile(null);
    }
    setFileHistory([]);
    setFileHistoryIdx(-1);
    if (!selectedRun) return;
    let cancelled = false;
    invokeRead("list_run_tree", { runId: selectedRun.run_id })
      .then((t) => {
        if (cancelled) return;
        const tree = Array.isArray(t) ? t : [];
        setRunTree(tree);
        // Default every top-level dir open EXCEPT inputs (the source
        // files the user already knows about — they just queued the
        // run). The 2-entities parent now auto-opens like
        // facts/patterns so the per-type breakdown + counts show
        // without a click (#603); the type groups under it stay
        // closed (user clicks a type, like a fact topic). Seed
        // seenTopDirsRef with every top-level dir we saw at first
        // fetch (incl. inputs + the entities parent), so the refresh
        // path only auto-opens dirs that arrive LATER (in-flight
        // runs) and never re-opens one the user explicitly closed.
        const { all, toOpen } = treeDefaultDirs(tree);
        seenTopDirsRef.current = new Set(all);
        setOpenDirs(new Set(toOpen));
      })
      .catch(() => {
        if (!cancelled) setRunTree([]);
      });
    // Fetch the run's facts on selection. For finished runs the cache
    // makes re-clicks instant; for in-flight runs we always re-fetch
    // so the InputFileView marks pick up newly-extracted facts. The
    // pipeline-progress-driven scheduleFactsRefresh keeps it fresh
    // while the user holds this run selected.
    const isRunning = selectedRun.status === "running";
    if (isRunning || !(selectedRun.run_id in runFacts)) {
      invokeRead("read_run_facts", { runId: selectedRun.run_id })
        .then((facts) => {
          if (cancelled) return;
          setRunFacts((prev) => ({
            ...prev,
            [selectedRun.run_id]: Array.isArray(facts) ? facts : [],
          }));
        })
        .catch(() => {
          if (cancelled) return;
          setRunFacts((prev) => ({ ...prev, [selectedRun.run_id]: [] }));
        });
    }
    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selectedRun?.run_id]);

  // Reveal a navigated-to record in the RUN tree: when selectedFile
  // points into the current run, open every ancestor dir on the path to
  // it (a wikilink/citation hop lands on a record whose group may be
  // collapsed). The leaf's `.selected` row then scrolls itself into view
  // (TreeNode). Tree-click navigation already has its ancestors open, so
  // this is a no-op there — it only expands closed groups on hops.
  useEffect(() => {
    if (!selectedFile || !runTree.length) return;
    if (selectedFile.runId !== selectedRun?.run_id) return;
    const keys = ancestorKeysForTarget(runTree, selectedFile.relPath);
    if (!keys.length) return;
    setOpenDirs((prev) => {
      if (keys.every((k) => prev.has(k))) return prev; // already open
      const next = new Set(prev);
      keys.forEach((k) => next.add(k));
      return next;
    });
  }, [selectedFile, runTree, selectedRun?.run_id]);

  // Load file content when the user clicks a file in the run tree.
  // Only 0-inputs/* paths flow through read_run_file → fileContent.
  // Stage views (1-facts, 2-entities, 3-patterns, 4-insights, 5-actions)
  // fetch their own structured data via per-stage Tauri commands —
  // see MarkdownPreview's dispatch.
  useEffect(() => {
    if (!selectedFile) {
      setFileContent("");
      setFileError(null);
      return;
    }
    if (!/^0-inputs\//.test(selectedFile.relPath)) {
      setFileContent("");
      setFileError(null);
      return;
    }
    let cancelled = false;
    // `selectedFile.runId` is a browse source token — a run_id, or a
    // vault `set:<id>` / `file:<key>`. read_source_file resolves all
    // three (bare token → run dir), so run + vault documents load the
    // same way.
    //
    // Per-file fallback: preprocessed documents are stored PER FILE in
    // the vault, at `file-<original-name>/stages/00-ingestion/documents/`
    // — NOT aggregated into every run dir or the set. A chunk citation
    // over the vault-wide chat often pins a run that didn't ingest the
    // cited file, so its run dir 404s ("file not available"). On a miss,
    // retry against the vault file source that holds the document.
    const relPath = selectedFile.relPath;
    const primary = selectedFile.runId;
    invokeRead("read_source_file", { source: primary, relPath })
      .catch((e) =>
        vaultDocumentSource(relPath, primary).then((fileSource) => {
          if (fileSource && primary !== fileSource) {
            return invokeRead("read_source_file", { source: fileSource, relPath });
          }
          throw e;
        })
      )
      .then((text) => {
        if (cancelled) return;
        setFileContent(typeof text === "string" ? text : "");
        setFileError(null);
      })
      .catch((e) => {
        if (cancelled) return;
        setFileContent("");
        setFileError(String(e?.message || e));
      });
    return () => {
      cancelled = true;
    };
  }, [selectedFile]);

  // Fetch size for newly-added paths and merge into the inputSizes
  // cache. Failures (missing path, permission error) collapse to 0
  // server-side so the UI never blanks out — a missing entry just
  // omits the size span on that row.
  const fetchSizesFor = useCallback(async (paths) => {
    if (!paths.length) return [];
    try {
      const results = await invokeRead("stat_paths", { paths });
      setInputSizes((prev) => {
        const next = { ...prev };
        for (const r of results || []) {
          if (r && typeof r.path === "string") next[r.path] = r.size_bytes ?? 0;
        }
        return next;
      });
      // Fold the exists flag into the dead-input set — add a path that's
      // gone, clear one that's back (a Relocate or a re-created file).
      setMissingInputs((prev) => {
        let changed = false;
        const next = new Set(prev);
        for (const r of results || []) {
          if (!r || typeof r.path !== "string") continue;
          if (r.exists === false) {
            if (!next.has(r.path)) { next.add(r.path); changed = true; }
          } else if (next.has(r.path)) {
            next.delete(r.path); changed = true;
          }
        }
        return changed ? next : prev;
      });
      return results || [];
    } catch {
      // stat_paths is purely cosmetic — silently skip on error.
      return [];
    }
  }, []);

  // Re-existence-check the config inputs on every panel refresh (startup is
  // covered by the bootstrap fetchSizesFor). A file deleted out from under
  // us then flips to the red "source missing" state without a restart.
  useEffect(() => {
    if (!configLoaded) return;
    const paths = inputsRef.current;
    if (paths?.length) fetchSizesFor(paths);
  }, [refreshTick, configLoaded, fetchSizesFor]);

  // "Is this a newer version?": asked about a file being added whose text
  // keeps most of one loaded file. Resolves true for Reload, false for the
  // default, Add as a separate file (also Escape or a click outside).
  // Questions from two adds wait for each other.
  const askChainRef = useRef(Promise.resolve());
  // The latest reloadCarrying (defined with the reload menu, below).
  const reloadCarryingRef = useRef(null);
  const askNewerVersion = useCallback(({ path, of, unchanged }) => {
    const [a, b] = [displayBasename(of), displayBasename(path)];
    const pct = Math.floor(unchanged * 100 + 1e-9);
    const asked = askChainRef.current.then(
      () =>
        new Promise((resolve) =>
          setConfirmDialog({
            title: `Adding “${b}”`,
            message:
              `This looks like a newer version of “${a}”: ${pct}% of it is unchanged. ` +
              `Reload from it (“${a}” is removed once it has loaded), or add it as a separate file?`,
            confirmLabel: "Reload",
            cancelLabel: "Add as a separate file",
            focusCancel: true,
            onConfirm: () => {
              setConfirmDialog(null);
              resolve(true);
            },
            onCancel: () => resolve(false),
          }),
        ),
    );
    askChainRef.current = asked;
    return asked;
  }, []);

  // Stage-time validation common to all three entry paths (picker,
  // folder, drop). Stat the candidates so the size check runs against
  // real bytes, then filter through validateInputs. Accepted paths
  // merge into the staging list; rejected paths populate the modal
  // (issue #156). Centralizing here keeps the three entry points in
  // sync — a new rejection rule lands once and applies everywhere.
  const stageCandidates = useCallback(async (candidates, { folder = false, skipped = [] } = {}) => {
    if (!candidates?.length) return;
    const stats = await fetchSizesFor(candidates);
    // stat_paths returns [{ path, size_bytes }, …]. Build a lookup so
    // validateInputs sees the same size the staging row will show, and
    // fall back to undefined when a stat result is missing — the
    // validator skips the size check in that case (still classifies on
    // extension/system rules so we don't leak `.DS_Store` into staging
    // when stat_paths failed).
    const statByPath = new Map();
    for (const r of Array.isArray(stats) ? stats : []) {
      if (r && typeof r.path === "string") statByPath.set(r.path, r);
    }
    const pathsWithSizes = candidates.map((p) => ({
      path: p,
      size: statByPath.get(p)?.size_bytes,
      exists: statByPath.get(p)?.exists,
    }));
    const { accepted, rejected } = validateInputs(pathsWithSizes);
    // Split accepted into genuinely-new vs already-staged. Read prior
    // state via inputsRef so this is a pure pre-state computation (no
    // side effect inside the setInputs updater). Paths already in the
    // list surface in the "already imported" modal group; within-batch
    // repeats of a not-yet-staged path collapse silently to one row.
    const existing = new Set(inputsRef.current);
    const seen = new Set(existing);
    const added = [];
    const dupes = [];
    for (const p of accepted) {
      if (existing.has(p)) {
        dupes.push(p);
      } else if (!seen.has(p)) {
        seen.add(p);
        added.push(p);
      }
    }
    // One engine check on the files being added: which not to add (empty,
    // unsupported, or a loaded file's text again), and which look like a
    // newer version of a loaded file. A check that fails answers nothing:
    // the files are added as before.
    let versions = [];
    if (added.length) {
      const check = await invokeRead("check_added_files", {
        paths: [...added],
        loaded: [...existing],
      }).catch(() => null);
      for (const { path, reason } of Array.isArray(check?.refusals) ? check.refusals : []) {
        const i = added.indexOf(path);
        if (i >= 0) {
          added.splice(i, 1);
          rejected.push({ path, reason });
        }
      }
      versions = (Array.isArray(check?.versions) ? check.versions : []).filter((v) =>
        added.includes(v.path),
      );
      for (const v of versions) added.splice(added.indexOf(v.path), 1);
    }
    // Files that are neither are added at once; a newer version waits for
    // its answer, without holding up the rest of the batch. While this
    // batch's questions are open, its files whose reading fails to start
    // are held for the one summary after them.
    let holding = versions.length > 0;
    const held = [];
    let heldRemoved = 0;
    // A report not yet closed (another add's, or this one's) is added to,
    // never replaced; this add's count joins it once.
    let imported = added.length;
    let counted = false;
    const report = (items, removed = 0) => {
      const delta = counted ? -removed : imported;
      counted = true;
      setRejectedFiles((prev) => ({
        items: [...(prev?.items || []), ...items],
        imported: Math.max(0, (prev?.imported ?? 0) + delta),
        folder: folder || !!prev?.folder,
      }));
    };
    const addFiles = (paths) => {
      newlyAddedInputsRef.current = paths;
      // Persisted record of paths added THIS session (never cleared, unlike
      // newlyAddedInputsRef which the highlight effect wipes right away).
      // The first-file content auto-open needs it to still be true seconds
      // later when the file finishes ingesting.
      for (const p of paths) sessionAddedInputsRef.current.add(p);
      // Append in arrival order so display-order == append-order: the
      // new rows land contiguously at the bottom, which StagingPane
      // scrolls to and transient-highlights. The defensive dedupe
      // guards a stale-ref race without re-introducing a side effect.
      setInputs((prev) => {
        const s = new Set(prev);
        const fresh = paths.filter((p) => !s.has(p));
        return fresh.length ? [...prev, ...fresh] : prev;
      });
      // Only signal scroll+highlight when at least one file is
      // genuinely new — a pure-duplicate batch leaves the list put.
      setInputsHighlightTick((t) => t + 1);
      // Fast-ingest background job (#618 Job 1): the added files
      // become chat-usable via RAG within seconds, before any Run
      // click. Fire-and-forget — the job shows up in the runs panel
      // via the normal spawn/progress path; a spawn failure surfaces
      // there, not as a staging error.
      // register: these files join `inputs` before any job starts.
      invoke("run_fast_ingest", { paths, mode, register: true })
        .then((res) => {
          // Nudge the runs + tree fetch as soon as the job is submitted
          // (the run is registered before the command returns) so the
          // file's fast-ingest animation — name pulse + spinner — starts
          // right away, instead of waiting for the job's first progress
          // event to arrive on its own.
          scheduleRefreshersRef.current.runs();
          scheduleRefreshersRef.current.tree();
          // Files whose job didn't start are registered and stay listed;
          // say which, so the user can Refresh them.
          const failed = (Array.isArray(res?.failed) ? res.failed : []).map(
            ({ path, error }) => ({
              path,
              reason: `added, but reading didn't start; select it and Reload (${error})`,
            }),
          );
          if (failed.length && holding) held.push(...failed);
          else if (failed.length) report(failed);
        })
        .catch((e) => {
          // Registration refused, so nothing was submitted: take the rows
          // back out and list them as not added (the inputs save that
          // follows persists their removal), so adding them again is a
          // plain retry.
          console.error("run_fast_ingest (add):", e);
          const failed = new Set(paths);
          setInputs((prev) => prev.filter((p) => !failed.has(p)));
          const reason = `could not be added (${e?.message || e})`;
          const items = paths.map((p) => ({ path: p, reason }));
          if (holding) {
            held.push(...items);
            heldRemoved += paths.length;
            return;
          }
          if (!counted) imported -= paths.length;
          report(items, paths.length);
        });
    };
    if (added.length) addFiles(added);
    const notAdded = [
      ...rejected,
      ...skipped,
      ...dupes.map((p) => ({ path: p, reason: "already imported" })),
    ];
    // Ask about each newer version in turn; the files not added are listed
    // once every question is answered.
    for (const v of versions) {
      const reload = await askNewerVersion(v);
      if (!reload) {
        addFiles([v.path]);
        imported += 1;
        continue;
      }
      const out = await reloadCarryingRef.current(v.of, v.path);
      if (out?.stage === "done") imported += 1;
      else notAdded.push({ path: v.path, reason: out?.reason || "could not reload from it" });
    }
    holding = false;
    notAdded.push(...held);
    imported -= heldRemoved;
    // The "X imported" summary is only meaningful for a folder load
    // (bulk, opaque) — a file pick is explicit about what was chosen.
    if (notAdded.length) {
      report(notAdded);
    }
  }, [fetchSizesFor, mode, askNewerVersion]);

  // Startup reconciliation backfill: once per app launch, fast-ingest
  // every tracker-known file that still has no completed ingestion-fast
  // job (crash recovery + pre-Job-1 vaults). Fired AFTER config
  // resolution so it runs with the user's real mode (at mount the mode
  // state is still the "local" default). This is ONE fast job PER
  // FILE: fetch the backlog, hand it to run_fast_ingest, which
  // fans out one job per path — no batch reconciliation job. Empty
  // backlog → nothing fires.
  const backfillFiredRef = useRef(false);
  const fireStartupBackfill = useCallback((resolvedMode) => {
    if (backfillFiredRef.current) return;
    backfillFiredRef.current = true;
    invokeRead("staged_files_needing_ingest")
      .then((paths) => {
        if (Array.isArray(paths) && paths.length) {
          invoke("run_fast_ingest", { paths, mode: resolvedMode }).catch(
            () => {},
          );
        }
      })
      .catch(() => {})
      .finally(() => {
        // Set-level half of the startup rebuild: a set whose vault
        // store is missing re-consolidates (should_consolidate
        // Condition C) — fired here so it happens at launch, not at
        // the scheduler's first 15-min tick. Ordering is safe: while
        // the per-file ingests above run, Condition C holds off, and
        // each job's completion re-fires this same check — so
        // ingestion first, then consolidation.
        invoke("recheck_consolidation").catch(() => {});
      });
  }, []);

  // Record the source directory of a successful import. update_config
  // merges import_dir server-side under a lock, so an export persisting
  // its own keys between two imports can't drop this one. Last-wins: a
  // single slot, overwritten by each import.
  const persistImportDir = useCallback(
    (dir) => {
      if (!dir || dir === importDir) return;
      setImportDir(dir);
      invoke("update_config", { patch: { import_dir: dir } }).catch((e) =>
        console.error("update_config (import dir):", e)
      );
    },
    [importDir]
  );

  function deselectAllInputs() {
    setSelectedInputs(new Set());
    setLastSelectedIndex(null);
  }

  // Add paths from the Add picker or a drop. Both can mix files and
  // folders, so route through expand_paths, which flattens folders (the
  // folder-walk rules live there) and passes files through unchanged.
  // Stage-time validation (whitelist + size + system files) happens in
  // stageCandidates, so both share the same rejection modal.
  // `refused`: items already turned away before the walk (ignored-pop-up
  // rows), shown with whatever the walk skips.
  const addPaths = useCallback(async (paths, refused = []) => {
    if (!paths?.length) {
      if (refused.length) setRejectedFiles({ items: refused, imported: 0, folder: false });
      return;
    }
    // Only expand_paths' output is ever staged: a raw selection can hold
    // folders, which must never reach validation or ingest as inputs.
    let out;
    try {
      out = await invokeRead("expand_paths", { paths });
      if (!Array.isArray(out?.files) || !Array.isArray(out?.skipped)) {
        throw new Error(`unexpected result: ${JSON.stringify(out)}`);
      }
    } catch (e) {
      console.error("expand_paths:", e);
      alert(`Nothing was added: couldn't read the selection.\n\n${String(e?.message || e)}`);
      return;
    }
    const expanded = out.files;
    // What the folder walk left out (hidden entries, links, unreadable
    // folders), each with its reason: shown in the "ignored" pop-up.
    const skipped = [...refused, ...out.skipped];
    if (!expanded.length) {
      // Something was chosen but holds no files to add: say so (with
      // what the walk skipped, if anything) instead of doing nothing.
      setRejectedFiles({
        items: skipped.length
          ? skipped
          : paths.map((p) => ({ path: p, reason: "no readable files found" })),
        imported: 0,
        folder: true,
      });
      return;
    }
    // A "folder" load when expand_paths flattened a directory — i.e.
    // the expanded set differs from what was given.
    const folder =
      skipped.length > 0 ||
      expanded.length !== paths.length ||
      expanded.some((p, i) => p !== paths[i]);
    await stageCandidates(expanded, { folder, skipped });
    // Last-wins: the parent of the last item given (the most recent
    // click, best predictor of where the next add goes). For a folder
    // that is the directory it sits in.
    persistImportDir(dirname(paths[paths.length - 1]));
    // An add signals "I want to add input" — return to the neutral
    // staging view so the user sees the inputs list, not whatever run
    // they were inspecting. No-op when nothing is selected.
    setSelectedRunIds(new Set());
    setCurrentRunId(null);
    setRunAnchorIndex(null);
    setDetailsModalRunId(null);
  }, [stageCandidates, persistImportDir]);

  // ── Input picker ──────────────────────────────────────────────────────────
  // One native panel for files, folders or a mix; empty on cancel. A picked
  // package (an app, a Photos library) shows as one file in the panel, so
  // it is refused rather than walked into like a folder.
  async function pickInputs() {
    const { paths = [], packages = [] } =
      (await invoke("pick_inputs", { defaultPath: importDir || null })) || {};
    const refused = packages.map((p) => ({
      path: p,
      reason: "App or library package (not opened)",
      kind: "file",
    }));
    await addPaths(paths, refused);
  }

  // Tauri 2 webview drag-drop event. Tauri 2 default is dragDropEnabled,
  // which routes the OS-level drop to this listener with absolute file
  // paths in the payload (browser DataTransfer is empty under Tauri).
  useEffect(() => {
    let unlisten;
    let cancelled = false;
    (async () => {
      try {
        const webview = getCurrentWebview();
        const off = await webview.onDragDropEvent((event) => {
          const t = event?.payload?.type;
          if (t === "enter" || t === "over") {
            setIsDragOver(true);
          } else if (t === "leave") {
            setIsDragOver(false);
          } else if (t === "drop") {
            setIsDragOver(false);
            const paths = event?.payload?.paths || [];
            addPaths(paths);
          }
        });
        if (cancelled) off?.();
        else unlisten = off;
      } catch (e) {
        console.error("onDragDropEvent:", e);
      }
    })();
    return () => {
      cancelled = true;
      unlisten?.();
    };
  }, [addPaths]);

  // Shift-click anchor for range select — preserved from the pre-3pane
  // layout. Without this, picking 50 files out of 200 means 50 clicks
  // (Finder muscle memory expects shift-click ranges).
  const [lastSelectedIndex, setLastSelectedIndex] = useState(null);
  function handleStagingRowClick(index, path, shiftKey) {
    if (shiftKey && lastSelectedIndex !== null && inputs.length > 0) {
      const start = Math.min(lastSelectedIndex, index);
      const end = Math.max(lastSelectedIndex, index);
      setSelectedInputs((prev) => {
        const next = new Set(prev);
        for (let i = start; i <= end; i++) {
          const p = inputs[i];
          if (p !== undefined) next.add(p);
        }
        return next;
      });
    } else {
      setSelectedInputs((prev) => {
        const next = new Set(prev);
        if (next.has(path)) next.delete(path);
        else next.add(path);
        return next;
      });
      setLastSelectedIndex(index);
    }
  }

  function askRemoveSelectedInputs() {
    askRemoveInputs([...selectedInputs]);
  }

  // Remove `paths` (the checked files, or one right-clicked row).
  function askRemoveInputs(paths) {
    const n = paths.length;
    if (n === 0) return;
    setConfirmDialog({
      title: n === 1 ? "Remove this file?" : `Remove ${n} files?`,
      message:
        "They'll be dropped from the Inputs list and their data leaves the vault. The files themselves aren't deleted from disk.",
      confirmLabel: "Yes, remove",
      onConfirm: async () => {
        // Per-file deletion cascade (#618): vector rows out of every
        // live set db + tombstone in the files tracker. Best-effort —
        // a staged-but-never-ingested path has nothing to cascade and
        // the backend errors benignly.
        const targets = [...paths];
        const gone = new Set(targets);
        // Optimistic UI: drop the rows + close the dialog immediately.
        setInputs((prev) => prev.filter((p) => !gone.has(p)));
        setInputSizes((prev) => {
          const next = { ...prev };
          for (const p of targets) delete next[p];
          return next;
        });
        setSelectedInputs((prev) => new Set([...prev].filter((p) => !gone.has(p))));
        setLastSelectedIndex(null);
        setConfirmDialog(null);
        // Delete SEQUENTIALLY, matching the CLI (whose cascades run one at
        // a time): running the per-file cascades in parallel races the
        // shared set-membership rewrite AND makes each intermediate state
        // look consolidation-ready.
        for (const p of targets) {
          // eslint-disable-next-line no-await-in-loop
          await invoke("delete_ingested_file", { fileRef: p }).catch(() => {});
        }
        // ONE consolidation re-check against the FINAL membership (the
        // per-file cascade no longer re-checks, so a batch never spawns a
        // consolidation for an intermediate set): a shrink that stays >=2
        // re-consolidates survivors; below the gate the cascade already
        // dropped the set-vault and this finds nothing ready. Mirrors the
        // CLI `delete` verb's single post-cascade `_consolidate_ready`.
        await invoke("recheck_consolidation").catch(() => {});
        // Removing either side of a replacement ends it.
        refreshReplacements();
        // Refresh both surfaces: the jobs list (a re-consolidation may have
        // spawned) and the vault pane. A below-gate drop runs NO job, so
        // no pipeline-progress bumps refreshTick — without this explicit
        // bump the now-deleted set-vault would linger until app restart.
        refreshRuns();
        setRemovals((n) => n + 1);
        setRefreshTick((t) => t + 1);
      },
    });
  }

  // Reload: read each file again where it is; only what changed, in the
  // file or in the models, is redone. A missing file has nothing to read
  // and is skipped (it needs Reload from a different file…).
  function reloadInputs(paths) {
    const live = paths.filter((p) => !missingInputs.has(p));
    if (!live.length) return;
    invoke("run_fast_ingest", { paths: live, mode }).catch(() => {});
  }
  function selectAllInputs() {
    setSelectedInputs(new Set(inputs));
    setLastSelectedIndex(null);
  }

  // Pick one file to stand in for the input `path` (Reload from a
  // different file…).
  // Returns the picked path, or null when nothing acceptable was picked.
  async function pickSuccessor(path) {
    const sel = await openDialog({
      multiple: false,
      directory: false,
      defaultPath: importDir || undefined,
    });
    if (!sel) return null;
    const next = Array.isArray(sel) ? sel[0] : sel;
    if (!next || next === path) return null;

    // Enforce the SAME acceptance contract as Add File before touching the
    // persisted input registry: validate the picked file (extension / size
    // / system-file rules) and reject a duplicate of an existing input
    // (other than the one being replaced). A rejected pick surfaces
    // the standard modal and leaves the row untouched — never writes a
    // duplicate or unsupported path into `inputs` or straight to ingest.
    const stats = await fetchSizesFor([next]);
    const stat = (Array.isArray(stats) ? stats : []).find((r) => r?.path === next);
    const { accepted, rejected } = validateInputs([
      { path: next, size: stat?.size_bytes, exists: stat?.exists },
    ]);
    const isDuplicate = inputsRef.current.includes(next); // next !== path already
    if (!accepted.includes(next) || isDuplicate) {
      setRejectedFiles({
        items: isDuplicate
          ? [...rejected, { path: next, reason: "already imported" }]
          : rejected,
        imported: 0,
        folder: false,
      });
      return null;
    }
    return next;
  }

  // Start reading the file a reload switched to. It is registered with the
  // submission (React persists the inputs list later, and an unregistered
  // path is not admitted); a refusal says so.
  function startReading(next) {
    const failed = (why, retry) =>
      alert(`Reloading from ${basename(next)} could not start: ${why}\n\n${retry}`);
    invoke("run_fast_ingest", { paths: [next], mode, register: true })
      .then((res) => {
        scheduleRefreshersRef.current.runs();
        scheduleRefreshersRef.current.tree();
        // Registered, but its job was not submitted: Reload can retry it.
        const [f] = Array.isArray(res?.failed) ? res.failed : [];
        if (f) failed(f.error, "Select it and use Reload to try again.");
      })
      // Nothing was submitted (the inputs list could not be saved): the
      // row points at the new file, which Reload cannot read until it is
      // registered.
      .catch((e) => failed(e?.message || e, "Remove it, then add it again."));
    persistImportDir(dirname(next));
  }

  // Reload a missing file from `next` when its state can't be carried over
  // (same name, or never loaded): swaps the path in place (same slot),
  // drops the old vault data, and reads the new file from scratch.
  async function relocateTo(path, next) {
    setInputs((prev) => prev.map((p) => (p === path ? next : p)));
    setMissingInputs((prev) => {
      const s = new Set(prev);
      s.delete(path);
      return s;
    });
    // This IS a delete cascade: drop the old source's vault data, then
    // run ONE recheck_consolidation against the final membership — mirroring
    // the batch-delete path, since delete_ingested_file no longer rechecks
    // inside the Rust command. Then fast-ingest the new source (nudging
    // runs+tree so its ingest animation shows immediately).
    await invoke("delete_ingested_file", { fileRef: path }).catch(() => {});
    await invoke("recheck_consolidation").catch(() => {});
    startReading(next);
    refreshRuns();
    setRefreshTick((t) => t + 1);
  }

  // ── Replace an input with a newer version of itself ──────────────────────
  // The engine carries the old file's last completed state into the new
  // file's vault dir as its previous version, so the new file loads like
  // any added file and only what changed is extracted again. The old file
  // stays loaded, and both answer, until the new file's full ingest has
  // completed; then the old one is removed as if deleted.
  // Under way, from the engine: [{ old, new, done }].
  const [replacements, setReplacements] = useState([]);
  const finishingRef = useRef(new Set());
  const refreshReplacements = useCallback(() => {
    invoke("list_replacements")
      .then((list) => setReplacements(Array.isArray(list) ? list : []))
      .catch(() => {});
  }, []);

  // Reload from a different file…: pick it, then carry the old file's work
  // over (see above). When the engine says the work can't be carried (a
  // refusal with a code: the same name, whose keys the two would share; or
  // no completed state) — which it says only once B's own name is free — a
  // missing file may instead be reloaded from scratch, after its own
  // confirmation, since that removes A at once.
  async function reloadFromFile(path) {
    const next = await pickSuccessor(path);
    if (!next) return;
    const [a, b] = [displayBasename(path), displayBasename(next)];
    const missing = missingInputs.has(path);
    const prepare = () =>
      invoke("replace_prepare", { old: path, new: next }).catch((e) => ({
        stage: "refused",
        reason: String(e),
      }));
    const refuse = (out) =>
      setRejectedFiles({
        items: [{ path: next, reason: out?.reason || "could not reload from it" }],
        imported: 0,
        folder: false,
      });
    const fromScratch = () =>
      setConfirmDialog({
        title: `Reload from “${b}”?`,
        message:
          `“${a}”'s work can't be carried over, so “${b}” is read from the start. ` +
          `“${a}” and its data are removed now, including from sets you made.`,
        confirmLabel: "Reload",
        onConfirm: async () => {
          setConfirmDialog(null);
          await relocateTo(path, next);
        },
      });
    if (missing && basename(next) === basename(path)) {
      // Known not to carry: ask the engine only whether B's name is free
      // (a refusal writes nothing), then confirm the from-scratch reload.
      const out = await prepare();
      if (out?.code === "same_name") fromScratch();
      else refuse(out);
      return;
    }
    setConfirmDialog({
      title: `Reload from “${b}”?`,
      message: `“${a}” is removed once the new one has loaded.`,
      confirmLabel: "Reload",
      onConfirm: async () => {
        setConfirmDialog(null);
        const out = await reloadCarrying(path, next);
        if (out?.stage !== "done") {
          if (missing && out?.code === "not_finished") fromScratch();
          else refuse(out);
        }
      },
    });
  }

  // Reload `path` from `next`, carrying its work over, once the person has
  // agreed (from the menu, or when adding a newer version): the engine
  // carries the state, then the new file is listed after the old one and
  // starts loading. Returns the engine's answer; a refusal changed nothing.
  async function reloadCarrying(path, next) {
    const out = await invoke("replace_prepare", { old: path, new: next }).catch((e) => ({
      stage: "refused",
      reason: String(e),
    }));
    if (out?.stage === "done") {
      setInputs((prev) => {
        const i = prev.indexOf(path);
        return i < 0 ? [...prev, next] : [...prev.slice(0, i + 1), next, ...prev.slice(i + 1)];
      });
      refreshReplacements();
      startReading(next);
    }
    return out;
  }
  reloadCarryingRef.current = reloadCarrying;

  useEffect(() => {
    if (configLoaded) refreshReplacements();
  }, [configLoaded, refreshReplacements]);
  // A full ingest of a file that is replacing another has completed: ask
  // the engine again, and the old file goes once it says `done`.
  const replacingPaths = new Set(replacements.map((r) => r.new));
  const replaceDoneSig = runs
    .filter(
      (r) =>
        r.job_type === "ingestion-full" &&
        r.status === "completed" &&
        (r.inputs || []).some((p) => replacingPaths.has(String(p))),
    )
    .map((r) => r.run_id)
    .join("|");
  useEffect(() => {
    if (replaceDoneSig) refreshReplacements();
  }, [replaceDoneSig, refreshReplacements]);
  useEffect(() => {
    for (const r of replacements) {
      if (!r.done || finishingRef.current.has(r.old)) continue;
      finishingRef.current.add(r.old);
      invoke("finish_replacement", { old: r.old, new: r.new })
        .then(async (out) => {
          if (out?.finished) {
            setInputs((prev) => prev.filter((p) => p !== r.old));
            setSelectedInputs((prev) => {
              const next = new Set(prev);
              next.delete(r.old);
              return next;
            });
            await invoke("recheck_consolidation").catch(() => {});
            refreshRuns();
            setRefreshTick((t) => t + 1);
          }
          refreshReplacements();
        })
        // Left as is: the next completed full ingest or launch retries.
        .catch((e) => console.error("finish_replacement:", e))
        .finally(() => finishingRef.current.delete(r.old));
    }
  }, [replacements, refreshReplacements, refreshRuns]);
  const replacedBy = new Map(replacements.map((r) => [r.old, r.new]));


  // ── Run lifecycle ─────────────────────────────────────────────────────────
  // dev_tracing: pendingRowRef + baselineLenRef are read by the
  // row_rendered useEffect below to fire exactly once per click — when
  // runs.length first exceeds the at-click count.
  const ltPendingRowRef = useRef(false);
  const ltBaselineLenRef = useRef(0);
  // dev_tracing: tracks the row's first appearance + its first observed
  // status. Two separate markers:
  //   row_rendered          — first commit where runs.length > baseline
  //   row_first_status_<s>  — first commit where the new row has status s
  // Splits "row appeared at all" from "row appeared with a non-terminal
  // status the user can see ticking." On cached runs the gap between
  // those two — or the lack of any non-terminal status — is what #406
  // is investigating.
  const ltFirstStatusSeenRef = useRef(false);
  useEffect(() => {
    if (ltPendingRowRef.current && runs.length > ltBaselineLenRef.current) {
      ltrace("row_rendered");
      ltPendingRowRef.current = false;
    }
    if (!ltFirstStatusSeenRef.current && runs.length > ltBaselineLenRef.current) {
      const newest = runs[0];
      if (newest && newest.status) {
        // Sanitize: status strings are currently alphabetic
        // (running / completed / paused / cancelled / failed /
        // unknown) but retry-classification vocabulary could carry
        // parens / spaces; a marker name with literal spaces breaks
        // downstream grep-and-split tooling. Strip everything that
        // isn't alphanumeric or underscore.
        const safe = String(newest.status).replace(/[^A-Za-z0-9_]+/g, "_");
        ltrace(`row_first_status_${safe}`);
        ltFirstStatusSeenRef.current = true;
      }
    }
  }, [runs]);

  // Poll the jobs list until the given run hits the desired status (or
  // times out). Returns the matched run, or null on timeout. Each
  // tick refreshes the runs list so the row updates in place — no
  // blind setTimeout wait, no missed state. It reads the SAME list_jobs
  // as refreshRuns: one single-flight read per key answers in issue order,
  // so this poll and a concurrent refresh can never publish an older
  // snapshot over a newer one, and both publish the full Jobs list.
  const pollUntilRunStatus = useCallback(async (runId, predicate) => {
    const deadline = Date.now() + PAUSE_RESUME_POLL_TIMEOUT_MS;
    while (Date.now() < deadline) {
      let list = null;
      try {
        list = await invokeRead("list_jobs");
        if (Array.isArray(list)) setRuns(pruneStaleAttestations(list));
      } catch (e) {
        // Tolerate transient IPC failures; just retry on the next tick.
      }
      const r = (list || []).find((x) => x.run_id === runId);
      if (r && predicate(r)) return r;
      await new Promise((r2) => setTimeout(r2, PAUSE_RESUME_POLL_INTERVAL_MS));
    }
    return null;
  }, []);

  async function doPause(runId) {
    setPausingRunId(runId);
    try {
      await invoke("pause_run", { runId });
      // Poll until the runner commits status=paused on disk. Real
      // transitions are sub-second; previously we waited a blind 3s
      // which made the action buttons disappear long after the
      // backend had already settled.
      await pollUntilRunStatus(runId, (r) => r.status === "paused");
    } catch (e) {
      console.error("pause_run:", e);
    } finally {
      setPausingRunId(null);
      refreshRuns();
    }
  }

  async function doResume(runId) {
    setResumingRunId(runId);
    try {
      await invoke("resume_run", { runId });
      // Wait for the spawned Python sidecar to flip status=running
      // before clearing the spinner. Without this, the UI stays
      // stuck on "Paused" between invoke() returning and the first
      // pipeline-progress event landing — which is exactly when users
      // re-click Resume and trigger "already running" errors.
      await pollUntilRunStatus(runId, (r) => r.status === "running");
    } catch (e) {
      alert(`Resume failed: ${e?.message || e}`);
    } finally {
      setResumingRunId(null);
      refreshRuns();
    }
  }

  function askCancel(runId) {
    setConfirmDialog({
      title: "Cancel run?",
      message:
        "This is unrecoverable — you won't be able to resume. The run's output so far stays on disk until you delete it.",
      confirmLabel: "Yes, cancel",
      onConfirm: async () => {
        try {
          await invoke("cancel_run", { runId });
        } catch (e) {
          console.error("cancel_run:", e);
        }
        setConfirmDialog(null);
        refreshRuns();
      },
    });
  }

  function askDelete(runId) {
    setConfirmDialog({
      title: "Delete run?",
      message:
        "This removes both the logs and the vault output for this run. Unrecoverable.",
      confirmLabel: "Yes, delete",
      onConfirm: async () => {
        try {
          await invoke("delete_run", { runId });
        } catch (e) {
          console.error("delete_run:", e);
        }
        setConfirmDialog(null);
        if (selectedRun?.run_id === runId) clearRunSelection();
        setSelectedRunIds((prev) => {
          if (!prev.has(runId)) return prev;
          const next = new Set(prev);
          next.delete(runId);
          return next;
        });
        refreshRuns();
      },
    });
  }

  function askDeleteSelectedRuns() {
    const ids = [...selectedRunIds];
    if (ids.length === 0) return;
    setConfirmDialog({
      title: ids.length === 1 ? "Delete this run?" : `Delete ${ids.length} runs?`,
      message:
        "Removes both the logs and the vault output for each selected run. Unrecoverable.",
      confirmLabel: ids.length === 1 ? "Yes, delete" : `Yes, delete ${ids.length}`,
      onConfirm: async () => {
        for (const id of ids) {
          try {
            await invoke("delete_run", { runId: id });
          } catch (e) {
            console.error("delete_run:", e);
          }
        }
        if (selectedRun && ids.includes(selectedRun.run_id)) {
          setCurrentRunId(null);
        }
        setSelectedRunIds(new Set());
        setRunAnchorIndex(null);
        setConfirmDialog(null);
        refreshRuns();
      },
    });
  }

  // Persist the destination + chosen privacy level into the global app
  // config so they survive restart. update_config merges these keys
  // server-side — same atomic-partial-write path as run_aliases /
  // inputs / mode / import_dir; config.json at the state root, not the
  // per-run state sidecar.
  function persistExportPrefs(dir, level) {
    invoke("update_config", {
      patch: { export_dir: dir, privacy_level: level },
    }).catch((e) => console.error("update_config (export prefs):", e));
  }

  // Open the Privacy Level gate in front of the whole-vault export.
  // Resolves the persisted destination (defaulting to ~/Documents/BaseVault)
  // and the vault export source — the consolidated `set:vault`, or the
  // single member file below the consolidation gate — then loads that
  // source's counts so the modal shows the privacy/completeness tradeoff
  // at the moment of choice.
  async function openVaultExport() {
    const source = vaultExportSource;
    if (!source) return; // guard: menu is disabled when nothing to export
    let dir = exportDir;
    if (!dir) {
      try {
        dir = await invoke("export_default_dir");
        setExportDir(dir);
      } catch (e) {
        alert(`Couldn't initialize export dir: ${e?.message || e}`);
        return;
      }
    }
    const [facts, ents, pats, ins, acts, inputs] = await Promise.all([
      invokeRead("read_source_facts_all", { source }).catch(() => ({})),
      invokeRead("read_source_entities", { source }).catch(() => null),
      invokeRead("read_source_patterns_all", { source }).catch(() => ({})),
      invokeRead("read_source_insights", { source }).catch(() => null),
      invokeRead("read_source_actions", { source }).catch(() => ({ actions: [] })),
      invokeRead("read_source_preprocessed_inputs", { source }).catch(() => ({})),
    ]);
    const counts = {
      facts: Object.values(facts || {}).reduce((n, l) => n + (l || []).length, 0),
      entities: (ents?.entities || []).length,
      patterns: Object.values(pats || {}).reduce((n, l) => n + (l || []).length, 0),
      insights: (ins?.cross_domain || []).length + (ins?.critical || []).length,
      actions: Array.isArray(acts?.actions) ? acts.actions.length : 0,
      rawDocs: Object.keys(inputs || {}).length,
    };
    setPrivacyModal({ counts, source });
  }

  // Run the whole-vault export at the chosen privacy level + destination.
  // Writes a fresh timestamped snapshot dir `<dest>/<iso-z>-vault/`
  // containing the consolidated view plus each file's extracted data under
  // `0-inputs/<name>/`. The cut is applied during manifest assembly inside
  // renderVaultFiles → exportRun. The source is captured at open time so it
  // can't shift between the modal opening and the export firing.
  async function runVaultExport() {
    if (!privacyModal) return;
    const dest = exportDir;
    const level = privacyLevel;
    const source = privacyModal.source;
    persistExportPrefs(dest, level);
    setPrivacyModal(null);
    // A fresh snapshot dir per export — sortable, never clobbers a prior
    // one. Millisecond precision so two exports in the same second stay
    // distinct. `2026-05-02T12:10:32.847Z` → `2026-05-02T12-10-32-847Z-vault`.
    const leaf = `${new Date().toISOString().replace(/[:.]/g, "-")}-vault`;
    // Per-file breakdown only when the consolidated set is the source (a
    // multi-file vault); a single-file vault's root IS that file's data.
    let perFileSources = [];
    if (source.startsWith("set:")) {
      const rows = await invokeRead("list_vault_inputs", {}).catch(() => []);
      perFileSources = (Array.isArray(rows) ? rows : [])
        .filter((r) => r.ready && r.file_key)
        .map((r) => ({ key: r.file_key }));
    }
    try {
      const files = await renderVaultFiles({
        // Reads only (read_source_*): single-flight like every other read.
        invoke: invokeRead, runName: leaf, privacyLevel: level, source, perFileSources,
      });
      await invoke("export_vault", { dest, leaf, files });
    } catch (e) {
      alert(`Export had errors:\n\n${String(e?.message || e)}`);
      return;
    }
    setSuccessModal({ dest });
  }

  // Native File-menu items (Rust emits these on click). Add reuses the
  // in-app picker; an add that lands returns to the neutral view, and a
  // cancelled one leaves the view as it was.
  // Export Vault routes into openVaultExport, which opens the Privacy
  // Level modal before writing. Read through a ref kept fresh each
  // render so the listen() registration stays mount-once while the
  // handlers still see current state at fire time.
  const menuActionsRef = useRef(null);
  menuActionsRef.current = {
    addFile: pickInputs,
    exportVault: openVaultExport,
  };
  useEffect(() => {
    const unlisteners = [];
    let cancelled = false;
    const wire = (event, run) =>
      listen(event, () => run()).then((u) => {
        if (cancelled) u?.();
        else unlisteners.push(u);
      });
    wire("menu-add-file", () => menuActionsRef.current.addFile());
    wire("menu-export-vault", () => menuActionsRef.current.exportVault());
    return () => {
      cancelled = true;
      unlisteners.forEach((u) => u?.());
    };
  }, []);

  // Resolve which source the vault export reads from — the consolidated
  // `set:vault`, the single member file below the consolidation gate, or
  // null when there's nothing coherent to export. Drives both the native
  // File ▸ Export Vault enabled state and the export itself, so the menu
  // is enabled exactly when the export would produce real content.
  // Recompute when files change (`inputs`) or the pipeline advances
  // (`refreshTick`).
  const [vaultExportSource, setVaultExportSource] = useState(null);
  const issueExportSourceRead = useLiveResult("vault_export_source");
  useEffect(() => {
    const live = issueExportSourceRead();
    invokeRead("vault_export_source")
      .then((src) => {
        if (live()) setVaultExportSource(src || null);
      })
      .catch(() => {});
  }, [inputs, refreshTick, issueExportSourceRead]);
  useEffect(() => {
    invoke("set_export_menu_enabled", { enabled: !!vaultExportSource }).catch(() => {});
  }, [vaultExportSource]);

  // What the chat's source can search right now, and the example
  // questions built from it (./chatReadiness, ./firstQuestions). The chat
  // panel reports the source it is confirmed to answer from (`chatSource`;
  // null while a switch is in flight), and both are read for exactly that
  // source, so a chip always names something the chat can find.
  //
  // A read is settled per (source, published generation, removals). The
  // generation is the set of completed pipeline jobs: each job publishes
  // what it adds when it completes, and a source keeps its token across a
  // rebuild. `removals` counts finished Removes, which take a file's
  // records out of the vault with no job completing. An entities doc that comes
  // back null (not published yet) leaves the key unsettled, so a later
  // tick retries; the message and the other chips show meanwhile. Any key change clears the old answer up front: the new
  // read can fail, and stale chips would describe another corpus.
  const [chatSource, setChatSource] = useState(null);
  const publishedGeneration = runs
    .filter(
      (r) => (r.job_kind ?? "pipeline") === "pipeline" && r.status === "completed",
    )
    .map((r) => r.run_id)
    .sort()
    .join("|");
  const availabilityKey = chatSource
    ? `${chatSource}#${publishedGeneration}#${removals}`
    : null;
  const [sourceState, setSourceState] = useState({
    key: null, source: null, availability: null, items: [],
  });
  const availabilityReadForRef = useRef(null);
  const issueAvailabilityRead = useLiveResult(availabilityKey);
  useEffect(() => {
    if (availabilityReadForRef.current !== availabilityKey) {
      setSourceState((prev) =>
        prev.key ? { key: null, source: null, availability: null, items: [] } : prev,
      );
    }
    if (!availabilityKey) {
      availabilityReadForRef.current = null;
      return;
    }
    if (availabilityReadForRef.current === availabilityKey) return;
    const source = chatSource;
    const live = issueAvailabilityRead();
    // A file picked by hand is named in its generic question.
    const fileName = source.startsWith("file:")
      ? source.slice("file:".length).replace(/^file-/, "")
      : "";
    (async () => {
      const availability = await invokeRead("source_availability", { source });
      const entitiesDoc = availability?.entities
        ? await invokeRead("read_source_entities", { source })
        : null;
      if (!live() || !availability) return;
      if (!(availability.entities && entitiesDoc == null)) {
        availabilityReadForRef.current = availabilityKey;
      }
      setSourceState({
        key: availabilityKey,
        source,
        availability,
        items: exampleQuestions({ availability, entitiesDoc, fileName }),
      });
    })().catch(() => {});
  }, [availabilityKey, chatSource, refreshTick, issueAvailabilityRead]);
  // Forward the answer only on a render where it belongs to the CURRENT
  // key. The clearing above runs in an effect, after the render in which
  // the key changed; without this the chat would get one render of chips
  // from the source it just left.
  const currentSource =
    sourceState.key && sourceState.key === availabilityKey
      ? sourceState
      : { source: null, availability: null, items: [] };

  // ── Derived UI state ──────────────────────────────────────────────────────
  const modeAvailable = {
    local: envFlags.local_usable,
    // Cloud availability gates on the key ONLY. Attestation is a
    // non-blocking visibility signal — a failed / in-flight attestation
    // does not disable Private Cloud or block a run. The real
    // per-connection guarantee stays at the transport layer (the
    // kernel's attested provider pins the enclave TLS key and refuses a
    // non-matching enclave); the UI just surfaces what it sees.
    tee: envFlags.tee_key_set,
  };

  // ── Pane width state — three columns; the markdown pane stretches.
  const [splitWidths, setSplitWidths] = useState(DEFAULT_SPLIT);
  // The Jobs pane starts COLLAPSED — the tree is leftmost, with a compact
  // status line at its top-left. Clicking that line opens the Jobs pane,
  // which pushes the tree + content panes to the right.
  const [jobsOpen, setJobsOpen] = useState(false);
  // One click from a tree row's progress bar or spinner to its job: its
  // details window, over the vault tree as it is, so closing it leaves the
  // user where they were. A job that finished in the meantime still opens
  // (finished jobs stay listed); one no longer listed is a no-op.
  const openJob = (runId) => {
    if (runs.some((r) => r.run_id === runId)) setDetailsModalRunId(runId);
  };

  // Mirrors the chat panel's open state (reported up by ChatbotHelper) so
  // the draggable content/chat splitter renders only when the panel is
  // actually beside the content — not when it's collapsed to the pill.
  // Starts false: the chat is minimized until the first file is
  // fast-ingested (see chatOpenSignal below).
  const [chatOpen, setChatOpen] = useState(false);
  // Bumped once, when the vault gains its first fast-ingested (ready) file,
  // to pop the chat open (first-file onboarding). VaultPane detects the
  // first ready file and calls onFirstReadyFile → openChatOnce.
  const [chatOpenSignal, setChatOpenSignal] = useState(0);
  // Vault chat-readiness, reported up by VaultPane. Held in
  // App because the chat panel — not the tree — is where the beat is
  // surfaced. Identity-stable: VaultPane re-reports on every tree
  // refresh, and a fresh object each time would churn the chat props.
  const [vaultReadiness, setVaultReadiness] = useState({
    readyCount: 0,
    firstReadyName: "",
  });
  const handleVaultReadiness = useCallback((next) => {
    setVaultReadiness((prev) =>
      prev.readyCount === next.readyCount
        && prev.firstReadyName === next.firstReadyName
        ? prev
        : next,
    );
  }, []);
  const chatOpenedRef = useRef(false);
  const openChatOnce = useCallback(() => {
    if (chatOpenedRef.current) return;
    chatOpenedRef.current = true;
    setChatOpenSignal((s) => s + 1);
  }, []);
  const dragRef = useRef(null);
  const onDragStart = (which) => (e) => {
    dragRef.current = {
      which,
      startX: e.clientX,
      runs: splitWidths.runs,
      tree: splitWidths.tree,
      chat: splitWidths.chat,
    };
    e.preventDefault();
  };
  useEffect(() => {
    function move(e) {
      const drag = dragRef.current;
      if (!drag) return;
      const dx = e.clientX - drag.startX;
      setSplitWidths((prev) => {
        if (drag.which === "runs") {
          const next = Math.max(180, Math.min(480, drag.runs + dx));
          return { ...prev, runs: next };
        }
        if (drag.which === "chat") {
          // The chat splitter sits to the LEFT of the chat panel, so
          // dragging right narrows chat (widens content) and vice versa.
          const next = Math.max(320, Math.min(720, drag.chat - dx));
          return { ...prev, chat: next };
        }
        const next = Math.max(220, Math.min(560, drag.tree + dx));
        return { ...prev, tree: next };
      });
    }
    function up() {
      dragRef.current = null;
    }
    window.addEventListener("mousemove", move);
    window.addEventListener("mouseup", up);
    return () => {
      window.removeEventListener("mousemove", move);
      window.removeEventListener("mouseup", up);
    };
  }, []);

  // Persist pane widths so they survive an app restart (update_config
  // merges the patch; loaded back in the bootstrap effect). Debounced so a
  // drag writes once on settle, not per mousemove. Skips the mount render
  // so it can't clobber the saved value before the bootstrap load applies
  // it (the load's setSplitWidths then persists the same value, a no-op).
  const splitSaveReadyRef = useRef(false);
  useEffect(() => {
    if (!splitSaveReadyRef.current) {
      splitSaveReadyRef.current = true;
      return undefined;
    }
    const t = setTimeout(() => {
      invoke("update_config", { patch: { split_widths: splitWidths } }).catch(
        () => {},
      );
    }, 400);
    return () => clearTimeout(t);
  }, [splitWidths]);

  // Compact summary the collapsed Jobs status line shows: an active run's
  // stage takes priority, then paused, then an idle job count, then empty.
  const activeRuns = runs.filter((r) => r.status === "running");
  const pausedRuns = runs.filter((r) => r.status === "paused");
  const jobsStatus = activeRuns.length
    ? {
        cls: "running",
        label:
          activeRuns.length === 1
            ? STAGE_LABELS[activeRuns[0].progress?.stage] ||
              activeRuns[0].progress?.stage ||
              "Running"
            : `${activeRuns.length} running`,
      }
    : pausedRuns.length
    ? { cls: "paused", label: `${pausedRuns.length} paused` }
    : runs.length
    ? { cls: "idle", label: `${runs.length} job${runs.length > 1 ? "s" : ""}` }
    : { cls: "empty", label: "No jobs" };

  // Per-file + consolidation activity for the vault tree spinners: the set
  // of input basenames with a running fast/full ingestion job, and whether
  // a consolidation job is running (shown on the Extracted data header).
  const runningInputBasenames = new Set();
  // Same, but keyed by FULL input path — used where a same-named file in a
  // different folder must not be confused for the one actually ingesting.
  const runningInputPaths = new Set();
  // FULL input paths whose running ingest is a FAST (chat-usable) pass. A
  // fast ingest's whole run IS the "loading, not yet usable by this run"
  // window (the file only becomes usable once it completes), so the
  // name-loading pulse must key on this RUN-SCOPED fact — not the vault-wide
  // `ready` flag (`file_key` non-empty), which stays true on a re-ingest from
  // the PRIOR ingest's data and would wrongly suppress the pulse. Keyed by
  // full path (like `runningInputPaths`) so a fast re-ingest of /a/notes.md
  // does not pulse a ready /b/notes.md sibling.
  const fastIngestingPaths = new Set();
  let consolidationRunning = false;
  // Current stages of the jobs that FEED the vault's extracted buckets: full
  // ingests produce facts (and, per file, entities); consolidation produces
  // the set-wide entities/patterns/insights/actions. The least-advanced of
  // these gates the per-bucket spinner. Plus each file's own full-ingest stage.
  const vaultRunningStages = [];
  const fileRunningStage = new Map(); // full input path → its full-ingest stage
  // The job each tree row's inline progress bar shows and opens on click:
  // per full input path, its running ingestion job (the newest when a fast
  // and a full pass overlap — `runs` arrives newest-first, so the first one
  // seen wins); and the running consolidation of the vault set, the set
  // Extracted data shows (other sets consolidate as their own jobs).
  const runningJobByPath = new Map();
  let consolidationJob = null;
  for (const r of runs) {
    if (r.status !== "running") continue;
    // The ingestion/consolidation tag is `job_type` (job_kind is
    // "pipeline" for every run — it doesn't distinguish them).
    if (r.job_type === "consolidation") {
      consolidationRunning = true;
      if (r.set === "vault") consolidationJob ||= r;
      vaultRunningStages.push(r.progress?.stage);
    } else if (r.job_type === "ingestion-fast" || r.job_type === "ingestion-full") {
      for (const p of r.inputs || []) {
        const base = String(p).split(/[/\\]/).pop();
        runningInputBasenames.add(base);
        runningInputPaths.add(String(p));
        if (!runningJobByPath.has(String(p))) runningJobByPath.set(String(p), r);
        if (r.job_type === "ingestion-fast") fastIngestingPaths.add(String(p));
      }
      if (r.job_type === "ingestion-full") {
        vaultRunningStages.push(r.progress?.stage);
        for (const p of r.inputs || [])
          fileRunningStage.set(String(p), r.progress?.stage);
      }
    }
  }
  const vaultSpinning = spinningBucketRelPaths(vaultRunningStages, EXTRACTED_BUCKETS);

  // "Has the user got pipeline work to look at?" — the question the
  // empty-vault state actually asks. Rows with no `job_kind` are legacy
  // pipeline runs, which predate the tag and must still count.
  const pipelineRunsCount = runs.filter(
    (r) => (r.job_kind ?? "pipeline") === "pipeline",
  ).length;

  // The chat panel's first-file beats. `tier` is what the
  // vault can honestly answer RIGHT NOW; `deepPassRunning` says whether
  // the next tier is on its way (a full ingest or a consolidation in
  // flight), which is what makes "not yet" read as progress rather than
  // as a limitation.
  //
  // "full" keys on the PROMOTED consolidation (`vault_export_source`
  // resolves `set:vault` only once `set-vault/stages` exists, which the
  // consolidation writes after the set-wide records are in the chat's
  // vector store). Not on the vault tree: that tree also shows the
  // in-flight `stages-new` overlay, which a cancel discards and which
  // chat can't search yet.
  const pickedFile = currentSource.source?.startsWith("file:");
  const chatReadiness = {
    availability: currentSource.availability,
    fileName: pickedFile
      ? displayBasename(currentSource.source.slice("file:".length).replace(/^file-/, ""))
      : vaultReadiness.firstReadyName,
    fileCount: pickedFile ? 1 : vaultReadiness.readyCount,
    deepPassRunning: vaultRunningStages.length > 0,
    isFile: pickedFile,
  };

  return (
    <main className="app">
      {/* The whole top bar is the privacy-tinted trust-bar — color
          spans the full width, mode-group floats on the left, lock +
          copy in the middle, app-state buttons (Attested when on
          Private Cloud, Settings always) float right inside the same
          tint. CSS transition on background makes mode flips read as
          the bar's color shifting. */}
      <header className={`top-bar trust-bar trust-bar-${mode}`}>
        <div className="mode-group" role="tablist">
          {Object.entries(MODE_META).map(([key, meta]) => {
            const available = modeAvailable[key] ?? false;
            const teeKeyAvailable = envFlags.tee_key_set;
            const disabled = !available;
            // Cloud disables only when no key is set — attestation no
            // longer gates it, so there is no "attestation failed" mode
            // tooltip (that context lives on the always-on indicator).
            const teeTooltip = !teeKeyAvailable
              ? "Set a Tinfoil API key in Settings to enable Private Cloud mode"
              : undefined;
            const tooltip = disabled
              ? key === "tee"
                ? teeTooltip
                : key === "local"
                ? envFlags.local_disabled_reason ||
                  "Set up a local model in Settings to enable Local mode."
                : undefined
              : undefined;
            return (
              <button
                key={key}
                type="button"
                role="tab"
                aria-selected={mode === key}
                className={`mode-btn mode-btn-${key} ${
                  mode === key ? "active" : ""
                }`}
                disabled={disabled}
                title={tooltip}
                onClick={() => !disabled && setMode(key)}
              >
                {meta.label}
                {disabled && " (disabled)"}
              </button>
            );
          })}
        </div>
        <span className="trust-text">{MODE_META[mode].trust}</span>
        <div className="top-bar-right">
          {/* Attestation indicator — shown in Private Cloud mode, and
              also whenever there's a non-clean attestation state so the
              failure context never vanishes after switching to Local
              (#899). It's a de-emphasized status light, not a gate. */}
          {attestationEnabled &&
            (mode === "tee" || (attestation && !attestation.ok)) && (
            <AttestationIndicator
              attestation={attestation}
              checking={attestationChecking}
              onClick={() => setAttModalOpen(true)}
            />
          )}
          <button
            type="button"
            className="settings-btn"
            onClick={() => setSettingsOpen(true)}
            title="Settings"
          >
            <span className="settings-btn-icon">⚙</span>
            <span className="settings-btn-text">Settings</span>
          </button>
        </div>
      </header>

      <div className="body body-3pane">
        {jobsOpen && (<>
        <aside
          className="pane runs-pane"
          style={{ width: splitWidths.runs }}
          onMouseDown={() => {
            // Suspend list refreshes for the duration of this click —
            // re-rendering RunRow's children between mousedown and
            // mouseup detaches the click target and the browser drops
            // the click (#406). Scoped to the active mousedown→mouseup
            // window only; idle hover does NOT suspend refreshes, so
            // the bar's stage label + bar position continue to update
            // through cached runs even when the cursor sits over the
            // pane.
            //
            // Global mouseup listener catches the drag-off-pane case:
            // if the user mousedowns inside and releases outside, the
            // aside's onMouseUp never fires, but document-level mouseup
            // does. Self-removes after firing once.
            hoveringRunsRef.current = true;
            const onUp = () => {
              hoveringRunsRef.current = false;
              refreshRuns();
              document.removeEventListener("mouseup", onUp);
            };
            document.addEventListener("mouseup", onUp);
          }}
        >
          <div className="pane-header">
            {/* The whole "◀ Jobs" lead is the collapse target, not just
                the caret — clicking anywhere on it collapses the pane. */}
            <button
              type="button"
              className="jobs-collapse-lead"
              onClick={() => {
                // Collapsing the Jobs pane leaves the jobs context, so
                // deselect any selected run — the tree/content fall back
                // to the vault (staging) view rather than keeping a run
                // selected behind a hidden pane. The tree also reclaims
                // the width it yields to the open Jobs pane (280 vs 240).
                clearRunSelection();
                setJobsOpen(false);
                setSplitWidths((w) => ({ ...w, tree: 280 }));
              }}
              title="Collapse jobs"
              aria-label="Collapse jobs"
            >
              <span className="jobs-collapse-caret" aria-hidden="true">◀</span>
              <span className="pane-title">Jobs</span>
              <span className="jobs-collapse-hint" aria-hidden="true">
                collapse
              </span>
            </button>
            {selectedRunIds.size > 0 && (
              <span className="pane-selection-count">
                {selectedRunIds.size} selected
              </span>
            )}
          </div>
          {runs.length === 0 ? (
            <p className="empty">No jobs yet. Pick files in the middle pane and run the pipeline.</p>
          ) : (
            <ul className="runs-list" ref={runsListRef}>
              {runs.map((run, idx) => (
                <RunRow
                  key={run.run_id}
                  run={run}
                  alias={runAliases[run.run_id] || ""}
                  selected={selectedRunIds.has(run.run_id)}
                  current={currentRunId === run.run_id}
                  isPausing={pausingRunId === run.run_id}
                  isResuming={resumingRunId === run.run_id}
                  reducedMotion={prefersReducedMotion}
                  onSelect={(e) => handleSelectRun(run, idx, e)}
                  onPause={() => doPause(run.run_id)}
                  onResume={() => doResume(run.run_id)}
                  onCancel={() => askCancel(run.run_id)}
                  onDelete={() => askDelete(run.run_id)}
                />
              ))}
            </ul>
          )}
          {/* Run-selection bulk actions (Clear / Delete) only render when
              one or more runs are selected. Vault export is not run-scoped —
              it lives on the File ▸ Export Vault menu item. */}
          {selectedRunIds.size > 0 && (
            <div className="pane-footer run-selection-actions">
              <div className="actions-row">
                <button
                  type="button"
                  className="nav-btn"
                  onClick={clearRunSelection}
                  title="Deselect all and return to input files"
                >
                  Clear
                </button>
                <button
                  type="button"
                  className="btn-danger"
                  onClick={askDeleteSelectedRuns}
                >
                  Delete ({selectedRunIds.size})
                </button>
              </div>
            </div>
          )}
        </aside>

        <div
          className="splitter"
          onMouseDown={onDragStart("runs")}
          aria-hidden="true"
        />
        </>)}

        <section className="pane tree-pane" style={{ width: splitWidths.tree }}>
          {!jobsOpen && (
            <button
              type="button"
              className={`jobs-status-line jobs-status-${jobsStatus.cls}`}
              onClick={() => {
                // Opening the Jobs pane; the tree yields some width to it.
                setJobsOpen(true);
                setSplitWidths((w) => ({ ...w, tree: 240 }));
              }}
              title="Show jobs"
              data-testid="jobs-status-line"
            >
              <span className="jobs-status-dot" aria-hidden="true" />
              <span className="jobs-status-text">{jobsStatus.label}</span>
              <span className="jobs-status-chevron" aria-hidden="true">▸</span>
            </button>
          )}
          {selectedRun ? (
            <RunTreePane
              run={selectedRun}
              tree={runTree}
              openDirs={openDirs}
              setOpenDirs={setOpenDirs}
              selectedFile={selectedFile}
              setSelectedFile={(file) =>
                file ? navigateToFile(file) : setSelectedFile(null)
              }
              alias={runAliases[selectedRun.run_id] || ""}
              onRename={(label) => renameRun(selectedRun.run_id, label)}
              mode={mode}
              onOpenDetails={() => setDetailsModalRunId(selectedRun.run_id)}
              refreshTick={refreshTick}
            />
          ) : (
            <VaultPane
              inputs={inputs}
              selectedFile={selectedFile}
              setSelectedFile={(file) =>
                file ? navigateToFile(file) : setSelectedFile(null)
              }
              inputSizes={inputSizes}
              selectedInputs={selectedInputs}
              handleRowClick={handleStagingRowClick}
              askDeleteSelected={askRemoveSelectedInputs}
              onRemoveInputs={askRemoveInputs}
              onReloadInputs={reloadInputs}
              onSelectAllInputs={selectAllInputs}
              deselectAllInputs={deselectAllInputs}
              newlyAddedInputsRef={newlyAddedInputsRef}
              sessionAddedInputsRef={sessionAddedInputsRef}
              inputsHighlightTick={inputsHighlightTick}
              pickInputs={pickInputs}
              refreshTick={refreshTick}
              runningInputBasenames={runningInputBasenames}
              fastIngestingPaths={fastIngestingPaths}
              runningInputPaths={runningInputPaths}
              consolidationRunning={consolidationRunning}
              vaultSpinning={vaultSpinning}
              fileRunningStage={fileRunningStage}
              runningJobByPath={runningJobByPath}
              consolidationJob={consolidationJob}
              onOpenJob={openJob}
              reducedMotion={prefersReducedMotion}
              onFirstReadyFile={openChatOnce}
              onVaultReadiness={handleVaultReadiness}
              missingInputs={missingInputs}
              onReloadFrom={reloadFromFile}
              replacedBy={replacedBy}
            />
          )}
        </section>

        <div
          className="splitter"
          onMouseDown={onDragStart("tree")}
          aria-hidden="true"
        />

        <section className="pane md-pane">
          <MarkdownPreview
            selectedRun={selectedRun}
            selectedFile={selectedFile}
            content={fileContent}
            error={fileError}
            inputsCount={inputs.length}
            // PIPELINE runs only. `runs` is the all-kinds jobs list (chat
            // turns, attestations, cache-warmups), and the app mints a
            // conversation at startup — so a `runs.length` gate made the
            // empty-vault state unreachable on a genuinely fresh install.
            runsCount={pipelineRunsCount}
            onAddFile={pickInputs}
            mode={mode}
            onNavigate={handleMarkdownNavigate}
            onOpenUrl={handleOpenUrl}
            canBack={fileHistoryIdx > 0}
            canForward={fileHistoryIdx < fileHistory.length - 1}
            onBack={fileNavBack}
            onForward={fileNavForward}
            runFacts={selectedRun ? runFacts[selectedRun.run_id] || [] : []}
            soleInputFile={soleInputFile}
            refreshTick={refreshTick}
          />
        </section>

        {/* Draggable content/chat edge — only while the chat panel is
            open (a collapsed pill has no edge to drag). */}
        {chatOpen && (
          <div
            className="splitter"
            onMouseDown={onDragStart("chat")}
            aria-hidden="true"
          />
        )}

        {/* Chat is a PERMANENT right-hand panel (tree | content | chat),
            in-flow beside the content pane rather than a bottom-right
            overlay. Collapsing it (header close) reverts to the docked
            pill, which reclaims the width for the content pane. Because
            the panel now sits beside content instead of over it, a
            citation click's navigation is visible in the content pane. */}
        <ChatbotHelper
          resolveRunName={resolveRunName}
          panelWidth={splitWidths.chat}
          onOpenChange={setChatOpen}
          openSignal={chatOpenSignal}
          readiness={chatReadiness}
          suggestions={currentSource.items}
          suggestionsSource={currentSource.source}
          onSourceChange={setChatSource}
          // Attestation does not gate chat send — it's a non-blocking
          // visibility signal on the top-bar indicator, so no mode /
          // attestation props are threaded down here.
          // Reuse the app's ONE confirm dialog (run cancel/delete, input
          // removal). The chat panel is a child of App, so the single
          // source is threaded down — no second modal, no duplicated
          // modal state. The wrapper auto-dismisses on confirm so callers
          // only supply title/message/confirmLabel/onConfirm.
          requestConfirm={(opts) =>
            setConfirmDialog({
              ...opts,
              onConfirm: async () => {
                await opts.onConfirm?.();
                setConfirmDialog(null);
              },
            })
          }
          resolveResource={(resource, runId) =>
            resolveCitation(
              runId, resource.kind, resource.record_id, invokeRead,
              resource[`${resource.kind}_id`],
            )
          }
          onOpenResource={(resolved, runId) => {
            if (resolved?.relPath) {
              // handleMarkdownNavigate retargets a document target from a
              // vault source to its per-file source (so a vault-chat
              // chunk/document citation opens the doc WITH highlights +
              // input-row selection), and keeps a run-bound chat's runId
              // (switching to that run, #536) — so just pass runId here.
              handleMarkdownNavigate({
                runId,
                relPath: resolved.relPath,
                anchor: resolved.anchor || "",
                chunkOffset: resolved.chunkOffset,
                // The raw chunk length rides the backend resource (not
                // the record_id, which has only the start offset), so
                // it's read straight off the merged resource here.
                chunkLen: resolved.chunk_len,
                citation: true,
              });
            }
          }}
        />
      </div>

      {wizardOpen && (
        <Wizard
          easy={!!wizardOpen.easy}
          allowCancel={!wizardOpen.firstRun}
          onComplete={(resultingMode) => {
            setWizardOpen(false);
            refreshEnv();
            if (attestationEnabled) refreshAttestation();
            if (resultingMode && MODE_META[resultingMode]) {
              setMode(resultingMode);
            }
          }}
          onCancel={() => {
            setWizardOpen(false);
          }}
        />
      )}
      {settingsOpen && (
        <Settings
          onClose={() => setSettingsOpen(false)}
          onChanged={() => {
            refreshEnv();
          }}
          onReloadAll={() => reloadInputs(inputs)}
          onResetPaneSizes={() => {
            // Reset EVERYTHING to the ship default: collapse the Jobs pane
            // (+ deselect its run), reset all pane widths (runs/tree/chat),
            // and reset the OS window to 1280×900. With jobs collapsed and
            // those default widths, the content and chat panes come up
            // equal. The window resize lives Rust-side so we don't have to
            // broaden capabilities with `core:window:allow-set-size`.
            clearRunSelection();
            setJobsOpen(false);
            setSplitWidths(DEFAULT_SPLIT);
            invoke("reset_window_size").catch((e) =>
              console.error("reset_window_size:", e)
            );
          }}
        />
      )}
      {attestationEnabled && attModalOpen && (
        <AttestationModal
          attestation={attestation}
          checking={attestationChecking}
          // Sanctioned attestation call site #2: Settings re-check
          // button (the modal's Recheck control → refreshAttestation).
          onRecheck={refreshAttestation}
          onClose={() => setAttModalOpen(false)}
        />
      )}
      {confirmDialog && (
        <ConfirmDialog
          title={confirmDialog.title}
          message={confirmDialog.message}
          confirmLabel={confirmDialog.confirmLabel}
          cancelLabel={confirmDialog.cancelLabel}
          focusCancel={confirmDialog.focusCancel}
          onConfirm={confirmDialog.onConfirm}
          onCancel={() => {
            setConfirmDialog(null);
            confirmDialog.onCancel?.();
          }}
        />
      )}
      {detailsModalRunId && (
        <RunDetailsModal
          runId={detailsModalRunId}
          run={runs.find((r) => r.run_id === detailsModalRunId)}
          alias={runAliases[detailsModalRunId] || ""}
          onClose={() => setDetailsModalRunId(null)}
        />
      )}
      {/* Not over an open question or confirm: both take Escape. */}
      {rejectedFiles && rejectedFiles.items.length > 0 && !confirmDialog && (
        <IgnoredFilesModal
          data={rejectedFiles}
          onClose={() => setRejectedFiles(null)}
        />
      )}
      {privacyModal && (
        <PrivacyLevelModal
          counts={privacyModal.counts}
          privacyLevel={privacyLevel}
          setPrivacyLevel={setPrivacyLevel}
          exportDir={exportDir}
          onPickDir={async () => {
            try {
              const picked = await invoke("pick_export_dir", { defaultPath: exportDir });
              if (picked) setExportDir(picked);
            } catch (e) {
              console.error("pick_export_dir:", e);
            }
          }}
          onExport={runVaultExport}
          onCancel={() => setPrivacyModal(null)}
        />
      )}
      {successModal && (
        <ExportSuccessModal
          dest={successModal.dest}
          onClose={() => setSuccessModal(null)}
        />
      )}
      {isDragOver && (
        <div className="drop-overlay" aria-hidden="true">
          <div className="drop-overlay-card">
            <div className="drop-overlay-icon">⤓</div>
            <div className="drop-overlay-title">Release to add files</div>
            <div className="drop-overlay-sub">
              Folders are expanded; rejected files surface the same error as
              the file picker.
            </div>
          </div>
        </div>
      )}
    </main>
  );
}

// Inline rename for the run-view header. The 4-letter short_id is the
// canonical reference (used to locate the run dir + log paths); the alias
// persisted to config.run_aliases is the user-visible label. Once an
// alias is set the short_id stops surfacing in the UI entirely — only
// the alias renders, and the rename input pre-fills with the alias.
// (The run LIST and chat picker carry the always-visible #<id> two-line
// layout; the header keeps its prior compact behaviour by design.)
function RunHeaderName({ run, alias, onRename }) {
  const [editing, setEditing] = useState(false);
  // Pre-fill with the alias; fall back to short_id so an alias-less
  // run opens the input with the visible label (e.g. `8bv3`) rather
  // than empty — auto-select-on-focus then makes it edit-or-replace.
  const [draft, setDraft] = useState(alias || run.short_id || "");
  const inputRef = useRef(null);
  useEffect(() => {
    if (editing && inputRef.current) {
      inputRef.current.focus();
      inputRef.current.select();
    }
  }, [editing]);
  // Re-sync draft when the alias changes from outside (e.g. switching
  // to a different run) so the prefilled value matches the current run.
  useEffect(() => {
    if (!editing) setDraft(alias || run.short_id || "");
  }, [alias, editing, run.short_id]);
  const shortLabel = run.short_id ? `#${run.short_id}` : "(no id)";
  const display = alias || `Run ${shortLabel}`;
  // Skip the onRename call when the draft is unchanged from what the
  // input opened with — clicking the name and clicking away (no typing)
  // would otherwise commit the pre-filled short_id as the alias (#181).
  const initial = alias || run.short_id || "";
  const commit = () => {
    if (draft.trim() !== initial) onRename(draft);
    setEditing(false);
  };
  if (editing) {
    return (
      <input
        ref={inputRef}
        className="run-header-rename"
        value={draft}
        onChange={(e) => setDraft(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === "Enter") {
            commit();
          } else if (e.key === "Escape") {
            e.stopPropagation();
            setDraft(alias || "");
            setEditing(false);
          }
        }}
        onBlur={commit}
        placeholder={`Run ${shortLabel}`}
      />
    );
  }
  return (
    <button
      type="button"
      className="run-header-name"
      onClick={() => setEditing(true)}
      title={alias ? "Click to rename" : "Click to rename"}
    >
      <span className="run-header-name-text">{display}</span>
      {!alias && (
        <span className="run-header-name-hint">click to rename</span>
      )}
    </button>
  );
}

// Stage order for routing-table rendering. Mirrors the pipeline's
// canonical stage list (progress.PIPELINE_STAGES) so the UI table
// reads top-to-bottom in the order calls actually fire.
const RUN_DETAILS_STAGE_ORDER = [
  "vision",           // image transcription, runs during ingest (#121)
  "timeprop",         // Stage 2: date-context propagation across splits
  "extract",
  "entities",
  "entities_dedupe",
  "patterns",
  "insights",
  "actions",
  "embeddings",       // mode-pinned embed model; snapshot row was fixed to
                      // stop echoing the chat primary (a model it never ran)
];

// The consolidated "Extracted data" buckets, in pipeline order, each tied to
// the stage that produces it (`order` is that global position: facts come from
// per-file extraction, the rest from set consolidation). Used to scaffold the
// tree with all buckets on a first run and to drive the per-bucket "still
// processing" spinner. A file's OWN tree shows only the first two — a file
// produces facts + entities; patterns/insights/actions are consolidation-only.
// `relPath` matches the tree node.
const EXTRACTED_BUCKETS = [
  { key: "facts", label: "Facts", relPath: "1-facts", order: 0 },
  { key: "entities", label: "Entities", relPath: "2-entities", order: 1 },
  { key: "patterns", label: "Patterns", relPath: "3-patterns", order: 2 },
  { key: "insights", label: "Insights", relPath: "4-insights.md", order: 3 },
  { key: "actions", label: "Actions", relPath: "5-actions.md", order: 4 },
];
const FILE_BUCKETS = EXTRACTED_BUCKETS.slice(0, 2); // facts, entities

// A running job's current stage → the bucket ORDER it's producing. A bucket
// spins while its order is >= the least-advanced running job's position
// (still-processing + not-yet-reached); earlier buckets are done. `timeprop`
// runs before extraction, so it maps to facts (nothing produced yet → all
// spin); `embeddings` is the finalizing tail after every bucket, so it maps
// past them (all done → none spin).
const STAGE_BUCKET_ORDER = {
  timeprop: 0, extract: 0,
  entities: 1, entity_grouping: 1, entities_dedupe: 1,
  patterns: 2, insights: 3, actions: 4,
  embeddings: 5,
};

// The set of bucket rel_paths that should show a spinner, given the running
// ingestion/consolidation jobs relevant to a surface. `stages` is the list of
// those jobs' current progress stages; the least-advanced position gates it.
function spinningBucketRelPaths(stages, buckets) {
  const orders = stages
    .map((s) => STAGE_BUCKET_ORDER[s])
    .filter((o) => o !== undefined);
  if (!orders.length) return EMPTY_SET; // nothing running → no spinners
  const active = Math.min(...orders);
  return new Set(buckets.filter((b) => b.order >= active).map((b) => b.relPath));
}

// Stage rows relevant per job type — mirrors each job's phase set
// (kernel Job.phase_names()): fast ingest is vision+embeddings, full
// ingest reuses the fast job's transcription so it never re-runs
// vision, and consolidation never ingests or extracts. Snapshots stamp
// all stages (legacy runners included), so the filter lives here;
// unknown or legacy job types keep the full table.
const JOB_TYPE_STAGES = {
  "ingestion-fast": ["vision", "embeddings"],
  "ingestion-full": [
    "timeprop", "extract", "entities", "entities_dedupe",
    "patterns", "insights", "actions", "embeddings",
  ],
  "consolidation": [
    "entities", "entities_dedupe", "patterns",
    "insights", "actions", "embeddings",
  ],
};

// List the stages that had reasoning enabled for a run. Source: the
// snapshotted `run_config.stage_reasoning` map written at run start.
// Empty array when no reasoning was enabled or the field is absent
// (pre-this-PR runs / non-TEE runs).
function reasoningStages(run) {
  const map = run?.run_config?.stage_reasoning;
  if (!map || typeof map !== "object") return [];
  return RUN_DETAILS_STAGE_ORDER.filter((s) => map[s] === true);
}

// Format a sha256 / git sha for display: first 8 chars, lowercase.
function shortSha(sha) {
  if (!sha) return "";
  return String(sha).toLowerCase().slice(0, 8);
}

// A job task/phase name ("local_model_warmup") → a human label
// ("Local model warmup") for the stage list.
function humanizeStage(name) {
  const s = String(name || "").replace(/_/g, " ").trim();
  return s ? s.charAt(0).toUpperCase() + s.slice(1) : String(name || "");
}

// Stage list for the NON-LLM jobs (#1064): prewarm (model-warmup +
// cache-prefill) and attestation. These tasks make no LLM call, so there's
// no per-call token/prompt detail — instead each carries a static `detail`
// describing what the stage does. Renders from the job record's `tasks`
// (name / status / detail) the sidecar/attestation view stamped.
export function JobStagesSection({ run }) {
  const tasks = run?.tasks;
  if (!Array.isArray(tasks) || tasks.length === 0) return null;
  return (
    <section className="run-details-section job-stages-section">
      <h3 className="job-stages-title">Stages</h3>
      <ul className="job-stages-list">
        {tasks.map((t) => (
          <li key={t.name} className="job-stage-row">
            <div className="job-stage-head">
              <span className="job-stage-name">{humanizeStage(t.name)}</span>
              <span
                className={`status-badge status-${t.status || "pending"} mode-${
                  run.mode || "unknown"
                }`}
              >
                {t.status || "pending"}
              </span>
            </div>
            {t.detail && <p className="job-stage-detail">{t.detail}</p>}
          </li>
        ))}
      </ul>
    </section>
  );
}

// Run summary section — surfaces the snapshotted run_config (per-stage
// routing, reasoning, temperature, pipeline version, sentiment, bundle
// mode, subject resolution, input file list).
//
// Issue #165 folded this into the RunDetailsModal header (above the
// cache hit-rate summary). Pre-#165 it was a collapsible panel above
// the file tree in RunTreePane; it's modal-only now since the modal
// is opt-in surface, the routing data is high-value, and the on-screen
// real estate justifies always-visible.
//
// Source: `run.run_config` written by the runner at run start (post-
// #165 the entities-stage subject_resolution + bundle_mode are
// overlaid by the Tauri side from llm-calls.jsonl `entities_decision`
// events so they appear on running runs too). Pre-#118 runs lack the
// field; falls back to a one-line provider + model summary.
function RunSummarySection({ run }) {
  const cfg = run?.run_config || null;
  const stageModels = cfg?.stage_models || null;
  const stageReasoning = cfg?.stage_reasoning || {};
  const temperature = cfg?.temperature ?? 0;
  const subjectRes = cfg?.subject_resolution || null;
  const bundleMode = cfg?.bundle_mode;
  const sentiment = cfg?.sentiment;
  const llmCacheEnabled = cfg?.llm_cache_enabled;
  const gitSha = cfg?.pipeline_git_sha;
  const appVersion = cfg?.app_version;
  // Inputs deliberately omitted — the staging pane and run-tree pane
  // already surface input files, and duplicating them in the modal
  // header just adds noise.

  const hasRouting = !!stageModels;

  return (
    <div className="run-summary-section">
      {hasRouting ? (
        <table className="run-details-routing">
          <thead>
            <tr>
              <th>Stage</th>
              <th>Model</th>
              <th>Reasoning</th>
              <th>Temp</th>
            </tr>
          </thead>
          <tbody>
            {RUN_DETAILS_STAGE_ORDER.map((s) => {
              const relevant = JOB_TYPE_STAGES[run?.job_type];
              if (relevant && !relevant.includes(s)) return null;
              const m = stageModels[s];
              if (!m) return null;
              const r = stageReasoning[s] === true;
              return (
                <tr key={s} className={r ? "reasoning-on" : ""}>
                  <td>{s}</td>
                  <td>{m}</td>
                  <td>{r ? "ON" : "off"}</td>
                  <td>{Number(temperature).toFixed(1)}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      ) : (
        <p className="run-details-empty">
          {run?.provider || run?.model
            ? `No run_config recorded (older run). provider=${run.provider || "?"} model=${run.model || "?"}`
            : "No run_config recorded (older run)."}
        </p>
      )}
      <dl className="run-details-meta">
        {appVersion && (
          <>
            <dt>App version</dt>
            <dd>{appVersion}</dd>
          </>
        )}
        {gitSha && (
          <>
            <dt>Pipeline git</dt>
            <dd title={gitSha}>{shortSha(gitSha)}</dd>
          </>
        )}
        {sentiment && (
          <>
            <dt>Sentiment</dt>
            <dd>{sentiment}</dd>
          </>
        )}
        {llmCacheEnabled !== undefined && (
          <>
            <dt>LLM cache</dt>
            <dd>{llmCacheEnabled ? "enabled" : "bypass"}</dd>
          </>
        )}
        {bundleMode !== undefined && (
          <>
            <dt>Bundle mode</dt>
            <dd>{bundleMode ? "yes (per-file narrators)" : "no"}</dd>
          </>
        )}
        {subjectRes && (
          <>
            <dt>Subject</dt>
            <dd
              title={`canonical_id=${subjectRes.canonical_id || "?"}\nsource=${subjectRes.source || "?"}`}
            >
              {subjectRes.display || subjectRes.canonical_id || "?"}{" "}
              <span className="run-details-meta-note">
                ({subjectRes.source || "?"})
              </span>
            </dd>
          </>
        )}
      </dl>
    </div>
  );
}

// The default (no-run-selected) view: the vault set browsed as a stage
// tree — consolidated Facts/Entities/Patterns/Insights/Actions from
// `set:vault` up top, and an Inputs section listing live membership.
// Each input expands to that file's OWN records (`file:<key>` source);
// clicking one opens its document with fact highlights, exactly like an
// input under a run. Add file/folder live on the Inputs header.
const VAULT_SOURCE = "set:vault";
const fileSource = (key) => `file:${key}`;
// A file's row (and its year/month rows) stays selected while its document
// is open from the file's in-progress overlay (`new:file:<key>`) too.
const isFileSourceOf = (runId, source) =>
  !!runId && !!source && runId.replace(/^new:/, "") === source;
const EMPTY_SET = new Set();
const EMPTY_MAP = new Map();

// Render a bucket tree: every REAL node in canonical bucket order (base +
// its "(new)" overlay twin, so live progress and deltas both show), and a
// muted "Label (0)" placeholder for each canonical bucket with no node yet —
// so a fresh vault/file reads as the full scaffold (Facts (0) / Entities (0) /
// …) rather than blank. `spinning` marks buckets still being produced.
// Non-canonical nodes (e.g. chat rows) render after the buckets.
function BucketTree({
  nodes,
  buckets,
  spinning = EMPTY_SET,
  depth = 1,
  runId,
  openDirs,
  setOpenDirs,
  selectedFile,
  setSelectedFile,
  headingsByPath,
}) {
  const canon = new Set(buckets.map((b) => b.relPath));
  const byRel = {};
  for (const n of nodes) (byRel[n.rel_path] ||= []).push(n); // base + twin
  const treeProps = {
    runId, openDirs, setOpenDirs, selectedFile, setSelectedFile,
    headingsByPath, spinning, depth,
  };
  const out = [];
  for (const b of buckets) {
    const bnodes = byRel[b.relPath];
    if (bnodes) {
      for (const node of bnodes) {
        out.push(
          <TreeNode
            key={node.state_key || node.rel_path}
            node={node} {...treeProps}
          />
        );
      }
    } else {
      out.push(
        <li key={b.relPath} className="tree-node">
          <div
            className="tree-row vault-empty-records"
            style={{ paddingLeft: 8 + depth * 14 }}
          >
            <span className="tree-bullet">·</span>
            <span className="tree-name">
              {b.label} <span className="vault-bucket-count">(0)</span>
            </span>
            {spinning.has(b.relPath) && (
              <span className="tree-spinner" title="Still processing" />
            )}
          </div>
        </li>
      );
    }
  }
  for (const n of nodes) {
    if (canon.has(n.rel_path)) continue;
    out.push(
      <TreeNode
        key={n.state_key || n.rel_path}
        node={n} {...treeProps}
      />
    );
  }
  return <>{out}</>;
}

// A tree row's "still running" spinner. When the row knows its running job,
// a click on the spinner opens that job (App's openJob).
function TreeSpinner({ title, job, onOpenJob }) {
  if (!job) return <span className="tree-spinner" title={title} />;
  return (
    <button
      type="button"
      className="tree-spinner tree-spinner-link"
      title={`${title} — open this job`}
      aria-label={`${title} — open this job`}
      data-testid="tree-job-spinner"
      data-run-id={job.run_id}
      onClick={(e) => {
        e.stopPropagation();
        onOpenJob(job.run_id);
      }}
    />
  );
}

// The jobs list's own progress bar, in its compact two-row form, under a
// tree row whose job is running. A click opens that job.
function TreeJobProgress({ run, indent, reducedMotion, onOpenJob }) {
  return (
    <button
      type="button"
      className="tree-job-progress"
      style={{ paddingLeft: indent }}
      title="Open this job"
      data-testid="tree-job-progress"
      data-run-id={run.run_id}
      onClick={(e) => {
        e.stopPropagation();
        onOpenJob(run.run_id);
      }}
    >
      <RunProgress run={run} reducedMotion={reducedMotion} compact />
    </button>
  );
}

function VaultPane({
  inputs,
  selectedFile,
  setSelectedFile,
  pickInputs,
  inputSizes,
  askDeleteSelected,
  deselectAllInputs,
  selectedInputs,
  handleRowClick,
  newlyAddedInputsRef,
  sessionAddedInputsRef,
  inputsHighlightTick,
  refreshTick,
  runningInputBasenames = EMPTY_SET,
  fastIngestingPaths = EMPTY_SET,
  runningInputPaths = EMPTY_SET,
  consolidationRunning = false,
  vaultSpinning = EMPTY_SET,
  fileRunningStage = EMPTY_MAP,
  runningJobByPath = EMPTY_MAP,
  consolidationJob = null,
  onOpenJob = () => {},
  reducedMotion = false,
  onFirstReadyFile = () => {},
  // Reports the vault's chat-readiness tier up to App, which forwards it
  // to the chat panel. VaultPane is the one component that
  // already holds BOTH halves — per-file `ready` (fast ingest published)
  // and the consolidated set tree — so deriving it here costs no extra
  // fetch and can't drift from what the tree is showing.
  onVaultReadiness = () => {},
  missingInputs = EMPTY_SET,
  onReloadFrom = () => {},
  onReloadInputs = () => {},
  onRemoveInputs = () => {},
  onSelectAllInputs = () => {},
  replacedBy = EMPTY_MAP,
}) {
  const [consolidated, setConsolidated] = useState([]);
  // An input row's right-click menu: { targets, ready, x, y, returnTo }
  // while open. Like Finder: a checked row's menu acts on every checked
  // file, an unchecked row's on that row only.
  // Shift+F10 or the context-menu key opens it from the keyboard (and
  // VoiceOver's own menu command sends a right-click); Escape closes it and
  // puts focus back where it was.
  const [rowMenu, setRowMenu] = useState(null);
  const rowMenuRef = useRef(null);
  // Reload, from the menu or 🔄: one missing file has nothing to re-read,
  // so it asks where the file is now; otherwise missing files are skipped.
  const reloadPaths = (paths) =>
    paths.length === 1 && missingInputs.has(paths[0])
      ? onReloadFrom(paths[0])
      : onReloadInputs(paths);
  const openRowMenu = (path, x, y) => {
    const onSelection = !!selectedInputs?.has(path);
    setRowMenu({
      targets: onSelection ? [...selectedInputs] : [path],
      onSelection,
      x,
      y,
      returnTo: document.activeElement,
    });
  };
  // Run a menu command on the menu's files, then close it. Reload clears
  // a selection it acted on, as 🔄 does; Remove leaves that to its
  // confirmation, as 🗑 does.
  const fromMenu = (act, clear = true) => {
    const m = rowMenu;
    setRowMenu(null);
    act(m.targets);
    if (clear && m.onSelection) deselectAllInputs();
  };
  // Fit the menu inside the window (a bottom row would cut it off), then
  // focus its item.
  useLayoutEffect(() => {
    const m = rowMenuRef.current;
    if (!rowMenu || !m) return;
    const r = m.getBoundingClientRect();
    const fit = (at, size, room) =>
      Math.max(4, Math.min(at, room - size - 4));
    m.style.left = `${fit(rowMenu.x, r.width, window.innerWidth)}px`;
    m.style.top = `${fit(rowMenu.y, r.height, window.innerHeight)}px`;
    m.querySelector('[role="menuitem"]:not([disabled])')?.focus();
  }, [rowMenu]);
  useEffect(() => {
    if (!rowMenu) return undefined;
    const close = () => setRowMenu(null);
    const onDown = (e) => {
      if (!rowMenuRef.current?.contains(e.target)) close();
    };
    const onKey = (e) => {
      if (e.key === "Escape") {
        close();
        rowMenu.returnTo?.focus?.();
      }
    };
    document.addEventListener("mousedown", onDown);
    document.addEventListener("keydown", onKey);
    window.addEventListener("scroll", close, true);
    window.addEventListener("blur", close);
    return () => {
      document.removeEventListener("mousedown", onDown);
      document.removeEventListener("keydown", onKey);
      window.removeEventListener("scroll", close, true);
      window.removeEventListener("blur", close);
    };
  }, [rowMenu]);
  // Per-source readiness/split enrichment, keyed by source_path. The
  // ROWS come from the reactive `inputs` registry (so a freshly added
  // file shows immediately, before ingest); this map just says which
  // are browsable yet and which split into sections.
  const [enrich, setEnrich] = useState({});
  const [headings, setHeadings] = useState({}); // source → { relPath → entries }
  const [inputsOpen, setInputsOpen] = useState(true);
  const [extractedOpen, setExtractedOpen] = useState(true);
  const [openInputs, setOpenInputs] = useState(() => new Set());
  const [subtrees, setSubtrees] = useState({}); // file_key → { records, docs }
  // Expand state is per-source: a set: node and a file: node both use
  // rel_path "1-facts", so one shared Set would cross-open them.
  const [openBySource, setOpenBySource] = useState({});

  const openPropsFor = useCallback(
    (source) => ({
      openDirs: openBySource[source] || EMPTY_SET,
      setOpenDirs: (updater) =>
        setOpenBySource((prev) => {
          const cur = prev[source] || EMPTY_SET;
          const next = typeof updater === "function" ? updater(cur) : updater;
          return { ...prev, [source]: next };
        }),
    }),
    [openBySource]
  );

  // Build the insights/actions entry list (one child per item) for a
  // source, mirroring RunTreePane's heading fetch.
  const headingsFrom = (insights, actions) => {
    const out = {};
    if (insights) {
      const cross = insights.cross_domain || [];
      const crit = insights.critical || [];
      let n = 0;
      const entries = [
        ...cross.map((ins, idx) => ({
          anchor: `cross-domain-${idx + 1}`,
          num: ++n,
          label: ins?.name || "(unnamed insight)",
        })),
        ...crit.map((ins, idx) => ({
          anchor: `critical-${idx + 1}`,
          num: ++n,
          label: ins?.name || "(unnamed insight)",
        })),
      ];
      if (entries.length) out[INSIGHTS_FILE] = entries;
    }
    if (actions) {
      const list = actions.actions || [];
      const entries = list.map((a, idx) => ({
        anchor: `action-${idx + 1}`,
        num: idx + 1,
        label: a?.recommendation || "(unnamed action)",
      }));
      if (entries.length) out[ACTIONS_FILE] = entries;
    }
    return out;
  };

  // Load the consolidated set tree + live inputs on mount and whenever
  // the pipeline advances (refreshTick).
  const issueVaultRead = useLiveResult(VAULT_SOURCE);
  useEffect(() => {
    const live = issueVaultRead();
    Promise.allSettled([
      invokeRead("list_source_tree", { source: VAULT_SOURCE }),
      invokeRead("list_vault_inputs", {}),
      invokeRead("read_source_insights", { source: VAULT_SOURCE }),
      invokeRead("read_source_actions", { source: VAULT_SOURCE }),
    ]).then(([treeRes, inputsRes, insRes, actRes]) => {
      if (!live()) return;
      const tree = treeRes.status === "fulfilled" && Array.isArray(treeRes.value)
        ? treeRes.value
        : [];
      // Inputs live in their own section, driven by list_vault_inputs;
      // drop the set tree's own 0-inputs copy.
      const cons = tree.filter((n) => n.rel_path !== "0-inputs");
      setConsolidated(cons);
      const rows =
        inputsRes.status === "fulfilled" && Array.isArray(inputsRes.value)
          ? inputsRes.value
          : [];
      const map = {};
      for (const r of rows) map[r.source_path] = r;
      setVaultInputs(rows);
      setEnrich(map);
      setHeadings((prev) => ({
        ...prev,
        [VAULT_SOURCE]: headingsFrom(
          insRes.status === "fulfilled" ? insRes.value : null,
          actRes.status === "fulfilled" ? actRes.value : null
        ),
      }));
      // Auto-open the consolidated sections (Facts/Entities/…), like a
      // run tree does — but only seed dirs we haven't tracked yet, so a
      // user-closed section stays closed across refresh ticks.
      setOpenBySource((prev) => {
        if (prev[VAULT_SOURCE]) return prev;
        const { toOpen } = treeDefaultDirs(cons);
        return { ...prev, [VAULT_SOURCE]: new Set(toOpen) };
      });
    });
  }, [refreshTick, issueVaultRead]);

  // Lazy-load a file's record subtree the first time it's expanded.
  const loadSubtree = useCallback(
    (fileKey, force = false) => {
      if (!force && subtrees[fileKey]) return;
      const source = fileSource(fileKey);
      Promise.allSettled([
        invokeRead("list_source_tree", { source }),
        invokeRead("read_source_insights", { source }),
        invokeRead("read_source_actions", { source }),
        invokeRead("list_vault_input_sections", { fileKey }),
      ]).then(([treeRes, insRes, actRes, secRes]) => {
        const tree = treeRes.status === "fulfilled" && Array.isArray(treeRes.value)
          ? treeRes.value
          : [];
        const inputsNode = tree.find((n) => n.rel_path === "0-inputs");
        const docs = inputsNode ? inputsNode.children : [];
        const records = tree.filter((n) => n.rel_path !== "0-inputs");
        const sections =
          secRes.status === "fulfilled" && Array.isArray(secRes.value)
            ? secRes.value
            : [];
        setSubtrees((prev) => ({ ...prev, [fileKey]: { records, docs, sections } }));
        setHeadings((prev) => ({
          ...prev,
          [source]: headingsFrom(
            insRes.status === "fulfilled" ? insRes.value : null,
            actRes.status === "fulfilled" ? actRes.value : null
          ),
        }));
        // Keep a file's record sections COLLAPSED on expand — show the
        // Facts / Entities / Patterns / Insights / Actions category
        // headers only, so navigating a file stays minimal (expanding
        // everything is too much). A citation/wikilink still reveals a
        // specific record by opening just its ancestors (reveal effect).
        setOpenBySource((prev) =>
          prev[source] ? prev : { ...prev, [source]: new Set() }
        );
      });
    },
    [subtrees]
  );

  // Reveal a navigated-to record in the vault tree: when selectedFile
  // addresses a vault source — the consolidated set OR a specific file's
  // subtree — open every ancestor group on the path to it so a
  // wikilink/citation hop into a collapsed section (Facts, an entity type
  // group, …) surfaces the record. Consolidated entities are only the
  // merged set; a per-file entity (e.g. one that appears in a single
  // chat/doc) lives in that file's subtree, so we expand the file's input
  // row + load its subtree first, then — once `subtrees` updates and the
  // effect re-runs — open the ancestors inside it. The `.selected` leaf
  // then scrolls itself into view (TreeNode). No-op once already open.
  //
  // Reveal fires ONCE PER SELECTION (latched below), not on every
  // dependency tick: during a running job each refreshTick force-reloads
  // open subtrees, and an unlatched reveal re-opened the very group the
  // user had just collapsed (close Facts mid-ingest → it popped back
  // open). The latch is set only once the reveal ran against loaded
  // data, so the load-then-re-run bootstrap above still works.
  const lastRevealedRef = useRef(null);
  useEffect(() => {
    if (!selectedFile) return;
    const src = selectedFile.runId;
    const selKey = `${src}|${selectedFile.relPath || ""}`;
    if (lastRevealedRef.current === selKey) return;
    const mergeOpen = (tree) => {
      const keys = ancestorKeysForTarget(tree, selectedFile.relPath);
      // Not in this tree yet (record still being written by the live
      // job) — do NOT latch; retry on the next subtrees update until
      // the target actually resolves.
      if (!keys.length) return;
      lastRevealedRef.current = selKey; // latch only after a real reveal
      setOpenBySource((prev) => {
        const cur = prev[src] || EMPTY_SET;
        if (keys.every((k) => cur.has(k))) return prev;
        const next = new Set(cur);
        keys.forEach((k) => next.add(k));
        return { ...prev, [src]: next };
      });
    };
    if (src === VAULT_SOURCE) {
      if (consolidated.length) mergeOpen(consolidated);
      return;
    }
    if (src && src.startsWith("file:")) {
      // A 0-inputs DOCUMENT target only selects the input row (its blue
      // `isSel` keys off the source — no expansion needed). Do NOT force
      // the row open here, or a click-to-collapse immediately re-opens.
      // Only a RECORD target inside the subtree reveals (expands the row +
      // its ancestor groups).
      if (/^0-inputs\//.test(selectedFile.relPath || "")) return;
      const fileKey = src.slice("file:".length);
      if (!openInputs.has(fileKey)) {
        setOpenInputs((prev) => {
          if (prev.has(fileKey)) return prev;
          const next = new Set(prev);
          next.add(fileKey);
          return next;
        });
        loadSubtree(fileKey);
        return; // re-runs once the subtree loads
      }
      const recs = subtrees[fileKey]?.records;
      if (recs?.length) mergeOpen(recs);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selectedFile, consolidated, subtrees, openInputs]);

  // Live-refresh open inputs on each job tick. The top-level fetch
  // (consolidated set:vault + input readiness) already re-runs on
  // refreshTick; this extends liveness INTO an expanded input so a
  // file's per-file records (facts, patterns, …) fill in as its
  // ingestion job writes them — refreshTick bumps for BOTH a file job
  // and a set/consolidation job (every hosted job re-emits as
  // pipeline-progress), so an open input tracks whichever is running.
  // force=true bypasses the subtrees cache; deps stay [refreshTick]
  // only so a resulting setSubtrees can't re-trigger this effect.
  useEffect(() => {
    if (refreshTick === 0) return;
    openInputs.forEach((fileKey) => loadSubtree(fileKey, true));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [refreshTick]);

  // Open a file's document in the right pane (with highlights). Prefer
  // the real doc leaf from the loaded subtree; fall back to the merged
  // `<name>.md` naming when the subtree hasn't loaded yet.
  const openInputDoc = useCallback(
    (path, enr) => {
      if (!enr?.file_key) return;
      const source = fileSource(enr.file_key);
      const loaded = subtrees[enr.file_key];
      const relPath =
        loaded && loaded.docs && loaded.docs[0]
          ? loaded.docs[0].rel_path
          : `0-inputs/${basename(path)}.md`;
      setSelectedFile({ runId: source, relPath, highlight: false });
    },
    [subtrees, setSelectedFile]
  );

  const toggleInput = useCallback(
    (fileKey) => {
      setOpenInputs((prev) => {
        const next = new Set(prev);
        if (next.has(fileKey)) next.delete(fileKey);
        else {
          next.add(fileKey);
          loadSubtree(fileKey);
        }
        return next;
      });
    },
    [loadSubtree]
  );

  // Scroll + transient-highlight newly-added input rows, mirroring the
  // old staging list (rows carry data-input-path; the tick restarts the
  // fade if the same row is re-flagged before it finishes).
  const inputsListRef = useRef(null);
  // Scroll the selected input row into view — parity with a record leaf
  // (TreeNode) so a chunk/document citation reveals its input file in the
  // tree. Stable callback ref: React invokes it only when the row it's
  // attached to mounts or selection moves to a different row.
  const scrollInputIntoView = useCallback((el) => {
    if (el) el.scrollIntoView({ block: "nearest" });
  }, []);
  const prevHighlightTickRef = useRef(inputsHighlightTick);
  useLayoutEffect(() => {
    // Fire ONLY when the tick genuinely advances — i.e. a real add.
    // Not on mount, and not on a plain `inputs` re-fetch (the live
    // refreshTick fetch produces new inputs every job tick). The ref
    // keeps its last add-batch, so keying on mount/inputs re-flashed
    // the last-loaded rows blue every time you selected the vault.
    if (inputsHighlightTick === prevHighlightTickRef.current) return;
    prevHighlightTickRef.current = inputsHighlightTick;
    const list = inputsListRef.current;
    const added = newlyAddedInputsRef?.current;
    if (!list || !added?.length) return;
    const addedSet = new Set(added);
    for (const row of list.querySelectorAll("[data-input-path]")) {
      if (!addedSet.has(row.dataset.inputPath)) continue;
      row.classList.remove("transient-highlight");
      void row.offsetWidth;
      row.classList.add("transient-highlight");
    }
    // Consumed: clear so a later mount/re-fetch can't replay this flash.
    newlyAddedInputsRef.current = [];
  }, [inputsHighlightTick, newlyAddedInputsRef]);

  const inputList = useMemo(
    () => (Array.isArray(inputs) ? inputs : []),
    [inputs],
  );
  const totalInputs = inputList.length;
  const hasSelection = (selectedInputs?.size || 0) > 0;

  // Readiness tiers for the chat panel's first-file beats.
  // Two honest transitions, both of which already happen invisibly:
  //   fast  — a file's fast ingest published, so its TEXT is searchable,
  //           but no facts/entities/patterns exist yet.
  //   full  — consolidation published the set-wide layer, so the
  //           extracted records are searchable too.
  // Whether the consolidated layer is searchable is decided in App from
  // the promoted set, not here: this tree includes the in-flight overlay.
  const readyPaths = inputList.filter((p) => enrich[p]?.ready);
  const readyCount = readyPaths.length;
  const firstReadyName = readyCount ? displayBasename(readyPaths[0]) : "";
  useEffect(() => {
    onVaultReadiness({ readyCount, firstReadyName });
  }, [readyCount, firstReadyName, onVaultReadiness]);

  // First-file onboarding. Once the vault has its first fast-ingested
  // (`ready`) file — a fresh ingest, or an already-populated vault at
  // startup — tell App so it can pop the chat panel open (it's minimized
  // on an empty vault). Latched: fires once, so a later user-minimize
  // sticks.
  const chatNotifiedRef = useRef(false);
  useEffect(() => {
    if (chatNotifiedRef.current) return;
    if (readyCount > 0) {
      chatNotifiedRef.current = true;
      onFirstReadyFile();
    }
  }, [readyCount, onFirstReadyFile]);

  // Auto-open the first file's content once it becomes ready — the
  // first-file "here's what we extracted" moment. Gated three ways so it
  // only fires for the genuine first-file case and never hijacks a
  // populated vault: (1) the file was ADDED this session (in
  // sessionAddedInputsRef, which — unlike newlyAddedInputsRef — is NOT
  // cleared by the highlight effect, so it's still true seconds later when
  // ingest finishes), (2) it's the SOLE input, (3) the user hasn't
  // selected anything. Latched to fire at most once.
  const autoOpenedRef = useRef(false);
  useEffect(() => {
    if (autoOpenedRef.current || selectedFile) return;
    if (inputList.length !== 1) return;
    const p = inputList[0];
    const added = sessionAddedInputsRef?.current;
    if (!added?.has(p)) return;
    const enr = enrich[p];
    if (!enr?.ready) return;
    autoOpenedRef.current = true;
    if (!enr.split) openInputDoc(p, enr);
  }, [enrich, inputList, selectedFile, openInputDoc, sessionAddedInputsRef]);

  // Auto-EXPAND a file in the tree while it's being ingested (added/
  // refreshed), so its extracted buckets (Facts, Entities) surface as they
  // fill in — no manual click. Latched per file_key; the latch releases once
  // the file stops ingesting, so a later refresh re-opens it, and a manual
  // collapse mid-ingest still stands (it re-opens only on the next fresh run).
  const autoOpenedIngestingRef = useRef(new Set());
  const ingestingReadyKey = inputList
    .filter((p) => {
      const enr = enrich[p];
      return (
        runningInputPaths.has(p) && // full-path keyed (no basename collision)
        enr?.ready &&
        enr?.file_key
      );
    })
    .map((p) => enrich[p].file_key)
    .sort()
    .join("|");
  useEffect(() => {
    const ingesting = new Set(
      ingestingReadyKey ? ingestingReadyKey.split("|") : []);
    for (const fk of ingesting) {
      if (autoOpenedIngestingRef.current.has(fk)) continue;
      autoOpenedIngestingRef.current.add(fk);
      loadSubtree(fk);
      setOpenInputs((prev) => (prev.has(fk) ? prev : new Set(prev).add(fk)));
    }
    for (const fk of [...autoOpenedIngestingRef.current])
      if (!ingesting.has(fk)) autoOpenedIngestingRef.current.delete(fk);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [ingestingReadyKey]);

  return (
    <>
      <div className="pane-header vault-view-header">
        <span className="vault-title">Vault</span>
        <span className="vault-sub">everything you've added</span>
      </div>
      {
        <ul className="run-tree vault-tree">
          {/* ── Inputs ─────────────────────────────────────────── */}
          <li className="tree-node tree-dir">
            <div className="tree-row vault-inputs-row" style={{ paddingLeft: 8 }}>
              <span
                className="tree-twirl"
                onClick={() => setInputsOpen((v) => !v)}
              >
                {inputsOpen ? "▾" : "▸"}
              </span>
              {totalInputs > 0 && (
                <input
                  type="checkbox"
                  className="vault-input-check vault-select-all"
                  aria-label="Select all"
                  title="Select all"
                  checked={(selectedInputs?.size || 0) === totalInputs}
                  ref={(el) => {
                    if (el)
                      el.indeterminate =
                        hasSelection && selectedInputs.size < totalInputs;
                  }}
                  onChange={(e) =>
                    e.target.checked ? onSelectAllInputs() : deselectAllInputs()
                  }
                />
              )}
              <span
                className="tree-name pane-title"
                onClick={() => setInputsOpen((v) => !v)}
              >
                Inputs ({totalInputs})
              </span>
              <span className="vault-inputs-actions">
                {/* Add file / folder only when NOT selecting rows — while
                    a selection is active the actions collapse to just
                    the reload + delete (+ clear) for that selection. */}
                {!hasSelection && (
                  <>
                    <button
                      type="button"
                      className="vault-add-btn"
                      onClick={pickInputs}
                      title="Add files or folders"
                    >
                      Add Files or Folders
                    </button>
                  </>
                )}
                {hasSelection && (
                  <>
                    <button
                      type="button"
                      className="vault-add-btn"
                      onClick={() => {
                        // Reload = re-read the file and start a fresh fast
                        // job; run_fast_ingest cancels ALL of the file's
                        // incomplete ingestion jobs first (only 1 active
                        // Fast/Full per file).
                        reloadPaths([...selectedInputs]);
                        deselectAllInputs();
                      }}
                      title="Reload"
                    >
                      🔄 {selectedInputs.size}
                    </button>
                    <button
                      type="button"
                      className="vault-del-btn"
                      onClick={askDeleteSelected}
                      title="Remove"
                    >
                      🗑 {selectedInputs.size}
                    </button>
                    <button
                      type="button"
                      className="vault-clear-btn"
                      onClick={deselectAllInputs}
                      title="Clear selection"
                    >
                      ✕
                    </button>
                  </>
                )}
              </span>
            </div>
            {rowMenu &&
              createPortal(
                <div
                  ref={rowMenuRef}
                  className="vault-row-menu"
                  role="menu"
                  style={{ left: rowMenu.x, top: rowMenu.y }}
                  onKeyDown={(e) => {
                    // Up/Down move between the enabled items.
                    if (e.key !== "ArrowDown" && e.key !== "ArrowUp") return;
                    e.preventDefault();
                    const items = [
                      ...e.currentTarget.querySelectorAll(
                        '[role="menuitem"]:not([disabled])',
                      ),
                    ];
                    const i = items.indexOf(document.activeElement);
                    const step = e.key === "ArrowDown" ? 1 : -1;
                    items[(i + step + items.length) % items.length]?.focus();
                  }}
                >
                  <button
                    type="button"
                    role="menuitem"
                    className="vault-row-menu-item"
                    onClick={() => fromMenu(reloadPaths)}
                  >
                    Reload
                  </button>
                  <button
                    type="button"
                    role="menuitem"
                    className="vault-row-menu-item"
                    disabled={rowMenu.targets.length !== 1}
                    onClick={() =>
                      fromMenu(([p]) => onReloadFrom(p))
                    }
                  >
                    Reload from a different file…
                  </button>
                  <button
                    type="button"
                    role="menuitem"
                    className="vault-row-menu-item"
                    onClick={() => fromMenu(onRemoveInputs, false)}
                  >
                    Remove
                  </button>
                </div>,
                document.body,
              )}
            {inputsOpen && (
              <ul className="tree-children inputs-list" ref={inputsListRef}>
                {inputList.map((path, idx) => {
                  const enr = enrich[path];
                  const ready = !!enr?.ready;
                  const running = runningInputBasenames.has(
                    path.split(/[/\\]/).pop(),
                  );
                  // Dead input: its source file is gone. Kept in the list,
                  // marked red ("missing"), with a Relocate action.
                  const missing = missingInputs.has(path);
                  // Two distinct file animations:
                  //  · fast loading (not yet chat-usable): pulse the name's
                  //    opacity AND spin the spinner.
                  //  · fast done, full still running: name settles to normal
                  //    opacity, spinner keeps going.
                  // A running FAST ingest is the loading window end-to-end
                  // (the file is usable only once it completes), so it pulses
                  // whenever it's fast-ingesting — REGARDLESS of `ready`, which
                  // is vault-wide (`file_key` non-empty) and stays true across
                  // a re-ingest, so `!ready` alone would hide the pulse while a
                  // previously-loaded file is actively re-loading. A FULL
                  // ingest keeps the settle-at-usable behavior via `!ready`:
                  // `ready` flips true when its fast pass makes the file
                  // RAG-usable; `running` stays true through the full-ingest
                  // tail, so the spinner outlives the name pulse.
                  const fastIngesting = fastIngestingPaths.has(path);
                  // The running job behind this row's spinner and bar.
                  const job = runningJobByPath.get(path);
                  const fastLoading = running && (fastIngesting || !ready);
                  const fileKey = enr?.file_key || "";
                  const source = ready ? fileSource(fileKey) : null;
                  const isExpanded = ready && openInputs.has(fileKey);
                  const isSel =
                    isFileSourceOf(selectedFile?.runId, source) &&
                    /^0-inputs\//.test(selectedFile?.relPath || "");
                  const checkSel = selectedInputs?.has(path);
                  const sub = ready ? subtrees[fileKey] : null;
                  const size = inputSizes?.[path] ?? enr?.size_bytes;
                  // Shared expand-select / collapse-deselect contract, used
                  // by BOTH the caret and the name so the caret doesn't
                  // bypass it (leaving content selected after a collapse, or
                  // not selecting on expand).
                  const activateInput = () => {
                    if (!ready) return;
                    if (isSel) {
                      // Already selected → collapse + clear the content pane.
                      if (isExpanded) toggleInput(fileKey);
                      setSelectedFile(null);
                    } else {
                      // Expand + open its document (a split file has no
                      // single doc — its year-sections are the expansion).
                      if (!isExpanded) toggleInput(fileKey);
                      if (!enr?.split) openInputDoc(path, enr);
                    }
                  };
                  return (
                    <li
                      key={path}
                      ref={isSel ? scrollInputIntoView : null}
                      className="tree-node tree-file"
                    >
                      <div
                        className={`tree-row vault-input-row input-row ${isSel ? "selected" : ""}${missing ? " source-missing" : ""}`}
                        style={{ paddingLeft: 8 + 14 }}
                        data-input-path={path}
                        title={missing ? `Missing: ${path}` : path}
                        onContextMenu={(e) => {
                          e.preventDefault();
                          openRowMenu(path, e.clientX, e.clientY);
                        }}
                        onKeyDown={(e) => {
                          if (
                            e.key !== "ContextMenu" &&
                            !(e.shiftKey && e.key === "F10")
                          )
                            return;
                          e.preventDefault();
                          const b = e.currentTarget.getBoundingClientRect();
                          openRowMenu(path, b.left + 24, b.bottom);
                        }}
                      >
                        <span
                          className="tree-twirl"
                          onClick={(e) => {
                            e.stopPropagation();
                            activateInput();
                          }}
                        >
                          {ready ? (isExpanded ? "▾" : "▸") : "·"}
                        </span>
                        <input
                          type="checkbox"
                          className="vault-input-check"
                          checked={!!checkSel}
                          onClick={(e) => e.stopPropagation()}
                          onChange={(e) =>
                            handleRowClick &&
                            handleRowClick(idx, path, e.shiftKey)
                          }
                        />
                        <span
                          className={`tree-name input-path${fastLoading ? " tree-name-loading" : ""}${replacedBy.has(path) ? " input-path-replaced" : ""}`}
                          onClick={activateInput}
                        >
                          {displayBasename(path)}
                        </span>
                        {running && (
                          <TreeSpinner
                            title="Ingestion running"
                            job={job}
                            onOpenJob={onOpenJob}
                          />
                        )}
                        {enr?.split && (
                          <span className="vault-split-badge">
                            · {enr.doc_count} sections
                          </span>
                        )}
                        {replacedBy.has(path) && (
                          <span
                            className="vault-split-badge vault-replaced-badge"
                            title={`Reloading from ${displayBasename(replacedBy.get(path))}: removed once it has loaded`}
                          >
                            · reloading
                          </span>
                        )}
                        {missing ? (
                          <span className="vault-missing">
                            <span className="vault-missing-badge">
                              · missing
                            </span>
                            <button
                              type="button"
                              className="vault-missing-btn"
                              title="Pick where this file is now"
                              onClick={(e) => {
                                e.stopPropagation();
                                onReloadFrom(path);
                              }}
                            >
                              Reload…
                            </button>
                          </span>
                        ) : (
                          typeof size === "number" && (
                            <span className="tree-size input-size">
                              {formatSizeShort(size)}
                            </span>
                          )
                        )}
                      </div>
                      {job && (
                        <TreeJobProgress
                          run={job}
                          indent={8 + 14 + 30}
                          reducedMotion={reducedMotion}
                          onOpenJob={onOpenJob}
                        />
                      )}
                      {isExpanded && sub && (
                        <ul className="tree-children">
                          {/* Sections: the file's sub-documents. A
                              journal splits by year, so each section is
                              one year's document; clicking opens it.
                              Only surfaced when there's more than one. */}
                          {Array.isArray(sub.sections) &&
                            sub.sections.length > 1 &&
                            sub.sections.map((sec) => {
                              const secSel =
                                isFileSourceOf(selectedFile?.runId, source) &&
                                selectedFile?.relPath === sec.rel_path;
                              return (
                                <li
                                  key={sec.rel_path}
                                  className={`tree-node tree-file ${secSel ? "selected" : ""}`}
                                >
                                  <div
                                    className="tree-row vault-section-row"
                                    style={{ paddingLeft: 8 + 28 }}
                                    onClick={() =>
                                      setSelectedFile({
                                        runId: source,
                                        relPath: sec.rel_path,
                                        highlight: false,
                                      })
                                    }
                                    title={sec.file_id}
                                  >
                                    <span className="tree-bullet">§</span>
                                    <span className="tree-name">{sec.label}</span>
                                    <span className="tree-size">
                                      {sec.entry_count}{" "}
                                      {sec.entry_count === 1 ? "entry" : "entries"}
                                    </span>
                                  </div>
                                </li>
                              );
                            })}
                          {/* A file produces Facts + Entities; scaffold both
                              (Facts (0) / Entities (0) when empty), stream real
                              nodes live, spin the ones still being produced by
                              this file's ingest. */}
                          <BucketTree
                            nodes={sub.records}
                            buckets={FILE_BUCKETS}
                            spinning={spinningBucketRelPaths(
                              [fileRunningStage.get(path)], FILE_BUCKETS)}
                            depth={2}
                            runId={source}
                            selectedFile={selectedFile}
                            setSelectedFile={setSelectedFile}
                            headingsByPath={headings[source] || {}}
                            {...openPropsFor(source)}
                          />
                        </ul>
                      )}
                    </li>
                  );
                })}
                {totalInputs === 0 && (
                  <li className="tree-node">
                    <div className="tree-row" style={{ paddingLeft: 8 + 14 }}>
                      <span className="tree-bullet">·</span>
                      <span className="tree-name vault-pending">
                        No inputs yet — add files or folders to begin
                      </span>
                    </div>
                  </li>
                )}
              </ul>
            )}
          </li>

          {/* ── Extracted data (consolidated set:vault) — mirrors the
                 Inputs section: a collapsible header + indented record
                 trees (Facts / Entities / Patterns / Insights / Actions). */}
          <li className="tree-node tree-dir">
            <div
              className="tree-row vault-inputs-row"
              style={{ paddingLeft: 8 }}
            >
              <span
                className="tree-twirl"
                onClick={() => setExtractedOpen((v) => !v)}
              >
                {extractedOpen ? "▾" : "▸"}
              </span>
              <span
                className="tree-name pane-title"
                onClick={() => setExtractedOpen((v) => !v)}
              >
                Extracted data
              </span>
              {consolidationRunning && (
                <TreeSpinner
                  title="Consolidation running"
                  job={consolidationJob}
                  onOpenJob={onOpenJob}
                />
              )}
            </div>
            {consolidationJob && (
              <TreeJobProgress
                run={consolidationJob}
                indent={8 + 14}
                reducedMotion={reducedMotion}
                onOpenJob={onOpenJob}
              />
            )}
            {extractedOpen && (
              <ul className="tree-children">
                {/* All five buckets scaffolded (Facts (0) … when empty); real
                    nodes stream live (incl. "(new)" delta twins); the still-
                    processing buckets spin. */}
                <BucketTree
                  nodes={consolidated}
                  buckets={EXTRACTED_BUCKETS}
                  spinning={vaultSpinning}
                  runId={VAULT_SOURCE}
                  selectedFile={selectedFile}
                  setSelectedFile={setSelectedFile}
                  headingsByPath={headings[VAULT_SOURCE] || {}}
                  {...openPropsFor(VAULT_SOURCE)}
                />
              </ul>
            )}
          </li>
        </ul>
      }
    </>
  );
}

function RunTreePane({
  run,
  tree,
  openDirs,
  setOpenDirs,
  selectedFile,
  setSelectedFile,
  alias,
  onRename,
  mode,
  onOpenDetails,
  refreshTick,
}) {
  // Fetch insights/actions structured data so the tree can show one
  // nested entry per item under `4-insights.md` / `5-actions.md`.
  // Anchors mirror obsidianRenderer (`cross-domain-N`, `critical-N`,
  // `action-N`); clicking an entry routes through setSelectedFile,
  // which feeds MarkdownPreview's existing scroll-to-anchor +
  // transient-highlight primitive.
  const runId = run?.run_id;
  const [headingsByPath, setHeadingsByPath] = useState({});
  const issueHeadingsRead = useLiveResult(runId);
  useEffect(() => {
    if (!runId) {
      setHeadingsByPath({});
      return undefined;
    }
    const live = issueHeadingsRead();
    Promise.allSettled([
      invokeRead("read_run_insights", { runId }),
      invokeRead("read_run_actions", { runId }),
    ]).then(([insRes, actRes]) => {
      if (!live()) return;
      const out = {};
      const insights = insRes.status === "fulfilled" ? insRes.value : null;
      const actions = actRes.status === "fulfilled" ? actRes.value : null;
      if (insights) {
        const cross = insights.cross_domain || [];
        const crit = insights.critical || [];
        // Numbering is continuous across cross-domain → critical so
        // the tree mirrors the running scan-index a user uses to
        // refer to an insight ("insight 5"), regardless of which
        // sub-section it lives in.
        let n = 0;
        const entries = [
          ...cross.map((ins, idx) => ({
            anchor: `cross-domain-${idx + 1}`,
            num: ++n,
            label: ins?.name || "(unnamed insight)",
          })),
          ...crit.map((ins, idx) => ({
            anchor: `critical-${idx + 1}`,
            num: ++n,
            label: ins?.name || "(unnamed insight)",
          })),
        ];
        if (entries.length) out[INSIGHTS_FILE] = entries;
      }
      if (actions) {
        const list = actions.actions || [];
        const entries = list.map((a, idx) => ({
          anchor: `action-${idx + 1}`,
          num: idx + 1,
          label: a?.recommendation || "(unnamed action)",
        }));
        if (entries.length) out[ACTIONS_FILE] = entries;
      }
      setHeadingsByPath(out);
    });
    return undefined;
  }, [runId, refreshTick, issueHeadingsRead]);

  return (
    <>
      <div className="pane-header run-view-header">
        <RunHeaderName run={run} alias={alias} onRename={onRename} />
        <button
          type="button"
          className="run-details-btn"
          title="Open run details — per-task stats, retry chains, outcome buckets"
          aria-label="Open run details"
          onClick={onOpenDetails}
        >
          ⋯
        </button>
      </div>
      {tree.length === 0 ? (
        <p className="empty">
          No vault output yet. Files will appear here as the pipeline writes
          them.
        </p>
      ) : (
        <ul className="run-tree">
          {tree.map((node) => (
            <TreeNode
              key={node.state_key || node.rel_path}
              node={node}
              depth={0}
              runId={run.run_id}
              openDirs={openDirs}
              setOpenDirs={setOpenDirs}
              selectedFile={selectedFile}
              setSelectedFile={setSelectedFile}
              headingsByPath={headingsByPath}
            />
          ))}
        </ul>
      )}
    </>
  );
}

/// One row of the browse tree. `stages-new` overlay roots (the in-progress
/// job's records) arrive from Rust already labeled and paired below the
/// last successful run's (spec: "Facts, Facts (new), Entities, Entities (new)").
function TreeNode({
  node,
  depth,
  runId,
  openDirs,
  setOpenDirs,
  selectedFile,
  setSelectedFile,
  headingsByPath,
  spinning = EMPTY_SET,
}) {
  // A bucket ROOT that's still being produced shows a spinner — but only on
  // the black/base row (never the blue "(new)" twin). Root rel_paths carry no
  // slash; descendants never match `spinning`.
  const showSpinner = !node.is_new && spinning.has(node.rel_path);
  // Resolved-view contract: Rust mints each node's read address
  // (`source`), its unique expand/collapse key (`state_key`, a base
  // root and its "(new)" twin share rel_path), and the final display
  // `name` ("(new)" already folded in). The frontend renders them
  // verbatim — it no longer knows the stages/stages-new split exists.
  // `is_new` remains purely as the blue styling hint.
  const effSource = node.source || runId;
  const stateKey = node.state_key || node.rel_path;
  const nameClass = node.is_new ? "tree-name tree-new" : "tree-name";
  const label = node.name;
  const isOpen = openDirs.has(stateKey);
  // Selected leaf scrolls itself into view when it becomes selected — so a
  // wikilink/citation hop (after ancestorKeysForTarget expands its groups)
  // brings the record on-screen, making it clear WHERE it lives in the
  // tree. Hooks run unconditionally, before the dir early-return below.
  const isSelected =
    !node.is_dir &&
    selectedFile?.runId === effSource &&
    selectedFile?.relPath === node.rel_path;
  const selRef = useRef(null);
  useEffect(() => {
    if (isSelected && selRef.current) {
      selRef.current.scrollIntoView({ block: "nearest" });
    }
  }, [isSelected]);
  if (node.is_dir) {
    return (
      <li className="tree-node tree-dir">
        <div
          className="tree-row"
          style={{ paddingLeft: 8 + depth * 14 }}
          onClick={() => {
            setOpenDirs((prev) => {
              const next = new Set(prev);
              if (next.has(stateKey)) next.delete(stateKey);
              else next.add(stateKey);
              return next;
            });
          }}
        >
          <span className="tree-twirl">{isOpen ? "▾" : "▸"}</span>
          <span className={nameClass}>{label}</span>
          {showSpinner && (
            <span className="tree-spinner" title="Still processing" />
          )}
        </div>
        {isOpen && node.children.length > 0 && (
          <ul className="tree-children">
            {node.children.map((c) => (
              <TreeNode
                key={c.state_key || c.rel_path}
                node={c}
                depth={depth + 1}
                runId={runId}
                openDirs={openDirs}
                setOpenDirs={setOpenDirs}
                selectedFile={selectedFile}
                setSelectedFile={setSelectedFile}
                headingsByPath={headingsByPath}
                spinning={spinning}
              />
            ))}
          </ul>
        )}
      </li>
    );
  }
  const entries = headingsByPath?.[node.rel_path];
  const hasEntries = Array.isArray(entries) && entries.length > 0;
  // Toggling on the file row matches the dir-click pattern: re-clicking
  // the row collapses, just like a dir. We also toggle when entries
  // haven't loaded yet for the special insights/actions paths so the
  // expand state is set BEFORE the data lands — otherwise the user
  // would have to click twice to see entries on a fresh run-select.
  const isExpandable =
    hasEntries || EXPANDABLE_TREE_FILES.includes(node.rel_path);
  const toggleOpen = () => {
    setOpenDirs((prev) => {
      const next = new Set(prev);
      if (next.has(stateKey)) next.delete(stateKey);
      else next.add(stateKey);
      return next;
    });
  };
  return (
    <li
      ref={selRef}
      className={`tree-node tree-file ${isSelected ? "selected" : ""}`}
    >
      <div
        className="tree-row"
        style={{ paddingLeft: 8 + depth * 14 }}
        onClick={() => {
          // Selection follows the open state: expanding a row selects it
          // (shows its content), collapsing deselects it (clears the
          // content pane) — so clicking a selected/open record collapses
          // AND deselects it, parity with input files. A leaf (no
          // children) just toggles its own selection.
          // `highlight: false` — a tree browse is not a hop, so it never
          // flashes the transient highlight (only wikilink/citation hops do).
          const select = () =>
            setSelectedFile({
              runId: effSource, relPath: node.rel_path, highlight: false,
            });
          if (isExpandable) {
            const willOpen = !isOpen;
            toggleOpen();
            if (willOpen) select();
            else setSelectedFile(null);
          } else if (isSelected) {
            setSelectedFile(null);
          } else {
            select();
          }
        }}
      >
        {isExpandable ? (
          // No own handler — let the click bubble to the row so the caret
          // follows the SAME expand-select / collapse-deselect contract.
          <span className="tree-twirl">{isOpen ? "▾" : "▸"}</span>
        ) : (
          <span className="tree-bullet">·</span>
        )}
        <span className={nameClass}>{label}</span>
        {showSpinner && (
          <span className="tree-spinner" title="Still processing" />
        )}
        {typeof node.size_bytes === "number" && (
          <span className="tree-size">{formatSizeShort(node.size_bytes)}</span>
        )}
      </div>
      {hasEntries && isOpen && (
        <ul className="tree-children tree-file-entries">
          {entries.map((entry) => {
            const entrySelected =
              isSelected && (selectedFile?.anchor || "") === entry.anchor;
            return (
              <li
                key={entry.anchor}
                className={`tree-node tree-file-entry ${entrySelected ? "selected" : ""}`}
              >
                <div
                  className="tree-row"
                  style={{ paddingLeft: 8 + (depth + 1) * 14 }}
                  onClick={(e) => {
                    e.stopPropagation();
                    // Tree-driven anchor jumps skip the smooth-scroll
                    // animation AND the transient highlight: this is
                    // TOC-style navigation, not a wikilink hop, so a
                    // flash on every entry click would be noisy.
                    // Wikilinks keep the default smooth + highlight.
                    setSelectedFile({
                      runId: effSource,
                      relPath: node.rel_path,
                      anchor: entry.anchor,
                      scrollBehavior: "auto",
                      highlight: false,
                    });
                  }}
                  title={entry.label}
                >
                  {entry.num != null ? (
                    <span className="tree-num">{entry.num}</span>
                  ) : (
                    <span className="tree-bullet">·</span>
                  )}
                  <span className="tree-name">{entry.label}</span>
                </div>
              </li>
            );
          })}
        </ul>
      )}
    </li>
  );
}

// Match an evidence span's file_path against the currently-rendered
// 0-inputs/ file. The vault writer post-fixes `.md` and preserves the
// user's original filename; the pipeline's evidence often emits a
// generic canonical name (e.g. "input.txt", "input.md") that doesn't
// equal the on-disk vault filename. So the matching strategy is:
//
//   1. Exact match: evidence file_path === basename(relPath)
//   2. Stem match : evidence file_path === basename without trailing .md
//   3. Single-file fallback: when the run has exactly one file under
//      0-inputs/, every evidence span references THAT file regardless
//      of the canonical name the pipeline used.
function inputFileMatchesEvidence(relPath, evidenceFilePath, soleInputFile) {
  if (!evidenceFilePath) return false;
  const base = relPath.replace(/^0-inputs\//, "");
  if (evidenceFilePath === base) return true;
  const stem = base.replace(/\.md$/, "");
  if (evidenceFilePath === stem) return true;
  // Single-input fallback: if the rendered file IS the only file
  // under 0-inputs/, treat every span as belonging to it.
  if (soleInputFile && relPath === soleInputFile) return true;
  return false;
}

// Wrap content in <mark> elements at evidence-span byte offsets.
// Sweep-line algorithm: build a list of boundary events (open-N at
// offset, close-N at offset+length), sort, then walk the content
// linearly emitting plain spans + nested marks. Overlapping spans
// produce nested <mark> elements (CSS handles the visual stacking).
function wrapWithMarks(content, spans, onClickMark) {
  if (!spans.length) return [content];
  // Build (offset, kind, ord, span) tuples. `ord` enforces a stable
  // order when two events share an offset: closes before opens, so
  // a span that ends at the same position another starts doesn't
  // visually merge.
  const events = [];
  spans.forEach((s, idx) => {
    events.push({ offset: s.file_offset, kind: "open", ord: idx, span: s });
    events.push({ offset: s.file_offset + s.file_length, kind: "close", ord: idx, span: s });
  });
  events.sort((a, b) => {
    if (a.offset !== b.offset) return a.offset - b.offset;
    if (a.kind !== b.kind) return a.kind === "close" ? -1 : 1;
    return a.ord - b.ord;
  });
  const out = [];
  let cursor = 0;
  let openStack = [];
  let key = 0;
  const totalLen = content.length;
  // Track which `offset-<N>` anchor IDs we've already emitted so a
  // single span doesn't get an id on multiple flush segments — id
  // duplication is invalid HTML and querySelector("#offset-N") would
  // only return the first. The id goes on the FIRST mark that uses
  // a given span. Subsequent flushes for the same span omit it.
  const emittedAnchorIds = new Set();
  // Helper: emit a leaf text node at the deepest open mark, or as
  // raw text if nothing's open. The deepest mark is the one most
  // recently opened — owns the click target visually.
  const flush = (toOffset) => {
    if (toOffset <= cursor) return;
    const slice = content.slice(cursor, Math.min(toOffset, totalLen));
    if (!slice) {
      cursor = toOffset;
      return;
    }
    if (openStack.length === 0) {
      out.push(slice);
    } else {
      const deepest = openStack[openStack.length - 1];
      // Anchor IDs match the wikilink convention the pipeline emits
      // in 1-facts/<topic>.md → `#^offset-<file_offset>`. Pipeline
      // strips the leading `^` at parse time, so the id we emit is
      // `offset-<N>`. Bound to the first mark for a span so the
      // back-link from a fact lands at the START of the highlighted
      // region, not at whatever segment happens to be visible.
      const anchorId = `offset-${deepest.file_offset}`;
      const wantsAnchor = !emittedAnchorIds.has(anchorId);
      if (wantsAnchor) emittedAnchorIds.add(anchorId);
      if (deepest.cited) {
        // Chat chunk-citation passage: same `offset-<N>` anchor so the
        // existing scroll-to-anchor + transient-highlight effect lands
        // here, but it's a non-clickable highlight (no fact to route
        // to) — distinct class so it can be styled apart from the
        // fact-source marks.
        out.push(
          <mark
            key={`cm-${key++}`}
            id={wantsAnchor ? anchorId : undefined}
            className="cited-chunk"
            title="Cited in chat"
          >
            {slice}
          </mark>
        );
      } else {
        out.push(
          <mark
            key={`fm-${key++}`}
            id={wantsAnchor ? anchorId : undefined}
            className="fact-source"
            data-fact-id={deepest.id}
            data-topic={deepest.topic}
            title={deepest.summary || `${deepest.item_type} (${deepest.topic})`}
            onClick={(e) => {
              e.stopPropagation();
              onClickMark(deepest);
            }}
          >
            {slice}
          </mark>
        );
      }
    }
    cursor = toOffset;
  };
  for (const ev of events) {
    if (ev.offset > cursor) flush(ev.offset);
    if (ev.kind === "open") {
      openStack.push(ev.span);
    } else {
      // Close: pop the matching span (could be nested deeper than the
      // top in pathological cases; filter by id reference).
      const idx = openStack.lastIndexOf(ev.span);
      if (idx >= 0) openStack.splice(idx, 1);
    }
  }
  if (cursor < totalLen) flush(totalLen);
  return out;
}

function InputFileView({
  relPath, content, facts, onNavigateToFact, runId, soleInputFile,
  citedChunkOffset, citedChunkLen,
}) {
  // Collect every (fact, evidence-span) pair whose file_path resolves
  // to this input file. We carry the (id, topic, item_type, summary)
  // in each span object so the renderer can show a tooltip + route
  // the click without a second lookup. Plus, when the user arrived
  // here by clicking a chat CHUNK citation, a synthetic span for the
  // grounded passage so it gets the same `offset-<N>` anchor + the
  // transient-highlight the scroll-to-anchor effect already applies —
  // chunks have no fact-evidence mark at their offset on their own.
  const spans = useMemo(() => {
    const out = [];
    if (Array.isArray(facts)) {
      for (const fact of facts) {
        for (const ev of fact.evidence || []) {
          if (!inputFileMatchesEvidence(relPath, ev.file_path, soleInputFile)) continue;
          const start = Number(ev.file_offset) || 0;
          const len = Number(ev.file_length) || 0;
          if (len <= 0) continue;
          out.push({
            file_offset: start,
            file_length: len,
            id: fact.id,
            topic: fact.topic,
            item_type: fact.item_type,
            summary: fact.summary,
          });
        }
      }
    }
    const off = Number(citedChunkOffset);
    if (Number.isInteger(off) && off >= 0 && off < content.length) {
      const len = Number(citedChunkLen);
      let end;
      if (Number.isInteger(len) && len > 0) {
        // The embeddings run persisted the chunk's raw char length, so
        // highlight the WHOLE chunk span `[off, off + len)` — the
        // faithful, exact bound.
        end = Math.min(off + len, content.length);
      } else {
        // Fallback for embeddings that predate the persisted length
        // (old / cache-wiped runs): approximate to the end of the
        // paragraph (next blank line), capped so a file with no blank
        // lines doesn't highlight the whole document.
        const PASSAGE_MAX = 1200;
        end = content.indexOf("\n\n", off);
        if (end < 0) end = content.length;
        end = Math.min(end, off + PASSAGE_MAX, content.length);
      }
      out.push({
        file_offset: off,
        file_length: Math.max(1, end - off),
        cited: true,
      });
    }
    return out;
  }, [facts, relPath, soleInputFile, citedChunkOffset, citedChunkLen, content]);

  const onClickMark = useCallback(
    (span) => {
      if (!onNavigateToFact || !span?.topic || !span?.id) return;
      onNavigateToFact({
        runId,
        relPath: `1-facts/${span.topic}.md`,
        anchor: span.id,
      });
    },
    [onNavigateToFact, runId]
  );

  const wrapped = useMemo(
    () => wrapWithMarks(content, spans, onClickMark),
    [content, spans, onClickMark]
  );

  return (
    <pre className="md-raw input-source">
      {wrapped.length === 0 ? content : wrapped}
    </pre>
  );
}

function MarkdownPreview({
  selectedRun,
  selectedFile,
  content,
  error,
  inputsCount,
  runsCount,
  onAddFile,
  // Live inference mode — the empty state names where a first file
  // would actually be processed, rather than a generic privacy claim.
  mode = "local",
  onNavigate,
  onOpenUrl,
  canBack,
  canForward,
  onBack,
  onForward,
  runFacts,
  soleInputFile,
  refreshTick,
}) {
  // Search-in-pane state (cmd+f / ctrl+f). Visible textbox renders
  // above the content when `searchOpen` is true. Matches are
  // surfaced via the CSS Custom Highlights API (`::highlight()`)
  // rather than DOM-mutating wrappers, so the underlying React
  // tree (which has its own anchor IDs, mark elements, etc.) is
  // never touched.
  const [searchOpen, setSearchOpen] = useState(false);
  const [searchQuery, setSearchQuery] = useState("");
  const [searchMatches, setSearchMatches] = useState([]);
  const [searchIdx, setSearchIdx] = useState(0);
  const [searchCapped, setSearchCapped] = useState(false);
  const searchInputRef = useRef(null);

  // A vault SOURCE (set:/file:) has no `selectedRun`, so the run-scoped
  // `runFacts` prop is empty for it. Fetch the source's own facts here
  // so the document view's fact highlights work identically to a run.
  const browseSource = selectedFile?.runId || null;
  const isVaultSource =
    !!browseSource &&
    (browseSource.startsWith("set:") || browseSource.startsWith("file:") ||
     browseSource.startsWith("new:"));
  const [vaultFacts, setVaultFacts] = useState([]);
  const issueVaultFactsRead = useLiveResult(isVaultSource ? browseSource : null);
  useEffect(() => {
    if (!isVaultSource) {
      setVaultFacts([]);
      return undefined;
    }
    const live = issueVaultFactsRead();
    invokeRead("read_source_facts", { source: browseSource })
      .then((f) => {
        if (live()) setVaultFacts(Array.isArray(f) ? f : []);
      })
      .catch(() => {
        if (live()) setVaultFacts([]);
      });
    return undefined;
  }, [browseSource, isVaultSource, refreshTick, issueVaultFactsRead]);
  // A file: source is one file's records, so every evidence span in it
  // belongs to the document under view — use the viewed doc as the
  // sole-input fallback so spans match even when evidence file_path
  // uses a generic canonical name.
  const effectiveFacts = isVaultSource ? vaultFacts : runFacts || [];
  const effectiveSole = isVaultSource
    ? selectedFile?.relPath?.replace(/^0-inputs\//, "") || null
    : soleInputFile;

  // Scroll-to-anchor + transient highlight, split into two effects:
  //
  // (1) Navigate effect — fires on selectedFile-identity change.
  //     Entity files (`2-entities/<slug>.md`) and anchorless files
  //     scroll to top, no highlight. Anchored jumps land the target
  //     at ~1/3 of the viewport (heading high enough that the next
  //     ~2/3 of body copy is visible). `selectedFile.scrollBehavior`
  //     picks the animation (default "auto"/instant — smooth lands
  //     on stale composite in WKWebView, see nudgePaint); `.highlight = false`
  //     suppresses the fade (used for TOC-style tree clicks).
  //     A MutationObserver re-applies the scroll on every DOM
  //     mutation under scrollRef for a 3s safety window so siblings
  //     rendering after the first scroll keep the target anchored.
  //
  // (2) Retry effect — fires on each `refreshTick` bump (pipeline-
  //     progress-driven stage refresh). Only invokes the navigate
  //     effect's `apply()` while the anchor is still unresolved.
  //     Once `apply()` hits its target it nulls `pendingApplyRef`
  //     so subsequent `refreshTick` bumps become no-ops. Without
  //     this gating, every in-flight pipeline-progress burst would
  //     re-scroll the open file — entity files would snap to top,
  //     anchored files would re-snap to the anchor's 1/3 position —
  //     leaving the user unable to scroll past row 1 during a run
  //     (issue #344).
  const scrollRef = useRef(null);
  const pendingApplyRef = useRef(null);
  useEffect(() => {
    pendingApplyRef.current = null;
    if (!selectedFile) return;
    const isRawInput = /^0-inputs\//.test(selectedFile.relPath);
    if (isRawInput && !content) return; // input view waits on read_run_file
    const isEntityFile = /(?:^|\/)2-entities\//.test(selectedFile.relPath);
    const anchor = selectedFile.anchor;
    const root = scrollRef.current;
    if (!root) return;
    if (isEntityFile && selectedFile.highlight !== false) {
      // Entity highlight-then-fade with NO scroll. The entity view is a
      // single file-level page (no anchor), so it can't ride the
      // scroll-to-anchor path below — but landing on an entity should
      // give the same 2.8s transient ring a cited fact's heading gets,
      // for ANY deliberate hop here: a chat entity citation, a
      // fact→entity wikilink, an entity-relation link, etc. The gate is
      // the SAME rule the anchored fact highlight uses
      // (`highlight !== false`): wikilink / citation / cross-link hops
      // flash; tree- and TOC-style browsing sets `highlight: false`
      // (the run-tree file click + the tree anchor-entry click) so
      // plain browsing stays flash-free — matching how opening a facts
      // file from the tree doesn't flash while a fact wikilink does.
      //
      // EntityView fetches async so its content isn't in the DOM on the
      // first run; reuse the same MutationObserver + refreshTick retry
      // + 3s safety the anchored path uses, applying the ring (no
      // scrollTo) once the page lands. (During an in-progress run the
      // entity may briefly render as the "not yet resolved"
      // placeholder, which also carries the title heading, so the ring
      // still shows.)
      //
      // Target the entity TITLE heading, NOT the `.md-view` container.
      // `.transient-highlight`'s `margin-left:-8px` + `inset 4px 0 0`
      // ring is designed to bleed past indented markdown content; on
      // `.md-view` — the full-width flex child flush inside the
      // x-clipping `.md-scroll` — that negative bleed pushes the ring
      // under the container edge and it renders INVISIBLE (the exact
      // pathology the `.input-row.transient-highlight` override already
      // documents). The `.md-h1` sits inside the article's left
      // padding, so the ring clears it and shows. jsdom has no layout /
      // box-shadow / clipping, so this only reproduces in WebKit.
      let highlighted = false;
      const apply = () => {
        if (highlighted) return;
        const heading =
          root.querySelector(".md-view .md-h1") ||
          root.querySelector(".md-view");
        if (!heading) return;
        highlighted = true;
        heading.classList.remove("transient-highlight");
        // eslint-disable-next-line no-unused-expressions
        heading.offsetWidth; // force reflow to restart the animation
        heading.classList.add("transient-highlight");
        pendingApplyRef.current = null;
      };
      apply();
      pendingApplyRef.current = apply;
      let observer = null;
      if (typeof MutationObserver !== "undefined") {
        observer = new MutationObserver(() => apply());
        observer.observe(root, { childList: true, subtree: true });
      }
      const safety = setTimeout(() => {
        observer?.disconnect();
        observer = null;
        pendingApplyRef.current = null;
      }, 3000);
      return () => {
        observer?.disconnect();
        clearTimeout(safety);
        pendingApplyRef.current = null;
      };
    }
    if (!anchor || isEntityFile) {
      const raf = requestAnimationFrame(() => {
        root.scrollTop = 0;
      });
      return () => cancelAnimationFrame(raf);
    }
    // Default to instant: WKWebView's smooth-scroll animation runs
    // ~300ms behind the React commit and lands the user on a stale
    // composite when the giant FactsView mutation arrives in the same
    // frame — see the nudgePaint comment below. Callers can still pass
    // an explicit `scrollBehavior` if they want the animation back.
    const requestedBehavior = selectedFile.scrollBehavior || "auto";
    const shouldHighlight = selectedFile.highlight !== false;
    const computeTarget = (el) => {
      const elRect = el.getBoundingClientRect();
      const rootRect = root.getBoundingClientRect();
      const elTopInRoot = elRect.top - rootRect.top + root.scrollTop;
      return Math.max(0, elTopInRoot - root.clientHeight / 3);
    };
    // WKWebView leaves the scroll container's compositor layer stale
    // after the huge DOM mutation that lands when async FactsView data
    // (and the matching jump-to-anchor scroll) arrives in one frame —
    // DOM, layout, and hit-testing all update (links are clickable,
    // cursor shape changes) but pixels don't repaint until any pointer
    // event reaches the WebView. User perceives the post-load viewport
    // as blank until they scroll or hover.
    //
    // The fix has two parts:
    //   1) First-hit uses `auto` (instant), not `smooth` — the smooth
    //      animation runs ~300ms behind the React commit, painting the
    //      pre-commit viewport into the layer and leaving the post-
    //      commit layer stale.
    //   2) After every scrollTo, toggle will-change:transform on root
    //      itself for one frame. Sticky positioning is position-based
    //      and unaffected by transform-related layer hints, so this
    //      doesn't break .md-pane-header pinning. The toggle forces a
    //      fresh composite of the scroll container's painted pixels,
    //      which is what a real user scroll would naturally trigger.
    const nudgePaint = () => {
      root.style.willChange = "transform";
      requestAnimationFrame(() => {
        root.style.willChange = "";
      });
    };
    let firstHit = false;
    let lastTarget = -1;
    const apply = () => {
      const quoted = `"${anchor.replace(/"/g, '\\"')}"`;
      // A fact, pattern, insight or action citation's anchor is the
      // item's id, on its row.
      const el = root.querySelector(`[id=${quoted}]`)
        || root.querySelector(`[data-item-id=${quoted}]`);
      if (!el) return;
      const target = computeTarget(el);
      if (!firstHit) {
        firstHit = true;
        root.scrollTo({ top: target, behavior: requestedBehavior });
        nudgePaint();
        if (shouldHighlight) {
          // Highlight the WHOLE section (heading + body) when the
          // anchor points at a section heading; otherwise the bare
          // paragraph.
          let highlightTarget = el;
          const sectionAncestor = el.closest(".md-section");
          if (sectionAncestor) {
            const sectionHeading = sectionAncestor.querySelector(
              ":scope > .md-section-heading",
            );
            if (sectionHeading && sectionHeading.id === anchor) {
              highlightTarget = sectionAncestor;
            }
          }
          highlightTarget.classList.remove("transient-highlight");
          // eslint-disable-next-line no-unused-expressions
          highlightTarget.offsetWidth;
          highlightTarget.classList.add("transient-highlight");
        }
        lastTarget = target;
        // Anchor resolved — retry effect short-circuits from here on.
        // MutationObserver still re-aligns within its 3s window for
        // siblings growing under the user.
        pendingApplyRef.current = null;
        return;
      }
      // Re-aligns after the first hit: only if the target moved more
      // than a px (avoid pointless calls). Always instant — competing
      // smooth animations would visibly fight each other; the first
      // smooth scroll has already played.
      if (Math.abs(target - lastTarget) < 2) return;
      root.scrollTo({ top: target, behavior: "auto" });
      nudgePaint();
      lastTarget = target;
    };
    apply();
    // Expose to the retry effect so refreshTick bumps can keep trying
    // until the anchor lands in the DOM. apply() nulls the ref itself
    // on firstHit, capping retries.
    pendingApplyRef.current = apply;
    let observer = null;
    if (typeof MutationObserver !== "undefined") {
      observer = new MutationObserver(() => apply());
      observer.observe(root, { childList: true, subtree: true });
    }
    const safety = setTimeout(() => {
      observer?.disconnect();
      observer = null;
      pendingApplyRef.current = null;
    }, 3000);
    return () => {
      observer?.disconnect();
      clearTimeout(safety);
      pendingApplyRef.current = null;
    };
  }, [
    content,
    selectedFile?.relPath,
    selectedFile?.anchor,
    selectedFile?.runId,
    selectedFile?.navRequest,
  ]);
  useEffect(() => {
    pendingApplyRef.current?.();
  }, [refreshTick]);

  // Cmd+F / Ctrl+F to open the search bar. Esc closes. Listener is
  // mounted on the window but only fires when this pane is the
  // user's intent — we accept the small global-hotkey footprint
  // since the markdown pane is the only place text-search makes
  // sense.
  useEffect(() => {
    function onKey(e) {
      const isFind = (e.metaKey || e.ctrlKey) && e.key === "f";
      if (isFind) {
        if (!selectedFile) return;
        e.preventDefault();
        setSearchOpen(true);
        // Defer the focus to next tick so the input has mounted.
        requestAnimationFrame(() => searchInputRef.current?.select());
        return;
      }
      if (e.key === "Escape" && searchOpen) {
        setSearchOpen(false);
      }
    }
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [selectedFile, searchOpen]);

  // Recompute match Ranges whenever the (debounced) query, content,
  // or open state changes. Walking strategy: collect every text node
  // under scrollRef into a single concatenated string with a
  // (start, end) index per node. Run the regex once on the concat,
  // then map each match back to a Range that may span multiple
  // adjacent text nodes — necessary because the input view splits
  // text into many fragments interleaved with fact-source <mark>
  // children, and a per-node regex would miss queries that straddle
  // a mark boundary (e.g. "DISAPPOINTED" with "DIS" outside and
  // "APPOINTED" inside a mark would silently disappear).
  const debouncedQuery = useDebouncedValue(
    searchOpen ? searchQuery : "",
    150,
  );
  useEffect(() => {
    if (!searchOpen || !debouncedQuery || !scrollRef.current) {
      setSearchMatches([]);
      setSearchIdx(0);
      setSearchCapped(false);
      if (typeof CSS !== "undefined" && CSS.highlights) {
        CSS.highlights.delete("md-search");
        CSS.highlights.delete("md-search-current");
      }
      return;
    }
    const root = scrollRef.current;
    const escaped = debouncedQuery.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    const re = new RegExp(escaped, "gi");
    const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT, {
      acceptNode: (n) => {
        // Skip text inside the search bar itself + inside the
        // top header chrome so a query that matches a button label
        // doesn't surface as a match.
        let parent = n.parentNode;
        while (parent) {
          if (parent.classList?.contains("md-pane-header")) return NodeFilter.FILTER_REJECT;
          if (parent.classList?.contains("md-search-bar")) return NodeFilter.FILTER_REJECT;
          parent = parent.parentNode;
        }
        return NodeFilter.FILTER_ACCEPT;
      },
    });
    // Collect nodes + concat. We don't walk-and-match in one pass
    // because we need stable indices into the concatenated string.
    const segments = [];
    let concat = "";
    let node;
    while ((node = walker.nextNode())) {
      const start = concat.length;
      const text = node.textContent;
      concat += text;
      segments.push({ node, start, end: start + text.length });
    }
    const ranges = [];
    // Two cursors thread monotonically across the segments array as
    // the regex iterator walks the concat. Both `m.index` and
    // `m.index + m[0].length` are non-decreasing across iterations
    // (regex /g over non-empty matches), so the cursors only ever
    // advance — making the per-match locator amortized O(1).
    let startCursor = 0;
    let endCursor = 0;
    let capped = false;
    let m;
    while ((m = re.exec(concat)) !== null) {
      if (m[0].length === 0) {
        re.lastIndex += 1;
        continue;
      }
      if (ranges.length >= MAX_SEARCH_MATCHES) {
        capped = true;
        break;
      }
      const startAbs = m.index;
      const endAbs = m.index + m[0].length;
      const startSeg = findSegmentForward(segments, startAbs, startCursor);
      if (startSeg < 0) break;
      startCursor = startSeg;
      if (endCursor < startSeg) endCursor = startSeg;
      // End offset is exclusive; the segment that contains it is the
      // one whose end is strictly greater than endAbs. Walk forward
      // from endCursor (which is at least startSeg).
      while (endCursor < segments.length - 1 && segments[endCursor].end < endAbs) {
        endCursor += 1;
      }
      try {
        const range = document.createRange();
        range.setStart(segments[startSeg].node, startAbs - segments[startSeg].start);
        range.setEnd(segments[endCursor].node, endAbs - segments[endCursor].start);
        ranges.push(range);
      } catch {
        // Range construction can throw on detached nodes between
        // walk + use; skip the offender and keep going.
      }
    }
    setSearchMatches(ranges);
    setSearchIdx(0);
    setSearchCapped(capped);
  }, [searchOpen, debouncedQuery, content, selectedFile?.relPath]);

  // Paint matches via CSS Custom Highlights API. The all-set excludes
  // the active range (rather than including it and relying on
  // `Highlight.priority`) so the active colour swap doesn't depend on
  // whether the underlying engine implements priority — earlier
  // WKWebView versions do not, and a wrong colour on the active match
  // destroys the Up/Down feedback. Rebuild on every (matches, idx)
  // change; at MAX_SEARCH_MATCHES the rebuild is a few ms, invisible
  // next to the regex/locator path.
  useEffect(() => {
    if (typeof CSS === "undefined" || !CSS.highlights) return;
    if (!searchMatches.length) {
      CSS.highlights.delete("md-search");
      CSS.highlights.delete("md-search-current");
      return;
    }
    // Constructor's varargs form `new Highlight(...ranges)` would spread
    // up to MAX_SEARCH_MATCHES arguments and trip engine arg-list limits;
    // build empty and add ranges in a loop.
    const all = new Highlight();
    for (let i = 0; i < searchMatches.length; i++) {
      if (i !== searchIdx) all.add(searchMatches[i]);
    }
    CSS.highlights.set("md-search", all);

    const current = searchMatches[searchIdx];
    if (!current) {
      CSS.highlights.delete("md-search-current");
      return;
    }
    CSS.highlights.set("md-search-current", new Highlight(current));
    // Centre the Range itself in the scroll container, not its parent.
    // `parent.scrollIntoView({block:"center"})` centres a paragraph-
    // sized element, which on long paragraphs can leave the actual
    // match offscreen at the top or bottom edge of the now-centred
    // parent. Manual `scrollBy(delta)` against the Range's own rect
    // always lands the match at viewport centre.
    try {
      const rect = current.getBoundingClientRect();
      const container = scrollRef.current;
      if (container && rect.height > 0) {
        const cRect = container.getBoundingClientRect();
        const target = rect.top + rect.height / 2 - cRect.top - cRect.height / 2;
        if (Math.abs(target) > 1) {
          container.scrollBy({ top: target, behavior: "auto" });
        }
      }
    } catch {
      // getBoundingClientRect can throw on detached ranges; bail.
    }
  }, [searchMatches, searchIdx]);

  // Clean up CSS highlights when the pane unmounts or the file
  // changes so stale highlights don't bleed across navigations.
  useEffect(() => {
    return () => {
      if (typeof CSS !== "undefined" && CSS.highlights) {
        CSS.highlights.delete("md-search");
        CSS.highlights.delete("md-search-current");
      }
    };
  }, []);

  const cycleMatch = useCallback((dir) => {
    setSearchIdx((prev) => {
      if (!searchMatches.length) return 0;
      const next = (prev + dir + searchMatches.length) % searchMatches.length;
      return next;
    });
  }, [searchMatches]);

  // Browser-style nav buttons. Always rendered when a file is open
  // so users have a consistent control surface; disabled at history
  // boundaries.
  const navHeader = selectedFile ? (
    <div className="md-pane-header">
      <div className="md-nav">
        <button
          type="button"
          className="md-nav-btn"
          disabled={!canBack}
          onClick={onBack}
          title="Back"
          aria-label="Back"
        >
          ‹
        </button>
        <button
          type="button"
          className="md-nav-btn"
          disabled={!canForward}
          onClick={onForward}
          title="Forward"
          aria-label="Forward"
        >
          ›
        </button>
      </div>
      <span className="pane-title">{displayFileId(displayBasename(selectedFile.relPath))}</span>
      {searchOpen && (
        <div className="md-search-bar">
          <input
            ref={searchInputRef}
            type="text"
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter") {
                e.preventDefault();
                cycleMatch(e.shiftKey ? -1 : 1);
              } else if (e.key === "Escape") {
                e.preventDefault();
                setSearchOpen(false);
              }
            }}
            placeholder="Search…"
            aria-label="Find in document"
          />
          <span
            className="md-search-count"
            title={searchCapped ? `Showing first ${MAX_SEARCH_MATCHES} matches; refine the query to narrow.` : undefined}
          >
            {searchMatches.length === 0
              ? searchQuery
                ? "0/0"
                : ""
              : `${searchIdx + 1}/${searchMatches.length}${searchCapped ? "+" : ""}`}
          </span>
          <button
            type="button"
            className="md-search-btn"
            disabled={searchMatches.length === 0}
            // mousedown's default action is to move focus to the button;
            // suppressing it keeps the search input focused so Enter /
            // Shift+Enter still chain after a click.
            onMouseDown={(e) => e.preventDefault()}
            onClick={() => cycleMatch(-1)}
            title="Previous match (Shift+Enter)"
            aria-label="Previous match"
          >
            ▲
          </button>
          <button
            type="button"
            className="md-search-btn"
            disabled={searchMatches.length === 0}
            onMouseDown={(e) => e.preventDefault()}
            onClick={() => cycleMatch(1)}
            title="Next match (Enter)"
            aria-label="Next match"
          >
            ▼
          </button>
          <button
            type="button"
            className="md-search-btn md-search-btn-close"
            onClick={() => setSearchOpen(false)}
            title="Close (Esc)"
            aria-label="Close search"
          >
            ✕
          </button>
        </div>
      )}
    </div>
  ) : null;
  if (selectedFile && error) {
    // A document is "0-inputs/<its name>.md". A chat citation whose
    // document is gone (its file removed or reloaded from another, or a
    // year an export no longer has) says so plainly: chat can cite what is
    // loaded now. Anything else stays an error, the name given once.
    const doc = /^0-inputs\/(?:.*\/)?([^/]+)\.md$/.exec(selectedFile.relPath || "");
    const missing = doc && /^file not available: /.test(error);
    const gone = missing && selectedFile.citation;
    return (
      <div className="md-scroll" ref={scrollRef}>
        {navHeader}
        <div className="md-empty">
          {gone ? (
            <p className="md-file-gone">
              The text this cites, from “{doc[1]}”, is no longer in the
              vault. Ask again in chat for citations from what is loaded now.
            </p>
          ) : (
            <p className="error-text">
              Couldn't read file: {missing ? `file not available: ${doc[1]}` : error}
            </p>
          )}
        </div>
      </div>
    );
  }
  if (selectedFile) {
    const rel = selectedFile.relPath;
    const isRawInput = /^0-inputs\//.test(rel);
    const factTopic = rel.match(/^1-facts\/(.+)\.md$/)?.[1] || null;
    const entityId = rel.match(/^2-entities\/(.+)\.md$/)?.[1] || null;
    const patternTopic = rel.match(/^3-patterns\/(.+)\.md$/)?.[1] || null;
    const isInsights = rel === INSIGHTS_FILE;
    const isActions = rel === ACTIONS_FILE;

    let body = null;
    if (isRawInput) {
      // Raw input view depends on read_run_file content; wait on it.
      if (!content) {
        return (
          <div className="md-scroll" ref={scrollRef}>
            {navHeader}
          </div>
        );
      }
      body = (
        <InputFileView
          relPath={rel}
          content={content}
          facts={effectiveFacts}
          onNavigateToFact={onNavigate}
          runId={selectedFile.runId}
          soleInputFile={effectiveSole}
          citedChunkOffset={selectedFile.chunkOffset}
          citedChunkLen={selectedFile.chunkLen}
        />
      );
    } else if (factTopic) {
      body = (
        <FactsView
          runId={selectedFile.runId}
          topic={factTopic}
          refreshTick={refreshTick}
          onNavigate={onNavigate}
        />
      );
    } else if (entityId) {
      body = (
        <EntityView
          runId={selectedFile.runId}
          entityId={entityId}
          refreshTick={refreshTick}
          onNavigate={onNavigate}
        />
      );
    } else if (patternTopic) {
      body = (
        <PatternsView
          runId={selectedFile.runId}
          topic={patternTopic}
          refreshTick={refreshTick}
          onNavigate={onNavigate}
        />
      );
    } else if (isInsights) {
      body = (
        <InsightsView
          runId={selectedFile.runId}
          refreshTick={refreshTick}
          onNavigate={onNavigate}
        />
      );
    } else if (isActions) {
      body = (
        <ActionsView
          runId={selectedFile.runId}
          refreshTick={refreshTick}
          onNavigate={onNavigate}
        />
      );
    } else if (content) {
      // Unknown path with raw text content (only `0-inputs/*` reaches
      // here today, and that's caught by the InputFileView branch
      // above). Show the raw payload so the user isn't left staring at
      // an empty pane.
      body = <pre className="md-raw">{content}</pre>;
    } else {
      body = (
        <div className="md-empty">
          <p>No view registered for {rel}.</p>
        </div>
      );
    }

    return (
      <div className="md-scroll" ref={scrollRef}>
        {navHeader}
        {body}
      </div>
    );
  }
  if (selectedRun) {
    return (
      <div className="md-empty">
        <p>Pick a file from the run tree to preview.</p>
      </div>
    );
  }
  if (runsCount === 0 && inputsCount === 0) {
    // First-file expectation-setting. The CTA alone told the
    // user what to DO but nothing about what works, where their file is
    // processed, or how long before it's useful — three unknowns a
    // cold-start user has to discover by trying. Each line answers one,
    // and each is sourced rather than asserted: the formats + cap come
    // from validateInputs (the same whitelist that would reject the
    // drop), the privacy line from the live mode, and the timing line
    // states the real two-stage shape (fast = searchable in seconds,
    // full = extraction afterwards) instead of a single vague wait.
    return (
      <div className="md-empty" data-testid="vault-empty-state">
        <h3>Your vault is empty.</h3>
        <p>
          Drag files or folders here (or use the button below) to add them —
          they're ingested automatically and their extracted data appears here.
        </p>
        <ul className="vault-empty-expectations">
          <li data-testid="vault-empty-formats">
            <strong>What works:</strong>{" "}
            {ACCEPTED_FAMILIES.join(", ")} — up to {MAX_FILE_SIZE_TEXT} each.
          </li>
          <li data-testid="vault-empty-privacy">
            <strong>Where it's processed:</strong>{" "}
            {mode === "tee"
              ? "in Private Cloud — the file's text and images are sent over an encrypted connection to an attested secure enclave (Tinfoil) to be processed. Your vault is stored on this Mac."
              : "on this Mac, in Local mode — nothing leaves your machine."}
          </li>
          <li data-testid="vault-empty-timing">
            <strong>How long:</strong> a short file is searchable in chat within
            seconds. Extracting facts, entities and patterns keeps running after
            that, and the vault fills in as it goes.
          </li>
        </ul>
        <button
          type="button"
          className="vault-empty-add-btn"
          onClick={onAddFile}
        >
          Add Files or Folders
        </button>
      </div>
    );
  }
  return (
    <div className="md-empty">
      <p>Navigate the vault items on the left</p>
      <p>or</p>
      <p>drag files or folders here to add them to the vault</p>
      <button
        type="button"
        className="vault-empty-add-btn"
        onClick={onAddFile}
      >
        Add Files or Folders
      </button>
    </div>
  );
}

function AttestationIndicator({ attestation, checking, onClick }) {
  // De-emphasized status light (not a hero badge): the NAME is always
  // "Attestations"; a lock icon + subtle color convey state, and the
  // tooltip carries the detail. Attestation is non-blocking — this only
  // surfaces the last check, it gates nothing.
  let icon;
  let className = "att-indicator";
  let label;
  const text = "Attestations";
  if (checking || attestation === null) {
    icon = "⏳";
    className += " att-checking";
    label = "Verifying attestations…";
  } else if (attestation.ok) {
    icon = "🔒";
    className += " att-ok";
    label = "Attestations verified — click for details";
  } else if (attestation.transient) {
    icon = "⏳";
    className += " att-checking";
    label = "Verifying attestations… (temporary hiccup, retrying)";
  } else {
    icon = "🔓";
    className += " att-fail";
    label = `Attestation failed — click for details: ${attestation.error || "unknown"}`;
  }
  return (
    <button
      type="button"
      className={className}
      onClick={onClick}
      title={label}
      aria-label={label}
    >
      <span className="att-icon">{icon}</span>
      <span className="att-text">{text}</span>
    </button>
  );
}

function AttestationModal({ attestation, checking, onRecheck, onClose }) {
  // ``checking`` from caller drives the spinner without unmounting the
  // previous result's chain — preserves modal size during a Recheck.
  // ``attestation === null`` only happens before the first verify
  // resolves; treat that as checking too.
  const isChecking = checking || attestation === null;
  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div
        className="modal attestation-modal"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="modal-header">
          <h2>Attestations</h2>
          <button
            type="button"
            className="modal-close"
            onClick={onClose}
            aria-label="Close"
          >
            ✕
          </button>
        </div>
        <p className="field-hint">
          Verifies that the Private Cloud backend is running unmodified inside
          a Trusted Execution Environment. Probed automatically on launch.
        </p>
        <AttestationPanel
          status={attestation}
          checking={isChecking}
          onRecheck={onRecheck}
        />
        <div className="modal-actions">
          <button type="button" className="btn-primary" onClick={onClose}>
            Close
          </button>
        </div>
      </div>
    </div>
  );
}

/**
 * Single source of truth for the run-row chip's percentage.
 *
 * DO NOT inline this formula at the call site, and DO NOT source pct
 * from anywhere other than the tick's `done / total`. The bar fill
 * and the chip text both render this one value, so they can't drift
 * apart (when the bar read python's `bar_position` while the chip read
 * rust's leaf count, it shipped "50% completed (22 / 42 calls)").
 *
 * Inputs:
 *   status    run.status — "completed" forces 100.
 *   stage     run.progress.stage — "done" also forces 100 (the runner
 *             emits this on natural completion before the status flips).
 *   fraction  the tick's done / total, or null before the first tick.
 *
 * Output: integer in [0, 100]. Capped at 99 mid-run so the bar can't
 * read 100% before the runner declares done. Returns 0 when fraction
 * is null (pre-tick window before the first progress_tick lands).
 */
export function progressChipPct({ status, stage, fraction }) {
  if (status === "completed" || stage === "done") return 100;
  if (fraction == null) return 0;
  return Math.min(99, Math.round(fraction * 100));
}

// The live progress of one running or paused job: stage, bar, task counts,
// elapsed and ETA. The jobs list's row renders it whole. The vault tree
// renders the same component `compact` (the bar, then elapsed + ETA) under a
// loading file and under Extracted data while consolidation runs, so the two
// surfaces share one bar, one percent and one set of formatters. It reads the
// 1Hz clock itself, so a tick re-renders the bars and nothing around them.
export function RunProgress({ run, reducedMotion, compact = false }) {
  // Live-ticking elapsed comes from the shared 1Hz clock, subscribed
  // only while this bar genuinely needs it — a running run without a
  // backend duration_ms yet (the pre-cycle_start window; see
  // liveElapsedMs). Any other bar reads a frozen snapshot, so it neither
  // re-renders each second nor keeps the interval alive.
  // The clock also runs while a time remaining is counting down, and stops
  // once it has run out: the label then holds until the next tick.
  const nowMs = useNowMs(
    run.status === "running" &&
      (!Number.isFinite(run.duration_ms) || liveEtaSeconds(run, Date.now()) > 0),
  );
  const done = run.progress?.completed || 0;
  const finished = run.status === "completed" || run.progress?.stage === "done";
  // `done` and `total` come from one tracker snapshot, which keeps
  // done < total while any stage is in flight. Older runs (numerator
  // from the leaf count) can still show done >= total; an unfinished
  // run then reads one call short of done — the estimate grows to
  // hold the work rather than the count being clipped to it.
  const rawTotal = run.progress?.total || 0;
  const total =
    rawTotal > 0 && !finished ? Math.max(rawTotal, done + 1) : rawTotal;
  const retries = run.progress?.retries || 0;
  const elapsedLabel = fmtElapsed(liveElapsedMs(run, nowMs));
  // ───────────────────────────────────────────────────────────────────
  // INVARIANTS — DO NOT BREAK
  // ───────────────────────────────────────────────────────────────────
  // The chip renders `${pct}% completed (${done} / ${total} estimated
  // tasks[, +${retries} retries])` and the bar fill is `${pct}%`.
  //
  //   1. ONE pct: `progressChipPct` is the single source for both the
  //      bar width and the chip text. Don't inline a divide, don't read
  //      pct from another field.
  //   2. Honest counts: the chip's `done / total` are the tick's own
  //      numbers (one tracker snapshot), never clipped to each other.
  //   3. Never done early: while running pct < 100 and done < total.
  //   4. pct === round(done / total * 100) of the same tick's counts.
  //      When the estimate's total grows, the bar steps back with it.
  //
  // App.test.jsx parses the rendered chip and checks all four.
  // ───────────────────────────────────────────────────────────────────
  const fraction = total > 0 && !finished ? done / total : null;
  const pct = progressChipPct({
    status: run.status,
    stage: run.progress?.stage,
    fraction,
  });
  const stageLabel =
    STAGE_LABELS[run.progress?.stage] || run.progress?.stage || "";
  const etaSeconds = liveEtaSeconds(run, nowMs || Date.now());
  const etaLabel =
    run.status === "running" && etaSeconds !== null && etaSeconds <= 0
      ? ETA_PAST_LABEL
      : formatEta(etaSeconds);

  return (
    <div className="run-progress">
      {/* Issue #161 layout: stage on its own line, progress bar,
          then two stacked detail lines (counts on top, elapsed +
          ETA below). The previous one-line "stage · pct · elapsed
          · ETA" jammed too much into a narrow sidebar. */}
      {!compact && <div className="progress-stage">{stageLabel}</div>}
      <div className="progress-track">
        <div
          className={`progress-fill progress-fill-${run.status} mode-${
            run.mode || "local"
          }${run.status === "running" && !reducedMotion ? " is-running" : ""}`}
          style={{ width: `${pct}%` }}
        />
      </div>
      <div className="progress-detail">
        {!compact && (
          <span
            className="progress-counts"
            title={
              retries > 0
                ? `${retries} retry call${retries === 1 ? "" : "s"} ` +
                  `not counted toward leaves (load backoff, halve ` +
                  `cascade intermediates, sample iterations, ` +
                  `reasoning-off retries). The X / Y count is productive ` +
                  `leaves on both sides.`
                : undefined
            }
          >
            {pct}% completed
            {total > 0 ? ` (${done} / ${total} estimated tasks` : ""}
            {total > 0 && retries > 0 ? `, +${retries} retries` : ""}
            {total > 0 ? ")" : ""}
          </span>
        )}
        {(elapsedLabel || etaLabel) && (
          <span className="progress-elapsed">
            {elapsedLabel ? `Elapsed ${elapsedLabel}` : ""}
            {elapsedLabel && etaLabel ? " " : ""}
            {etaLabel ? `(${etaLabel})` : ""}
          </span>
        )}
      </div>
    </div>
  );
}

function RunRow({
  run,
  alias,
  selected,
  current,
  isPausing,
  isResuming,
  reducedMotion,
  onSelect,
  onPause,
  onResume,
  onCancel,
  onDelete,
}) {
  // Live-ticking elapsed comes from the shared 1Hz clock, subscribed
  // only while this row genuinely needs it — a running run without a
  // backend duration_ms yet (the pre-cycle_start window; see
  // liveElapsedMs). Any other row reads a frozen snapshot, so it neither
  // re-renders each second nor keeps the interval alive.
  const nowMs = useNowMs(
    run.status === "running" && !Number.isFinite(run.duration_ms),
  );
  const retries = run.progress?.retries || 0;
  const elapsedLabel = fmtElapsed(liveElapsedMs(run, nowMs));
  const statusLabel = STATUS_LABELS[run.status] || run.status || "";

  return (
    <li
      data-run-id={run.run_id}
      className={`run-row status-${run.status || "unknown"} mode-${
        run.mode || "local"
      } ${selected ? "selected" : ""} ${current ? "current" : ""}`}
      onClick={(e) => onSelect(e)}
    >
      {/* Two-line entry (human layout, shared with the chat picker):
          line 1 = creation date (left) + the immutable #<4-letter id>
          pinned top-right, ALWAYS shown; line 2 = the renameable name /
          alias, secondary. The perma-id is primary and survives rename
          (rename only edits the alias on line 2); the dir-name-suffix
          fallback (Rust read path) guarantees short_id is populated. */}
      <div className="run-header">
        <div className="run-id-line">
          <span className="run-date">{formatDate(run.created_at)}</span>
          {run.short_id && (
            <span
              className="run-short-id"
              title="Run ID — quote these 4 letters to find this run in logs / vault"
            >
              #{run.short_id}
            </span>
          )}
        </div>
        <span
          className="run-title"
          title={(run.inputs || []).join("\n")}
        >
          {alias || run.title || runTitle(run)}
        </span>
      </div>
      <div className="run-meta">
        {/* Per-row job-type badge (#1064): the left panel lists every job
            kind, so each row says what it is — Pipeline / Chat / Attestation
            / Local Cache Warmup. */}
        <span className={`job-type-badge job-kind-${run.job_kind || "pipeline"}`}>
          {run.job_label || "Pipeline"}
        </span>
        <span
          className={`status-badge status-${
            isPausing ? "pausing" : isResuming ? "resuming" : run.status || "unknown"
          } mode-${run.mode || "local"}`}
        >
          {isPausing ? "Pausing…" : isResuming ? "Resuming…" : statusLabel}
        </span>
        {/* The "running" time sits next to the status badge. It reuses
            the SAME live-elapsed value RunProgress renders under the bar
            (fmtElapsed(liveElapsedMs(run, nowMs)) on the one shared
            clock) — one clock, not two. Running ==
            elapsed by construction, ticking on the same 1Hz wallclock,
            hour-rolled "Hh Mm Ss" (issue #586). Finished runs fall back
            to duration_ms through liveElapsedMs; null → "—". */}
        <span className="run-dur">{elapsedLabel || "—"}</span>
        <span className="run-count" title="files — calls in flight (running) or productive leaves (done); +N retries surfaces the retry storm">
          {`${run.input_count || 0} file${run.input_count === 1 ? "" : "s"}`}
          {run.status === "running" || run.status === "paused"
            ? ` — ${run.progress?.in_flight_calls || 0} call${
                (run.progress?.in_flight_calls || 0) === 1 ? "" : "s"
              } in progress`
            : run.progress?.completed > 0
              ? ` — ${run.progress.completed} call${
                  run.progress.completed === 1 ? "" : "s"
                }${retries > 0 ? ` (+${retries} retries)` : ""}`
              : ""}
        </span>
      </div>
      {(run.provider || run.model || run.mode) && (
        <div className="run-meta run-engine-row">
          <span
            className="run-engine"
            title={`mode=${run.mode || "?"}\nprovider=${run.provider || "?"}\nmodel=${run.model || "?"}`}
          >
            {MODE_META[run.mode]?.label || run.mode || ""}
            {/* Issue #161: drop the ` / <modelDisplay>` segment from
                the run-row card. Per-stage routing (and the model
                name for single-model runs) is the source-of-truth in
                the Details modal + RunDetails routing snapshot, so
                showing it here too is redundant churn. The `TEE`
                marker that used to ride on the model now rides on
                the provider, gated on tee-mode. */}
            {run.provider
              ? ` (${providerDisplayName(run.provider)}${run.mode === "tee" ? " TEE" : ""})`
              : ""}
          </span>
          {(() => {
            const stages = reasoningStages(run);
            if (stages.length === 0) return null;
            return (
              <span
                className="run-reasoning-badge"
                title={`Reasoning enabled on: ${stages.join(", ")}`}
              >
                🧠
              </span>
            );
          })()}
        </div>
      )}
      {(run.status === "running" || run.status === "paused") && (
        <RunProgress run={run} reducedMotion={reducedMotion} />
      )}
      {run.error && (
        <div
          className={
            run.status === "cancelled" || run.status === "paused"
              ? "run-note"
              : "run-error"
          }
          title={String(run.error).split("\n")[0].slice(0, 200)}
        >
          {String(run.error).split("\n")[0]}
        </div>
      )}
      {run.job_kind === "attestation" && !run.error && (
        <div
          className={run.status === "failed" ? "run-error" : "run-note"}
          title={
            run.status === "completed"
              ? "TEE enclave attestation verified — every backend the config routes to was proven."
              : undefined
          }
        >
          {run.status === "completed"
            ? "✓ Attestation verified"
            : run.status === "failed"
              ? "✗ Attestation failed"
              : `Attestation ${run.status}`}
        </div>
      )}
      {(run.warnings?.cap_hits > 0
        || run.warnings?.empty_responses > 0
        || run.warnings?.interrupted > 0
        || run.warnings?.input_overflows > 0
        || run.warnings?.timeouts > 0
        || run.warnings?.parse_errors > 0
        || run.warnings?.sampled > 0
        || run.warnings?.failed > 0
        || run.warnings?.not_embedded > 0) && (() => {
        // Counts only the ⚠-firing leaves: actual failures +
        // input_overflow + sampled (sizing retry that dropped
        // inputs). `success_empty` and `success_reasoning_off`
        // are caveat-yellow but DATA-COMPLETE — they don't fire
        // the ⚠ icon and don't count toward the run badge.
        // `not_embedded` counts records, not calls: content the run
        // could not put in the search index.
        const cap = run.warnings.cap_hits || 0;
        const empty = run.warnings.empty_responses || 0;
        const intr = run.warnings.interrupted || 0;
        const over = run.warnings.input_overflows || 0;
        const tout = run.warnings.timeouts || 0;
        const perr = run.warnings.parse_errors || 0;
        const samp = run.warnings.sampled || 0;
        const failed = run.warnings.failed || 0;
        const notEmbedded = run.warnings.not_embedded || 0;
        const total = (
          cap + empty + intr + over + tout + perr + samp + failed + notEmbedded
        );
        const parts = [];
        if (cap) parts.push(`${cap} hit output cap`);
        if (empty) parts.push(`${empty} returned empty`);
        if (intr) parts.push(`${intr} stream interrupted`);
        if (over) parts.push(`${over} input overflowed`);
        if (tout) parts.push(`${tout} timed out`);
        if (perr) parts.push(`${perr} parse error${perr === 1 ? "" : "s"}`);
        if (samp) parts.push(`${samp} succeeded with reduced inputs`);
        if (failed) parts.push(`${failed} failed`);
        if (notEmbedded) parts.push(`${notEmbedded} not added to search`);
        return (
          <div
            className="run-warning"
            title={
              `${parts.join(", ")}. Open the run (click ⋯) ` +
              `for per-task detail.`
            }
          >
            ⚠ {total} task{total === 1 ? "" : "s"} flagged —
            {" "}results may be incomplete
          </div>
        );
      })()}
      {/* Per-row icon buttons for in-flight controls only. Trash + book
          were removed (the bottom-of-pane Delete handles bulk delete;
          the file-tree pane replaces "Open vault in Obsidian"). The
          regen-vault arrow stays — it's a recovery action with no
          equivalent elsewhere. */}
      <div className="run-actions" onClick={(e) => e.stopPropagation()}>
          {run.status === "running" && !isPausing && !isResuming && (
            <>
              <button type="button" className="icon-btn" title="Pause" onClick={onPause}>⏸</button>
              <button type="button" className="icon-btn" title="Cancel" onClick={onCancel}>✕</button>
            </>
          )}
          {run.status === "paused" && !isPausing && !isResuming && (
            <>
              <button type="button" className="icon-btn" title="Resume" onClick={onResume}>▶</button>
              <button type="button" className="icon-btn" title="Cancel" onClick={onCancel}>✕</button>
            </>
          )}
          {(isPausing || isResuming) && (
            // In-flight transition: keep Cancel reachable so the user
            // isn't stranded if the runner hangs. Pause / Resume are
            // suppressed (clicking again would only race with the
            // call already in flight).
            <button type="button" className="icon-btn" title="Cancel" onClick={onCancel}>✕</button>
          )}
        </div>
    </li>
  );
}

function ConfirmDialog({
  title,
  message,
  confirmLabel,
  cancelLabel = "No, keep it",
  focusCancel = false,
  onConfirm,
  onCancel,
}) {
  // Escape closes the dialog — matches the Wizard / Attestation modals.
  useEffect(() => {
    const onKey = (e) => {
      if (e.key === "Escape") {
        e.stopPropagation();
        onCancel?.();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onCancel]);
  return (
    <div className="modal-backdrop" onClick={onCancel}>
      <div className="modal confirm-modal" onClick={(e) => e.stopPropagation()}>
        <h2>{title}</h2>
        <p>{message}</p>
        <div className="modal-actions">
          <button
            type="button"
            className="btn-secondary"
            onClick={onCancel}
            autoFocus={focusCancel}
          >
            {cancelLabel}
          </button>
          <button
            type="button"
            className="btn-primary btn-danger"
            onClick={onConfirm}
          >
            {confirmLabel}
          </button>
        </div>
      </div>
    </div>
  );
}

// Privacy Level gate shown before any export. One ordinal
// slider: the handle position is the privacy statement. The floor
// (Actions + Insights) is always included and cannot be dragged below;
// the rightmost stop (Raw Inputs) crosses the trust boundary and is
// gated behind an explicit acknowledgement.
function PrivacyLevelModal({
  counts, privacyLevel, setPrivacyLevel,
  exportDir, onPickDir, onExport, onCancel,
}) {
  const [rawAck, setRawAck] = useState(false);
  useEffect(() => {
    const onKey = (e) => {
      if (e.key === "Escape") { e.stopPropagation(); onCancel?.(); }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onCancel]);

  let idx = PRIVACY_SLIDER.findIndex((s) => s.level === privacyLevel);
  if (idx < 0) idx = PRIVACY_FLOOR_INDEX;
  const cur = PRIVACY_SLIDER[idx];
  const rawSelected = !!cur.raw;
  const exportDisabled = rawSelected && !rawAck;

  const plur = (n, s) => (n === 1 ? s.noun : s.nounPlural || `${s.noun}s`);

  return (
    <div className="modal-backdrop" onClick={onCancel}>
      <div
        className="modal privacy-modal"
        onClick={(e) => e.stopPropagation()}
      >
        <h1>Privacy Level</h1>
        <p className="modal-lead">
          Filter your personal data before sharing with other apps,
          people, or AI agents.
        </p>

        <div className="privacy-bar">
          <div className="privacy-ticks">
            {PRIVACY_SLIDER.map((s, i) => {
              const last = PRIVACY_SLIDER.length - 1;
              const tx = i === 0 ? "0" : i === last ? "-100%" : "-50%";
              return (
                <span
                  key={s.level}
                  className={
                    i < PRIVACY_FLOOR_INDEX
                      ? "disabled"
                      : i <= idx ? "included" : "excluded"
                  }
                  style={{ left: `${(i / last) * 100}%`, transform: `translateX(${tx})` }}
                >
                  {/* Both floor levels carry the lock (always exported);
                      only Actions is non-selectable — Insights stays the
                      leftmost selectable tick. */}
                  {s.floor ? `🔒 ${s.name}` : s.name}
                </span>
              );
            })}
          </div>
          <input
            type="range"
            className="privacy-slider"
            min={0}
            max={PRIVACY_SLIDER.length - 1}
            step={1}
            value={idx}
            onChange={(e) => {
              // 6 evenly-spaced ticks align with the 6 labels; the
              // handle just can't rest below the Actions+Insights floor.
              const v = Math.max(PRIVACY_FLOOR_INDEX, Number(e.target.value));
              setPrivacyLevel(PRIVACY_SLIDER[v].level);
              if (!PRIVACY_SLIDER[v].raw) setRawAck(false);
            }}
          />
          <div className="privacy-ends">
            <span>most private</span>
            <span>least private (incl. raw documents)</span>
          </div>
        </div>

        <ul className="privacy-preview">
          {PRIVACY_SLIDER.map((s, i) => {
            const included = i <= idx;
            const n = counts[s.countKey];
            return (
              <li
                key={s.level}
                className={included ? "included" : "excluded"}
              >
                <span className="privacy-row-label">{s.name}</span>
                <span className="privacy-row-count">
                  {n} {plur(n, s)}
                  {s.floor ? " · always included" : ""}
                </span>
              </li>
            );
          })}
        </ul>

        {rawSelected && (
          <div className="privacy-warning">
            <p>
              ⚠ Raw source documents will leave this machine. This is the
              genuinely irreversible step — the unprocessed personal
              substrate, not just the derived layers.
            </p>
            <label>
              <input
                type="checkbox"
                checked={rawAck}
                onChange={(e) => setRawAck(e.target.checked)}
              />
              I understand
            </label>
          </div>
        )}

        <div className="privacy-dest">
          <span className="privacy-dest-label">Destination</span>
          <code title={exportDir || ""}>{exportDir || "…"}</code>
          <button type="button" className="btn-secondary" onClick={onPickDir}>
            Change…
          </button>
        </div>

        <div className="modal-actions">
          <button type="button" className="btn-secondary" onClick={onCancel}>
            Cancel
          </button>
          <button
            type="button"
            className="btn-primary"
            disabled={exportDisabled}
            onClick={onExport}
          >
            Export
          </button>
        </div>
      </div>
    </div>
  );
}

// Day-One-style "Export completed" confirmation: centered app logo,
// bold title, stacked primary + secondary buttons.
function ExportSuccessModal({ dest, onClose }) {
  useEffect(() => {
    const onKey = (e) => {
      if (e.key === "Escape") { e.stopPropagation(); onClose?.(); }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);
  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div
        className="modal success-modal"
        onClick={(e) => e.stopPropagation()}
      >
        <img className="success-logo" src={baseVaultLogo} alt="" />
        <h1>Export successful</h1>
        <div className="success-actions">
          <button type="button" className="btn-primary" onClick={onClose}>
            OK
          </button>
          <button
            type="button"
            className="btn-secondary"
            onClick={() =>
              invoke("reveal_in_finder", { path: dest }).catch((e) =>
                console.error("reveal_in_finder:", e)
              )
            }
          >
            Show in Finder
          </button>
        </div>
      </div>
    </div>
  );
}

// Display labels for per-call outcome buckets (issue #104, expanded
// with `cap_hit` per #175 + `pending` per #165's in-flight
// materializer + `aborted` per #206's call-classification fix).
// Mirror python's OUTCOME_* constants in engine/runner.py —
// keep the keys in sync if you add a new outcome there.
//
// `cap_hit` (#175): the model finished cleanly but with
// `finish_reason="length"` — output truncated at the max_tokens
// boundary. Distinct from `success` so the user can tell at a glance
// the response is incomplete by construction.
//
// `pending`: in-flight-only — a call whose `begin` event landed but
// `end` hasn't yet, on a run that's still alive. Semantics: not a
// failure, not a success yet — just waiting. Renders neutral.
// Short display labels for the canonical success / pending / aborted
// outcomes. Failure outcomes are passed through verbatim
// ("cap_hit (sizing)", "failed (load)", etc.) — no abbreviation
// since the classification suffix is itself the user-visible signal.
//
// `aborted`: begin landed, end never did, and we've stopped waiting —
// paused / cancelled / errored / superseded by resume. Distinct from
// `pending` (still waiting) and from any `failed (X)` (call didn't
// error). No warning glyph: aborted calls redo cheaply via the LLM
// cache, nothing for the user to act on.
const OUTCOME_LABELS = {
  success: "ok",
  success_empty: "empty (success)",
  success_sampled: "sampled (success)",
  success_reasoning_off: "reasoning_off (success)",
  pending: "pending",
  aborted: "aborted",
  skipped: "skipped",
};

// Outcomes that suppress the leaf-warning ⚠ icon. `success_empty`
// and `success_reasoning_off` are yellow (caveat) but the data is
// COMPLETE — empty is a legit `[]` answer; reasoning-off processed
// the full input. `success_sampled` keeps the ⚠ because inputs
// were dropped (the sizing sample cascade kept only the surviving
// 50%). `skipped` is an intentional human action — no warning, no
// provider-shape signal.
const NO_WARN_ICON = new Set([
  "success", "pending", "success_empty", "success_reasoning_off",
  "skipped",
]);

const OUTCOME_ORDER = [
  "success", "pending", "aborted", "skipped", "success_empty",
  "success_sampled", "success_reasoning_off",
  "cap_hit (sizing)",
  "timeout (sizing)", "timeout (load)",
  "parse_error (sizing)", "empty_response (load)",
  "interrupted (sizing)", "interrupted (load)",
  "failed (load)", "failed (sizing)", "failed (other)",
];

// Per-stage summary columns. Success outcomes stay specific; failure
// outcomes roll up into the three retry strategies (load / sizing /
// other). Per-call rows + outcome pills still use the specific failure
// names (cap_hit, timeout (X), parse_error, empty_response,
// interrupted (X), failed (X)) — the per-stage summary trades that
// detail for uniform 3-strategy totals so each strategy column counts
// ALL failures of that kind, not a leftover bucket.
const STAGE_OUTCOME_COLUMNS = [
  { key: "success", label: "ok" },
  { key: "pending", label: "pending" },
  { key: "success_empty", label: "empty (success)" },
  { key: "success_sampled", label: "sampled (success)" },
  { key: "success_reasoning_off", label: "reasoning_off (success)" },
  {
    key: "all_load",
    label: "Load Failures",
    sumOf: [
      "timeout (load)", "interrupted (load)",
      "empty_response (load)", "failed (load)",
    ],
  },
  {
    key: "all_sizing",
    label: "Sizing Failures",
    sumOf: [
      "cap_hit (sizing)", "timeout (sizing)",
      "interrupted (sizing)", "parse_error (sizing)",
      "failed (sizing)",
    ],
  },
  { key: "all_other", label: "Other Failures", sumOf: ["failed (other)"] },
];

function _stageOutcomeCount(col, oc) {
  if (col.sumOf) {
    return col.sumOf.reduce((acc, k) => acc + (oc[k] || 0), 0);
  }
  return oc[col.key] || 0;
}

// Outcome keys can contain spaces / parens (e.g. "cap_hit (sizing)").
// HTML class attributes split on whitespace so we normalize to
// snake-case for the `outcome-...` className. Used for both row
// styling and the outcome pill.
function _outcomeClass(outcome) {
  return (outcome || "")
    .replace(/[\s()/]+/g, "_")
    .replace(/^_+|_+$/g, "")
    .toLowerCase();
}

function fmtMs(ms) {
  if (ms === null || ms === undefined) return "—";
  if (ms < 1000) return `${ms}ms`;
  return formatDuration(ms);
}

function fmtNum(n) {
  if (n === null || n === undefined) return "—";
  return Number(n).toLocaleString();
}

// A count from our chars/3 estimator reads "~N" (zero included); the
// provider's own count reads plain; a count nobody recorded reads "—".
function fmtTokens(n, estimated) {
  if (n === null || n === undefined) return "—";
  return estimated ? `~${fmtNum(n)}` : fmtNum(n);
}

const ESTIMATE_TITLE =
  "~ = estimated from text length (chars/3); plain = the provider's count";

// The per-call prompt / payload / reasoning cells. `success` stays null
// until the call's end event lands, so every count on such a row is still
// an estimate. After the end, a prompt is an estimate only when the
// provider never reported one. The payload / reasoning split is exact only
// when the provider reported it ("api"). An "estimated" split is chars/3 of
// the visible text with reasoning = completion minus that, clamped at 0;
// older "streamed" logs counted reasoning text by chars/3 too. With usage
// but no split recorded (no visible text), the split is unknown.
export function callTokenCells(c) {
  const running = c.success === null;
  const prompt = fmtTokens(
    c.prompt_tokens, running || c.prompt_tokens_estimated === true,
  );
  const src = c.reasoning_tokens_source;
  if (running || src === "estimated" || src === "streamed") {
    return {
      prompt,
      payload: fmtTokens(c.content_tokens, true),
      reasoning: fmtTokens(c.reasoning_tokens, true),
    };
  }
  if (src === "api") {
    return {
      prompt,
      payload: fmtTokens(c.content_tokens, false),
      reasoning: fmtTokens(c.reasoning_tokens, false),
    };
  }
  if (c.completion_tokens) {
    return { prompt, payload: "—", reasoning: "—" };
  }
  // No provider usage: a positive payload is chars/3 of the returned text;
  // a zero can't tell no text from a couple of characters.
  return {
    prompt,
    payload: c.content_tokens ? fmtTokens(c.content_tokens, true) : "—",
    reasoning: "—",
  };
}

// Module-level cache: pin per-call duration_ms for aborted calls
// (#617). Backend's per-call materializer + overlay_live_token_state
// re-stamps duration_ms = now - started_at_iso for in-flight
// (success.is_null()) calls on every read, and aborted calls have
// success=null by definition (begin landed, end never did). UI-only
// fix: snapshot the first-observed duration_ms for an aborted call
// and use that forever. Once a (runId, callId) pair lands here, the
// displayed value never updates again — Aborted never updates its
// timer. Period.
//
// Keyed by `${runId}\x00${callId}` (null byte separator avoids any
// run_id / call_id formatting collision). Self-bounded by the modal's
// lifetime in practice; small (a few dozen aborted calls per run max).
const FROZEN_ABORTED_CALL_DURATION_MS = new Map();
function _abortedKey(runId, callId) {
  return `${runId}\x00${callId}`;
}
export function freezeAbortedCallDurations(stats, runId) {
  if (!stats || !Array.isArray(stats.calls) || !runId) return stats;
  let mutated = false;
  const calls = stats.calls.map((c) => {
    if (!c || c.outcome !== "aborted" || !c.call_id) return c;
    const k = _abortedKey(runId, c.call_id);
    const cached = FROZEN_ABORTED_CALL_DURATION_MS.get(k);
    if (cached !== undefined) {
      if (c.duration_ms !== cached) {
        mutated = true;
        return { ...c, duration_ms: cached };
      }
      return c;
    }
    if (Number.isFinite(c.duration_ms)) {
      FROZEN_ABORTED_CALL_DURATION_MS.set(k, c.duration_ms);
    }
    return c;
  });
  return mutated ? { ...stats, calls } : stats;
}

// Test seam: reset the frozen-aborted cache so unit tests don't leak.
export function _resetFrozenAbortedCacheForTests() {
  FROZEN_ABORTED_CALL_DURATION_MS.clear();
}

// Render the per-run llm-stats.json into the dense detail surface
// (issue #104 part 2). Modal pattern matches Wizard / Attestation /
// Confirm: backdrop click + Escape close, body click stops propagation.
// Dense rows: one row per call, retry chains collapse to the FIRST
// attempt and expand on click. Per-stage summary shows outcome buckets
// + cached vs non-cached + drop counts.
export function RunDetailsModal({ runId, run, alias = "", onClose }) {
  // See RunRow: subscribe to the shared 1Hz clock only while the run
  // needs a live-ticking elapsed, so the modal doesn't re-render (or
  // hold the interval open) once a backend duration_ms exists.
  const nowMs = useNowMs(
    run?.status === "running" && !Number.isFinite(run?.duration_ms),
  );
  const [stats, setStats] = useState(null);
  const [error, setError] = useState(null);
  const [loading, setLoading] = useState(true);
  // Track which retry-chain root call_ids the user has clicked-to-expand.
  const [expandedChains, setExpandedChains] = useState(() => new Set());
  // Per-call cached_now overrides — local-state shim that lets a
  // post-bust click flip a row's button off without re-fetching the
  // whole rollup. Keys are call_id strings; values are bool. Missing
  // keys fall back to the call's `cached_now` from the loaded stats.
  const [cachedNowOverride, setCachedNowOverride] = useState(() => new Map());
  // Issue #333: optimistic local-state for per-call skip ✕ clicks.
  // Set<call_id>. On click we flip the row's pill to "skipped"
  // immediately; the next stats refetch reads the marker-dir-stamped
  // outcome from disk and supersedes this shim.
  const [skipOverride, setSkipOverride] = useState(() => new Set());
  // Set<call_id> for which the per-row details expander is open. Each
  // expander reveals the call's "long tail" fields (budget, request
  // extras, error trace, streaming-token timings when those land) as
  // a colspan'd row beneath its main row. Orthogonal to retry-chain
  // expand: a chain root can be open as a chain AND have its detail
  // panel open at the same time.
  const [expandedDetails, setExpandedDetails] = useState(() => new Set());

  // Expand/collapse in the calls list inserts or removes rows. The
  // modal is the scroll container, and WebKit (the macOS Tauri
  // webview) has no CSS scroll anchoring, so the clicked row would
  // shift in the viewport on expand. Pin it: record the clicked
  // row's offset from the scroller top before the toggle, restore
  // scrollTop after the DOM updates (useLayoutEffect, pre-paint) so
  // the row stays put — first expand and every one after.
  const modalScrollRef = useRef(null);
  const pinRef = useRef(null);
  const capturePin = (callId) => {
    const scroller = modalScrollRef.current;
    const row = scroller?.querySelector(
      `[data-call-id="${CSS.escape(callId)}"]`,
    );
    if (!row) return;
    pinRef.current = {
      callId,
      offset:
        row.getBoundingClientRect().top
        - scroller.getBoundingClientRect().top,
    };
  };
  useLayoutEffect(() => {
    const pin = pinRef.current;
    pinRef.current = null;
    const scroller = modalScrollRef.current;
    if (!pin || !scroller) return;
    const row = scroller.querySelector(
      `[data-call-id="${CSS.escape(pin.callId)}"]`,
    );
    if (!row) return;
    const offset =
      row.getBoundingClientRect().top
      - scroller.getBoundingClientRect().top;
    scroller.scrollTop += offset - pin.offset;
  }, [expandedChains, expandedDetails]);

  // Loader factored out of the mount-effect so cache-changed and
  // pipeline-progress event listeners below can re-fire it without
  // duplicating the setLoading / setError / setStats triplet.
  //
  // `silent=true` skips the loading-spinner flicker: live re-renders
  // on pipeline-progress (issue #165) keep the table on screen while
  // the new payload streams in. The mount-effect call uses silent=false
  // so the first paint shows the spinner.
  const refetchStats = useCallback((silent = false) => {
    let cancelled = false;
    if (!silent) setLoading(true);
    setError(null);
    invokeRead("read_run_llm_stats", { runId })
      .then((r) => {
        if (cancelled) return;
        const frozen = freezeAbortedCallDurations(r, runId);
        setStats(frozen);
        // Drop any optimistic cached_now overrides — fresh server data
        // is now the source of truth (covers both this-modal busts and
        // out-of-band wipes via Settings).
        setCachedNowOverride(new Map());
        // Prune the optimistic skip override against the fresh canonical
        // payload: a clicked-skip id stays in the override until the
        // materializer has stamped a non-pending outcome for it. Wiping
        // unconditionally on every poll (the older behavior) flickered
        // the row back to "pending" for the gap between the click and
        // the end-event landing on disk — which on a slow pre-first-
        // token call could be many seconds. Dropping the id only on
        // terminal-state arrival keeps the user's intent visible without
        // ever contradicting canonical state once it lands.
        const pendingIds = new Set();
        const collectPending = (calls) => {
          if (!Array.isArray(calls)) return;
          for (const c of calls) {
            if (c && c.outcome === "pending") pendingIds.add(c.call_id);
          }
        };
        collectPending(frozen?.calls);
        setSkipOverride((prev) => {
          if (prev.size === 0) return prev;
          const next = new Set();
          for (const id of prev) {
            if (pendingIds.has(id)) next.add(id);
          }
          return next;
        });
        setLoading(false);
      })
      .catch((e) => {
        if (cancelled) return;
        setError(String(e?.message || e));
        setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [runId]);

  useEffect(() => {
    return refetchStats(false);
  }, [refetchStats]);

  // Refetch on cache-changed events — fired by `wipe_llm_cache` and
  // `bust_llm_cache_entry` from Rust. Without this, the modal's
  // "cache" column stays cached after the user wipes the cache via
  // Settings (or busts an entry from a different open modal).
  useEffect(() => {
    let unlisten = null;
    let cancelled = false;
    listen("llm-cache-changed", () => {
      // Ignore events that arrive after unmount / runId change.
      if (cancelled) return;
      refetchStats(false);
    }).then((u) => {
      if (cancelled) {
        u();
      } else {
        unlisten = u;
      }
    });
    return () => {
      cancelled = true;
      if (unlisten) unlisten();
    };
  }, [refetchStats]);

  // Live re-render for in-flight runs (issue #165). When the modal is
  // open AND the run is still alive, refetch via two complementary
  // paths:
  //
  //   1. `pipeline-progress` event listener — fast path. Fires for
  //      every stdout line the runner emits (begin / end / progress_
  //      tick / live_tokens heartbeats). 500ms-coalesced via a single
  //      in-flight timer so a 50-events/sec burst collapses into one
  //      refetch per tick.
  //   2. 1s setInterval — slow-path floor. The Rust-side overlay
  //      recomputes `duration_ms = now - started_at_iso` for every
  //      in-flight rec on each read, so the per-call elapsed ticks
  //      regardless of whether any stdout activity is happening.
  //      Covers the dead zones:
  //        * TTFT phase on streaming providers — the `for chunk in
  //          stream` loop is blocked waiting on the first chunk, so
  //          live_tokens heartbeats can't fire from Python.
  //        * Tinfoil server-side reasoning — provider sits silent
  //          for 10-30s before any visible content streams.
  //        * Pool full + no completions — scheduler isn't dispatching
  //          new calls, in-flight calls are mid-stream, the only
  //          jsonl-mtime / stdout activity is the live_tokens
  //          heartbeats from streaming calls (gated on tokens having
  //          flowed at all, so still nothing during TTFT).
  //      `read_run_llm_stats` is mtime-cached + in-memory-overlay,
  //      so the per-tick cost is sub-ms; at 1Hz this is well under
  //      what the modal would do under heavy event load anyway.
  const isLive = run?.status === "running" || run?.status === "paused";
  const inflightRefetchTimerRef = useRef(null);
  useEffect(() => {
    if (!isLive) return;
    let unlisten = null;
    let cancelled = false;
    const scheduleRefetch = () => {
      if (inflightRefetchTimerRef.current) return;
      inflightRefetchTimerRef.current = setTimeout(() => {
        inflightRefetchTimerRef.current = null;
        if (cancelled) return;
        refetchStats(true);
      }, 500);
    };
    listen("pipeline-progress", () => {
      if (cancelled) return;
      scheduleRefetch();
    }).then((u) => {
      if (cancelled) {
        u();
      } else {
        unlisten = u;
      }
    });
    const tickId = setInterval(() => {
      if (cancelled) return;
      refetchStats(true);
    }, 1000);
    return () => {
      cancelled = true;
      clearInterval(tickId);
      if (inflightRefetchTimerRef.current) {
        clearTimeout(inflightRefetchTimerRef.current);
        inflightRefetchTimerRef.current = null;
      }
      if (unlisten) unlisten();
    };
  }, [isLive, refetchStats]);

  // Issue #237 follow-up: fire one final refetch on the
  // running→terminal transition. Without this, the LAST stage's
  // end event can race with the run-terminal status flip:
  //   1. actions end event written (mtime invalidates materializer cache)
  //   2. pipeline-progress fires → modal schedules a 500ms refetch
  //   3. cycle_end written → status flips → isLive becomes false
  //   4. live-subscription cleanup CANCELS the scheduled refetch
  //   5. modal stays stale, shows actions as pending until manual reopen
  // The down-transition refetch closes the gap by reading the
  // post-cycle_end materializer state once. Tracks previous isLive
  // via a ref so the effect ONLY fires on the down-transition (not
  // on first mount when isLive is already false).
  const prevIsLiveRef = useRef(isLive);
  useEffect(() => {
    if (prevIsLiveRef.current === true && isLive === false) {
      refetchStats(true);
    }
    prevIsLiveRef.current = isLive;
  }, [isLive, refetchStats]);

  useEffect(() => {
    const onKey = (e) => {
      if (e.key === "Escape") {
        e.stopPropagation();
        onClose?.();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  // While the run is alive, prefer the live-ticking elapsed (issue
  // #159) over the stale duration_ms recorded at the last list_runs
  // refresh — it makes the modal header confirm the run is moving.
  const elapsedMs = liveElapsedMs(run, nowMs);
  const elapsedHeader =
    run && run.status === "running"
      ? fmtElapsed(elapsedMs)
      : formatDuration(run?.duration_ms);
  // Surface a [RUNNING] tag prominently when the run is in flight — the
  // modal opens for in-flight runs since #165, and the legacy header
  // line read like a completed-run summary which was confusing.
  const statusTag = run?.status === "running"
    ? "[RUNNING] · Elapsed: "
    : "";
  // Which job this is, named as its jobs-list row names it, so the window
  // reads on its own when opened from the vault tree with the list closed.
  const headerLabel = run
    ? `${alias || run.title || runTitle(run)} — ${run.short_id ? `#${run.short_id}` : run.run_id} — ${statusTag}${run.status === "running" ? "" : (run.status || "?") + " · "}${elapsedHeader || "—"}`
    : runId;

  // Issue #105 v3 follow-up #2: render LEAVES, not chain roots.
  // A leaf is a call whose call_id is NOT referenced as anyone's
  // retry_of_call_id — the terminal node of a chain. Halving makes
  // chains a TREE (one root, multiple leaves via parallel halve
  // children); pre-fix the modal flattened the tree to a single
  // ordered list and showed only the last attempt by attempt-asc
  // order, which silently dropped sibling halves. Now each leaf
  // gets its own row; clicking expands to the oldest-first ancestor
  // chain ABOVE the leaf.
  const calls = (stats && Array.isArray(stats.calls)) ? stats.calls : [];
  const callById = useMemo(() => {
    const m = new Map();
    for (const c of calls) m.set(c.call_id, c);
    return m;
  }, [calls]);
  // Set of call_ids that are anyone's parent. Anything not in this
  // set is a leaf.
  const childOf = useMemo(() => {
    const s = new Set();
    for (const c of calls) {
      if (c.retry_of_call_id) s.add(c.retry_of_call_id);
    }
    return s;
  }, [calls]);
  // Ancestor chains keyed by LEAF call_id. NEWEST-first (leaf →
  // ... → root inclusive) so the expanded render shows the most
  // recent attempt at the top — when debugging the user wants to
  // see what the model did LAST, not scan past N earlier retries
  // to find it. Pre-fix used `unshift` (oldest-first); the user
  // explicitly asked for reverse chronological.
  const ancestorsByLeaf = useMemo(() => {
    const out = new Map();
    for (const c of calls) {
      if (childOf.has(c.call_id)) continue;  // not a leaf
      const chain = [];
      const seen = new Set();
      let cur = c;
      while (cur && !seen.has(cur.call_id)) {
        seen.add(cur.call_id);
        chain.push(cur);  // newest-first (leaf at index 0)
        if (!cur.retry_of_call_id) break;
        cur = callById.get(cur.retry_of_call_id);
      }
      out.set(c.call_id, chain);
    }
    return out;
  }, [calls, childOf, callById]);
  // Order leaves by their root's first-seen position so two leaves
  // sharing a root render adjacently (e.g. extract halve children).
  const leafOrder = useMemo(() => {
    const rootOrderIndex = new Map();
    for (let i = 0; i < calls.length; i++) {
      const c = calls[i];
      const chain = ancestorsByLeaf.get(c.call_id);
      if (!chain || chain.length === 0) continue;
      // Chains are newest-first (leaf at index 0); the ROOT is the
      // LAST element. Key sibling order on the root so two leaves
      // sharing a root (e.g. extract halve children, retry stacks)
      // render adjacently.
      const rootId = chain[chain.length - 1].call_id;
      if (!rootOrderIndex.has(rootId)) {
        rootOrderIndex.set(rootId, i);
      }
    }
    const leaves = [];
    for (const c of calls) {
      if (childOf.has(c.call_id)) continue;
      leaves.push(c);
    }
    leaves.sort((a, b) => {
      const aChain = ancestorsByLeaf.get(a.call_id);
      const bChain = ancestorsByLeaf.get(b.call_id);
      const aRoot = aChain?.[aChain.length - 1]?.call_id;
      const bRoot = bChain?.[bChain.length - 1]?.call_id;
      const ai = rootOrderIndex.get(aRoot) ?? 0;
      const bi = rootOrderIndex.get(bRoot) ?? 0;
      if (ai !== bi) return ai - bi;
      // Same root, multiple leaves (halve siblings) — use call_id
      // for stable order.
      return String(a.call_id).localeCompare(String(b.call_id));
    });
    return leaves.map(c => c.call_id);
  }, [calls, childOf, ancestorsByLeaf]);

  const perStage = (stats && stats.per_stage) || {};
  // Sort by canonical pipeline order, NOT alphabetical. Stages not in
  // RUN_DETAILS_STAGE_ORDER (defensive: future stage someone added
  // without updating the list) fall to the end in their natural order.
  const perStageEntries = Object.entries(perStage).sort(([a], [b]) => {
    const ai = RUN_DETAILS_STAGE_ORDER.indexOf(a);
    const bi = RUN_DETAILS_STAGE_ORDER.indexOf(b);
    if (ai === -1 && bi === -1) return 0;
    if (ai === -1) return 1;
    if (bi === -1) return -1;
    return ai - bi;
  });

  // Cache summary at top of modal. Two branches:
  //   Bypassed: run_config.llm_cache_enabled was false at run start
  //     (Settings checkbox off OR BASEVAULT_LLM_CACHE_BYPASS env var).
  //     The hit-rate is meaningless — every call was a forced miss.
  //   Hit rate: sum calls_cached / calls_total across stages, render as
  //     "X of Y calls served from cache (Z% hit rate)".
  // run_config sits under the run record (passed in from App.jsx),
  // not under the stats payload — the runner stamps it to config.json
  // at start. Defensive against null for older runs that pre-date the
  // run_config snapshot.
  const cacheSummary = useMemo(() => {
    const bypassed = run?.run_config?.llm_cache_enabled === false;
    let total = 0;
    let cached = 0;
    for (const [, b] of perStageEntries) {
      total += (b.calls_total || 0);
      cached += (b.calls_cached || 0);
    }
    const pct = total > 0 ? Math.round((cached / total) * 100) : 0;
    return { bypassed, total, cached, pct };
  }, [run, perStageEntries]);

  const toggleDetails = (callId) => {
    capturePin(callId);
    setExpandedDetails((prev) => {
      const next = new Set(prev);
      if (next.has(callId)) next.delete(callId);
      else next.add(callId);
      return next;
    });
  };

  const toggleChain = (leafId) => {
    capturePin(leafId);
    setExpandedChains((prev) => {
      const next = new Set(prev);
      // Keyed on the clicked leaf id. Each leaf expands/collapses
      // independently — clicking a call shows the attempts that preceded
      // it; halve siblings are separate leaf rows and toggle separately.
      if (next.has(leafId)) next.delete(leafId);
      else next.add(leafId);
      return next;
    });
  };

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div
        ref={modalScrollRef}
        className="modal run-details-modal"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="modal-header">
          <h2>Run details — {headerLabel}</h2>
          <button
            type="button"
            className="modal-close"
            onClick={onClose}
            aria-label="Close"
          >
            ✕
          </button>
        </div>
        {loading && <p className="field-hint">Loading…</p>}
        {error && (
          <p className="field-hint">
            Failed to load stats: {error}
          </p>
        )}
        {!loading && !error && !stats && !run?.tasks?.length && (
          <p className="field-hint">
            No LLM tasks have landed yet for this run — per-task detail
            will appear as the pipeline progresses.
          </p>
        )}
        {/* #1064: non-LLM jobs (prewarm, attestation) have no LLM-call
            stats — surface their stages + descriptions from the record. */}
        {run?.tasks?.length > 0 && <JobStagesSection run={run} />}
        {/* #1185: an attestation job persists its full panel-shaped result
            in `debug`; render the SAME AttestationPanel the attestation
            button shows, for this historical run. No `onRecheck` — a stored
            record is read-only, not a live re-verify. */}
        {run?.job_kind === "attestation" && run?.debug && (
          <section className="run-details-section">
            <AttestationPanel status={run.debug} checking={false} />
          </section>
        )}
        {/* Run summary header (#165): always-visible at the top of
            the modal, above the cache hit-rate line. Renders even
            before stats finish loading so the routing snapshot is
            visible immediately on open. Folded in from the in-tree
            RunDetails panel that used to live above the file tree. */}
        {run && (
          <section className="run-details-section run-summary-header">
            <RunSummarySection run={run} />
          </section>
        )}
        {stats && (
          <>
            <section className="run-details-section run-details-cache-summary">
              {cacheSummary.bypassed ? (
                <p className="cache-summary-line bypassed">
                  Cache: bypassed (BASEVAULT_LLM_CACHE_BYPASS set or Settings cache toggle off)
                </p>
              ) : (
                <p className="cache-summary-line">
                  Cache:{" "}
                  <strong>{cacheSummary.cached.toLocaleString()}</strong> of{" "}
                  <strong>{cacheSummary.total.toLocaleString()}</strong> calls served from cache
                  {cacheSummary.total > 0 ? (
                    <> (<strong>{cacheSummary.pct}%</strong> hit rate)</>
                  ) : null}
                </p>
              )}
            </section>
            <section className="run-details-section">
              <h3>Per-stage summary</h3>
              {perStageEntries.length === 0 ? (
                <p className="field-hint">No per-stage data.</p>
              ) : (
                // Outcome columns: 5 success buckets + 4 strategy
                // failure totals. Wrap in a horizontal-scroll container
                // so the leftmost columns (stage / calls / cached) stay
                // pinned-feeling on narrower windows.
                <div className="run-details-stages-scroll">
                <table className="run-details-stages">
                  <thead>
                    <tr>
                      <th>stage</th>
                      <th className="numeric">calls</th>
                      <th className="numeric">cached</th>
                      {STAGE_OUTCOME_COLUMNS.map((col) => (
                        <th
                          key={col.key}
                          className="numeric"
                          title={col.sumOf ? col.sumOf.join(" + ") : col.key}
                        >
                          {col.label}
                        </th>
                      ))}
                      <th className="numeric">p50 dur</th>
                      <th className="numeric" title="p50 time-to-first-token across calls in this stage">p50 ttft</th>
                    </tr>
                  </thead>
                  <tbody>
                    {perStageEntries.map(([stageName, b]) => {
                      const oc = b.outcomes || {};
                      const dur = (b.duration_ms || {});
                      const ttft = (b.ttft_ms || {});
                      return (
                        <tr key={stageName}>
                          <td>{stageName}</td>
                          <td className="numeric">{fmtNum(b.calls_total)}</td>
                          <td className="numeric">{fmtNum(b.calls_cached || 0)}</td>
                          {STAGE_OUTCOME_COLUMNS.map((col) => (
                            <td key={col.key} className="numeric">
                              {fmtNum(_stageOutcomeCount(col, oc))}
                            </td>
                          ))}
                          <td className="numeric">{fmtMs(dur.median)}</td>
                          <td className="numeric">{fmtMs(ttft.median)}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
                </div>
              )}
            </section>
            <section className="run-details-section">
              <h3>
                Per-task ({calls.length} task{calls.length === 1 ? "" : "s"}
                {leafOrder.length !== calls.length
                  ? `, ${leafOrder.length} chain${leafOrder.length === 1 ? "" : "s"}`
                  : ""})
              </h3>
              {calls.length === 0 ? (
                <p className="field-hint">No tasks recorded yet.</p>
              ) : (
                <div className="run-details-calls">
                  <table>
                    <thead>
                      <tr>
                        <th>task</th>
                        <th>stage</th>
                        <th>name</th>
                        <th>model</th>
                        <th>outcome</th>
                        <th className="numeric" title={ESTIMATE_TITLE}>prompt</th>
                        <th className="numeric" title={`completion content tokens. ${ESTIMATE_TITLE}`}>payload</th>
                        <th className="numeric" title={`reasoning tokens. ${ESTIMATE_TITLE}`}>reasoning</th>
                        <th className="numeric" title="time between request-start and first-token-received (ms / s)">wait time</th>
                        <th className="numeric">dur</th>
                        <th>cache hit</th>
                        <th>cache</th>
                        <th>more</th>
                      </tr>
                    </thead>
                    <tbody>
                      {(() => {
                        // Embeddings collapse under ONE parent row, reusing
                        // the retry collapse/expand machinery (expandedChains
                        // + toggleChain + ▸/▾ + the row CSS). Retries
                        // collapse-to-leaf / expand-up; embeddings need the
                        // inverse — a parent SUMMARY that hides the per-chunk
                        // calls until expanded. Default collapsed; the parent
                        // shows N passed / M failed + a prompt-token sum. The
                        // header row is emitted once, just before the first
                        // embeddings leaf; the individual embeddings rows are
                        // gated behind its expand state. Non-embeddings leaves
                        // render exactly as before (empty `pre`).
                        const EMB_KEY = "__embeddings_parent__";
                        const embExpanded = expandedChains.has(EMB_KEY);
                        const embCalls = leafOrder
                          .map((id) => callById.get(id))
                          .filter((c) => c && c.stage === "embeddings");
                        const embPassed = embCalls
                          .filter((c) => c.success === true).length;
                        const embFailed = embCalls
                          .filter((c) => c.success === false).length;
                        const embTokenSum = embCalls
                          .reduce((a, c) => a + (c.prompt_tokens || 0), 0);
                        const embTokenSumEstimated = embCalls.some(
                          (c) => c.success === null || c.prompt_tokens_estimated === true,
                        );
                        let embHeaderDone = false;
                        const embHeaderRow = () => (
                          <tr
                            key={EMB_KEY}
                            data-call-id={EMB_KEY}
                            className="run-details-call-row chain-leaf embeddings-parent-row"
                            onClick={() => toggleChain(EMB_KEY)}
                            title={embExpanded
                              ? "Click to collapse embedding tasks"
                              : `Click to expand ${embCalls.length} embedding tasks`}
                          >
                            <td>{embExpanded ? "▾ " : "▸ "}
                              {`embeddings (${embCalls.length})`}</td>
                            <td>embeddings</td>
                            <td>—</td>
                            <td>{embCalls[0]
                              ? (modelDisplayName(embCalls[0].model, embCalls[0].mode)
                                 || embCalls[0].model || "—")
                              : "—"}</td>
                            <td>
                              <span className="outcome-cell-content">
                                <span className="embeddings-parent-stats">
                                  {embPassed} passed / {embFailed} failed
                                  {" · "}{fmtTokens(embTokenSum, embTokenSumEstimated)} tok
                                </span>
                              </span>
                            </td>
                            <td className="numeric">—</td>
                            <td className="numeric">—</td>
                            <td className="numeric">—</td>
                            <td className="numeric">—</td>
                            <td className="numeric">—</td>
                            <td>—</td>
                            <td>—</td>
                            <td>—</td>
                          </tr>
                        );
                        // A call is drawn at most ONCE across the whole list.
                        // Leaves of a deep halve tree share the trunk
                        // (root → … → first split); without this, every
                        // EXPANDED leaf redraws that shared spine and the same
                        // 0001/0002/0003 rows pile up. The first expanded leaf
                        // to reach an ancestor renders it; later leaves skip the
                        // already-drawn part (their own unique tail still shows).
                        const renderedIds = new Set();
                        return leafOrder.flatMap((leafId) => {
                        const isEmb =
                          (callById.get(leafId)?.stage) === "embeddings";
                        const pre = [];
                        if (isEmb && !embHeaderDone) {
                          embHeaderDone = true;
                          pre.push(embHeaderRow());
                        }
                        // Collapsed: emit the header once, hide individuals.
                        if (isEmb && !embExpanded) return pre;
                        const chain = ancestorsByLeaf.get(leafId) || [];
                        // chain is NEWEST-first: [leaf, prev, ...,
                        // root]. Leaf is at index 0; root at end.
                        const leaf = chain[0] || callById.get(leafId);
                        if (!leaf) return pre;
                        const expandable = chain.length > 1;
                        // Keyed on the LEAF id alone, so only the chain whose
                        // leaf was clicked expands. Each leaf is independent —
                        // halve siblings (separate leaf rows) never co-expand,
                        // so a shared ancestor is never rendered twice. Empty
                        // set → collapsed by default.
                        const expanded = expandedChains.has(leafId);
                        // Default render: leaf only. Expanded: leaf
                        // STAYS at the top, then prior attempts in
                        // newest-first order — try N-1, N-2, ..., 1.
                        const ancestorsNewestFirst = chain.slice(1);
                        const visibleAll = expanded
                          ? [leaf, ...ancestorsNewestFirst]
                          : [leaf];
                        // Drop any row already drawn under an earlier leaf (the
                        // shared trunk of a halve tree) so it isn't repeated.
                        const visible = visibleAll.filter((c) => {
                          if (renderedIds.has(c.call_id)) return false;
                          renderedIds.add(c.call_id);
                          return true;
                        });
                        if (visible.length === 0) return pre;
                        // (try N) is the call's CHRONOLOGICAL
                        // position: 1 = original (root), N = leaf.
                        // chain is newest-first, so the leaf at
                        // index 0 gets try=chain.length, root at
                        // index chain.length-1 gets try=1.
                        const tryByCallId = new Map(
                          chain.map((c, i) => [c.call_id, chain.length - i])
                        );
                        const __leafRows = visible.flatMap((c, idx) => {
                          // Issue #333: optimistic local-state flip
                          // overrides the materializer's outcome until
                          // the next refetch reads the marker-dir
                          // result. Defended against stale UI by the
                          // refetch dropping `skipOverride` to an
                          // empty Set.
                          const outcomeKey = skipOverride.has(c.call_id)
                            ? "skipped"
                            : c.outcome;
                          const tok = callTokenCells(c);
                          const isLeafRow = idx === 0;
                          const detailsOpen = expandedDetails.has(c.call_id);
                          // Two independent cache facts on each row,
                          // surfaced as separate columns:
                          //   c.cached     — RUN-TIME hit. Historical
                          //                  fact about how this call
                          //                  was served; never changes
                          //                  after the run. Renders as
                          //                  the "cache hit" yes/no.
                          //   c.cached_now — IS the response still in
                          //                  the cache right now? Live
                          //                  filesystem check from
                          //                  read_run_llm_stats.
                          //                  Renders as "cache": copy
                          //                  button (clipboards the
                          //                  payload JSON) + bust ✕.
                          // The copy + bust buttons render only when
                          // cache=yes — busting a key that isn't
                          // there is allowed at the API layer (it's
                          // idempotent), but hiding the affordance is
                          // honest about what state the click would
                          // actually change. Un-cached rows show "–".
                          const cachedNow = cachedNowOverride.has(c.call_id)
                            ? cachedNowOverride.get(c.call_id)
                            : !!c.cached_now;
                          const canBust = !!c.cache_key;
                          // Visual dim when the user busted this row's
                          // cache in the current modal session — the
                          // override map says "no" while the
                          // historical `cached` says "yes". Survives
                          // the trash-button vanishing so feedback
                          // doesn't evaporate.
                          const justBusted =
                            cachedNowOverride.get(c.call_id) === false
                            && c.cached === true;
                          // Click target = the LEAF row (the bottom
                          // row when expanded, the only row when
                          // collapsed). Ancestor rows are read-only.
                          const isClickable = expandable && isLeafRow;
                          return [
                            <tr
                              key={c.call_id}
                              data-call-id={c.call_id}
                              className={
                                "run-details-call-row "
                                + `outcome-${_outcomeClass(outcomeKey)} `
                                + (expandable && isLeafRow ? "chain-leaf " : "")
                                + (expandable && !isLeafRow ? "chain-ancestor " : "")
                                + (justBusted ? "cache-busted " : "")
                              }
                              onClick={
                                isClickable
                                  ? () => toggleChain(leafId)
                                  : undefined
                              }
                              title={
                                isClickable
                                  ? (expanded
                                      ? "Click to collapse retry chain"
                                      : `Click to expand ${chain.length} attempts`)
                                  : undefined
                              }
                            >
                              <td>
                                {/* ⚠ marker on flagged LEAVES only.
                                    Decision tree per orchestrator:
                                    leaf outcome ≠ success AND ≠
                                    pending → ⚠. Else nothing.
                                    Ancestor rows (visible only when
                                    expanded) keep their own outcome
                                    pill but skip the icon — warning
                                    belongs to the chain's terminal
                                    state, not each intermediate
                                    failure. Renders BEFORE the ▸/▾
                                    expand arrow so the row's
                                    leftmost glyph is the user's
                                    attention anchor. Yellow ⚠ kept
                                    for consistency with the rest of
                                    the warning surface in the app;
                                    visibility comes from the CSS
                                    (font-size 1.35em + bold). */}
                                {isLeafRow
                                    && !NO_WARN_ICON.has(outcomeKey) ? (
                                  <span
                                    className="run-details-warn-icon"
                                    title={`leaf outcome: ${OUTCOME_LABELS[outcomeKey] || outcomeKey}`}
                                  >
                                    ⚠
                                  </span>
                                ) : null}
                                {expandable && isLeafRow
                                  ? (expanded ? "▾ " : "▸ ")
                                  : ""}
                                {c.call_id}
                                {/* (try N) suffix: chain position
                                    (1-based, oldest-first). The leaf
                                    of an N-attempt chain shows
                                    "(try N)"; the original parent
                                    shows "(try 1)". User: "Drop the
                                    3x ahead of it … show (try X) for
                                    each item that was retried." */}
                                {expandable
                                  ? ` (try ${tryByCallId.get(c.call_id) ?? "?"})`
                                  : ""}
                              </td>
                              <td>{c.stage || "—"}</td>
                              <td>{c.category || "—"}</td>
                              <td>
                                {modelDisplayName(c.model, c.mode) || c.model || "—"}
                                {c.request_extras?.reasoning === true ? (
                                  <span
                                    className="run-reasoning-badge per-call-reasoning-badge"
                                    title="reasoning enabled"
                                  >
                                    🧠
                                  </span>
                                ) : null}
                              </td>
                              <td>
                                {/* Wrapper keeps pill + skip ✕ as a single
                                    non-wrapping inline group. Without it,
                                    the inter-element whitespace is a wrap
                                    opportunity and the ✕ falls to a second
                                    line at narrow column widths, lifting
                                    pending-row height and orphaning the ✕
                                    next to the wrong row. */}
                                <span className="outcome-cell-content">
                                  <span className={`outcome-pill outcome-${_outcomeClass(outcomeKey)}`}>
                                    {OUTCOME_LABELS[outcomeKey] || outcomeKey}
                                  </span>
                                  {outcomeKey === "pending" ? (
                                    <button
                                      type="button"
                                      className="run-details-skip-btn"
                                      title={
                                        "Skip this task. Terminal — the task "
                                        + "is given up on (no retry). The "
                                        + "stage proceeds with whatever the "
                                        + "missing task would have produced."
                                      }
                                      aria-label="Skip this task"
                                      onClick={(e) => {
                                        e.stopPropagation();
                                        setSkipOverride((prev) => {
                                          const next = new Set(prev);
                                          next.add(c.call_id);
                                          return next;
                                        });
                                        invoke("skip_call", {
                                          runId,
                                          callId: c.call_id,
                                        }).catch((err) => {
                                          console.error(
                                            "skip_call failed:", err,
                                          );
                                          setSkipOverride((prev) => {
                                            const next = new Set(prev);
                                            next.delete(c.call_id);
                                            return next;
                                          });
                                        });
                                      }}
                                    >
                                      ✕
                                    </button>
                                  ) : null}
                                </span>
                              </td>
                              <td className="numeric">{tok.prompt}</td>
                              <td className="numeric">{tok.payload}</td>
                              <td className="numeric">{tok.reasoning}</td>
                              {/* Wait = request-start → first-token. '—'
                                  for rows with no clean wire-call wait
                                  signal: cache hits never touched the wire;
                                  aborted/skipped have no user-meaningful
                                  first-token reading (an aborted row may
                                  carry a stamped ttft_ms anyway, but the
                                  wait is undefined as "how long before
                                  anything happened").

                                  A pending (in-flight) call is NOT blank:
                                  the wait is shown live. Once the first
                                  token lands, ttft_ms is on the record
                                  (via the mid-flight stream_progress
                                  event) — show the true, now-frozen wait.
                                  Before any token, the accumulating wait
                                  IS the live elapsed-since-start (the same
                                  value the `dur` column ticks, overlaid
                                  every refresh) — show it muted with a
                                  trailing ellipsis so it reads as a
                                  still-running count, not a final number. */}
                              <td className="numeric">{
                                c.cached
                                || outcomeKey === "aborted"
                                || outcomeKey === "skipped"
                                  ? "—"
                                  : outcomeKey === "pending"
                                    ? (c.ttft_ms !== null && c.ttft_ms !== undefined
                                        ? fmtMs(c.ttft_ms)
                                        : (c.duration_ms !== null && c.duration_ms !== undefined
                                            ? <span
                                                className="muted"
                                                title="Call is waiting — accumulating wait so far (request-start → now). Settles to the true wait once the first token arrives."
                                              >{fmtMs(c.duration_ms)}…</span>
                                            : "—"))
                                    : fmtMs(c.ttft_ms)
                              }</td>
                              <td className="numeric">{fmtMs(c.duration_ms)}</td>
                              <td
                                className={`cache-hit-cell ${c.cached ? "yes" : "no"}`}
                                title={
                                  c.cached
                                    ? "This call was served from the prompt-hash cache during the run — no provider call was made."
                                    : "This call was a cache miss; the provider was hit."
                                }
                              >
                                {c.cached ? "yes" : "no"}
                              </td>
                              <td
                                className={`in-cache-cell ${cachedNow ? "yes" : "no"}`}
                                title={
                                  cachedNow
                                    ? "The response is currently stored in the prompt-hash cache. The next matching call will be served from disk."
                                    : "Nothing is stored under this call's cache key right now (never stored, or already busted/wiped)."
                                }
                              >
                                {/* Layout container is an inner span so the
                                    `<td>` itself stays a normal table-cell
                                    and inherits the row's vertical-align.
                                    Putting display:grid on the `<td>`
                                    directly took it out of the row's
                                    centering, so this cell sat at the top
                                    of any tall row. */}
                                <span className="in-cache-cell-content">
                                  {cachedNow && canBust ? (
                                    <>
                                      {/* Span wrapper catches the click
                                          before it bubbles to the row's
                                          chain-toggle handler. CopyButton
                                          itself doesn't take an event arg
                                          so we can't stopPropagation from
                                          inside its onClick. */}
                                      <span onClick={(e) => e.stopPropagation()}>
                                        <CopyButton
                                          inline
                                          borderless
                                          onClick={() => copyCacheEntryToClipboard(
                                            c.stage || "_unknown",
                                            c.cache_key,
                                          )}
                                          label="Copy cache payload"
                                          testId={`cache-copy-${c.call_id}`}
                                        />
                                      </span>
                                      <button
                                        type="button"
                                        className="run-details-bust-btn"
                                        title={
                                          "Remove this call's response from the "
                                          + "prompt-hash cache. The next run that "
                                          + "would have hit this entry will fall "
                                          + "through to the provider."
                                        }
                                        aria-label="Remove from cache"
                                        onClick={(e) => {
                                          e.stopPropagation();
                                          // Optimistic flip: this row's
                                          // "cache" cell goes yes → no
                                          // immediately. The rust-side
                                          // event will refetch and confirm
                                          // (or correct) shortly.
                                          setCachedNowOverride((prev) => {
                                            const next = new Map(prev);
                                            next.set(c.call_id, false);
                                            return next;
                                          });
                                          invoke("bust_llm_cache_entry", {
                                            stage: c.stage || "_unknown",
                                            cacheKey: c.cache_key,
                                          }).catch((err) => {
                                            console.error(
                                              "bust_llm_cache_entry failed:",
                                              err,
                                            );
                                            // On error, restore.
                                            setCachedNowOverride((prev) => {
                                              const next = new Map(prev);
                                              next.set(c.call_id, !!c.cached_now);
                                              return next;
                                            });
                                          });
                                        }}
                                      >
                                        ✕
                                      </button>
                                    </>
                                  ) : (
                                    // Empty cache: render a dash placeholder
                                    // instead of "no" — less visual noise on
                                    // the table when most rows are misses.
                                    <span className="in-cache-label">–</span>
                                  )}
                                </span>
                              </td>
                              <td className="run-details-detail-toggle-cell">
                                <button
                                  type="button"
                                  className="run-details-detail-toggle"
                                  aria-expanded={detailsOpen}
                                  aria-label={detailsOpen ? "Collapse details" : "Expand details"}
                                  title={detailsOpen ? "Hide task details" : "Show task details"}
                                  onClick={(e) => {
                                    e.stopPropagation();
                                    toggleDetails(c.call_id);
                                  }}
                                >
                                  …
                                </button>
                              </td>
                            </tr>,
                            detailsOpen ? (
                              <tr
                                key={`${c.call_id}-details`}
                                className="run-details-call-detail-row"
                              >
                                <td colSpan={13}>
                                  <CallDetailPanel
                                    call={c}
                                    chainTry={
                                      expandable
                                        ? (tryByCallId.get(c.call_id)
                                           ?? null)
                                        : null
                                    }
                                    chainLength={
                                      expandable ? chain.length : null
                                    }
                                  />
                                </td>
                              </tr>
                            ) : null,
                          ].filter(Boolean);
                        });
                        return [...pre, ...__leafRows];
                        });
                      })()}
                    </tbody>
                  </table>
                </div>
              )}
            </section>
            <FullPromptLogs calls={calls} />
          </>
        )}
        <div className="modal-actions">
          <button type="button" className="btn-primary" onClick={onClose}>
            Close
          </button>
        </div>
      </div>
    </div>
  );
}

// Per-row detail panel — colspan'd row beneath each per-call row in
// the dense table. Surfaces the long-tail fields that don't deserve
// their own column (most are present-but-quiet for normal runs):
//
//   request_extras: temperature, reasoning, max_tokens_reserved
//   budget:         stage_cap, max_output, scaffolding
//   timing-tokens:  ttft_ms, ttfr_ms, last_token_ms (streaming worker)
//   token tail:     reasoning_tokens, content_tokens (streaming worker)
//   provider tail:  finish_reason
//   error trace:    error.message + error.traceback (timeout / failure rows)
//   chain raw:      attempt + retry_of_call_id (vs the chain-collapse view)
//   template_hash:  moved from its prior column — same value across
//                   rows for the same template, more useful in detail
//
// Renders as a 2-column key/value grid. Fields with no value (most are
// missing on default runs) collapse to a "—" stub so the panel shape
// stays readable.
function CallDetailPanel({ call, chainTry, chainLength }) {
  const c = call;
  const ex = c.request_extras || {};
  const b = c.budget || {};
  const err = c.error || null;
  // "attempt" surfaced in the panel = chain position when this row
  // is part of a chain (matches the "(try N)" label in the row's
  // call_id column). Pre-fix it showed `c.attempt` which is the
  // wrapper-INTERNAL counter — every fresh wrapper invocation
  // (e.g. a stage-helper sample-N call) starts at 1, so a sample
  // attempt mid-chain showed "attempt 1" while the chain UI
  // labeled it "try 8" (run pd5w call 0065).
  const attemptLabel = chainTry !== null && chainTry !== undefined
    ? (chainLength != null ? `${chainTry} of ${chainLength}` : String(chainTry))
    : (c.attempt != null ? String(c.attempt) : null);
  const rows = [
    ["started_at", c.started_at_iso || null],
    // Backend provider this call ran against (tinfoil / ollama / mlx).
    // Stamped at begin-time so cache-hit and failure paths carry it
    // too; null on legacy records that pre-date the begin-time stamp.
    // Finer-grained than the user-facing `mode` (which folds MLX +
    // Ollama into "local").
    ["provider", c.provider || null],
    ["retry_delay",
      c.retry_delay_ms != null ? `${c.retry_delay_ms}ms` : null],
    ["temperature", ex.temperature],
    ["reasoning", typeof ex.reasoning === "boolean" ? String(ex.reasoning) : null],
    ["max_tokens_reserved", c.max_tokens_reserved],
    ["stage_cap", b.stage_cap],
    ["max_output", b.max_output],
    ["scaffolding", b.scaffolding],
    ["ttft_ms", c.ttft_ms],
    ["ttfr_ms", c.ttfr_ms],
    ["last_token_ms", c.last_token_ms],
    ["finish_reason", c.finish_reason],
    ["reasoning_tokens", c.reasoning_tokens],
    ["reasoning_tokens_source", c.reasoning_tokens_source],
    ["content_tokens", c.content_tokens],
    ["attempt", attemptLabel],
    ["retry_of_call_id", c.retry_of_call_id],
    ["template_hash", c.template_hash],
  ];
  return (
    <div className="run-details-detail-panel">
      <dl className="run-details-detail-grid">
        {rows.map(([k, v]) => (
          <div key={k} className="run-details-detail-pair">
            <dt>{k}</dt>
            <dd>
              {v === null || v === undefined || v === ""
                ? <span className="run-details-detail-empty">—</span>
                : <code>{String(v)}</code>}
            </dd>
          </div>
        ))}
      </dl>
      {/* #1185: a chat tool-dispatch row (web_search / retrieval) carries
          its content-free diagnostics here — result counts, junk/degenerate/
          tied drops, per-lookup shape, and a web failure REASON (missing_key
          vs request_failed) so a fail-soft empty is legible. Numerics only,
          no vault content. */}
      {ex.chat_diag ? (
        <div className="run-details-detail-diag">
          <h4>tool diagnostics</h4>
          <pre className="run-details-detail-diag-body">
            {JSON.stringify(ex.chat_diag, null, 2)}
          </pre>
        </div>
      ) : null}
      {err ? (
        <div className="run-details-detail-error">
          <h4>error</h4>
          {err.class ? <div><code>{err.class}</code></div> : null}
          {err.message ? <pre className="run-details-detail-error-msg">{err.message}</pre> : null}
          <TracebackDetails
            trace={err.traceback}
            preClassName="run-details-detail-error-tb"
          />
        </div>
      ) : (c.success === false && c.llm_status
            && c.llm_status !== "ABORTED" && c.llm_status !== "SKIPPED") ? (
        // A no-exception kernel FAILURE: the `from_status` path finalizes
        // success=false WITHOUT raising, so `error` is null and there's no
        // traceback (injected or real LOAD / OTHER / TIMEOUT_WITH_TOKENS /
        // PARSE_ERROR). The kernel still categorized the outcome in
        // `llm_status`, so surface it in the same red block rather than
        // rendering an empty panel — the row's outcome column carries the
        // load/sizing label, this names the kernel status behind it (#963).
        // ABORTED / SKIPPED are excluded: a cooperative pause/skip is not a
        // failure (its outcome pill already renders neutral-grey), so it must
        // never paint this red block.
        <div className="run-details-detail-error">
          <h4>error</h4>
          <div><code>{c.llm_status}</code></div>
          <pre className="run-details-detail-error-msg">
            kernel-classified failure — no exception raised
          </pre>
        </div>
      ) : null}
    </div>
  );
}

// Section under the per-call table that surfaces the full prompt +
// response for any call where the runner stamped them (Settings →
// Development → Full prompt logging toggle for the stage was ON when
// the run fired). Renders as a collapsed list — each entry expands on
// click to show the messages list and the response text. No-op when
// no calls in the loaded run carry the fields. Disk impact is real;
// the modal lazy-renders content only for calls the user clicks open.
// Multimodal-aware renderer for one captured message's `content`.
// Vision-stage calls stamp content as an OpenAI-multimodal array
// (text parts + image_url parts with base64 data URLs); every other
// stage stamps a plain string. Rendering an array of part-objects
// inside a single <pre> crashes React with "objects are not valid as
// a child."
function FullPromptMessageContent({ content }) {
  if (typeof content === "string") {
    return <pre className="full-prompt-content">{content}</pre>;
  }
  if (Array.isArray(content)) {
    return (
      <>
        {content.map((part, j) => {
          if (part?.type === "text") {
            return (
              <pre key={j} className="full-prompt-content">
                {part.text || ""}
              </pre>
            );
          }
          if (part?.type === "image_url") {
            const url = part?.image_url?.url || "";
            return url ? (
              <img key={j} className="full-prompt-image" src={url} alt="" />
            ) : (
              <pre key={j} className="full-prompt-content">[empty image_url]</pre>
            );
          }
          return (
            <pre key={j} className="full-prompt-content">
              {JSON.stringify(part, null, 2)}
            </pre>
          );
        })}
      </>
    );
  }
  if (content == null) {
    return <pre className="full-prompt-content"></pre>;
  }
  return (
    <pre className="full-prompt-content">
      {JSON.stringify(content, null, 2)}
    </pre>
  );
}


// Copy a cache entry to the system clipboard. The naive form —
// `invoke(...).then(copyToClipboard)` — quietly fails in WKWebView
// (Tauri on macOS): awaiting the invoke promise drops out of the
// click handler's synchronous user-activation window, and
// `navigator.clipboard.writeText` then rejects with a focus/gesture
// error. The documented WebKit escape hatch is
// `navigator.clipboard.write([new ClipboardItem({ "text/plain": <promise> })])`:
// the ClipboardItem accepts a Promise<Blob>, the browser holds the
// activation context across its resolution, and the write lands.
// ClipboardItem is unavailable in jsdom (test env), so the fallback
// path runs there — vitest mocks `navigator.clipboard.writeText` and
// asserts directly against it.
function copyCacheEntryToClipboard(stage, cacheKey) {
  if (typeof ClipboardItem !== "undefined" && navigator.clipboard?.write) {
    const blobPromise = invoke("read_llm_cache_entry", { stage, cacheKey })
      .then((text) => new Blob([text ?? ""], { type: "text/plain" }));
    navigator.clipboard
      .write([new ClipboardItem({ "text/plain": blobPromise })])
      .catch((err) => console.error("clipboard.write cache entry:", err));
    return;
  }
  invoke("read_llm_cache_entry", { stage, cacheKey })
    .then((text) => navigator.clipboard.writeText(text ?? ""))
    .catch((err) => console.error("read_llm_cache_entry / clipboard:", err));
}

// Flatten one logged call into a single plain-text block for clipboard
// paste. Mirrors the on-screen layout (Prompt then Response, role
// headers, message bodies) so what the user copies matches what they
// see — no provider-specific JSON noise. Multimodal vision parts are
// inlined as text (text parts verbatim, image parts as a `[image: url]`
// placeholder) since clipboard text can't carry the bytes.
function fullPromptEntryClipboardText(c) {
  const parts = [];
  if (Array.isArray(c.full_prompt)) {
    parts.push("=== PROMPT ===");
    for (const m of c.full_prompt) {
      const role = (m?.role || "?").toUpperCase();
      parts.push(`--- ${role} ---`);
      if (typeof m?.content === "string") {
        parts.push(m.content);
      } else if (Array.isArray(m?.content)) {
        for (const part of m.content) {
          if (part?.type === "text") {
            parts.push(part.text || "");
          } else if (part?.type === "image_url") {
            parts.push(`[image: ${part?.image_url?.url || ""}]`);
          } else {
            parts.push(JSON.stringify(part, null, 2));
          }
        }
      } else if (m?.content != null) {
        parts.push(JSON.stringify(m.content, null, 2));
      }
    }
  }
  if (typeof c.full_response === "string") {
    parts.push("=== RESPONSE ===");
    parts.push(c.full_response);
  }
  return parts.join("\n\n");
}

function FullPromptLogs({ calls }) {
  const logged = useMemo(
    () => (calls || []).filter(
      (c) => Array.isArray(c.full_prompt) || typeof c.full_response === "string"
    ),
    [calls],
  );
  const [openIds, setOpenIds] = useState(() => new Set());
  if (logged.length === 0) return null;
  const toggle = (id) => {
    setOpenIds((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  };
  return (
    <section className="run-details-section run-details-full-prompt-logs">
      <h3>Full prompt + response logs ({logged.length})</h3>
      <p className="field-hint">
        Captured because Settings → Development → Full prompt logging
        was on for the stage. Disk-heavy by design.
      </p>
      {logged.map((c) => {
        const open = openIds.has(c.call_id);
        return (
          <details
            key={c.call_id}
            open={open}
            className="full-prompt-entry"
            onToggle={(e) => {
              if (e.currentTarget.open !== open) toggle(c.call_id);
            }}
          >
            <summary>
              <code>{c.call_id}</code>{" "}
              <span className="full-prompt-entry-meta">
                {c.stage || "—"} · {c.category || "—"}
              </span>
            </summary>
            {open ? (
              <div className="full-prompt-entry-body">
                {/* Upper-right CopyButton — same affordance the
                    attestation modal uses. Copies prompt + response
                    together as one plain-text block so a debug paste
                    into a chat / scratchpad has both sides in context.
                    The bare CopyButton positions itself absolutely; the
                    parent div is position:relative via CSS. */}
                <CopyButton
                  onClick={() => copyToClipboard(
                    fullPromptEntryClipboardText(c)
                  )}
                  testId={`full-prompt-copy-${c.call_id}`}
                  label="Copy prompt + response"
                />
                {Array.isArray(c.full_prompt) ? (
                  <div className="full-prompt-block">
                    <h4>Prompt</h4>
                    {c.full_prompt.map((m, i) => (
                      <div key={i} className="full-prompt-message">
                        <div className="full-prompt-role">{m.role || "?"}</div>
                        <FullPromptMessageContent content={m.content} />
                      </div>
                    ))}
                  </div>
                ) : null}
                {typeof c.full_response === "string" ? (
                  <div className="full-prompt-block">
                    <h4>Response</h4>
                    <pre className="full-prompt-content">{c.full_response}</pre>
                  </div>
                ) : null}
              </div>
            ) : null}
          </details>
        );
      })}
    </section>
  );
}

// Modal that surfaces files filtered out at staging time (issue #156).
// Informational only — accepted files are already in the staging list
// when this opens. Grouped by reason so a flood of `.DS_Store` doesn't
// drown the one `too large` row that the user actually wants to see.
export function IgnoredFilesModal({ data, onClose }) {
  const { items = [], imported = 0, folder = false } = data || {};
  useEffect(() => {
    const onKey = (e) => {
      if (e.key === "Escape") {
        e.stopPropagation();
        onClose?.();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  // Group by reason for scannability. Reasons are stable strings from
  // validateInputs (`system file (.DS_Store)`, `too large (45.0 MB > 40
  // MB limit)`, …); insertion-order iteration follows first-occurrence
  // order, which roughly mirrors the input order.
  const byReason = new Map();
  for (const r of items) {
    if (!byReason.has(r.reason)) byReason.set(r.reason, []);
    byReason.get(r.reason).push(r);
  }
  // Title reports up to three counts: successfully imported now (only
  // meaningful for a bulk folder load), already-staged duplicates, and
  // validation rejections. Empty clauses drop out, so a pure rejection
  // batch still reads "N files ignored" — unchanged from before
  // duplicates were surfaced here.
  const fileWord = (k) => `${k} file${k === 1 ? "" : "s"}`;
  const folderWord = (k) => `${k} folder${k === 1 ? "" : "s"}`;
  const linkWord = (k) => `${k} link${k === 1 ? "" : "s"}`;
  const dupeCount = items.filter((r) => r.reason === "already imported").length;
  // A folder walk reports a skipped folder as one row, and a link as a
  // link (kind), whatever it points to.
  const ignoredFolders = items.filter((r) => r.kind === "folder").length;
  const ignoredLinks = items.filter((r) => r.kind === "link").length;
  const ignoredFiles = items.length - dupeCount - ignoredFolders - ignoredLinks;
  const ignoredText = [
    ignoredFolders && folderWord(ignoredFolders),
    ignoredFiles && fileWord(ignoredFiles),
    ignoredLinks && linkWord(ignoredLinks),
  ]
    .filter(Boolean)
    .join(", ");
  const title = [
    folder && imported && `${fileWord(imported)} imported`,
    dupeCount && `${fileWord(dupeCount)} already imported`,
    ignoredText && `${ignoredText} ignored`,
  ]
    .filter(Boolean)
    .join(", ");

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div
        className="modal ignored-files-modal"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="modal-header">
          <h2>{title}</h2>
          <button
            type="button"
            className="modal-close"
            onClick={onClose}
            aria-label="Close"
          >
            ✕
          </button>
        </div>
        <p className="modal-lead">
          These weren&apos;t added to the staging list. Hover a row
          to see the full path.
        </p>
        <div className="ignored-files-body">
          {[...byReason.entries()].map(([reason, items]) => (
            <section key={reason} className="ignored-files-group">
              <h3>
                {reason} <span className="ignored-files-count">({items.length})</span>
              </h3>
              <ul>
                {items.map(({ path, kind }) => (
                  <li key={path} title={path}>
                    {basename(path) || path}
                    {kind === "folder" ? "/" : ""}
                  </li>
                ))}
              </ul>
            </section>
          ))}
        </div>
        <div className="modal-actions">
          <button type="button" className="btn-primary" onClick={onClose}>
            OK
          </button>
        </div>
      </div>
    </div>
  );
}
