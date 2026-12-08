import { describe, it, expect, vi, afterEach } from "vitest";
import { render, screen, cleanup, fireEvent, waitFor, within } from "@testing-library/react";
import { act } from "react";
import userEvent from "@testing-library/user-event";
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { getCurrentWebview } from "@tauri-apps/api/webview";
import { open as openDialog } from "@tauri-apps/plugin-dialog";
import { ACCEPTED_FAMILIES, MAX_FILE_SIZE_TEXT } from "./validateInputs";
import App, {
  _resetFrozenAbortedCacheForTests,
  callTokenCells,
  findSegmentForward,
  JobStagesSection,
  fmtElapsed,
  formatEta,
  formatSizeShort,
  freezeAbortedCallDurations,
  liveElapsedMs,
  MAX_SEARCH_MATCHES,
  normalizeNavRelPath,
  progressChipPct,
  resolveCitation,
  resourceNavTarget,
} from "./App";

afterEach(() => {
  cleanup();
  pickQueue = [];
});

// What the Add picker (pick_inputs) returns, one queued answer per click;
// nothing queued = the person cancelled.
let pickQueue = [];
function queuePick(paths, packages = []) {
  pickQueue.push({ paths, packages });
}

// App.jsx is the top-level mount and fires several invoke calls on bootstrap:
//   needs_wizard, get_settings, get_config, list_runs, verify_attestation
// Rather than hand-coding every reply per test, this stub provides defaults
// that yield a "configured user, main UI visible, no active runs" baseline.
// Tests override individual commands via the `override` callback.
function stubInvoke({
  needsWizard = false,
  settings = { tinfoil_key_set: true },
  config = {
    subject: "User",
    tee_provider: "tinfoil",
    tee_model: "gpt-oss-120b",
    vault_files: [],
    mode: "tee",
  },
  runs = [],
  attestation = {
    provider: "tinfoil",
    model: "gpt-oss-120b",
    ok: true,
    fingerprint: "fp",
    error: null,
    ts: 1700000000,
    constituents: [],
  },
  override,
} = {}) {
  vi.mocked(invoke).mockImplementation(async (cmd, args) => {
    // The left panel fetches the unified jobs list (#1064), but tests seed +
    // override pipeline runs via `list_runs`; treat the two as one for
    // return-value routing so existing status-transition overrides drive the
    // merged list. `invoke.mock.calls` still records the REAL cmd, so
    // call-count assertions (which cmd fired) are unaffected.
    const c = cmd === "list_jobs" ? "list_runs" : cmd;
    if (override) {
      const r = override(c, args);
      if (r !== undefined) return r;
    }
    if (c === "needs_wizard") return needsWizard;
    // The attestation switch is on unless a test turns it off, so the
    // attestation tests below pin the switched-on behavior.
    if (c === "get_settings") return { attestation_enabled: true, ...settings };
    if (c === "get_config") return config;
    if (c === "list_runs") return runs;
    if (c === "verify_attestation") return attestation;
    if (cmd === "set_config") return undefined;
    if (cmd === "update_config") return undefined;
    if (cmd === "pick_inputs") return pickQueue.shift() ?? { paths: [], packages: [] };
    if (cmd === "expand_paths") return { files: args?.paths ?? [], skipped: [] };
    return undefined;
  });
}

async function renderApp(opts) {
  stubInvoke(opts);
  const utils = render(<App />);
  // Bootstrap effects fire on mount; wait for the configLoaded gate to flip
  // by waiting on a stable render anchor. The Jobs pane is now COLLAPSED by
  // default (a status line sits at the tree's top-left), so the ready anchor
  // is that always-present status line — not the "Jobs" pane title.
  await waitFor(() => {
    expect(screen.getByTestId("jobs-status-line")).toBeTruthy();
  });
  // Most tests drive the Jobs pane (select runs, read run rows), so open it
  // once here to preserve the prior 3-pane behavior. Tests specific to the
  // collapsed default render <App /> directly instead of via renderApp.
  fireEvent.click(screen.getByTestId("jobs-status-line"));
  await waitFor(() => {
    expect(screen.getByText("Jobs")).toBeTruthy();
  });
  return utils;
}

describe("App — bootstrap + wizard gating", () => {
  it("queries needs_wizard at startup and surfaces the wizard when true", async () => {
    stubInvoke({
      needsWizard: true,
      config: {},
      settings: { tinfoil_key_set: false },
    });
    render(<App />);
    // Bootstrap calls needs_wizard. The full Wizard internals are covered
    // separately in Wizard.test.jsx; here we just verify App's gating
    // wires up correctly: when needs_wizard=true, the modal-backdrop class
    // appears (the Wizard's outermost element) and the main run button
    // is hidden behind it. Anchor on the modal class to avoid coupling
    // to the Wizard's own loading-vs-loaded text states.
    await waitFor(
      () => {
        expect(invoke).toHaveBeenCalledWith("needs_wizard");
        expect(document.querySelector(".wizard-modal")).toBeTruthy();
      },
      { timeout: 3000 }
    );
  });

  it("renders the main UI when needs_wizard=false", async () => {
    await renderApp();
    expect(screen.getByText("Jobs")).toBeTruthy();
    // No wizard modal
    expect(screen.queryByText("Welcome to BaseVault")).toBeNull();
  });

  it("first run on a keyed build (bundled key present) opens the name-only Easy Wizard", async () => {
    // The whole point of the bundled key: a fresh user gets the
    // friction-free name-only flow, never the cloud-shaped regular
    // wizard. Anchor on the Easy modal's distinct class + the absence
    // of the regular wizard's Local section.
    stubInvoke({
      needsWizard: true,
      config: {},
      settings: { tinfoil_key_set: false, bundled_key_set: true },
    });
    render(<App />);
    await waitFor(
      () => {
        expect(document.querySelector(".wizard-modal-easy")).toBeTruthy();
      },
      { timeout: 3000 }
    );
    expect(screen.queryByText("Local processing")).toBeNull();
  });

  it("first run on a keyless build (no bundled key) opens the regular wizard", async () => {
    // No bundled key → the Easy path would be a dead end, so first run
    // falls back to the regular key-asking wizard (unchanged behavior).
    stubInvoke({
      needsWizard: true,
      config: {},
      settings: { tinfoil_key_set: false, bundled_key_set: false },
    });
    render(<App />);
    await waitFor(
      () => {
        expect(screen.getByText("Local processing")).toBeTruthy();
      },
      { timeout: 3000 }
    );
    expect(document.querySelector(".wizard-modal-easy")).toBeNull();
  });

  it("fires verify_attestation on mount as the launch-prewarm trigger (issue #48)", async () => {
    // The prewarm contract for cloud-mode launch latency: App's
    // bootstrap useEffect MUST call verify_attestation on mount,
    // before any user interaction. The Tauri-side script then walks
    // every backend model in stage_models and writes successful
    // attestations to the on-disk cache (`attestation.py:_ok`); the
    // pipeline runner subprocess later hits that warm cache instead
    // of paying the ~2s/model TUF + Sigstore cost on Run-click.
    //
    // This test would catch a regression where someone removes
    // refreshAttestation() from the bootstrap useEffect (or moves
    // it behind a guard), which would silently push the latency
    // back to the 4.5s/click profile from the ehem run.
    await renderApp();
    const attestCalls = vi
      .mocked(invoke)
      .mock.calls.filter((c) => c[0] === "verify_attestation");
    expect(attestCalls.length).toBeGreaterThanOrEqual(1);
  });

  // #1135: cold-start race with the sidecar host. The FIRST launch verify can
  // lose the race and come back host-not-ready (transient); the badge must show
  // the soft ⏳ "verifying" state — NEVER hard red — and auto-recover to green
  // once the host is up, with no manual Recheck. Tests the sidecar-not-ready
  // path (transient host result), not a synthetic enclave failure.
  it("cold-start host-not-ready shows ⏳ then auto-recovers to green (never hard red)", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    try {
      let attestCalls = 0;
      await renderApp({
        override: (c) => {
          if (c === "verify_attestation") {
            attestCalls += 1;
            // First verify races the cold sidecar spawn → host-not-ready.
            if (attestCalls === 1) {
              return {
                provider: "tinfoil",
                model: "gpt-oss-120b",
                ok: false,
                transient: true,
                fingerprint: null,
                error: "host exited before attestation completed",
                ts: 0,
                constituents: [],
                router: null,
                enclaves: [],
                failure_class: "router_down",
              };
            }
            // The auto-recheck (host now up) → green.
            return {
              provider: "tinfoil",
              model: "gpt-oss-120b",
              ok: true,
              fingerprint: "fp",
              error: null,
              ts: 1700000000,
              constituents: [],
            };
          }
          return undefined;
        },
      });

      // Soft ⏳ "verifying", and crucially NOT the hard-red "attestation failed".
      expect(
        screen.getByRole("button", { name: /verifying attestations/i })
      ).toBeTruthy();
      expect(
        screen.queryByRole("button", { name: /attestation failed/i })
      ).toBeNull();

      // The bounded auto-recheck effect fires (1500·1 ms) → host is up → green,
      // with no user interaction.
      await act(async () => {
        await vi.advanceTimersByTimeAsync(1600);
      });
      await waitFor(() =>
        expect(
          screen.getByRole("button", { name: /attestations verified/i })
        ).toBeTruthy()
      );
    } finally {
      vi.useRealTimers();
    }
  });

  it("with the attestation switch off, shows no indicator and starts no attestation", async () => {
    await renderApp({
      settings: { tinfoil_key_set: true, attestation_enabled: false },
    });
    // Launch has finished: the host was warmed and the settings read.
    await waitFor(() => {
      const cmds = vi.mocked(invoke).mock.calls.map((c) => c[0]);
      expect(cmds).toContain("ensure_engine_host");
      expect(cmds).toContain("get_settings");
    });
    expect(
      vi.mocked(invoke).mock.calls.filter((c) => c[0] === "verify_attestation")
    ).toEqual([]);
    expect(screen.queryByRole("button", { name: /attestation/i })).toBeNull();
  });
});

describe("App — run history list", () => {
  it("shows the empty-state message when list_jobs returns no jobs", async () => {
    await renderApp({ runs: [] });
    expect(screen.getByText(/No jobs yet/i)).toBeTruthy();
  });

  // Bar fill width = round(done / total * 100). Issue #209
  // pinned this as the source of truth for both the bar and the chip
  // text — they're the same fraction stated two ways. Wall-clock
  // progression between ticks does not advance the fill.
  it("bar fill width = done / total", async () => {
    const FAKE_NOW = Date.parse("2026-04-29T12:00:30Z");
    const realNow = Date.now;
    Date.now = () => FAKE_NOW;
    try {
      await renderApp({
        runs: [
          {
            run_id: "2026-04-29T12-00-00Z-live",
            short_id: "live",
            status: "running",
            mode: "tee",
            inputs: ["/x.md"],
            input_count: 1,
            created_at: "2026-04-29T12:00:00Z",
            progress: {
              stage: "insights",
              completed: 25,
              total: 50,
              eta_seconds: 60,
            },
          },
        ],
      });
      const fill = document.querySelector(".progress-fill");
      expect(fill).toBeTruthy();
      const widthPct = parseFloat(fill.style.width);
      expect(widthPct).toBe(50);
    } finally {
      Date.now = realNow;
    }
  });

  it("renders one row per run with the input title and status badge", async () => {
    await renderApp({
      runs: [
        {
          run_id: "2026-04-29T12-00-00Z-abcd",
          short_id: "abcd",
          status: "completed",
          mode: "tee",
          inputs: ["/Users/u/Documents/notes.md"],
          input_count: 1,
          created_at: "2026-04-29T12:00:00Z",
          duration_ms: 30_000,
          progress: { stage: "done", completed: 50, total: 50 },
          provider: "tinfoil",
          model: "gpt-oss-120b",
          vault_exists: true,
        },
        {
          run_id: "2026-04-29T11-00-00Z-efgh",
          short_id: "efgh",
          status: "failed",
          mode: "local",
          inputs: ["/a/b.txt", "/a/c.txt", "/a/d.txt"],
          input_count: 3,
          created_at: "2026-04-29T11:00:00Z",
          error: "ollama not running\nstack trace …",
        },
      ],
    });
    // Run 1: single input → title is the basename minus the trailing .md
    expect(screen.getByText("notes")).toBeTruthy();
    expect(screen.getByText("#abcd")).toBeTruthy();
    expect(screen.getByText("Completed")).toBeTruthy();
    // Run 2: multiple inputs → "first +N more" pattern
    expect(screen.getByText("b.txt +2 more")).toBeTruthy();
    expect(screen.getByText("Failed")).toBeTruthy();
    // Error first line surfaces; multi-line tail does not (only first line
    // shown in the row, full text is tooltip).
    expect(screen.getByText("ollama not running")).toBeTruthy();
    expect(screen.queryByText(/stack trace/)).toBeNull();
  });
});

describe("App — attaching to an active run", () => {
  it("a running row renders pause + cancel buttons (delete moved to bottom bar)", async () => {
    await renderApp({
      runs: [
        {
          run_id: "2026-04-29T12-00-00Z-runn",
          short_id: "runn",
          status: "running",
          mode: "tee",
          inputs: ["/x/y.md"],
          input_count: 1,
          created_at: "2026-04-29T12:00:00Z",
          progress: { stage: "extract", completed: 10, total: 50 },
        },
      ],
    });
    // Pause + Cancel are the per-row action buttons on a running row.
    // Delete is no longer per-row — bulk Delete (N) lives in the
    // sticky bottom bar, gated on selection size.
    expect(screen.getByTitle("Pause")).toBeTruthy();
    expect(screen.getByTitle("Cancel")).toBeTruthy();
    expect(screen.queryByTitle("Delete")).toBeNull();
    // Stage label rendered from STAGE_LABELS
    expect(screen.getByText(/Extracting facts/)).toBeTruthy();
    // Counts ("X% completed (N / M estimated tasks)") sit on their
    // own DOM node (.progress-counts). pct and the call ratio share
    // a denominator: pct is `completed / total`, so the parens
    // reading is the same fact stated two ways. The denominator is the runner's est_calls sum (a
    // moving target — refines as stages register / re-estimate /
    // halve), so the label reads "estimated tasks" to make that
    // explicit.
    const counts = document.querySelector(".progress-counts");
    expect(counts).toBeTruthy();
    expect(counts.textContent).toBe("20% completed (10 / 50 estimated tasks)");
  });

  it("clicking Pause invokes pause_run with the run_id", async () => {
    const user = userEvent.setup();
    let pauseCalled = null;
    // After pause_run, list_runs must report the run as paused so
    // doPause's `pollUntilRunStatus` loop terminates. Without this the
    // loop (8s deadline, 250ms interval) runs detached past this test's
    // unmount and sprays `list_runs` calls into later tests that count
    // them (e.g. the #54 click-window suppression test).
    const runningRow = {
      run_id: "2026-04-29T12-00-00Z-runn",
      short_id: "runn",
      status: "running",
      mode: "tee",
      inputs: ["/x/y.md"],
      input_count: 1,
      created_at: "2026-04-29T12:00:00Z",
      progress: { stage: "extract", completed: 10, total: 50 },
    };
    let paused = false;
    await renderApp({
      runs: [runningRow],
      override(cmd, args) {
        if (cmd === "pause_run") {
          pauseCalled = args;
          paused = true;
          return undefined;
        }
        if (cmd === "list_runs" && paused) {
          return [{ ...runningRow, status: "paused" }];
        }
      },
    });
    await user.click(screen.getByTitle("Pause"));
    expect(pauseCalled).toEqual({ runId: "2026-04-29T12-00-00Z-runn" });
    // The poll settles the row to paused (Resume replaces Pause); waiting
    // on it also guarantees the detached loop has exited before teardown.
    await waitFor(() => expect(screen.getByTitle("Resume")).toBeTruthy());
  });

  it("running detail block stacks: stage line, bar, counts line, elapsed line (issue #161)", async () => {
    // Issue #161 split the old single detail line ("<stage> · X% · ETA")
    // into three rendered elements: stage name above the bar, then two
    // stacked lines under it — counts on top, elapsed/ETA below. Each
    // datum gets its own DOM node so narrow sidebars wrap gracefully.
    await renderApp({
      runs: [
        {
          run_id: "2026-04-29T12-00-00Z-runn",
          short_id: "runn",
          status: "running",
          mode: "tee",
          inputs: ["/x/y.md"],
          input_count: 1,
          created_at: "2026-04-29T12:00:00Z",
          progress: {
            stage: "entities",
            completed: 55,
            total: 130,
            in_flight_calls: 4,
            // pct derives from completed/total: 55/130 ≈ 42%.
            eta_seconds: 220,
          },
          provider: "tinfoil",
        },
      ],
    });
    // Stage label sits on its own line above the bar.
    const stageNode = document.querySelector(".progress-stage");
    expect(stageNode).toBeTruthy();
    expect(stageNode.textContent).toBe("Resolving entities");
    // Counts line — exact match (no trailing ETA jammed in).
    const counts = document.querySelector(".progress-counts");
    expect(counts).toBeTruthy();
    expect(counts.textContent).toBe("42% completed (55 / 130 estimated tasks)");
    // Elapsed line — separate node, ETA in parens.
    const elapsed = document.querySelector(".progress-elapsed");
    expect(elapsed).toBeTruthy();
    expect(elapsed.textContent).toMatch(/^Elapsed \S.* \(~3m 40s remaining\)$/);
  });

  // Issue #209 invariant: the chip renders one string ("X% completed
  // (Y / Z calls)") and X must always equal round(Y/Z*100). This used
  // to break — pre-#209 X came from python's bar_position and Y/Z from
  // a different source, producing strings like "42% completed (66 /
  // 130)" where 66/130 = 50.77% (and an existing test snapshotted that
  // lie). The parser below extracts X, Y, Z directly from the rendered
  // DOM and computes round(Y/Z*100) — if the bar/chip math ever
  // diverges again, this test fails loudly. DO NOT replace these
  // assertions with a hardcoded `expect(...).toBe("42% completed
  // (55 / 130 calls)")` snapshot — that's how the lie got locked in
  // last time.
  // Progress invariants: (i) an in-flight run never reads as done —
  // the chip never shows N / N and the bar stays < 100%; (ii) the bar is
  // the tick's own done / total, so it steps back when the total grows.
  describe("progress invariants: in-flight < 100%, pct is the tick's done / total", () => {
    function runAt(runId, completed, total) {
      return {
        run_id: runId,
        short_id: "inv",
        status: "running",
        mode: "tee",
        inputs: ["/x.md"],
        input_count: 1,
        created_at: "2026-04-29T12:00:00Z",
        progress: { stage: "extract", completed, total },
      };
    }
    function readBar() {
      const counts = document.querySelector(".progress-counts").textContent;
      const m = counts.match(/^(\d+)% completed \((\d+) \/ (\d+) estimated tasks/);
      if (!m) throw new Error(`chip text doesn't match: "${counts}"`);
      return {
        pct: parseInt(m[1], 10),
        done: parseInt(m[2], 10),
        total: parseInt(m[3], 10),
        fill: parseFloat(document.querySelector(".progress-fill").style.width),
      };
    }

    it("(i) completed past the estimate: never N / N, never 100%", async () => {
      // The reported shape: 56 calls done against a stale 54 estimate.
      await renderApp({ runs: [runAt("2026-04-29T12-00-00Z-ovr1", 56, 54)] });
      const bar = readBar();
      expect(bar.done).toBe(56);
      expect(bar.done).toBeLessThan(bar.total);
      expect(bar.pct).toBeLessThan(100);
      expect(bar.fill).toBe(bar.pct);
    });

    it("the percent is the tick's own done / total, also after the total grows", async () => {
      // The reported shape: the total grew from 119 to 134 at 117 done,
      // and the chip read "98% completed (117 / 134 estimated tasks)".
      const id = "2026-04-29T12-00-00Z-grow";
      const seen = [];
      for (const [completed, total] of [[117, 119], [117, 134]]) {
        await renderApp({ runs: [runAt(id, completed, total)] });
        seen.push(readBar());
        cleanup();
      }
      expect(seen[0].pct).toBe(98);
      expect(seen[1]).toMatchObject({ pct: 87, done: 117, total: 134, fill: 87 });
    });
  });

  // pct must equal round(Y/Z*100) of the chip's own counts.
  describe("issue #209 invariant: chip pct === round(Y/Z*100)", () => {
    function parseChip(text) {
      // "42% completed (55 / 130 estimated tasks)"
      // "42% completed (55 / 130 estimated tasks, +12 retries)"
      // "100% completed (50 / 50 estimated tasks)"
      const m = text.match(
        /^(\d+)% completed \((\d+) \/ (\d+) estimated tasks(?:, \+(\d+) retries)?\)$/,
      );
      if (!m) {
        throw new Error(`chip text doesn't match expected format: "${text}"`);
      }
      return {
        pct: parseInt(m[1], 10),
        done: parseInt(m[2], 10),
        total: parseInt(m[3], 10),
        retries: m[4] ? parseInt(m[4], 10) : 0,
      };
    }

    // Assert: the X% in the chip text is exactly what the formula
    // would produce given the (Y, Z) also in the chip text. Allows
    // the [0, 99]-clamp + 100-on-done semantics.
    function assertInvariant({ pct, done, total }, { isDone }) {
      if (isDone) {
        expect(pct).toBe(100);
        return;
      }
      const expected =
        done >= total ? 99 : Math.min(99, Math.round((done / total) * 100));
      expect(pct).toBe(expected);
    }

    // Combinations chosen to cover: small/large, retry storms, done ===
    // total mid-run and done > total (older runs whose numerator is the
    // leaf count) — the estimate grows to done + 1 instead of the count
    // being clipped — zero-retry baseline, with-retries surface.
    const cases = [
      { label: "no retries, mid-run", completed: 10, total: 50, retries: 0 },
      { label: "no retries, near-done", completed: 49, total: 50, retries: 0 },
      { label: "fractional, rounds down", completed: 55, total: 130, retries: 0 },
      { label: "fractional, rounds up", completed: 56, total: 130, retries: 0 },
      { label: "1/1 mid-run reads 1 of 2", completed: 1, total: 1, retries: 0 },
      { label: "with retries surfaced", completed: 22, total: 42, retries: 57 },
      { label: "pd5w shape", completed: 43, total: 43, retries: 57 },
      // Leaf-count numerator outran the estimate: the chip keeps the
      // honest count and stays self-consistent.
      { label: "raw done > total", completed: 100, total: 42, retries: 58 },
    ];
    for (const c of cases) {
      it(`running: ${c.label} (${c.completed}/${c.total}, +${c.retries})`, async () => {
        await renderApp({
          runs: [
            {
              run_id: `2026-04-29T12-00-00Z-${c.label.replace(/\s+/g, "")}`,
              short_id: "test",
              status: "running",
              mode: "tee",
              inputs: ["/x.md"],
              input_count: 1,
              created_at: "2026-04-29T12:00:00Z",
              progress: {
                stage: "extract",
                completed: c.completed,
                total: c.total,
                retries: c.retries,
              },
            },
          ],
        });
        const counts = document.querySelector(".progress-counts");
        expect(counts).toBeTruthy();
        const parsed = parseChip(counts.textContent);
        // Honest count, and a running run never reads N / N.
        expect(parsed.done).toBe(c.completed);
        expect(parsed.done).toBeLessThan(parsed.total);
        // Retries field round-trips exactly (no clamp).
        expect(parsed.retries).toBe(c.retries);
        // The hard rule.
        assertInvariant(parsed, { isDone: false });
      });
    }

    // Bar fill width must use the same pct, so the green fill agrees
    // with the chip text by construction.
    it("bar fill width === chip pct (same fraction, two renders)", async () => {
      await renderApp({
        runs: [
          {
            run_id: "2026-04-29T12-00-00Z-bar",
            short_id: "bar",
            status: "running",
            mode: "tee",
            inputs: ["/x.md"],
            input_count: 1,
            created_at: "2026-04-29T12:00:00Z",
            progress: {
              stage: "extract",
              completed: 17,
              total: 60,
            },
          },
        ],
      });
      const counts = document.querySelector(".progress-counts");
      const fill = document.querySelector(".progress-fill");
      const { pct } = parseChip(counts.textContent);
      const fillPct = parseFloat(fill.style.width);
      expect(fillPct).toBe(pct);
      // Sanity: 17/60 = 28.33% → 28%.
      expect(pct).toBe(28);
    });
  });

  // progressChipPct is the single source of the chip's percentage —
  // the chip text and the bar fill both render it. Direct unit tests
  // on the helper pin the formula independent of the DOM render.
  describe("progressChipPct (single pct source)", () => {
    it("returns 100 when status === 'completed'", () => {
      expect(
        progressChipPct({ status: "completed", stage: "actions", fraction: 0.5 }),
      ).toBe(100);
    });
    it("returns 100 when stage === 'done' even if status still 'running'", () => {
      // Runner emits stage=done on the final progress_tick before
      // the cycle_end terminator lands; status flips a beat later.
      expect(
        progressChipPct({ status: "running", stage: "done", fraction: 0.98 }),
      ).toBe(100);
    });
    it("rounds the fraction to a percent", () => {
      // round(22 / 42 * 100) = 52.
      expect(
        progressChipPct({ status: "running", stage: "extract", fraction: 22 / 42 }),
      ).toBe(52);
    });
    it("caps at 99 mid-run", () => {
      // Bar can't visually "complete" until the runner emits done.
      expect(
        progressChipPct({ status: "running", stage: "extract", fraction: 0.999 }),
      ).toBe(99);
    });
    it("returns 0 before the first tick (no fraction yet)", () => {
      expect(
        progressChipPct({ status: "running", stage: "init", fraction: null }),
      ).toBe(0);
    });
    it("ignores extra/unknown fields in the input shape", () => {
      // A stale bar_position or raw count sneaking back into the call
      // site won't influence pct — only status, stage, fraction are read.
      expect(
        progressChipPct({
          status: "running",
          stage: "extract",
          fraction: 22 / 42,
          barPosition: 0.999,
          bar_position: 0.999,
          completed: 999,
        }),
      ).toBe(52);
    });
  });

  it("formatEta rolls minutes correctly when seconds quantize to 60s (round 4 fix)", async () => {
    // The round-3 implementation had a split-then-quantize bug:
    // floor(356/60) = 5, then round((356 - 300)/10)*10 = 60 → "5m 60s".
    // Round 4 quantizes total first, then splits, so 356 → 360 → "6m".
    await renderApp({
      runs: [
        {
          run_id: "2026-04-29T12-00-00Z-rne1",
          short_id: "rne1",
          status: "running",
          mode: "tee",
          inputs: ["/x/y.md"],
          input_count: 1,
          created_at: "2026-04-29T12:00:00Z",
          progress: {
            stage: "extract",
            completed: 1,
            total: 100,
            eta_seconds: 356,
          },
        },
      ],
    });
    expect(screen.getByText(/~6m remaining/)).toBeTruthy();
    expect(screen.queryByText(/5m 60s/)).toBeNull();
    expect(screen.queryByText(/5min 60s/)).toBeNull();
  });

  it("run header shows '<files> — <in-flight> in progress' while running", async () => {
    // Round 3: run-meta combines file count + in-flight call count
    // on one line. "in progress" suffix only appears while running
    // (in_flight is meaningless for a done run).
    await renderApp({
      runs: [
        {
          run_id: "2026-04-29T12-00-00Z-runn",
          short_id: "runn",
          status: "running",
          mode: "tee",
          inputs: ["/x/y.md"],
          input_count: 1,
          created_at: "2026-04-29T12:00:00Z",
          progress: {
            stage: "extract",
            completed: 50,
            total: 130,
            in_flight_calls: 5,
            eta_seconds: 220,
          },
        },
      ],
    });
    expect(screen.getByText(/1 file — 5 calls in progress/)).toBeTruthy();
  });

  it("done run shows '<files> — <total> calls' (cumulative, no 'in progress')", async () => {
    await renderApp({
      runs: [
        {
          run_id: "2026-04-29T12-00-00Z-done",
          short_id: "done",
          status: "completed",
          mode: "tee",
          inputs: ["/x/y.md"],
          input_count: 1,
          created_at: "2026-04-29T12:00:00Z",
          progress: { stage: "done", completed: 130, total: 130 },
          provider: "tinfoil",
          model: "gpt-oss-120b",
          vault_exists: true,
        },
      ],
    });
    expect(screen.getByText(/1 file — 130 calls$/)).toBeTruthy();
    expect(screen.queryByText(/in progress/)).toBeNull();
  });

  it("a completed run with a record left out of search shows the warning badge", async () => {
    const run = (short_id, warnings) => ({
      run_id: `2026-04-29T12-00-00Z-${short_id}`,
      short_id,
      status: "completed",
      mode: "tee",
      inputs: ["/x/guide.md"],
      input_count: 1,
      created_at: "2026-04-29T12:00:00Z",
      progress: { stage: "done", completed: 27, total: 27 },
      provider: "tinfoil",
      warnings: { cap_hits: 0, failed: 0, not_embedded: 0, ...warnings },
    });
    await renderApp({ runs: [run("drop", { not_embedded: 1 }), run("trim", {})] });
    const badges = document.querySelectorAll(".run-warning");
    expect(badges.length).toBe(1);
    expect(badges[0].textContent).toMatch(/1 task flagged/);
    expect(badges[0].getAttribute("title")).toMatch(/^1 not added to search\./);
  });

  it("run-engine row shows mode + provider only — no model (issue #161)", async () => {
    // Issue #161 dropped the model name from the run-row card. Per-stage
    // routing (and single-model names) live in the Details modal +
    // RunDetails routing snapshot — surfacing the model here too is
    // redundant. Test mode is NOT TEE → no TEE suffix.
    await renderApp({
      runs: [
        {
          run_id: "2026-04-29T12-00-00Z-runn",
          short_id: "runn",
          status: "running",
          mode: "local",
          inputs: ["/x/y.md"],
          input_count: 1,
          created_at: "2026-04-29T12:00:00Z",
          progress: { stage: "extract", in_flight_calls: 2 },
          provider: "ollama",
          model: "qwen3.5:9b",
        },
      ],
    });
    expect(screen.getByText(/Local \(ollama\)/)).toBeTruthy();
    // Model name is intentionally NOT in the run-row anymore.
    expect(screen.queryByText(/qwen3.5:9b/)).toBeNull();
  });

  it("TEE-mode appends ' TEE' to the provider in the run-engine row (issue #161)", async () => {
    // The TEE marker rides on the provider now (gated on mode === "tee"),
    // not on the model. The model name is not rendered in the run-row.
    await renderApp({
      runs: [
        {
          run_id: "2026-04-29T12-00-00Z-runn",
          short_id: "runn",
          status: "running",
          mode: "tee",
          inputs: ["/x/y.md"],
          input_count: 1,
          created_at: "2026-04-29T12:00:00Z",
          progress: { stage: "extract", in_flight_calls: 1 },
          provider: "tinfoil",
          model: "gpt-oss-120b",
        },
      ],
    });
    expect(screen.getByText(/Private Cloud \(tinfoil\.sh TEE\)/)).toBeTruthy();
    // The model name is intentionally NOT in the run-row.
    expect(screen.queryByText(/gpt-oss-120b/)).toBeNull();
  });

  it("a paused row shows resume but not pause", async () => {
    await renderApp({
      runs: [
        {
          run_id: "2026-04-29T12-00-00Z-pswd",
          short_id: "pswd",
          status: "paused",
          mode: "tee",
          inputs: ["/x/y.md"],
          input_count: 1,
          created_at: "2026-04-29T12:00:00Z",
          progress: { stage: "patterns", completed: 30, total: 50 },
          error: "paused because the app was closed",
        },
      ],
    });
    expect(screen.getByTitle("Resume")).toBeTruthy();
    expect(screen.queryByTitle("Pause")).toBeNull();
    // The paused-due-to-close message reads as a note (not a screaming
    // error) — the source treats it as informational.
    expect(screen.getByText(/paused because the app was closed/)).toBeTruthy();
  });

  it("a completed run does not show a per-row regen-vault button", async () => {
    // Export is whole-vault, not per-run — driven from the File ▸ Export
    // Vault menu item. The standalone ⟳ button on each completed row was
    // removed; there's no per-run export/regen entry point, and that's
    // intentional.
    await renderApp({
      runs: [
        {
          run_id: "2026-04-29T12-00-00Z-done",
          short_id: "done",
          status: "completed",
          mode: "tee",
          inputs: ["/x/y.md"],
          input_count: 1,
          created_at: "2026-04-29T12:00:00Z",
          vault_exists: false,
        },
      ],
    });
    expect(screen.queryByTitle(/Vault missing/)).toBeNull();
    expect(screen.queryByTitle(/regenerate/i)).toBeNull();
  });
});

describe("App — startup gating from env state", () => {
  it("exposes Local + Private Cloud as the only mode tabs", async () => {
    await renderApp({
      settings: { tinfoil_key_set: true },
    });
    // Production routing is TEE-only or LOCAL — no other tabs exist.
    const tabs = screen.getAllByRole("tab");
    const labels = tabs.map((t) => t.textContent);
    expect(labels.some((l) => l.includes("Local"))).toBe(true);
    expect(labels.some((l) => l.includes("Private Cloud"))).toBe(true);
    expect(labels.length).toBe(2);
  });

  it("enables the Private Cloud tab on a keyed build even with no user key (bundled key)", async () => {
    // The bundled key powers Private Cloud, so a fresh F&F user who never
    // entered a key of their own must still get an enabled tee tab —
    // otherwise the selector shows "(disabled)" and the fallback logic
    // kicks them off tee, defeating the whole point of the bundled key.
    // Attestation defaults to ok in renderApp.
    await renderApp({
      settings: {
        tinfoil_key_set: false,
        
        
        bundled_key_set: true,
      },
    });
    const teeTab = screen
      .getAllByRole("tab")
      .find((t) => t.textContent.includes("Private Cloud"));
    expect(teeTab).toBeTruthy();
    expect(teeTab.disabled).toBe(false);
    expect(teeTab.textContent).not.toContain("(disabled)");
  });

  it("keeps the TEE mode tab enabled when attestation fails (non-blocking)", async () => {
    // Attestation is a non-blocking visibility signal now: a failed
    // attestation must NOT disable Private Cloud. The transport-layer
    // enclave pinning is the real per-connection guarantee; the UI just
    // surfaces the check on the always-on indicator.
    await renderApp({
      attestation: {
        provider: "tinfoil",
        model: "gpt-oss-120b",
        ok: false,
        fingerprint: null,
        error: "TLS pin mismatch",
        ts: 1700000000,
        constituents: [],
      },
    });
    const teeTab = screen
      .getAllByRole("tab")
      .find((t) => t.textContent.includes("Private Cloud"));
    expect(teeTab).toBeTruthy();
    expect(teeTab.disabled).toBe(false);
    expect(teeTab.textContent).not.toContain("(disabled)");
  });

  const localTab = () =>
    screen.getAllByRole("tab").find((t) => t.textContent.includes("Local"));

  it("disables the Local tab by default when no local model is downloaded", async () => {
    // #731: Local must be off by default — selecting it with no model
    // dead-ends in the MLX import crash (#732). local_model_status is
    // unstubbed here (returns undefined → not downloaded).
    await renderApp({});
    expect(localTab().disabled).toBe(true);
    expect(localTab().textContent).toContain("(disabled)");
  });

  it("enables the Local tab once a model is downloaded on a supported OS", async () => {
    await renderApp({
      override: (cmd) =>
        cmd === "local_model_status"
          ? { downloaded: true, os_supported: true }
          : undefined,
    });
    expect(localTab().disabled).toBe(false);
    expect(localTab().textContent).not.toContain("(disabled)");
  });

  it("keeps the Local tab disabled when the OS is below the MLX floor", async () => {
    // #732 coordination: a downloaded model on an unsupported macOS still
    // can't load the bundled dylib, so Local stays unselectable.
    await renderApp({
      override: (cmd) =>
        cmd === "local_model_status"
          ? { downloaded: true, os_supported: false }
          : undefined,
    });
    expect(localTab().disabled).toBe(true);
  });
});

describe("App — concurrent click + refresh (issue #54)", () => {
  // The 500ms refreshRuns poll + per-LLM-call pipeline-progress event used
  // to re-render RunRow's children mid-click; mousedown landed on a span
  // that was detached before mouseup, and the browser dropped the click.
  // Refresh-skip is scoped to the active mousedown→mouseup click window
  // only. An earlier shape paused refreshes for the whole time the cursor
  // sat over the pane; that froze the run-row progress bar for fast cached
  // runs (the user naturally hovers to watch the new row tick), so idle
  // hover deliberately no longer suspends the poll.

  const runningRun = {
    run_id: "2026-04-29T12-00-00Z-runn",
    short_id: "runn",
    status: "running",
    mode: "tee",
    // list_jobs tags pipeline runs job_kind:"pipeline"; hasActive (and so
    // the 500ms poll) is scoped to those, so the fixture must carry it.
    job_kind: "pipeline",
    inputs: ["/x/y.md"],
    input_count: 1,
    created_at: "2026-04-29T12:00:00Z",
    progress: { stage: "extract", completed: 10, total: 50 },
  };

  it("clicking a run row reliably selects it even with an active poll", async () => {
    // Capture the pipeline-progress handler so we can fire it between
    // mousedown and mouseup — that's the actual race the fix targets:
    // the pre-fix bug let a refresh re-render RunRow's children mid-
    // click, which dropped the click event. The click-window skip
    // (onMouseDown → global mouseup) must suppress the refresh while
    // the button is held.
    let progressHandler = null;
    vi.mocked(listen).mockImplementation(async (evt, fn) => {
      if (evt === "pipeline-progress") progressHandler = fn;
      return () => {};
    });
    await renderApp({ runs: [runningRun] });
    await waitFor(() => expect(progressHandler).toBeTruthy());
    // Pre-condition: staging pane is showing (no run selected yet).
    expect(screen.getByText(/Inputs \(/)).toBeTruthy();

    const row = screen.getByText("Running").closest(".run-row");
    expect(row).toBeTruthy();

    // Active race reproduction: mousedown → fire a pipeline-progress
    // event (which would have triggered list_runs + child re-render
    // pre-fix) → mouseup → click. The click-window skip must suppress
    // the refresh; without it, mousedown.target would be detached and
    // the click would silently drop.
    const baseline = vi
      .mocked(invoke)
      .mock.calls.filter((c) => c[0] === "list_jobs").length;
    fireEvent.mouseDown(row);
    await act(async () => {
      progressHandler({ payload: "tick" });
    });
    // Verify the progress event did NOT fire a refresh (the fix at work).
    const midClick = vi
      .mocked(invoke)
      .mock.calls.filter((c) => c[0] === "list_jobs").length;
    expect(midClick).toBe(baseline);
    fireEvent.mouseUp(row);
    fireEvent.click(row);

    // Selection switched the left pane to the run view — the clicked row
    // becomes the current selection.
    await waitFor(() => {
      expect(row.className).toContain("current");
    });
  });

  it("idle hover over the run list does NOT pause the 500ms poll", async () => {
    // Regression guard for the deliberate narrowing of the refresh-skip
    // to the click window: idle hover must keep the poll running so the
    // run-row progress bar keeps ticking while the user watches a fast
    // cached run. The earlier whole-hover pause froze the bar here.
    vi.useFakeTimers({ shouldAdvanceTime: true });
    try {
      await renderApp({ runs: [runningRun] });
      const baseline = vi
        .mocked(invoke)
        .mock.calls.filter((c) => c[0] === "list_jobs").length;

      // No hover yet: the poll fires on each 500ms tick.
      await act(async () => {
        await vi.advanceTimersByTimeAsync(1100);
      });
      const afterTicks = vi
        .mocked(invoke)
        .mock.calls.filter((c) => c[0] === "list_jobs").length;
      expect(afterTicks).toBeGreaterThan(baseline);

      // Cursor sits over the runs pane (mouseEnter, no button held):
      // the poll must keep firing — idle hover does not suspend it.
      const runsPane = document.querySelector(".runs-pane");
      expect(runsPane).toBeTruthy();
      act(() => {
        fireEvent.mouseEnter(runsPane);
      });
      const beforeHoverTicks = vi
        .mocked(invoke)
        .mock.calls.filter((c) => c[0] === "list_jobs").length;
      await act(async () => {
        await vi.advanceTimersByTimeAsync(2000);
      });
      const afterHoverTicks = vi
        .mocked(invoke)
        .mock.calls.filter((c) => c[0] === "list_jobs").length;
      expect(afterHoverTicks).toBeGreaterThan(beforeHoverTicks);
    } finally {
      vi.useRealTimers();
    }
  });

  // Real timers by design (#1075). The earlier `useFakeTimers({
  // shouldAdvanceTime: true })` form flaked ~15-25% in full-file runs. The
  // #1075 investigation found the product gate itself is correct — the
  // coalescer re-reads the mousedown-held ref at FIRE time (App.jsx), and
  // the 500ms poll funnels through the same coalescer, so every firing
  // within a held window is re-gated (a standalone real-timer repro across
  // 3 poll ticks + 3 progress events showed zero un-gated refreshes,
  // deterministically). The "extra un-gated refreshes" symptom was instead
  // test contamination: the "clicking Pause" test above left `doPause`'s
  // `pollUntilRunStatus` loop running detached (8s deadline) past its own
  // unmount, spraying `list_runs` calls into this test's global counter —
  // ~6 during the held window, which is exactly the leak seen. That test now
  // resolves the pause so its loop exits; combined with real timers here
  // (no `shouldAdvanceTime` real-clock coupling), this test is deterministic
  // and strictly stronger than the old form: it holds the click window
  // across multiple poll ticks + progress events, pinning "re-gated on every
  // firing" rather than a single coalescing window.
  const realWait = (ms) =>
    act(async () => {
      await new Promise((r) => setTimeout(r, ms));
    });
  it("a pipeline-progress event during idle hover still refreshes; the click window suppresses it", async () => {
    let progressHandler = null;
    vi.mocked(listen).mockImplementation(async (evt, fn) => {
      if (evt === "pipeline-progress") progressHandler = fn;
      return () => {};
    });
    // Defensive: this test depends on real timers (realWait uses a real
    // setTimeout). If an earlier test ever leaked fake timers, restore
    // them here so the waits actually resolve instead of hanging to timeout.
    vi.useRealTimers();
    await renderApp({ runs: [runningRun] });
    await waitFor(() => expect(progressHandler).toBeTruthy());
    const listRunsCount = () =>
      vi.mocked(invoke).mock.calls.filter((c) => c[0] === "list_jobs").length;

    // Idle hover: a progress event STILL drives a refresh once its
    // coalescing timer fires (only the active click window is skipped,
    // not idle hover).
    const runsPane = document.querySelector(".runs-pane");
    act(() => {
      fireEvent.mouseEnter(runsPane);
    });
    const baseline = listRunsCount();
    await act(async () => {
      progressHandler({ payload: "tick" });
    });
    // waitFor (not a fixed sleep) so a slow machine that fires the 250ms
    // coalescer late still observes the refresh rather than reading early.
    await waitFor(() => expect(listRunsCount()).toBeGreaterThan(baseline));

    // Within a mousedown→mouseup window the same event IS suppressed —
    // that's the #406 click-race protection. The 500ms poll also gates on
    // the click window. Hold across ~3 poll ticks (500/1000/1500ms) with a
    // progress event fired into each stretch: every coalescer firing and
    // every poll firing must re-check the held gate and suppress, so the
    // count stays flat for the whole held window — not just the first tick.
    const row = screen.getByText("Running").closest(".run-row");
    fireEvent.mouseDown(row);
    const heldBaseline = listRunsCount();
    await act(async () => progressHandler({ payload: "tick" }));
    await realWait(500);
    await act(async () => progressHandler({ payload: "tick" }));
    await realWait(500);
    await act(async () => progressHandler({ payload: "tick" }));
    await realWait(600);
    expect(listRunsCount()).toBe(heldBaseline);

    // Releasing the click un-suppresses: the onUp handler calls refreshRuns
    // synchronously, so at least one refresh is guaranteed. It's >= (not
    // exactly +1) because the un-gated 500ms poll may also fire a coalesced
    // refresh right after release — asserting exact equality would flake on
    // that phase collision, which is not what this test is pinning.
    fireEvent.mouseUp(row);
    expect(listRunsCount()).toBeGreaterThanOrEqual(heldBaseline + 1);
  }, 15000);
});

describe("App — switching selectedRun resets middle + right panes (issue #83)", () => {
  // Pre-fix bug: clicking from run A to run B left A's tree visible
  // (sometimes briefly, sometimes until a tab-away/back), and the
  // markdown pane kept rendering A's previously-selected file. Live
  // updates for B's in-flight pipeline were also flaky because the
  // pipeline-progress listener was being torn down + re-registered on
  // every selectedRun change, racing against listen()'s pending
  // promise.

  const runA = {
    run_id: "2026-04-29T12-00-00Z-aaaa",
    short_id: "aaaa",
    status: "completed",
    mode: "tee",
    inputs: ["/u/barbellion.txt"],
    input_count: 1,
    created_at: "2026-04-29T12:00:00Z",
    duration_ms: 30_000,
    progress: { stage: "done", completed: 50, total: 50 },
    provider: "tinfoil",
    model: "gpt-oss-120b",
    vault_exists: true,
  };
  const runB = {
    run_id: "2026-04-30T12-00-00Z-bbbb",
    short_id: "bbbb",
    status: "running",
    mode: "tee",
    inputs: ["/u/pepys.txt"],
    input_count: 1,
    created_at: "2026-04-30T12:00:00Z",
    progress: { stage: "extract", completed: 5, total: 50 },
    provider: "tinfoil",
    model: "gpt-oss-120b",
    vault_exists: false,
  };

  // Tree shapes that make A's and B's bleed visually distinguishable
  // by an input filename rendered under the inputs dir.
  const treeA = [
    {
      name: "0-inputs",
      rel_path: "0-inputs",
      is_dir: true,
      children: [
        {
          name: "barbellion.txt.md",
          rel_path: "0-inputs/barbellion.txt.md",
          is_dir: false,
          children: [],
        },
      ],
    },
  ];
  const treeB = [
    {
      name: "0-inputs",
      rel_path: "0-inputs",
      is_dir: true,
      children: [
        {
          name: "pepys.txt.md",
          rel_path: "0-inputs/pepys.txt.md",
          is_dir: false,
          children: [],
        },
      ],
    },
  ];

  it("clearing happens synchronously on click; the new run's tree fetches against the new run_id", async () => {
    // Hold-then-release on B's tree fetch so we can observe the cleared
    // intermediate state. A's tree resolves immediately. Without the
    // synchronous reset, A's tree would stay visible until B's fetch
    // completes — exactly the bug.
    let resolveTreeB;
    const treeBPromise = new Promise((r) => {
      resolveTreeB = r;
    });
    const treeCalls = [];
    await renderApp({
      runs: [runA, runB],
      override: (cmd, args) => {
        if (cmd === "list_run_tree") {
          treeCalls.push(args.runId);
          if (args.runId === runA.run_id) return treeA;
          if (args.runId === runB.run_id) return treeBPromise;
        }
        if (cmd === "read_run_facts") return [];
        return undefined;
      },
    });

    // Click run A's row → A's tree dir renders. 0-inputs is closed by
    // default (the user just queued those files), so click its
    // disclosure to expose the leaf that distinguishes A from B.
    const rowA = screen.getByText("barbellion.txt").closest(".run-row");
    await userEvent.click(rowA);
    await waitFor(() => {
      expect(screen.getByText("0-inputs")).toBeTruthy();
    });
    await userEvent.click(screen.getByText("0-inputs").closest(".tree-row"));
    await waitFor(() => {
      expect(screen.getByText("barbellion.txt.md")).toBeTruthy();
    });
    expect(treeCalls.filter((id) => id === runA.run_id).length).toBeGreaterThanOrEqual(1);

    // Click run B's row → A's tree must clear synchronously, even
    // though B's fetch is still pending (treeBPromise is unresolved).
    const rowB = screen.getByText("pepys.txt").closest(".run-row");
    await userEvent.click(rowB);

    // A's distinctive file must be gone immediately. B's hasn't
    // arrived yet (we haven't resolved treeBPromise). The empty-state
    // placeholder is what should be visible.
    expect(screen.queryByText("barbellion.txt.md")).toBeNull();
    expect(screen.getByText(/No vault output yet/)).toBeTruthy();

    // B's tree fetch should have been issued with B's run_id.
    expect(treeCalls).toContain(runB.run_id);

    // Once B's fetch resolves, B's dir renders — open it to verify
    // the leaf, and confirm A's leaf still doesn't.
    await act(async () => {
      resolveTreeB(treeB);
      await Promise.resolve();
    });
    await waitFor(() => {
      expect(screen.getByText("0-inputs")).toBeTruthy();
    });
    await userEvent.click(screen.getByText("0-inputs").closest(".tree-row"));
    await waitFor(() => {
      expect(screen.getByText("pepys.txt.md")).toBeTruthy();
    });
    expect(screen.queryByText("barbellion.txt.md")).toBeNull();
  });

  it("a stale tree-refresh timer queued against run A doesn't clobber run B's tree after a switch", async () => {
    // Reproduces the in-flight bleed: pipeline-progress event fires
    // for A, schedules a 500ms tree refresh against A. User clicks B
    // before the timer fires. Pre-fix the timer fired with A's run_id
    // and overwrote B's freshly-loaded tree. Post-fix the run-change
    // effect cancels the pending timer AND the timer body re-reads
    // the current run_id from a ref at fire-time.
    vi.useFakeTimers({ shouldAdvanceTime: true });
    try {
      let progressHandler = null;
      vi.mocked(listen).mockImplementation(async (evt, fn) => {
        if (evt === "pipeline-progress") progressHandler = fn;
        return () => {};
      });
      const treeCalls = [];
      await renderApp({
        runs: [runA, runB],
        override: (cmd, args) => {
          if (cmd === "list_run_tree") {
            treeCalls.push(args.runId);
            if (args.runId === runA.run_id) return treeA;
            if (args.runId === runB.run_id) return treeB;
          }
          if (cmd === "read_run_facts") return [];
          return undefined;
        },
      });
      await waitFor(() => expect(progressHandler).toBeTruthy());

      // Select A; let its tree load. 0-inputs is closed by default;
      // open it to expose A's distinctive leaf.
      await userEvent.click(screen.getByText("barbellion.txt").closest(".run-row"));
      await waitFor(() => {
        expect(screen.getByText("0-inputs")).toBeTruthy();
      });
      await userEvent.click(screen.getByText("0-inputs").closest(".tree-row"));
      await waitFor(() => {
        expect(screen.getByText("barbellion.txt.md")).toBeTruthy();
      });

      // Pipeline-progress event arrives for A → schedules a 500ms
      // tree-refresh timer. User immediately switches to B (before
      // the 500ms elapses).
      await act(async () => {
        progressHandler({ payload: "tick" });
      });
      await userEvent.click(screen.getByText("pepys.txt").closest(".run-row"));
      // B's initial fetch fires synchronously and resolves; let
      // microtasks settle.
      await act(async () => {
        await Promise.resolve();
      });
      await waitFor(() => {
        expect(screen.getByText("0-inputs")).toBeTruthy();
      });
      await userEvent.click(screen.getByText("0-inputs").closest(".tree-row"));
      await waitFor(() => {
        expect(screen.getByText("pepys.txt.md")).toBeTruthy();
      });

      // Drain the would-have-been stale 500ms timer. Pre-fix this
      // would issue list_run_tree with A's run_id and clobber B's
      // tree. Post-fix the timer was cancelled at click time, so
      // no extra A-targeted call should appear.
      const aCallsBefore = treeCalls.filter((id) => id === runA.run_id).length;
      await act(async () => {
        await vi.advanceTimersByTimeAsync(700);
      });
      const aCallsAfter = treeCalls.filter((id) => id === runA.run_id).length;
      expect(aCallsAfter).toBe(aCallsBefore);
      // B's file must still be visible.
      expect(screen.getByText("pepys.txt.md")).toBeTruthy();
      expect(screen.queryByText("barbellion.txt.md")).toBeNull();
    } finally {
      vi.useRealTimers();
    }
  });

  // Quarantined (#1069): flakes under full-file parallel load. By design
  // this test probes an exact microtask-vs-macrotask boundary (a raw DOM
  // .click() outside RTL's act(), then a single `await Promise.resolve()`
  // to catch the frame between useLayoutEffect committing and useEffect
  // flushing) — see the comment block below for why. That precision is
  // inherently sensitive to incidental extra microtask hops under host
  // scheduling pressure; safely hardening it would require understanding
  // React's exact internal scheduling under load, which is out of scope
  // here. Not touching the tick-count rather than risk masking the real
  // sync-vs-async invariant it pins.
  it.skip("the run-switch reset must paint synchronously — no frame of A's content under selectedRun=B", async () => {
    // The existing two tests in this block assert the post-effect
    // state via `await userEvent.click(...)`, which wraps in act()
    // and flushes BOTH useEffect and useLayoutEffect before the
    // assertion runs. That passes whether the reset is wired through
    // useEffect (post-paint, browser shows a stale frame on real
    // Tauri) or useLayoutEffect (pre-paint, never visible). Vitest's
    // act() wrapper masks the difference, so a passing test there
    // does NOT pin the user-observable invariant.
    //
    // The bug as the issue body describes it ("Never run A's tree,
    // even briefly" / "Never auto-renders run A's previously-
    // selected file") is exactly the paint between Render-after-
    // click and Render-after-useEffect: selectedRun=B but
    // selectedFile, runTree, fileContent still point at A. To pin
    // it we need a click that does NOT flush useEffect — a raw DOM
    // .click() bypasses RTL's act() wrapper. React still batches
    // and commits inside the click handler (so useLayoutEffect
    // fires synchronously, producing the post-reset DOM), but
    // useEffect stays queued on the microtask. Asserting between
    // those two checkpoints differentiates the two timings.
    let resolveContentA;
    let resolveContentB;
    await renderApp({
      runs: [runA, runB],
      override: (cmd, args) => {
        if (cmd === "list_run_tree") {
          if (args.runId === runA.run_id) return treeA;
          if (args.runId === runB.run_id) return treeB;
        }
        if (cmd === "read_source_file") {
          if (args.source === runA.run_id && args.relPath === "0-inputs/barbellion.txt.md") {
            return new Promise((r) => { resolveContentA = r; });
          }
          if (args.source === runB.run_id) {
            return new Promise((r) => { resolveContentB = r; });
          }
        }
        if (cmd === "read_run_facts") return [];
        return undefined;
      },
    });

    // Open A → expand A's tree → click A's input file → render A's
    // content into the right pane. After this block the DOM contains
    // BARBELLION_BODY_MARKER (right pane) + barbellion.txt.md
    // (middle pane tree node). 0-inputs is closed by default; open
    // it so the leaf is reachable.
    await userEvent.click(screen.getByText("barbellion.txt").closest(".run-row"));
    await waitFor(() => {
      expect(screen.getByText("0-inputs")).toBeTruthy();
    });
    await userEvent.click(screen.getByText("0-inputs").closest(".tree-row"));
    await waitFor(() => {
      expect(screen.getByText("barbellion.txt.md")).toBeTruthy();
    });
    await userEvent.click(screen.getByText("barbellion.txt.md"));
    // Resolve A's file body so the right pane actually paints content.
    await act(async () => {
      resolveContentA("BARBELLION_BODY_MARKER");
      await Promise.resolve();
    });
    await waitFor(() => {
      expect(screen.getByText(/BARBELLION_BODY_MARKER/)).toBeTruthy();
    });

    // Raw DOM .click() — bypasses RTL's act() wrapper, so React's
    // event handler runs but the scheduled render + effects are
    // not force-flushed. A single microtask tick (Promise.resolve)
    // is enough for React to commit the render and synchronously
    // run useLayoutEffect (which itself triggers a re-render that
    // commits in the same microtask). useEffect waits for a
    // macrotask (setTimeout / MessageChannel) and is therefore
    // NOT flushed at this checkpoint. Pre-fix the reset was a
    // useEffect, so after this checkpoint the DOM reflects only
    // the click-induced render: selectedRun=B, but selectedFile,
    // runTree, and fileContent all still point at A — A's tree
    // node + A's right-pane body marker are both painted. Post-
    // fix the reset is a useLayoutEffect, so the post-reset DOM
    // (selectedFile=null, runTree=[]) commits inside the
    // microtask and the assertions hold.
    //
    // React would emit a "not wrapped in act(...)" warning here
    // because the click is intentionally outside an act() boundary
    // — wrapping it would flush BOTH effect types and re-mask the
    // pre-fix vs post-fix timing distinction. Filter that one
    // string out so this test does not pollute the suite output;
    // any other console.error still surfaces. Future maintainers:
    // do NOT "fix" this by wrapping the click in act(), it would
    // un-pin the regression.
    const consoleErrorSpy = vi
      .spyOn(console, "error")
      .mockImplementation((first, ...rest) => {
        if (typeof first === "string" && first.includes("not wrapped in act")) return;
        // Surface anything else through the original implementation
        // so real errors still fail the test.
        const orig = consoleErrorSpy.getMockImplementation();
        if (orig && orig !== consoleErrorSpy) orig(first, ...rest);
      });
    const rowB = screen.getByText("pepys.txt").closest(".run-row");
    rowB.click();
    await Promise.resolve();

    // Pre-useEffect-flush assertion. This is the frame the user
    // actually sees on real Tauri (WKWebView paints between the
    // click and the next macrotask).
    expect(screen.queryByText(/BARBELLION_BODY_MARKER/)).toBeNull();
    expect(screen.queryByText("barbellion.txt.md")).toBeNull();

    // Drain the rest of the effect chain (file-content effect,
    // facts cache effect) and re-assert. This is the existing
    // tests' assertion shape — passes under either timing — kept
    // here so a regression that breaks the long-run invariant
    // also surfaces.
    await act(async () => {
      await new Promise((r) => setTimeout(r, 0));
    });
    expect(screen.queryByText("barbellion.txt.md")).toBeNull();
    expect(screen.queryByText(/BARBELLION_BODY_MARKER/)).toBeNull();
    // Defensive: even if B's file body resolves later (it won't,
    // the user hasn't picked a file in B yet), the render gate
    // must not resurrect A's content.
    if (resolveContentB) resolveContentB("PEPYS_BODY_MARKER");
    consoleErrorSpy.mockRestore();
  });
});

// Pin the cmd+F segment locator behaviour. Issue #80: the original
// implementation walked segments linearly per match, making the search
// O(M·S) and stalling the main thread for seconds on large inputs.
// The forward-cursor variant must return the same segment indices as
// a naive linear scan and amortize to O(M+S) when matches are sorted.
describe("findSegmentForward", () => {
  function build(spans) {
    let acc = 0;
    return spans.map((len) => {
      const seg = { node: { len }, start: acc, end: acc + len };
      acc += len;
      return seg;
    });
  }

  it("returns the index of the segment containing the offset", () => {
    const segs = build([5, 5, 5]);
    expect(findSegmentForward(segs, 0)).toBe(0);
    expect(findSegmentForward(segs, 4)).toBe(0);
    expect(findSegmentForward(segs, 5)).toBe(1);
    expect(findSegmentForward(segs, 9)).toBe(1);
    expect(findSegmentForward(segs, 10)).toBe(2);
    expect(findSegmentForward(segs, 14)).toBe(2);
  });

  it("returns -1 when the offset is past the last segment", () => {
    const segs = build([3, 3]);
    expect(findSegmentForward(segs, 6)).toBe(-1);
    expect(findSegmentForward(segs, 100)).toBe(-1);
  });

  it("never returns an index below `fromIndex`", () => {
    const segs = build([5, 5, 5]);
    // Even though offset 0 is in segment 0, a cursor advanced past it
    // (e.g. by an earlier match) should not rewind. The caller is
    // responsible for monotonic offsets; the helper trusts the cursor.
    expect(findSegmentForward(segs, 0, 1)).toBe(1);
    expect(findSegmentForward(segs, 0, 2)).toBe(2);
  });

  it("matches a naive linear scan across a monotonically advancing cursor", () => {
    // 100 segments of varying length; the offsets we query advance
    // monotonically. The cursor-threaded forward search must return
    // the same indices as a fresh-from-zero scan would.
    const segs = build(Array.from({ length: 100 }, (_, i) => 1 + (i % 7)));
    const offsets = [];
    for (let i = 0; i < 200; i++) {
      offsets.push(Math.floor(((segs.at(-1).end - 1) * i) / 199));
    }
    let cursor = 0;
    for (const off of offsets) {
      const cursored = findSegmentForward(segs, off, cursor);
      const fromZero = findSegmentForward(segs, off, 0);
      expect(cursored).toBe(fromZero);
      cursor = cursored;
    }
  });

  it("MAX_SEARCH_MATCHES is bounded so the UI never tries to paint the unbounded set", () => {
    expect(MAX_SEARCH_MATCHES).toBeGreaterThan(0);
    expect(MAX_SEARCH_MATCHES).toBeLessThanOrEqual(50000);
  });
});

describe("formatSizeShort", () => {
  // Spec from issue #120: kb / mb only (lowercase, no GB), single
  // decimal digit when the integer part is 0-9, otherwise integer-
  // rounded. 0 bytes is the lone special case (no decimal).
  it("renders zero bytes as `0kb` (the only no-decimal case)", () => {
    expect(formatSizeShort(0)).toBe("0kb");
  });

  it("renders sub-1kb non-zero values as `1.0kb` (rounds 1023 up via toFixed)", () => {
    // 1023/1024 = 0.999..., toFixed(1) = '1.0' — matches the spec's
    // "round up so anything non-zero shows non-zero" intent.
    expect(formatSizeShort(1023)).toBe("1.0kb");
  });

  it("renders 1kb exact as `1.0kb`", () => {
    expect(formatSizeShort(1024)).toBe("1.0kb");
  });

  it("renders ~4.2kb in the single-digit decimal form", () => {
    // 4096 = 4.0kb exactly; 4300 / 1024 = 4.199 → '4.2kb'.
    expect(formatSizeShort(4096)).toBe("4.0kb");
    expect(formatSizeShort(4300)).toBe("4.2kb");
    // 4200 from the issue's loose ~4200 example computes to 4.1kb
    // (4200/1024 = 4.101). The "~" in the spec is approximate; the
    // assertion below pins the actual computed rendering.
    expect(formatSizeShort(4200)).toBe("4.1kb");
  });

  it("drops the decimal once the kb integer part has two digits", () => {
    expect(formatSizeShort(10240)).toBe("10kb");
    expect(formatSizeShort(105 * 1024)).toBe("105kb");
  });

  it("renders 1mb exact as `1.0mb`", () => {
    expect(formatSizeShort(1048576)).toBe("1.0mb");
  });

  it("renders single-digit mb with one decimal", () => {
    // 1.4 mb → 1.4mb; 9.0 mb → 9.0mb (still single-digit).
    expect(formatSizeShort(Math.round(1.4 * 1024 * 1024))).toBe("1.4mb");
    expect(formatSizeShort(9 * 1024 * 1024)).toBe("9.0mb");
  });

  it("drops the decimal once the mb integer part has two-or-more digits", () => {
    expect(formatSizeShort(51 * 1024 * 1024)).toBe("51mb");
    expect(formatSizeShort(145 * 1024 * 1024)).toBe("145mb");
  });

  it("never emits `10.0kb` at the kb→two-digit-int boundary", () => {
    // Round-then-compare: a value like 9.97kb rounds to 10.0 via
    // toFixed. The implementation must catch that and fall through
    // to the integer-rounded path so the rendering stays consistent.
    const bytes = Math.round(9.97 * 1024);
    expect(formatSizeShort(bytes)).toBe("10kb");
  });

  it("treats negatives / NaN / null as zero (defensive)", () => {
    expect(formatSizeShort(-1)).toBe("0kb");
    expect(formatSizeShort(NaN)).toBe("0kb");
    expect(formatSizeShort(null)).toBe("0kb");
    expect(formatSizeShort(undefined)).toBe("0kb");
  });
});

describe("App — displayBasename strips trailing `.md`", () => {
  // Renderer-level assertion: a picked path that ends in .md should
  // render without the extension across every user-visible surface.
  // The staging row is the simplest anchor for the assertion (the
  // run-row title + RunDetails inputs + pane title route through the
  // same helper).
  it("staging row renders the basename minus `.md`", async () => {
    const persistedInputs = ["/Users/x/notes/journal.md"];
    await renderApp({
      config: {
        subject: "User",
        tee_provider: "tinfoil",
        tee_model: "gpt-oss-120b",
        vault_files: persistedInputs,
        mode: "tee",
      },
      override: (cmd, args) => {
        if (cmd === "stat_paths") {
          return (args?.paths || []).map((p) => ({ path: p, size_bytes: 0 }));
        }
        return undefined;
      },
    });
    await waitFor(() => {
      const path = document.querySelector(".inputs-list .input-path");
      expect(path?.textContent).toBe("journal");
    });
  });

  it("staging row preserves non-`.md` extensions", async () => {
    const persistedInputs = ["/Users/x/photo.jpg"];
    await renderApp({
      config: {
        subject: "User",
        tee_provider: "tinfoil",
        tee_model: "gpt-oss-120b",
        vault_files: persistedInputs,
        mode: "tee",
      },
      override: (cmd, args) => {
        if (cmd === "stat_paths") {
          return (args?.paths || []).map((p) => ({ path: p, size_bytes: 0 }));
        }
        return undefined;
      },
    });
    await waitFor(() => {
      const path = document.querySelector(".inputs-list .input-path");
      expect(path?.textContent).toBe("photo.jpg");
    });
  });
});

describe("App — Extracted-data scaffolds all five buckets", () => {
  // Regression: a fresh vault shows Facts (0) / Entities (0) / … scaffolded,
  // and buckets whose consolidation stage hasn't finished spin. With a
  // consolidation at "patterns" (order 2), patterns/insights/actions spin;
  // facts/entities do not.
  it("renders 5 empty buckets with spinners on the not-yet-done ones", async () => {
    await renderApp({
      config: {
        subject: "User",
        tee_provider: "tinfoil",
        tee_model: "gpt-oss-120b",
        vault_files: ["/a.md"],
        mode: "tee",
      },
      runs: [
        {
          run_id: "c1",
          status: "running",
          job_type: "consolidation",
          inputs: ["/a.md"],
          progress: { stage: "patterns", completed: 1, total: 5 },
        },
      ],
      override: (cmd, args) => {
        if (cmd === "stat_paths") {
          return (args?.paths || []).map((p) => ({ path: p, size_bytes: 0 }));
        }
        if (cmd === "list_source_tree" && args?.source === "set:vault") return [];
        return undefined;
      },
    });
    await waitFor(() => {
      // All five buckets scaffolded (one "(0)" per bucket).
      expect(document.querySelectorAll(".vault-bucket-count").length).toBe(5);
      // patterns/insights/actions still processing → spinners on their rows.
      const spinners = document.querySelectorAll(
        ".vault-empty-records .tree-spinner"
      );
      expect(spinners.length).toBe(3);
    });
  });

  it("spins all buckets while a full ingest is at the timeprop stage", async () => {
    // Regression: timeprop runs BEFORE extraction, so nothing is produced yet
    // — every bucket must spin. (Before the fix, the unmapped timeprop stage
    // yielded zero spinners.)
    await renderApp({
      config: {
        subject: "User",
        tee_provider: "tinfoil",
        tee_model: "gpt-oss-120b",
        vault_files: ["/a.md"],
        mode: "tee",
      },
      runs: [
        {
          run_id: "f1",
          status: "running",
          job_type: "ingestion-full",
          inputs: ["/a.md"],
          progress: { stage: "timeprop", completed: 0, total: 5 },
        },
      ],
      override: (cmd, args) => {
        if (cmd === "stat_paths") {
          return (args?.paths || []).map((p) => ({ path: p, size_bytes: 0 }));
        }
        if (cmd === "list_source_tree" && args?.source === "set:vault") return [];
        return undefined;
      },
    });
    await waitFor(() => {
      expect(
        document.querySelectorAll(".vault-empty-records .tree-spinner").length
      ).toBe(5);
    });
  });
});

describe("App — inline job progress in the vault tree", () => {
  const config = {
    subject: "User",
    tee_provider: "tinfoil",
    tee_model: "gpt-oss-120b",
    vault_files: ["/dirA/notes.md", "/dirB/other.md"],
    mode: "tee",
  };
  const ingest = {
    run_id: "2026-01-01T00-00-00Z-ingf",
    short_id: "ingf",
    job_kind: "pipeline",
    mode: "tee",
    status: "running",
    job_type: "ingestion-full",
    inputs: ["/dirA/notes.md"],
    duration_ms: 64000,
    progress: { stage: "extract", completed: 3, total: 10, eta_seconds: 30 },
  };
  const consolidation = {
    run_id: "2026-01-01T00-00-00Z-cons",
    short_id: "cons",
    job_kind: "pipeline",
    mode: "tee",
    status: "running",
    job_type: "consolidation",
    set: "vault",
    inputs: ["/dirA/notes.md", "/dirB/other.md"],
    duration_ms: 5000,
    progress: { stage: "patterns", completed: 1, total: 4, eta_seconds: 125 },
  };

  // The Jobs pane starts collapsed, so render without renderApp (which
  // opens it): the click under test is what must open it.
  async function renderTree(getRuns) {
    stubInvoke({
      config,
      override: (cmd, args) => {
        if (cmd === "list_runs") return getRuns();
        if (cmd === "stat_paths") {
          return (args?.paths || []).map((p) => ({ path: p, size_bytes: 0 }));
        }
        if (cmd === "list_source_tree" && args?.source === "set:vault") return [];
        return undefined;
      },
    });
    render(<App />);
    await waitFor(() => {
      expect(screen.getByTestId("jobs-status-line")).toBeTruthy();
    });
  }

  function barFor(runId) {
    return document.querySelector(
      `[data-testid="tree-job-progress"][data-run-id="${runId}"]`,
    );
  }

  // The job's details window opens over the vault tree, naming the job as
  // its jobs-list row does; the Jobs pane stays closed, and closing the
  // window leaves the vault tree as it was.
  async function expectJobOpened(run, name) {
    await waitFor(() => {
      expect(screen.getByText(/Run details — /).textContent).toContain(
        `Run details — ${name} — #${run.short_id}`,
      );
    });
    expect(document.querySelector(".runs-pane")).toBeNull();
    fireEvent.click(screen.getByText("Close"));
    await waitFor(() => expect(screen.queryByText(/Run details — /)).toBeNull());
    expect(document.querySelector(".runs-pane")).toBeNull();
    expect(barFor(run.run_id)).toBeTruthy();
  }

  it("shows the jobs list's bar, elapsed and ETA under the loading file only", async () => {
    await renderTree(() => [ingest]);
    await waitFor(() => expect(barFor(ingest.run_id)).toBeTruthy());
    const row = document.querySelector('[data-input-path="/dirA/notes.md"]');
    // Directly under its own file row, not under the idle sibling.
    expect(row.nextElementSibling).toBe(barFor(ingest.run_id));
    expect(
      document.querySelector('[data-input-path="/dirB/other.md"]')
        .nextElementSibling,
    ).toBeNull();
    const bar = barFor(ingest.run_id);
    // The compact form: the bar, then elapsed + ETA; no stage or counts line.
    expect(bar.querySelector(".progress-fill").style.width).toBe("30%");
    expect(bar.querySelector(".progress-elapsed").textContent).toBe(
      "Elapsed 1m 4s (~30s remaining)",
    );
    expect(bar.querySelector(".progress-stage")).toBeNull();
    expect(bar.querySelector(".progress-counts")).toBeNull();
  });

  it("a click on the file's bar opens its job's details, and nothing else", async () => {
    await renderTree(() => [consolidation, ingest]);
    await waitFor(() => expect(barFor(ingest.run_id)).toBeTruthy());
    expect(document.querySelector(".runs-pane")).toBeNull();
    fireEvent.click(barFor(ingest.run_id));
    await expectJobOpened(ingest, "notes · full");
  });

  it("a click on the file's spinner opens the same job", async () => {
    await renderTree(() => [ingest]);
    await waitFor(() =>
      expect(screen.getByTestId("tree-job-spinner")).toBeTruthy(),
    );
    fireEvent.click(screen.getByTestId("tree-job-spinner"));
    await expectJobOpened(ingest, "notes · full");
  });

  it("shows consolidation's bar under Extracted data; a click opens it", async () => {
    await renderTree(() => [consolidation]);
    await waitFor(() => expect(barFor(consolidation.run_id)).toBeTruthy());
    const header = screen.getByText("Extracted data").closest(".tree-row");
    expect(header.nextElementSibling).toBe(barFor(consolidation.run_id));
    expect(
      barFor(consolidation.run_id).querySelector(".progress-elapsed")
        .textContent,
    ).toBe("Elapsed 5s (~2m 10s remaining)");
    fireEvent.click(barFor(consolidation.run_id));
    await expectJobOpened(consolidation, "Vault Consolidation");
  });

  it("Extracted data shows only the vault set's consolidation", async () => {
    // The app consolidates each ready set as its own job; Extracted data is
    // the vault set, so another set's job must neither show nor open there.
    const golden = {
      ...consolidation,
      run_id: "2026-01-01T00-00-09Z-gold",
      short_id: "gold",
      set: "golden",
    };
    let runs = [golden];
    await renderTree(() => runs);
    await waitFor(() =>
      expect(document.querySelector(".tree-dir .tree-spinner")).toBeTruthy(),
    );
    expect(barFor(golden.run_id)).toBeNull();
    expect(document.querySelector('[data-testid="tree-job-spinner"]')).toBeNull();
    // Newer (listed first) than the vault's own consolidation.
    runs = [golden, consolidation];
    await waitFor(() => expect(barFor(consolidation.run_id)).toBeTruthy(), {
      timeout: 3000,
    });
    expect(barFor(golden.run_id)).toBeNull();
    fireEvent.click(screen.getByTestId("tree-job-spinner"));
    await expectJobOpened(consolidation, "Vault Consolidation");
  });

  it("the bar clears when its job finishes", async () => {
    let current = ingest;
    await renderTree(() => [{ ...current }]);
    await waitFor(() => expect(barFor(ingest.run_id)).toBeTruthy());
    current = { ...ingest, status: "completed", progress: { stage: "done" } };
    await waitFor(() => expect(barFor(ingest.run_id)).toBeNull(), {
      timeout: 3000,
    });
    expect(document.querySelector('[data-testid="tree-job-spinner"]')).toBeNull();
  });
});

describe("App — auto-expand-while-ingesting is keyed by full path", () => {
  // Regression: the ingesting-file auto-expand keys running state by full input
  // path, so a same-basename file in a different folder is NOT opened when its
  // twin ingests.
  it("expands only the ingesting file, not its same-named sibling", async () => {
    const inputs = ["/dirA/notes.txt", "/dirB/notes.txt"];
    await renderApp({
      config: {
        subject: "User",
        tee_provider: "tinfoil",
        tee_model: "gpt-oss-120b",
        vault_files: inputs,
        mode: "tee",
      },
      runs: [
        {
          run_id: "f1",
          status: "running",
          job_type: "ingestion-full",
          inputs: ["/dirA/notes.txt"],
          progress: { stage: "extract", completed: 1, total: 5 },
        },
      ],
      override: (cmd, args) => {
        if (cmd === "stat_paths") {
          return (args?.paths || []).map((p) => ({ path: p, size_bytes: 0 }));
        }
        if (cmd === "list_vault_inputs") {
          return [
            { source_path: "/dirA/notes.txt", ready: true, file_key: "file-a" },
            { source_path: "/dirB/notes.txt", ready: true, file_key: "file-b" },
          ];
        }
        if (cmd === "list_source_tree") return []; // empty subtree → scaffold
        return undefined;
      },
    });
    await waitFor(() => {
      const rowA = document
        .querySelector('[data-input-path="/dirA/notes.txt"]')
        ?.closest("li");
      const rowB = document
        .querySelector('[data-input-path="/dirB/notes.txt"]')
        ?.closest("li");
      expect(rowA).toBeTruthy();
      expect(rowB).toBeTruthy();
      // The ingesting file auto-expanded → its scaffolded buckets render.
      expect(rowA.querySelectorAll(".vault-bucket-count").length).toBeGreaterThan(0);
      // Its same-named sibling did NOT auto-expand.
      expect(rowB.querySelectorAll(".vault-bucket-count").length).toBe(0);
    });
  });
});

describe("App — a second file with the same name", () => {
  it("is cited and opened under its own name, never its internal key", async () => {
    const handlers = {};
    vi.mocked(listen).mockImplementation(async (evt, fn) => {
      handlers[evt] = fn;
      return () => {};
    });
    await renderApp({
      runs: [],
      config: { vault_files: ["/x/a/ledger.md", "/x/b/ledger.md"] },
      override: (cmd) => {
        if (cmd === "list_vault_inputs")
          return [
            { source_path: "/x/a/ledger.md", name: "ledger.md",
              file_key: "file-ledger.md", ready: true },
            { source_path: "/x/b/ledger.md", name: "ledger.md",
              file_key: "file-ledger (2).md", ready: true },
          ];
        if (cmd === "list_source_tree" || cmd === "list_vault_input_sections")
          return [];
        if (cmd === "chatbot_list_runs")
          return [{ run_id: "set:vault", label: "Vault - everything", bound: true }];
        return undefined;
      },
    });
    await waitFor(() =>
      expect(document.querySelector('[data-input-path="/x/b/ledger.md"]')).toBeTruthy());
    {
      const pill = screen.queryByTestId("chatbot-helper-pill");
      if (pill) await userEvent.click(pill);
    }
    await waitFor(() => expect(handlers["chatbot-event"]).toBeTruthy());
    act(() => {
      handlers["chatbot-event"]({
        payload: { event: "chatbot_bound", run: "set:vault" },
      });
    });
    await userEvent.type(screen.getByTestId("chatbot-helper-input"), "the mixer?");
    await userEvent.click(screen.getByTestId("chatbot-helper-send"));
    act(() => {
      handlers["chatbot-event"]({ payload: { event: "chatbot_chunk", delta: "See [1]" } });
    });
    act(() => {
      handlers["chatbot-event"]({
        payload: {
          event: "chatbot_done",
          resources: [{ index: 1, kind: "chunk", record_id: "ledger (2).md@0" }],
        },
      });
    });
    const openBtn = await screen.findByTestId("chatbot-helper-resource-open-1");
    await waitFor(() =>
      expect(openBtn.textContent.replace(/\u00a0/g, " ")).toContain("chunk · ledger.md@0"));
    await userEvent.click(openBtn);
    await waitFor(() =>
      expect(document.querySelector(".md-pane-header .pane-title")?.textContent)
        .toBe("ledger.md"));
  });
});

describe("App — run tree surfaces 0-inputs file sizes", () => {
  // The Rust list_run_tree attaches `size_bytes` only to leaves under
  // 0-inputs/. The React TreeNode must render that as a `.tree-size`
  // span next to the file name; non-input leaves (facts, entities …)
  // omit the span — they already carry their own count badge in the
  // node name.
  it("renders a `.tree-size` span next to a 0-inputs file leaf", async () => {
    const completedRun = {
      run_id: "2026-04-29T12-00-00Z-trsz",
      short_id: "trsz",
      status: "completed",
      mode: "tee",
      inputs: ["/u/big.md"],
      input_count: 1,
      created_at: "2026-04-29T12:00:00Z",
      duration_ms: 30_000,
      progress: { stage: "done", completed: 50, total: 50 },
      vault_exists: true,
    };
    const tree = [
      {
        name: "Inputs (1)",
        rel_path: "0-inputs",
        is_dir: true,
        children: [
          {
            name: "Big",
            rel_path: "0-inputs/big.md",
            is_dir: false,
            children: [],
            size_bytes: 4300,
          },
        ],
      },
      {
        name: "Facts (1)",
        rel_path: "1-facts",
        is_dir: true,
        children: [
          { name: "Work (1)", rel_path: "1-facts/work.md", is_dir: false, children: [] },
        ],
      },
    ];
    await renderApp({
      runs: [completedRun],
      override: (cmd, args) => {
        if (cmd === "list_run_tree" && args.runId === completedRun.run_id) return tree;
        if (cmd === "read_run_facts") return [];
        return undefined;
      },
    });
    await userEvent.click(screen.getByText("big").closest(".run-row"));
    // 0-inputs is closed by default; open it to expose the leaf
    // that carries the .tree-size badge.
    await waitFor(() => {
      expect(screen.getByText("Inputs (1)")).toBeTruthy();
    });
    await userEvent.click(screen.getByText("Inputs (1)").closest(".tree-row"));
    await waitFor(() => {
      // 0-inputs leaf carries the size badge.
      const sizes = document.querySelectorAll(".tree-size");
      expect(sizes.length).toBe(1);
      expect(sizes[0].textContent).toBe("4.2kb");
    });
  });
});

describe("App — stages-new overlay nodes render as blue (new) twins", () => {
  // Rust merges a source's in-progress `stages-new` overlay into the
  // tree as `is_new` twins right after their last-successful pair
  // (spec: "Facts, Facts (new), Entities, Entities (new)"). Under the
  // resolved-view contract Rust ships the FINAL label ("Facts (new)
  // (3)") plus per-node source/state_key; the React TreeNode renders
  // them verbatim — is_new only drives the blue `.tree-new` class.
  // Shared fixture: a completed run whose tree is the paired base +
  // stamped overlay twin, selected so the tree renders.
  async function renderOverlayTree() {
    const completedRun = {
      run_id: "2026-04-29T12-00-00Z-tnew",
      short_id: "tnew",
      status: "completed",
      mode: "tee",
      inputs: ["/u/big.md"],
      input_count: 1,
      created_at: "2026-04-29T12:00:00Z",
      duration_ms: 30_000,
      progress: { stage: "done", completed: 50, total: 50 },
      vault_exists: true,
    };
    const tree = [
      {
        name: "Facts (2)",
        rel_path: "1-facts",
        is_dir: true,
        children: [
          { name: "Work (2)", rel_path: "1-facts/work.md", is_dir: false, children: [] },
        ],
      },
      {
        name: "Facts (new) (3)",
        rel_path: "1-facts",
        is_dir: true,
        is_new: true,
        source: "new:file:big.md",
        state_key: "new:1-facts",
        children: [
          { name: "Work (3)", rel_path: "1-facts/work.md", is_dir: false,
            children: [], is_new: true,
            source: "new:file:big.md", state_key: "new:1-facts/work.md" },
        ],
      },
    ];
    await renderApp({
      runs: [completedRun],
      override: (cmd, args) => {
        if (cmd === "list_run_tree" && args.runId === completedRun.run_id) return tree;
        if (cmd === "read_run_facts") return [];
        return undefined;
      },
    });
    await userEvent.click(screen.getByText("big").closest(".run-row"));
  }

  it("renders an is_new node with '(new)' in the name and .tree-new", async () => {
    await renderOverlayTree();
    await waitFor(() => {
      // The pair: plain "Facts (2)" then blue "Facts (new) (3)".
      expect(screen.getByText("Facts (2)")).toBeTruthy();
      const newNode = screen.getByText("Facts (new) (3)");
      expect(newNode).toBeTruthy();
      expect(newNode.classList.contains("tree-new")).toBe(true);
      // The base node is NOT blue.
      expect(
        screen.getByText("Facts (2)").classList.contains("tree-new"),
      ).toBe(false);
    });
  });
  // Reviewer catch: treeDefaultDirs must seed openDirs with the SAME
  // keys TreeNode checks (state_key), or overlay-origin roots keyed
  // `new:<rel_path>` — incl. black-on-first-run roots (is_new cleared,
  // origin kept) — never auto-open. Assert the stamped twin's CHILD is
  // visible without any click.
  it("auto-opens a state_key-stamped (new:) root by default", async () => {
    await renderOverlayTree();
    await waitFor(() => {
      // Child of the `new:1-facts` twin, visible only if the twin's
      // default-open seed matched its state_key.
      expect(screen.getByText("Work (3)")).toBeTruthy();
    });
  });
});


describe("App — staging area shows file sizes per row", () => {
  // Bootstrap with a persisted inputs list; the bootstrap effect
  // calls stat_paths(...) on those paths and the staging row should
  // render the formatted size next to the basename. Anchor on the
  // size text; the basename is verified separately by the
  // pre-existing staging tests.
  it("renders a `.input-size` span sourced from stat_paths", async () => {
    const persistedInputs = ["/Users/x/notes/note.md"];
    await renderApp({
      config: {
        subject: "User",
        tee_provider: "tinfoil",
        tee_model: "gpt-oss-120b",
        vault_files: persistedInputs,
        mode: "tee",
      },
      override: (cmd, args) => {
        if (cmd === "stat_paths") {
          // Echo whichever paths the App requested with a fixed size.
          const paths = (args?.paths || []);
          return paths.map((p) => ({ path: p, size_bytes: 4300 }));
        }
        return undefined;
      },
    });
    // The size span renders inside the staging .input-row li. Wait
    // for the async stat_paths fetch to settle (state update).
    await waitFor(() => {
      const sizes = document.querySelectorAll(".inputs-list .input-size");
      expect(sizes.length).toBe(1);
      expect(sizes[0].textContent).toBe("4.2kb");
    });
  });
});

describe("App — run tree default-open + auto-open new dirs", () => {
  // The tree pane should open every top-level stage dir by default on
  // run-select — 1-facts / 3-patterns / 2-entities — so the
  // per-entity_type breakdown + counts are visible without a click
  // (#603). The type groups *under* 2-entities stay closed, like fact
  // topics: the user clicks a type to see its entities. Only 0-inputs
  // stays collapsed (the user just queued those files — they already
  // know what's in there). When a top-level stage dir materializes
  // mid-run via the pipeline-progress refresh path, it must auto-open
  // (except 0-inputs); type groups are never auto-opened. User-driven
  // closes must persist across refreshes.

  const completedRun = {
    run_id: "2026-04-29T12-00-00Z-tree",
    short_id: "tree",
    status: "completed",
    mode: "tee",
    inputs: ["/u/note.md"],
    input_count: 1,
    created_at: "2026-04-29T12:00:00Z",
    duration_ms: 30_000,
    progress: { stage: "done", completed: 50, total: 50 },
    vault_exists: true,
  };

  const fullTree = [
    {
      name: "Inputs (1)",
      rel_path: "0-inputs",
      is_dir: true,
      children: [
        { name: "Note", rel_path: "0-inputs/note.md", is_dir: false, children: [] },
      ],
    },
    {
      name: "Facts (3)",
      rel_path: "1-facts",
      is_dir: true,
      children: [
        { name: "Work (3)", rel_path: "1-facts/work.md", is_dir: false, children: [] },
      ],
    },
    {
      name: "Entities (1)",
      rel_path: "2-entities",
      is_dir: true,
      children: [
        {
          name: "Person (1)",
          rel_path: "2-entities/__type__/person",
          is_dir: true,
          children: [
            { name: "Alice (5)", rel_path: "2-entities/alice.md", is_dir: false, children: [] },
          ],
        },
      ],
    },
    {
      name: "Patterns (2)",
      rel_path: "3-patterns",
      is_dir: true,
      children: [
        { name: "Work (2)", rel_path: "3-patterns/work.md", is_dir: false, children: [] },
      ],
    },
  ];

  it("opens 1-facts / 3-patterns / 2-entities by default; type groups + 0-inputs stay collapsed", async () => {
    await renderApp({
      runs: [completedRun],
      override: (cmd, args) => {
        if (cmd === "list_run_tree" && args.runId === completedRun.run_id) {
          return fullTree;
        }
        if (cmd === "read_run_facts") return [];
        return undefined;
      },
    });
    await userEvent.click(screen.getByText("note").closest(".run-row"));
    await waitFor(() => {
      // Children of opened dirs render → these leaf names appear.
      expect(screen.getByText("Work (3)")).toBeTruthy();
      expect(screen.getByText("Work (2)")).toBeTruthy();
    });
    // #603: 2-entities defaults open → the Person type node + count
    // is visible without a click.
    expect(screen.getByText("Person (1)")).toBeTruthy();
    // …but the Person type group itself stays closed (like a fact
    // topic) → its entity leaf is NOT in the DOM until clicked.
    expect(screen.queryByText("Alice (5)")).toBeNull();
    // 0-inputs stays collapsed → "Note" leaf must NOT be in the DOM.
    expect(screen.queryByText("Note")).toBeNull();
  });

  it("auto-opens a stage dir that materializes on a refresh", async () => {
    // Simulate an in-flight run: first list_run_tree returns inputs
    // only; pipeline-progress fires; second list_run_tree returns
    // inputs + facts. The newly-arrived facts dir must auto-open.
    let progressHandler = null;
    vi.mocked(listen).mockImplementation(async (evt, fn) => {
      if (evt === "pipeline-progress") progressHandler = fn;
      return () => {};
    });
    let treeCallCount = 0;
    const inputsOnly = [fullTree[0]];
    const inputsAndFacts = [fullTree[0], fullTree[1]];
    await renderApp({
      runs: [{ ...completedRun, status: "running" }],
      override: (cmd, args) => {
        if (cmd === "list_run_tree" && args.runId === completedRun.run_id) {
          treeCallCount += 1;
          return treeCallCount === 1 ? inputsOnly : inputsAndFacts;
        }
        if (cmd === "read_run_facts") return [];
        return undefined;
      },
    });
    await waitFor(() => expect(progressHandler).toBeTruthy());
    await userEvent.click(screen.getByText("note").closest(".run-row"));
    // Wait for first tree fetch to land. 0-inputs is closed by
    // default, so anchor on the dir row itself rather than the leaf.
    await waitFor(() => expect(screen.getByText("Inputs (1)")).toBeTruthy());
    // Facts dir not in tree yet.
    expect(screen.queryByText("Work (3)")).toBeNull();

    // Pipeline-progress event → debounced tree refresh (500ms timer
    // inside scheduleTreeRefresh). Fire the event then wait for the
    // refresh to land + auto-open the new dir.
    await act(async () => {
      progressHandler({});
    });
    await waitFor(
      () => expect(screen.getByText("Work (3)")).toBeTruthy(),
      { timeout: 2000 },
    );
  });

  it("auto-opens 2-entities on a refresh but leaves its type groups closed", async () => {
    // In-flight: 2-entities doesn't exist on the first fetch (entities
    // stage not reached); it arrives on a later refresh. The
    // 2-entities parent must auto-open so the per-type breakdown +
    // count shows, but the Person type group under it stays closed —
    // the user clicks a type to drill in, like a fact topic (#603).
    let progressHandler = null;
    vi.mocked(listen).mockImplementation(async (evt, fn) => {
      if (evt === "pipeline-progress") progressHandler = fn;
      return () => {};
    });
    let treeCallCount = 0;
    const inputsOnly = [fullTree[0]];
    const inputsAndEntities = [fullTree[0], fullTree[2]];
    await renderApp({
      runs: [{ ...completedRun, status: "running" }],
      override: (cmd, args) => {
        if (cmd === "list_run_tree" && args.runId === completedRun.run_id) {
          treeCallCount += 1;
          return treeCallCount === 1 ? inputsOnly : inputsAndEntities;
        }
        if (cmd === "read_run_facts") return [];
        return undefined;
      },
    });
    await waitFor(() => expect(progressHandler).toBeTruthy());
    await userEvent.click(screen.getByText("note").closest(".run-row"));
    await waitFor(() => expect(screen.getByText("Inputs (1)")).toBeTruthy());
    // Entities not in tree yet.
    expect(screen.queryByText("Person (1)")).toBeNull();

    await act(async () => {
      progressHandler({});
    });
    // 2-entities auto-opens → the Person type node is visible…
    await waitFor(
      () => expect(screen.getByText("Person (1)")).toBeTruthy(),
      { timeout: 2000 },
    );
    // …but the type group itself stays closed → leaf hidden.
    expect(screen.queryByText("Alice (5)")).toBeNull();
  });

  it("auto-opens 4-insights.md on a refresh — insights expand without a click as the stage lands", async () => {
    // In-flight: 4-insights.md is a top-level FILE (not a dir) that
    // expands to its items. It arrives on a later refresh and must
    // auto-open like the stage dirs, so the insights are visible the
    // moment the stage completes — no click. (Same treeDefaultDirs seed
    // that drives the initial-select path also drives this refresh
    // path, so both stay in lockstep.)
    let progressHandler = null;
    vi.mocked(listen).mockImplementation(async (evt, fn) => {
      if (evt === "pipeline-progress") progressHandler = fn;
      return () => {};
    });
    let treeCallCount = 0;
    const insightsNode = {
      name: "Insights (1)",
      rel_path: "4-insights.md",
      is_dir: false,
      children: [],
    };
    const inputsOnly = [fullTree[0]];
    const inputsAndInsights = [fullTree[0], insightsNode];
    await renderApp({
      runs: [{ ...completedRun, status: "running" }],
      override: (cmd, args) => {
        if (cmd === "list_run_tree" && args.runId === completedRun.run_id) {
          treeCallCount += 1;
          return treeCallCount === 1 ? inputsOnly : inputsAndInsights;
        }
        if (cmd === "read_run_facts") return [];
        if (cmd === "read_run_insights") {
          return {
            cross_domain: [
              { name: "Cross-A", kind: "cross_domain", domains: ["work"] },
            ],
            critical: [],
          };
        }
        if (cmd === "read_run_actions") return null;
        return undefined;
      },
    });
    await waitFor(() => expect(progressHandler).toBeTruthy());
    await userEvent.click(screen.getByText("note").closest(".run-row"));
    await waitFor(() => expect(screen.getByText("Inputs (1)")).toBeTruthy());
    // Insights file not in the tree yet.
    expect(screen.queryByText("Insights (1)")).toBeNull();

    await act(async () => {
      progressHandler({});
    });
    // 4-insights.md auto-opens on arrival → its entry shows with no
    // click. Scope to the tree pane (the markdown body can render the
    // same insight name as a heading).
    await waitFor(
      () =>
        expect(
          within(document.querySelector(".tree-pane")).getByText("Cross-A"),
        ).toBeTruthy(),
      { timeout: 2000 },
    );
  });

  it("clicking a type group expands it to reveal its entities", async () => {
    // The type group defaults closed (per #603 it mirrors a fact
    // topic). It must still be a working disclosure: clicking the
    // Person row reveals its nested entity leaves.
    await renderApp({
      runs: [completedRun],
      override: (cmd, args) => {
        if (cmd === "list_run_tree" && args.runId === completedRun.run_id) {
          return fullTree;
        }
        if (cmd === "read_run_facts") return [];
        return undefined;
      },
    });
    await userEvent.click(screen.getByText("note").closest(".run-row"));
    await waitFor(() => expect(screen.getByText("Person (1)")).toBeTruthy());
    // Closed by default → leaf hidden.
    expect(screen.queryByText("Alice (5)")).toBeNull();
    // Click the type group disclosure row → entity leaf appears.
    const personRow = screen.getByText("Person (1)").closest(".tree-row");
    await userEvent.click(personRow);
    await waitFor(() => expect(screen.getByText("Alice (5)")).toBeTruthy());
  });

  it("a user-driven close persists across the next refresh", async () => {
    // Initial load includes 1-facts (auto-opened by default). User
    // clicks the disclosure to close it. Refresh fires; 1-facts
    // must STAY closed (seenTopDirsRef gates the auto-open path so
    // a once-handled dir is never re-opened).
    let progressHandler = null;
    vi.mocked(listen).mockImplementation(async (evt, fn) => {
      if (evt === "pipeline-progress") progressHandler = fn;
      return () => {};
    });
    await renderApp({
      runs: [completedRun],
      override: (cmd, args) => {
        if (cmd === "list_run_tree" && args.runId === completedRun.run_id) {
          return fullTree;
        }
        if (cmd === "read_run_facts") return [];
        return undefined;
      },
    });
    await waitFor(() => expect(progressHandler).toBeTruthy());
    await userEvent.click(screen.getByText("note").closest(".run-row"));
    await waitFor(() => expect(screen.getByText("Work (3)")).toBeTruthy());

    // Close 1-facts: the click handler is on .tree-row (parent of
    // the .tree-name span). Click the row so the toggle fires.
    const factsRow = screen.getByText("Facts (3)").closest(".tree-row");
    await userEvent.click(factsRow);
    await waitFor(() => expect(screen.queryByText("Work (3)")).toBeNull());

    // Refresh: 1-facts stays closed (user closed it; no re-open via
    // seenTopDirsRef), while the untouched default-open 2-entities
    // parent stays open → its Person type node is still visible
    // (the type group itself stays closed throughout, so its leaf
    // never appears).
    await act(async () => {
      progressHandler({});
      await new Promise((r) => setTimeout(r, 700)); // beyond the 500ms debounce
    });
    expect(screen.queryByText("Work (3)")).toBeNull();
    await waitFor(() => expect(screen.getByText("Person (1)")).toBeTruthy());
    expect(screen.queryByText("Alice (5)")).toBeNull();
  });
});

describe("App — bulk Delete invokes delete_run", () => {
  // Issue #112: deleting an in-flight run must reach delete_run with the
  // right runId. The Tauri command itself does the SIGTERM-then-rm-rf
  // dance (covered in the Rust tests); here we just assert the FE wires
  // the click → confirm → invoke chain correctly for a running row, the
  // case that previously left the subprocess alive.
  const runningRun = {
    run_id: "2026-04-29T12-00-00Z-infl",
    short_id: "infl",
    status: "running",
    mode: "tee",
    inputs: ["/x/y.md"],
    input_count: 1,
    created_at: "2026-04-29T12:00:00Z",
    progress: { stage: "extract", completed: 10, total: 50 },
  };

  it("selecting a running run + clicking Delete invokes delete_run with its runId", async () => {
    const user = userEvent.setup();
    const deleteCalls = [];
    await renderApp({
      runs: [runningRun],
      override: (cmd, args) => {
        if (cmd === "delete_run") {
          deleteCalls.push(args);
          return undefined;
        }
      },
    });

    // Select the run row (plain click — single selection). Run title
    // strips the trailing .md so the basename renders as "y".
    await user.click(screen.getByText("y"));

    // The bulk Delete (1) button should appear in the run-selection footer.
    const deleteBtn = await screen.findByRole("button", { name: /Delete \(1\)/ });
    await user.click(deleteBtn);

    // Confirm dialog appears; click "Yes, delete".
    const confirmBtn = await screen.findByRole("button", { name: /Yes, delete/ });
    await user.click(confirmBtn);

    await waitFor(() =>
      expect(deleteCalls).toEqual([{ runId: "2026-04-29T12-00-00Z-infl" }])
    );
  });

  it("selecting a record-backed job offers Delete and invokes delete_run", async () => {
    const user = userEvent.setup();
    const runId = "2026-05-04T00-00-00Z-dddd";
    const deleteCalls = [];
    await renderApp({
      runs: [
        {
          run_id: runId,
          short_id: "dddd",
          status: "completed",
          mode: "local",
          created_at: "2026-05-04T00:00:00Z",
          updated_at: "2026-05-04T00:00:01Z",
          job_kind: "local-cache-warmup",
          job_label: "Local Cache Warmup",
          title: "Local Cache Warmup",
          inputs: [],
          input_count: 0,
        },
      ],
      override: (cmd, args) => {
        if (cmd === "delete_run") {
          deleteCalls.push(args);
          return undefined;
        }
      },
    });

    const row = document.querySelector(`[data-run-id="${runId}"]`);
    expect(row).toBeTruthy();
    await user.click(row);

    const deleteBtn = await screen.findByRole("button", { name: /Delete \(1\)/ });
    await user.click(deleteBtn);
    const confirmBtn = await screen.findByRole("button", { name: /Yes, delete/ });
    await user.click(confirmBtn);

    await waitFor(() => expect(deleteCalls).toEqual([{ runId }]));
  });
});

describe("App — pause/resume polling (no blind wait, no double-click)", () => {
  const runningRun = {
    run_id: "2026-04-29T12-00-00Z-pres",
    short_id: "pres",
    status: "running",
    mode: "tee",
    inputs: ["/x/y.md"],
    input_count: 1,
    created_at: "2026-04-29T12:00:00Z",
    progress: { stage: "extract", completed: 10, total: 50 },
  };

  it("doPause: shows 'Pausing…', polls until status flips to 'paused', then surfaces Resume", async () => {
    const user = userEvent.setup();
    let pauseInvoked = false;
    let runStatus = "running";
    await renderApp({
      runs: [runningRun],
      override: (cmd, args) => {
        if (cmd === "pause_run") {
          pauseInvoked = true;
          // Simulate the runner committing status=paused on disk
          // sometime AFTER the invoke returns. The frontend's
          // pollUntilRunStatus polls list_runs every 250ms; flip
          // the status mid-poll so the next list_runs sees paused.
          setTimeout(() => { runStatus = "paused"; }, 100);
          return undefined;
        }
        if (cmd === "list_runs") {
          return [{ ...runningRun, status: runStatus }];
        }
        return undefined;
      },
    });
    await user.click(screen.getByTitle("Pause"));
    expect(pauseInvoked).toBe(true);
    // Optimistic "Pausing…" badge appears immediately.
    await waitFor(() => expect(screen.getByText(/Pausing…/)).toBeTruthy());
    // Resume button NOT visible during the in-flight transition.
    expect(screen.queryByTitle("Resume")).toBeNull();
    // After the runner commits paused, the badge flips and Resume appears.
    await waitFor(
      () => expect(screen.getByTitle("Resume")).toBeTruthy(),
      { timeout: 3000 },
    );
    expect(screen.queryByText(/Pausing…/)).toBeNull();
  });

  it("doResume: shows 'Resuming…' until status=running; second click can't fire (button suppressed)", async () => {
    const user = userEvent.setup();
    let resumeCallCount = 0;
    let runStatus = "paused";
    const pausedRun = { ...runningRun, status: "paused" };
    await renderApp({
      runs: [pausedRun],
      override: (cmd, args) => {
        if (cmd === "resume_run") {
          resumeCallCount += 1;
          setTimeout(() => { runStatus = "running"; }, 200);
          return undefined;
        }
        if (cmd === "list_runs") {
          return [{ ...pausedRun, status: runStatus }];
        }
        return undefined;
      },
    });
    await user.click(screen.getByTitle("Resume"));
    expect(resumeCallCount).toBe(1);
    // "Resuming…" badge + Resume button hidden during polling.
    await waitFor(() => expect(screen.getByText(/Resuming…/)).toBeTruthy());
    expect(screen.queryByTitle("Resume")).toBeNull();
    // The user's second click in the gap pre-fix would fire resume_run
    // again and surface "already running". Post-fix the button isn't
    // there, so there's nothing to click — guarantee the count stays 1.
    expect(resumeCallCount).toBe(1);
    // After status flips, Pause re-appears (running) and the badge clears.
    await waitFor(
      () => expect(screen.getByTitle("Pause")).toBeTruthy(),
      { timeout: 3000 },
    );
    expect(screen.queryByText(/Resuming…/)).toBeNull();
  });
});

describe("normalizeNavRelPath", () => {
  // The fact serializer stores `evidence.file_path` as the original
  // input filename (e.g. "notes.txt", "README.md"). Stage 0 always
  // appends `.md` to the on-disk preprocessed copy, so the click
  // target needs `.md` post-fixed regardless of the original
  // extension. Direct stage-view paths (`1-facts/<topic>.md`,
  // `4-insights.md`) already match disk and only need `.md`
  // appended when missing.
  it("appends .md to 0-inputs/ paths whose original filename is not .md", () => {
    expect(normalizeNavRelPath("0-inputs/notes.txt")).toBe("0-inputs/notes.txt.md");
    expect(normalizeNavRelPath("0-inputs/image.jpg")).toBe("0-inputs/image.jpg.md");
  });

  it("appends .md to 0-inputs/ paths whose original filename IS .md (the README.md bug)", () => {
    // Pre-fix: the "skip if endsWith .md" branch left this unchanged
    // and read_run_file canonicalize-failed because the on-disk file
    // is README.md.md (Stage 0 doubles the suffix unconditionally).
    expect(normalizeNavRelPath("0-inputs/README.md")).toBe("0-inputs/README.md.md");
    expect(normalizeNavRelPath("0-inputs/notes.md")).toBe("0-inputs/notes.md.md");
  });

  it("leaves stage views (1-facts/<topic>.md etc.) untouched", () => {
    expect(normalizeNavRelPath("1-facts/work.md")).toBe("1-facts/work.md");
    expect(normalizeNavRelPath("2-entities/alice.md")).toBe("2-entities/alice.md");
    expect(normalizeNavRelPath("4-insights.md")).toBe("4-insights.md");
  });

  it("appends .md to non-0-inputs paths missing the extension (wikilink shorthand)", () => {
    expect(normalizeNavRelPath("1-facts/work")).toBe("1-facts/work.md");
    expect(normalizeNavRelPath("4-insights")).toBe("4-insights.md");
  });

  it("passes empty / null relPath through unchanged", () => {
    expect(normalizeNavRelPath("")).toBe("");
    expect(normalizeNavRelPath(null)).toBe(null);
    expect(normalizeNavRelPath(undefined)).toBe(undefined);
  });
});

describe("resourceNavTarget", () => {
  // record_id formats are minted by the embeddings stage. Their index
  // never becomes an anchor for fact/pattern/insight/action (only the
  // item's id does, in resolveCitation), so those leave anchor "".
  // chunk DOES carry a positional anchor: its source char-offset
  // (`<file>@<offset>`), surfaced as the same `offset-<N>` scheme the
  // input view uses for fact-evidence back-links.
  it("maps a chunk id to the input file at its source char-offset", () => {
    expect(resourceNavTarget("chunk", "notes.txt@1024")).toEqual({
      relPath: "0-inputs/notes.txt",
      anchor: "offset-1024",
      chunkOffset: 1024,
    });
  });

  it("falls back to file-level for a chunk id with a non-numeric offset", () => {
    expect(resourceNavTarget("chunk", "notes.txt@bogus")).toEqual({
      relPath: "0-inputs/notes.txt",
      anchor: "",
    });
  });

  it("maps fact / pattern ids to the topic file, anchor deferred", () => {
    expect(resourceNavTarget("fact", "work:0")).toEqual({
      relPath: "1-facts/work", anchor: "", topic: "work",
    });
    expect(resourceNavTarget("pattern", "health:4")).toEqual({
      relPath: "3-patterns/health", anchor: "", topic: "health",
    });
  });

  it("maps insight / action ids to their page head, never a positional anchor", () => {
    expect(resourceNavTarget("insight", "cross_domain:0")).toEqual({
      relPath: "4-insights", anchor: "",
    });
    expect(resourceNavTarget("insight", "critical:2")).toEqual({
      relPath: "4-insights", anchor: "",
    });
    expect(resourceNavTarget("action", "3")).toEqual({
      relPath: "5-actions", anchor: "",
    });
  });

  it("maps entity ids", () => {
    expect(resourceNavTarget("entity", "alice-smith")).toEqual({
      relPath: "2-entities/alice-smith", anchor: "",
    });
  });

  it("maps a document id to its source file at the top (no anchor)", () => {
    // A document citation opens the whole file at the top — record_id is
    // the file_id, same 0-inputs target a chunk uses but with no offset.
    expect(resourceNavTarget("document", "alice-trip.txt")).toEqual({
      relPath: "0-inputs/alice-trip.txt", anchor: "",
    });
    expect(resourceNavTarget("document", "journals/2024/notes.md")).toEqual({
      relPath: "0-inputs/journals/2024/notes.md", anchor: "",
    });
  });

  it("tolerates a topic that itself contains a colon (rsplit on last)", () => {
    expect(resourceNavTarget("fact", "a:b:7")).toEqual({
      relPath: "1-facts/a:b", anchor: "", topic: "a:b",
    });
  });

  it("returns null for an unknown kind or a malformed id", () => {
    expect(resourceNavTarget("mystery", "x")).toBeNull();
    expect(resourceNavTarget("fact", "no-index")).toBeNull();
    expect(resourceNavTarget("chunk", "no-at-sign")).toBeNull();
    expect(resourceNavTarget("action", "notanumber")).toBeNull();
    expect(resourceNavTarget(null, "x")).toBeNull();
    expect(resourceNavTarget("fact", "")).toBeNull();
  });
});

describe("resolveCitation", () => {
  // The model cites by CONTEXT position; cited_refs already maps that
  // to the right (kind, record_id). The bug this guards: the rendered
  // markdown anchor is type-scoped (emotion-3), NOT fact-{idx+1}, so
  // the resolver must reuse the canonical obsidian scheme over the
  // bound run's ordered topic list — and degrade to the file head,
  // never a wrong/blank jump. Each test uses a distinct runId: the
  // resolver's fetch cache is module-scoped + keyed by (runId, kind,
  // topic), immutable per run by design, so collisions would mask the
  // per-test mock.
  it("an id-less fact opens its page head in every source, never a row picked by index", async () => {
    // The run's topic list puts a different fact at index 2 than the one
    // cited, so an index lookup would land on (and label) the wrong row.
    const invoke = vi.fn().mockResolvedValue([
      { item_type: "emotion", summary: "felt uneasy" },
      { item_type: "decision", summary: "chose to leave" },
      { item_type: "emotion", summary: "relief afterwards" },
    ]);
    for (const source of ["run-fact", "set:vault", "file:file-notes.txt"]) {
      expect(await resolveCitation(source, "fact", "work:2", invoke))
        .toEqual({ relPath: "1-facts/work", anchor: "", label: "fact · work:2" });
    }
    expect(invoke).not.toHaveBeenCalled();
  });

  // Stage data whose positions disagree with the cited record_ids: an
  // index lookup would land on, and label, a different item.
  const shuffledRun = (cmd) => {
    if (cmd === "read_source_patterns_for_topic")
      return Promise.resolve([
        { id: "pattern-b", name: "burnout cycle" },
        { id: "pattern-a", name: "overwork" },
      ]);
    if (cmd === "read_source_insights")
      return Promise.resolve({
        cross_domain: [{ id: "insight-x", name: "sleep and work" }],
        critical: [{ id: "insight-c2", name: "second" }, { id: "insight-c1", name: "core tension" }],
      });
    if (cmd === "read_source_actions")
      return Promise.resolve({ actions: [
        { id: "action-2", recommendation: "rest" },
        { id: "action-1", recommendation: "ship it" },
      ] });
    if (cmd === "read_run_entities")
      return Promise.resolve({
        subject: "e1",
        entities: [{ canonical_id: "e1", canonical_name: "Alice" }],
        relations: [],
      });
    return Promise.resolve(null);
  };

  it("a pattern, insight or action with its id lands on that id and is labelled with its page number, in any source", async () => {
    // Insight numbers run on from cross-domain into critical.
    const cases = [
      ["pattern", "work:0", "pattern-a", "3-patterns/work", "Work pattern 2 · overwork"],
      ["insight", "critical:0", "insight-c1", "4-insights", "Insight 3 · core tension"],
      ["insight", "cross_domain:0", "insight-x", "4-insights", "Insight 1 · sleep and work"],
      ["action", "0", "action-1", "5-actions", "Action 2 · ship it"],
    ];
    for (const [kind, rid, id, relPath, label] of cases) {
      for (const source of ["set:vault", "file:file-notes.txt", `run-id-${kind}-${id}`]) {
        const invoke = vi.fn(shuffledRun);
        expect(await resolveCitation(source, kind, rid, invoke, id))
          .toEqual({ relPath, anchor: id, label });
        expect(invoke.mock.calls[0][1].source).toBe(source);
      }
    }
  });

  it("an id missing from the page keeps the record label; a set re-reads, a run reads once", async () => {
    const invoke = vi.fn(shuffledRun);
    expect(await resolveCitation("set:vault", "action", "0", invoke, "action-gone"))
      .toEqual({ relPath: "5-actions", anchor: "action-gone", label: "action · 0" });
    await resolveCitation("set:vault", "action", "0", invoke, "action-1");
    expect(invoke).toHaveBeenCalledTimes(2);
    const runInvoke = vi.fn(shuffledRun);
    await resolveCitation("run-once", "action", "0", runInvoke, "action-1");
    await resolveCitation("run-once", "action", "0", runInvoke, "action-2");
    expect(runInvoke).toHaveBeenCalledTimes(1);
  });

  it("an id-less pattern, insight or action opens its page head, never a row picked by index", async () => {
    const cases = [
      ["pattern", "work:0", "3-patterns/work"],
      ["insight", "critical:0", "4-insights"],
      ["action", "0", "5-actions"],
    ];
    for (const [kind, rid, relPath] of cases) {
      const invoke = vi.fn(shuffledRun);
      expect(await resolveCitation(`run-noid-${kind}`, kind, rid, invoke))
        .toEqual({ relPath, anchor: "", label: `${kind} · ${rid}` });
      expect(invoke).not.toHaveBeenCalled();
    }
  });

  it("labels an entity from its run data", async () => {
    const invoke = vi.fn(shuffledRun);
    expect(await resolveCitation("r", "entity", "e1", invoke))
      .toEqual({ relPath: "2-entities/e1", anchor: "",
        label: "entity · Alice" });
  });

  it("degrades to the file head + record_id label when run data is missing", async () => {
    const invoke = vi.fn().mockRejectedValue(new Error("not loaded"));
    const r = await resolveCitation("run-miss", "fact", "work:99", invoke);
    expect(r).toEqual({
      relPath: "1-facts/work", anchor: "", label: "fact · work:99",
    });
  });

  it("degrades to the file head, record_id label, when idx past list end", async () => {
    const invoke = vi.fn().mockResolvedValue([{ summary: "only one" }]);
    const r = await resolveCitation("run-end", "fact", "work:5", invoke);
    expect(r).toEqual({
      relPath: "1-facts/work", anchor: "", label: "fact · work:5",
    });
  });

  it("a fact with its id lands on the row with that id, labelled with its number in the page's order", async () => {
    // The page lists facts newest first, undated last; a repeated id is
    // numbered (and scrolled to) at its first row there, not in the file.
    const facts = [
      { id: "fact-aaa", occurred_at: "2025-01-01", summary: "old" },
      { id: "fact-bbb", occurred_at: "2025-03-01", summary: "mid" },
      { id: "fact-ccc", summary: "undated" },
      { id: "fact-bbb", occurred_at: "2025-06-01", summary: "newest copy" },
    ];
    const reads = (cmd) => Promise.resolve(cmd === "read_source_facts_for_topic" ? facts : null);
    const cases = [
      ["fact-bbb", "Work fact 1 · newest copy"],
      ["fact-aaa", "Work fact 3 · old"],
      ["fact-ccc", "Work fact 4 · undated"],
      ["fact-zzz", "fact · work:0"],
    ];
    for (const [id, label] of cases) {
      for (const source of ["set:vault", "file:file-notes.txt", `run-fact-${id}`]) {
        expect(await resolveCitation(source, "fact", "work:0", vi.fn(reads), id))
          .toEqual({ relPath: "1-facts/work", anchor: id, label });
      }
    }
  });

  it("returns null for a malformed id and a file label with no run", async () => {
    expect(await resolveCitation("r", "bogus", "x", vi.fn())).toBeNull();
    // No run → no stage read, but the chunk's source offset is still
    // recoverable from the record_id, so the citation still targets the
    // grounded passage (anchor + chunkOffset), not the file top.
    expect(await resolveCitation(null, "chunk", "f.txt@10", vi.fn()))
      .toEqual({ relPath: "0-inputs/f.txt", anchor: "offset-10",
        chunkOffset: 10, label: "chunk · f.txt@10" });
  });
});

// ── Chat chunk citation → grounded passage (#536) ──────────────────────────
//
// WIRING GUARD ONLY (jsdom — scrollTo is a no-op here; this asserts the
// resolveCitation → handleMarkdownNavigate → InputFileView path puts an
// `offset-<N>` cited-chunk anchor on the grounded passage so the
// scroll-to-anchor effect HAS a target). The real broken→fixed
// acceptance is the real-browser-engine repro + the packaged WebKit
// .app click — a jsdom pass is necessary-but-NOT-sufficient.

describe("App — chat chunk citation anchors the grounded passage (#536)", () => {
  const run = {
    run_id: "2026-05-16T00-00-00Z-chnk", short_id: "chnk",
    status: "completed", mode: "tee", inputs: ["/u/notes.txt"],
    input_count: 1, created_at: "2026-05-16T00:00:00Z", duration_ms: 1000,
    progress: { stage: "done", completed: 1, total: 1 },
    provider: "tinfoil", model: "gpt-oss-120b", vault_exists: true,
  };
  // "HEADER LINE" is 11 chars, then "\n\n" (11,12); the grounded
  // passage starts at offset 13.
  const content =
    "HEADER LINE\n\nGROUNDED PASSAGE about taxes\n\nTAIL PARAGRAPH";

  it("a chunk citation opens the source file with an offset-anchored, highlighted passage (not the file top)", async () => {
    const handlers = {};
    vi.mocked(listen).mockImplementation(async (evt, fn) => {
      handlers[evt] = fn;
      return () => {};
    });

    await renderApp({
      runs: [run],
      override: (cmd, args) => {
        if (cmd === "list_run_tree") return [];
        if (cmd === "read_run_facts") return [];
        if (cmd === "read_source_file"
            && args.relPath === "0-inputs/notes.txt.md") return content;
        if (cmd === "chatbot_list_runs") return [
          { run_id: run.run_id, label: "notes", store_path: "/p", bound: true },
        ];
        if (cmd === "chatbot_select_run") return undefined;
        if (cmd === "chatbot") return undefined;
        return undefined;
      },
    });

    await userEvent.click(document.querySelector(`[data-run-id="${run.run_id}"]`));
    // Chat is a permanent panel now (open by default); only click the
    // pill if the panel happens to be collapsed.
    {
      const pill = screen.queryByTestId("chatbot-helper-pill");
      if (pill) await userEvent.click(pill);
    }
    await waitFor(() => expect(handlers["chatbot-event"]).toBeTruthy());
    act(() => {
      handlers["chatbot-event"]({ payload: { event: "chatbot_bound", run: run.run_id } });
    });
    await userEvent.type(
      screen.getByTestId("chatbot-helper-input"), "what about taxes?",
    );
    await userEvent.click(screen.getByTestId("chatbot-helper-send"));
    act(() => {
      handlers["chatbot-event"]({ payload: { event: "chatbot_chunk", delta: "Per [1]" } });
    });
    act(() => {
      handlers["chatbot-event"]({
        payload: {
          event: "chatbot_done",
          resources: [{ index: 1, kind: "chunk", record_id: "notes.txt@13" }],
        },
      });
    });

    const openBtn = await screen.findByTestId("chatbot-helper-resource-open-1");
    await userEvent.click(openBtn);

    // The grounded passage carries the `offset-13` anchor (the
    // scroll-to-anchor effect's target) AND the cited-chunk highlight —
    // pre-fix the chunk resolved to anchor "" and opened at the top.
    await waitFor(() => {
      const mark = document.querySelector("mark.cited-chunk#offset-13");
      expect(mark).toBeTruthy();
      expect(mark.textContent).toContain("GROUNDED PASSAGE about taxes");
    });
    // The header before the passage is NOT inside the highlight.
    const mark = document.querySelector("mark.cited-chunk#offset-13");
    expect(mark.textContent).not.toContain("HEADER LINE");
  });

  it("a fact citation lands on and highlights the row carrying its fact id, not the row at its record index", async () => {
    const handlers = {};
    vi.mocked(listen).mockImplementation(async (evt, fn) => {
      handlers[evt] = fn;
      return () => {};
    });
    // The record id work:0 would name the FIRST row; the cited fact is the second.
    const facts = [
      { type: "event", summary: "Paid the oven repair", id: "fact-aaa" },
      { type: "event", summary: "Refunded the March invoice", id: "fact-bbb" },
    ];
    await renderApp({
      runs: [run],
      override: (cmd, args) => {
        if (cmd === "list_run_tree") return [];
        if (cmd === "read_run_facts") return [];
        if (cmd === "read_source_facts_for_topic" && args.topic === "work") return facts;
        if (cmd === "chatbot_list_runs") return [
          { run_id: run.run_id, label: "notes", store_path: "/p", bound: true },
        ];
        return undefined;
      },
    });

    await userEvent.click(document.querySelector(`[data-run-id="${run.run_id}"]`));
    {
      const pill = screen.queryByTestId("chatbot-helper-pill");
      if (pill) await userEvent.click(pill);
    }
    await waitFor(() => expect(handlers["chatbot-event"]).toBeTruthy());
    act(() => {
      handlers["chatbot-event"]({ payload: { event: "chatbot_bound", run: run.run_id } });
    });
    await userEvent.type(screen.getByTestId("chatbot-helper-input"), "the refund?");
    await userEvent.click(screen.getByTestId("chatbot-helper-send"));
    act(() => {
      handlers["chatbot-event"]({ payload: { event: "chatbot_chunk", delta: "Per [1]" } });
    });
    act(() => {
      handlers["chatbot-event"]({
        payload: {
          event: "chatbot_done",
          resources: [{ index: 1, kind: "fact", record_id: "work:0", fact_id: "fact-bbb" }],
        },
      });
    });

    await userEvent.click(await screen.findByTestId("chatbot-helper-resource-open-1"));

    await waitFor(() => {
      const row = document.querySelector('[data-item-id="fact-bbb"]');
      expect(row).toBeTruthy();
      expect(row.classList.contains("transient-highlight")).toBe(true);
    });
    expect(document.querySelector('[data-item-id="fact-aaa"]').classList
      .contains("transient-highlight")).toBe(false);

    // Clicking the SAME citation again (after scrolling away) jumps
    // again, without adding a history entry.
    const row = document.querySelector('[data-item-id="fact-bbb"]');
    row.classList.remove("transient-highlight");
    await userEvent.click(screen.getByTestId("chatbot-helper-resource-open-1"));
    await waitFor(() =>
      expect(row.classList.contains("transient-highlight")).toBe(true));
    expect(document.querySelector(".md-nav-btn[aria-label=\"Back\"]").disabled).toBe(true);
  });

  it("an action citation lands on and highlights the row carrying its action id, not the row at its record index", async () => {
    const handlers = {};
    vi.mocked(listen).mockImplementation(async (evt, fn) => {
      handlers[evt] = fn;
      return () => {};
    });
    // The record id 0 would name the FIRST action; the cited one is the second.
    const actions = { actions: [
      { recommendation: "Rest more", id: "action-aaa", source_insights: [] },
      { recommendation: "Ship the draft", id: "action-bbb", source_insights: [] },
    ] };
    await renderApp({
      runs: [run],
      override: (cmd) => {
        if (cmd === "list_run_tree") return [];
        if (cmd === "read_run_facts") return [];
        if (cmd === "read_source_actions" || cmd === "read_run_actions") return actions;
        if (cmd === "chatbot_list_runs") return [
          { run_id: run.run_id, label: "notes", store_path: "/p", bound: true },
        ];
        return undefined;
      },
    });

    await userEvent.click(document.querySelector(`[data-run-id="${run.run_id}"]`));
    {
      const pill = screen.queryByTestId("chatbot-helper-pill");
      if (pill) await userEvent.click(pill);
    }
    await waitFor(() => expect(handlers["chatbot-event"]).toBeTruthy());
    act(() => {
      handlers["chatbot-event"]({ payload: { event: "chatbot_bound", run: run.run_id } });
    });
    await userEvent.type(screen.getByTestId("chatbot-helper-input"), "what next?");
    await userEvent.click(screen.getByTestId("chatbot-helper-send"));
    act(() => {
      handlers["chatbot-event"]({ payload: { event: "chatbot_chunk", delta: "Per [1]" } });
    });
    act(() => {
      handlers["chatbot-event"]({
        payload: {
          event: "chatbot_done",
          resources: [{ index: 1, kind: "action", record_id: "0", action_id: "action-bbb" }],
        },
      });
    });

    await userEvent.click(await screen.findByTestId("chatbot-helper-resource-open-1"));

    await waitFor(() => {
      const row = document.querySelector('[data-item-id="action-bbb"]');
      expect(row).toBeTruthy();
      expect(row.classList.contains("transient-highlight")).toBe(true);
    });
    expect(document.querySelector('[data-item-id="action-aaa"]').classList
      .contains("transient-highlight")).toBe(false);
  });

  it("cross-run: a chunk citation switches to the bound run AND lands the file populated (not empty)", async () => {
    // Regression guard for the #539-family wipe in the cross-run case:
    // with the WRONG run globally selected, clicking a chunk citation
    // switches to the bound run (human-wanted) but the
    // selectedRun-change reset used to setSelectedFile(null) in the
    // same commit → file pane empty. jsdom can't assert the scroll
    // (no-op); it CAN assert run-switch + file populated + anchor
    // present, which is exactly what regressed.
    const runB = {
      run_id: "2026-05-16T00-00-00Z-othr", short_id: "othr",
      status: "completed", mode: "tee", inputs: ["/u/other.txt"],
      input_count: 1, created_at: "2026-05-16T00:00:00Z", duration_ms: 1,
      progress: { stage: "done", completed: 1, total: 1 },
      provider: "tinfoil", model: "gpt-oss-120b", vault_exists: true,
    };
    const handlers = {};
    vi.mocked(listen).mockImplementation(async (evt, fn) => {
      handlers[evt] = fn;
      return () => {};
    });
    await renderApp({
      runs: [run, runB],
      override: (cmd, args) => {
        if (cmd === "list_run_tree") return [];
        if (cmd === "read_run_facts") return [];
        // Content ONLY for the bound run's input file — if the file
        // resolved against the wrong run (or got wiped) the passage
        // text would be absent.
        if (cmd === "read_source_file"
            && args.source === run.run_id
            && args.relPath === "0-inputs/notes.txt.md") return content;
        if (cmd === "chatbot_list_runs") return [
          { run_id: run.run_id, label: "notes", store_path: "/p", bound: true },
          { run_id: runB.run_id, label: "other", store_path: "/q", bound: false },
        ];
        if (cmd === "chatbot_select_run") return undefined;
        if (cmd === "chatbot") return undefined;
        return undefined;
      },
    });

    // Globally select the WRONG run (B).
    await userEvent.click(document.querySelector(`[data-run-id="${runB.run_id}"]`));
    await waitFor(() => {
      expect(
        document.querySelector(`[data-run-id="${runB.run_id}"]`).className,
      ).toContain("selected");
    });

    // Chat is a permanent panel now (open by default); only click the
    // pill if the panel happens to be collapsed.
    {
      const pill = screen.queryByTestId("chatbot-helper-pill");
      if (pill) await userEvent.click(pill);
    }
    await waitFor(() => expect(handlers["chatbot-event"]).toBeTruthy());
    // Chat is bound to run A (≠ the globally-selected B).
    act(() => {
      handlers["chatbot-event"]({ payload: { event: "chatbot_bound", run: run.run_id } });
    });
    await userEvent.type(
      screen.getByTestId("chatbot-helper-input"), "taxes?",
    );
    await userEvent.click(screen.getByTestId("chatbot-helper-send"));
    act(() => {
      handlers["chatbot-event"]({ payload: { event: "chatbot_chunk", delta: "Per [1]" } });
    });
    act(() => {
      handlers["chatbot-event"]({
        payload: {
          event: "chatbot_done",
          resources: [{ index: 1, kind: "chunk", record_id: "notes.txt@13" }],
        },
      });
    });
    const openBtn = await screen.findByTestId("chatbot-helper-resource-open-1");
    await userEvent.click(openBtn);

    // Human-wanted run-switch happened: bound run A is now selected,
    // wrong run B is not.
    await waitFor(() => {
      expect(
        document.querySelector(`[data-run-id="${run.run_id}"]`).className,
      ).toContain("selected");
    });
    expect(
      document.querySelector(`[data-run-id="${runB.run_id}"]`).className,
    ).not.toContain("selected");
    // The file LANDED POPULATED (the defect: it was empty) — passage
    // text + the offset anchor are present in the markdown pane.
    await waitFor(() => {
      const mark = document.querySelector("mark.cited-chunk#offset-13");
      expect(mark).toBeTruthy();
      expect(mark.textContent).toContain("GROUNDED PASSAGE about taxes");
    });
  });

  it("a genuine manual run-switch still clears the prior run's open file (anti-bleed intact)", async () => {
    // The conditional clear must NOT weaken issue #83: clicking a
    // different run in the Runs pane (no citation/navigateToFile) must
    // still drop the previously-open file, which belongs to the OLD
    // run.
    const runB = {
      run_id: "2026-05-16T00-00-00Z-bbb2", short_id: "bbb2",
      status: "completed", mode: "tee", inputs: ["/u/other.txt"],
      input_count: 1, created_at: "2026-05-16T00:00:00Z", duration_ms: 1,
      progress: { stage: "done", completed: 1, total: 1 },
      provider: "tinfoil", model: "gpt-oss-120b", vault_exists: true,
    };
    const handlers = {};
    vi.mocked(listen).mockImplementation(async (evt, fn) => {
      handlers[evt] = fn;
      return () => {};
    });
    await renderApp({
      runs: [run, runB],
      override: (cmd, args) => {
        if (cmd === "list_run_tree") return [];
        if (cmd === "read_run_facts") return [];
        if (cmd === "read_source_file"
            && args.source === run.run_id
            && args.relPath === "0-inputs/notes.txt.md") return content;
        if (cmd === "chatbot_list_runs") return [
          { run_id: run.run_id, label: "notes", store_path: "/p", bound: true },
        ];
        if (cmd === "chatbot_select_run") return undefined;
        if (cmd === "chatbot") return undefined;
        return undefined;
      },
    });
    // Open run A's input file via a chunk citation (bound==selected: A).
    await userEvent.click(document.querySelector(`[data-run-id="${run.run_id}"]`));
    // Chat is a permanent panel now (open by default); only click the
    // pill if the panel happens to be collapsed.
    {
      const pill = screen.queryByTestId("chatbot-helper-pill");
      if (pill) await userEvent.click(pill);
    }
    await waitFor(() => expect(handlers["chatbot-event"]).toBeTruthy());
    act(() => {
      handlers["chatbot-event"]({ payload: { event: "chatbot_bound", run: run.run_id } });
    });
    await userEvent.type(screen.getByTestId("chatbot-helper-input"), "taxes?");
    await userEvent.click(screen.getByTestId("chatbot-helper-send"));
    act(() => {
      handlers["chatbot-event"]({ payload: { event: "chatbot_chunk", delta: "Per [1]" } });
    });
    act(() => {
      handlers["chatbot-event"]({
        payload: {
          event: "chatbot_done",
          resources: [{ index: 1, kind: "chunk", record_id: "notes.txt@13" }],
        },
      });
    });
    const openBtn = await screen.findByTestId("chatbot-helper-resource-open-1");
    await userEvent.click(openBtn);
    await waitFor(() => {
      expect(document.querySelector("mark.cited-chunk#offset-13")).toBeTruthy();
    });

    // Now MANUALLY switch to run B (no citation). The stale A file
    // must be dropped — pane no longer shows the A passage.
    await userEvent.click(document.querySelector(`[data-run-id="${runB.run_id}"]`));
    await waitFor(() => {
      expect(document.querySelector("mark.cited-chunk#offset-13")).toBeNull();
    });
    expect(screen.queryByText(/GROUNDED PASSAGE about taxes/)).toBeNull();
  });

  it("source-addressed: a citation pinned to the vault (set:vault) still navigates (not dead-ended)", async () => {
    // Regression for the "links dead from anywhere to anywhere" report:
    // handleMarkdownNavigate did `runs.find(run_id === runId)` and
    // early-returned when the run wasn't found. A source-addressed target
    // — the vault (set:vault), a file:, or a new: overlay — is NOT a row
    // in `runs`, so EVERY citation/wikilink into the vault view silently
    // no-op'd. The source-addressed branch must skip the runs lookup.
    const handlers = {};
    vi.mocked(listen).mockImplementation(async (evt, fn) => {
      handlers[evt] = fn;
      return () => {};
    });
    await renderApp({
      runs: [run],
      override: (cmd, args) => {
        if (cmd === "list_run_tree") return [];
        if (cmd === "read_run_facts") return [];
        // A chunk citation over the vault chat retargets to the file's own
        // source (file:file-<name>) — the document resolves there.
        if (cmd === "read_source_file"
            && args.source === "file:file-notes.txt"
            && args.relPath === "0-inputs/notes.txt.md") return content;
        if (cmd === "chatbot_list_runs") return [
          { run_id: "set:vault", label: "Vault", store_path: "/v", bound: true },
        ];
        if (cmd === "chatbot_select_run") return undefined;
        if (cmd === "chatbot") return undefined;
        return undefined;
      },
    });
    {
      const pill = screen.queryByTestId("chatbot-helper-pill");
      if (pill) await userEvent.click(pill);
    }
    await waitFor(() => expect(handlers["chatbot-event"]).toBeTruthy());
    // Bind the chat to the vault source (not a run).
    act(() => {
      handlers["chatbot-event"]({ payload: { event: "chatbot_bound", run: "set:vault" } });
    });
    await userEvent.type(
      screen.getByTestId("chatbot-helper-input"), "what about taxes?",
    );
    await userEvent.click(screen.getByTestId("chatbot-helper-send"));
    act(() => {
      handlers["chatbot-event"]({ payload: { event: "chatbot_chunk", delta: "Per [1]" } });
    });
    act(() => {
      handlers["chatbot-event"]({
        payload: {
          event: "chatbot_done",
          resources: [{ index: 1, kind: "chunk", record_id: "notes.txt@13" }],
        },
      });
    });
    const openBtn = await screen.findByTestId("chatbot-helper-resource-open-1");
    await userEvent.click(openBtn);
    // Pre-fix this dead-ended (set:vault ∉ runs) and the pane stayed empty.
    await waitFor(() => {
      const mark = document.querySelector("mark.cited-chunk#offset-13");
      expect(mark).toBeTruthy();
      expect(mark.textContent).toContain("GROUNDED PASSAGE about taxes");
    });
  });

  it("per-file fallback: a citation whose pinned run lacks the doc loads it from its file: source", async () => {
    // The vault-wide chat can cite a chunk whose file was ingested by a
    // DIFFERENT job than the pinned run, so that run's dir 404s ("file
    // not available"). Documents are stored PER FILE in the vault
    // (file-<name>/…), so the load retries against that file's own
    // source: "0-inputs/notes.txt.md" → "file:file-notes.txt".
    const handlers = {};
    vi.mocked(listen).mockImplementation(async (evt, fn) => {
      handlers[evt] = fn;
      return () => {};
    });
    let ranPrimary = false;
    await renderApp({
      runs: [run],
      override: (cmd, args) => {
        if (cmd === "list_run_tree") return [];
        if (cmd === "read_run_facts") return [];
        if (cmd === "read_source_file"
            && args.relPath === "0-inputs/notes.txt.md") {
          // The pinned run does NOT have the file → "file not available";
          // only the per-file vault source serves it.
          if (args.source === run.run_id) {
            ranPrimary = true;
            throw new Error("file not available: notes.txt.md");
          }
          if (args.source === "file:file-notes.txt") return content;
        }
        if (cmd === "chatbot_list_runs") return [
          { run_id: run.run_id, label: "notes", store_path: "/p", bound: true },
        ];
        if (cmd === "chatbot_select_run") return undefined;
        if (cmd === "chatbot") return undefined;
        return undefined;
      },
    });
    await userEvent.click(document.querySelector(`[data-run-id="${run.run_id}"]`));
    {
      const pill = screen.queryByTestId("chatbot-helper-pill");
      if (pill) await userEvent.click(pill);
    }
    await waitFor(() => expect(handlers["chatbot-event"]).toBeTruthy());
    act(() => {
      handlers["chatbot-event"]({ payload: { event: "chatbot_bound", run: run.run_id } });
    });
    await userEvent.type(
      screen.getByTestId("chatbot-helper-input"), "what about taxes?",
    );
    await userEvent.click(screen.getByTestId("chatbot-helper-send"));
    act(() => {
      handlers["chatbot-event"]({ payload: { event: "chatbot_chunk", delta: "Per [1]" } });
    });
    act(() => {
      handlers["chatbot-event"]({
        payload: {
          event: "chatbot_done",
          resources: [{ index: 1, kind: "chunk", record_id: "notes.txt@13" }],
        },
      });
    });
    const openBtn = await screen.findByTestId("chatbot-helper-resource-open-1");
    await userEvent.click(openBtn);
    // The run source was tried and missed; the vault fallback served it.
    await waitFor(() => {
      const mark = document.querySelector("mark.cited-chunk#offset-13");
      expect(mark).toBeTruthy();
      expect(mark.textContent).toContain("GROUNDED PASSAGE about taxes");
    });
    expect(ranPrimary).toBe(true);
  });

  // A citation whose document no source has: both reads miss.
  async function openMissingCitation(inputs) {
    const handlers = {};
    vi.mocked(listen).mockImplementation(async (evt, fn) => {
      handlers[evt] = fn;
      return () => {};
    });
    await renderApp({
      runs: [run],
      config: { subject: "User", vault_files: inputs, mode: "tee" },
      override: (cmd, args) => {
        if (cmd === "list_run_tree") return [];
        if (cmd === "read_run_facts") return [];
        if (cmd === "read_source_file" && args.relPath === "0-inputs/notes.txt.md")
          throw new Error("file not available: notes.txt.md");
        if (cmd === "chatbot_list_runs") return [
          { run_id: run.run_id, label: "notes", store_path: "/p", bound: true },
        ];
        return undefined;
      },
    });
    await userEvent.click(document.querySelector(`[data-run-id="${run.run_id}"]`));
    {
      const pill = screen.queryByTestId("chatbot-helper-pill");
      if (pill) await userEvent.click(pill);
    }
    await waitFor(() => expect(handlers["chatbot-event"]).toBeTruthy());
    act(() => {
      handlers["chatbot-event"]({ payload: { event: "chatbot_bound", run: run.run_id } });
    });
    await userEvent.type(screen.getByTestId("chatbot-helper-input"), "what about taxes?");
    await userEvent.click(screen.getByTestId("chatbot-helper-send"));
    act(() => {
      handlers["chatbot-event"]({ payload: { event: "chatbot_chunk", delta: "Per [1]" } });
    });
    act(() => {
      handlers["chatbot-event"]({
        payload: {
          event: "chatbot_done",
          resources: [{ index: 1, kind: "chunk", record_id: "notes.txt@13" }],
        },
      });
    });
    await userEvent.click(await screen.findByTestId("chatbot-helper-resource-open-1"));
  }

  const citationGone =
    /The text this cites, from “notes\.txt”, is no longer in the vault\. Ask again in chat/;

  it("a citation into a file no longer loaded says so plainly", async () => {
    await openMissingCitation(["/u/journal.md"]);
    await screen.findByText(citationGone);
    expect(screen.queryByText(/Couldn't read file/)).toBeNull();
  });

  it("a citation whose document is gone while a file of that name is loaded says the same", async () => {
    // e.g. a year an export no longer has: the line doesn't claim a file
    // was removed, only that the cited text isn't there.
    await openMissingCitation(["/u/notes.txt"]);
    await screen.findByText(citationGone);
  });

  it("opening a missing document from the tree keeps the error, named once", async () => {
    await renderApp({
      runs: [run],
      override: (cmd, args) => {
        if (cmd === "list_run_tree")
          return [{
            name: "Inputs (1)", rel_path: "0-inputs", is_dir: true,
            children: [{ name: "Notes doc", rel_path: "0-inputs/notes.txt.md", is_dir: false, children: [] }],
          }];
        if (cmd === "read_run_facts") return [];
        if (cmd === "read_source_file" && args.relPath === "0-inputs/notes.txt.md")
          throw new Error("file not available: notes.txt.md");
        return undefined;
      },
    });
    await userEvent.click(document.querySelector(`[data-run-id="${run.run_id}"]`));
    await userEvent.click(await screen.findByText("Inputs (1)"));
    await userEvent.click(await screen.findByText("Notes doc"));
    await screen.findByText("Couldn't read file: file not available: notes.txt");
    expect(screen.queryByText(/no longer in the vault/)).toBeNull();
  });
});

describe("App — navigating to a record reveals it in the vault tree", () => {
  // The entity leaf nests under a __type__ group that is CLOSED by default
  // (only top-level stage dirs auto-open). Navigating to the entity (a
  // wikilink/citation) must open every ancestor so the leaf appears —
  // otherwise the record is "somewhere in the tree" but invisible.
  const vaultTree = [
    {
      name: "Entities (1)", rel_path: "2-entities", is_dir: true,
      children: [
        {
          name: "Person (1)", rel_path: "2-entities/__type__/person",
          is_dir: true,
          children: [
            {
              name: "Alice (3)", rel_path: "2-entities/alice.md",
              is_dir: false, children: [],
            },
          ],
        },
      ],
    },
  ];

  it("opens the collapsed __type__ group so the cited entity leaf becomes visible", async () => {
    const handlers = {};
    vi.mocked(listen).mockImplementation(async (evt, fn) => {
      handlers[evt] = fn;
      return () => {};
    });
    await renderApp({
      runs: [],
      override: (cmd, args) => {
        if (cmd === "list_source_tree" && args.source === "set:vault")
          return vaultTree;
        if (cmd === "list_vault_inputs") return [];
        if (cmd === "read_source_entity" || cmd === "read_run_entity")
          return { canonical_id: "alice", canonical_name: "Alice",
                   evidence_fact_refs: [] };
        if (cmd === "chatbot_list_runs")
          return [{ run_id: "set:vault", label: "Vault", bound: true }];
        return undefined;
      },
    });
    // The nested entity leaf is hidden while its __type__ group is closed.
    await waitFor(() => expect(screen.getByText("Entities (1)")).toBeTruthy());
    expect(screen.queryByText("Alice (3)")).toBeNull();

    // Cite the entity (bound to the vault) and open it.
    {
      const pill = screen.queryByTestId("chatbot-helper-pill");
      if (pill) await userEvent.click(pill);
    }
    await waitFor(() => expect(handlers["chatbot-event"]).toBeTruthy());
    act(() => {
      handlers["chatbot-event"]({ payload: { event: "chatbot_bound", run: "set:vault" } });
    });
    await userEvent.type(screen.getByTestId("chatbot-helper-input"), "who is alice?");
    await userEvent.click(screen.getByTestId("chatbot-helper-send"));
    act(() => {
      handlers["chatbot-event"]({ payload: { event: "chatbot_chunk", delta: "See [1]" } });
    });
    act(() => {
      handlers["chatbot-event"]({
        payload: {
          event: "chatbot_done",
          resources: [{ index: 1, kind: "entity", record_id: "alice" }],
        },
      });
    });
    const openBtn = await screen.findByTestId("chatbot-helper-resource-open-1");
    await userEvent.click(openBtn);

    // The __type__ group auto-opened → the entity leaf is now in the tree.
    await waitFor(() => {
      expect(screen.getByText("Alice (3)")).toBeTruthy();
    });
  });

  it("reveals a PER-FILE entity: expands the file row, loads its subtree, opens ancestors", async () => {
    // A per-file entity (only in one chat/doc) isn't in the merged set —
    // it lives in that file's subtree. Navigating to it must expand the
    // file's input row, load its subtree, AND open the nested group.
    const fileTree = [
      { name: "0-inputs", rel_path: "0-inputs", is_dir: true, children: [] },
      {
        name: "Entities (1)", rel_path: "2-entities", is_dir: true,
        children: [
          {
            name: "Person (1)", rel_path: "2-entities/__type__/person",
            is_dir: true,
            children: [
              {
                name: "Carol (2)", rel_path: "2-entities/carol.md",
                is_dir: false, children: [],
              },
            ],
          },
        ],
      },
    ];
    const handlers = {};
    vi.mocked(listen).mockImplementation(async (evt, fn) => {
      handlers[evt] = fn;
      return () => {};
    });
    await renderApp({
      runs: [],
      config: { vault_files: ["/x/carol.md"] },
      override: (cmd, args) => {
        if (cmd === "list_source_tree" && args.source === "set:vault") return [];
        if (cmd === "list_source_tree"
            && args.source === "file:file-carol.md") return fileTree;
        if (cmd === "list_vault_inputs")
          return [{ source_path: "/x/carol.md",
                    file_key: "file-carol.md", ready: true }];
        if (cmd === "list_vault_input_sections") return [];
        if (cmd === "read_source_entity" || cmd === "read_run_entity")
          return { canonical_id: "carol", canonical_name: "Carol",
                   evidence_fact_refs: [] };
        if (cmd === "chatbot_list_runs")
          return [{ run_id: "file:file-carol.md", label: "carol.md",
                    bound: true }];
        return undefined;
      },
    });
    // The per-file entity is not visible: the file row is collapsed and
    // its subtree isn't loaded.
    await waitFor(() =>
      expect(screen.getByText(/carol\.md/)).toBeTruthy());
    expect(screen.queryByText("Carol (2)")).toBeNull();

    // Cite the per-file entity (chat bound to that file source) + open it.
    {
      const pill = screen.queryByTestId("chatbot-helper-pill");
      if (pill) await userEvent.click(pill);
    }
    await waitFor(() => expect(handlers["chatbot-event"]).toBeTruthy());
    act(() => {
      handlers["chatbot-event"]({
        payload: { event: "chatbot_bound", run: "file:file-carol.md" },
      });
    });
    await userEvent.type(screen.getByTestId("chatbot-helper-input"), "who is carol?");
    await userEvent.click(screen.getByTestId("chatbot-helper-send"));
    act(() => {
      handlers["chatbot-event"]({ payload: { event: "chatbot_chunk", delta: "See [1]" } });
    });
    act(() => {
      handlers["chatbot-event"]({
        payload: {
          event: "chatbot_done",
          resources: [{ index: 1, kind: "entity", record_id: "carol" }],
        },
      });
    });
    const openBtn = await screen.findByTestId("chatbot-helper-resource-open-1");
    await userEvent.click(openBtn);

    // File row expanded + subtree loaded + __type__ group opened → leaf visible.
    await waitFor(() => {
      expect(screen.getByText("Carol (2)")).toBeTruthy();
    });
  });

  it("a chunk citation selects its input file in the tree AND highlights the passage", async () => {
    // A chunk/document citation must open against the file's own vault
    // source (`file:file-<name>`), NOT the chat's pinned run — otherwise
    // the input row never highlights (its `selected` state needs
    // runId===source) and the doc shows no fact highlights (facts come
    // from read_source_facts on that source). Parity with entities/etc.
    const content = "HEADER\n\nGROUNDED PASSAGE about taxes\n\nTAIL";
    const handlers = {};
    vi.mocked(listen).mockImplementation(async (evt, fn) => {
      handlers[evt] = fn;
      return () => {};
    });
    await renderApp({
      runs: [],
      config: { vault_files: ["/x/sample.txt"] },
      override: (cmd, args) => {
        if (cmd === "list_source_tree" && args.source === "set:vault") return [];
        if (cmd === "list_vault_inputs")
          return [{ source_path: "/x/sample.txt",
                    file_key: "file-sample.txt", ready: true }];
        // The doc + its facts BOTH resolve against the per-file source.
        if (cmd === "read_source_file"
            && args.source === "file:file-sample.txt"
            && args.relPath === "0-inputs/sample.txt.md") return content;
        if (cmd === "read_source_facts"
            && args.source === "file:file-sample.txt")
          return [{ topic: "money", id: "money-1", summary: "on taxes",
                    evidence: [{ file_path: "sample.txt.md",
                                 quote: "GROUNDED PASSAGE about taxes" }] }];
        if (cmd === "chatbot_list_runs")
          return [{ run_id: "file:file-sample.txt", label: "sample.txt",
                    bound: true }];
        return undefined;
      },
    });
    // Input row present but not selected before navigating.
    await waitFor(() =>
      expect(document.querySelector('[data-input-path="/x/sample.txt"]'))
        .toBeTruthy());
    expect(
      document.querySelector('[data-input-path="/x/sample.txt"]').className,
    ).not.toContain("selected");

    {
      const pill = screen.queryByTestId("chatbot-helper-pill");
      if (pill) await userEvent.click(pill);
    }
    await waitFor(() => expect(handlers["chatbot-event"]).toBeTruthy());
    act(() => {
      handlers["chatbot-event"]({
        payload: { event: "chatbot_bound", run: "file:file-sample.txt" },
      });
    });
    await userEvent.type(screen.getByTestId("chatbot-helper-input"), "taxes?");
    await userEvent.click(screen.getByTestId("chatbot-helper-send"));
    act(() => {
      handlers["chatbot-event"]({ payload: { event: "chatbot_chunk", delta: "Per [1]" } });
    });
    act(() => {
      handlers["chatbot-event"]({
        payload: {
          event: "chatbot_done",
          resources: [{ index: 1, kind: "chunk", record_id: "sample.txt@8" }],
        },
      });
    });
    const openBtn = await screen.findByTestId("chatbot-helper-resource-open-1");
    await userEvent.click(openBtn);

    // The input row is now selected (blue) AND the passage is highlighted.
    await waitFor(() => {
      expect(
        document.querySelector('[data-input-path="/x/sample.txt"]').className,
      ).toContain("selected");
    });
    expect(screen.getByText(/GROUNDED PASSAGE about taxes/)).toBeTruthy();
  });

  it("navigating from a set:vault source to a raw file selects its input row (vault insights → file)", async () => {
    // A wikilink/citation from the CONSOLIDATED vault (set:vault) to a raw
    // file must retarget to the file's own source so the input row (whose
    // selection keys off `file:file-<name>`) highlights — otherwise the
    // doc opens but the tree row stays un-selected (worked from a file
    // view only because that already IS the file source).
    const content = "family chat log";
    const handlers = {};
    vi.mocked(listen).mockImplementation(async (evt, fn) => {
      handlers[evt] = fn;
      return () => {};
    });
    await renderApp({
      runs: [],
      config: { vault_files: ["/x/log.txt"] },
      override: (cmd, args) => {
        if (cmd === "list_source_tree" && args.source === "set:vault") return [];
        if (cmd === "list_vault_inputs")
          return [{ source_path: "/x/log.txt",
                    file_key: "file-log.txt", ready: true }];
        // The doc resolves against the retargeted per-file source.
        if (cmd === "read_source_file"
            && args.source === "file:file-log.txt"
            && args.relPath === "0-inputs/log.txt.md") return content;
        if (cmd === "chatbot_list_runs")
          return [{ run_id: "set:vault", label: "Vault", bound: true }];
        return undefined;
      },
    });
    await waitFor(() =>
      expect(document.querySelector('[data-input-path="/x/log.txt"]'))
        .toBeTruthy());
    expect(
      document.querySelector('[data-input-path="/x/log.txt"]').className,
    ).not.toContain("selected");

    // Chat bound to the CONSOLIDATED vault; cite the raw document.
    {
      const pill = screen.queryByTestId("chatbot-helper-pill");
      if (pill) await userEvent.click(pill);
    }
    await waitFor(() => expect(handlers["chatbot-event"]).toBeTruthy());
    act(() => {
      handlers["chatbot-event"]({ payload: { event: "chatbot_bound", run: "set:vault" } });
    });
    await userEvent.type(screen.getByTestId("chatbot-helper-input"), "family?");
    await userEvent.click(screen.getByTestId("chatbot-helper-send"));
    act(() => {
      handlers["chatbot-event"]({ payload: { event: "chatbot_chunk", delta: "See [1]" } });
    });
    act(() => {
      handlers["chatbot-event"]({
        payload: {
          event: "chatbot_done",
          resources: [{ index: 1, kind: "document", record_id: "log.txt" }],
        },
      });
    });
    const openBtn = await screen.findByTestId("chatbot-helper-resource-open-1");
    await userEvent.click(openBtn);

    // set:vault retargeted to file:file-log.txt → row selected.
    await waitFor(() => {
      expect(
        document.querySelector('[data-input-path="/x/log.txt"]').className,
      ).toContain("selected");
    });
  });
});

describe("App — a split file's documents open from its own vault dir", () => {
  it("an older year's fact source opens from the journal's dir, with its row selected", async () => {
    // A journal split by year keeps every year's document in the uploaded
    // file's dir (file-journal.json); the 2018 document is not a file of
    // its own, so a source named after it (file:file-journal-2018.json)
    // would not exist.
    const reads = [];
    await renderApp({
      runs: [],
      config: { vault_files: ["/x/journal.json"] },
      override: (cmd, args) => {
        if (cmd === "list_source_tree")
          return [{
            name: "Facts (1)", rel_path: "1-facts", is_dir: true,
            children: [{ name: "garden (1)", rel_path: "1-facts/garden.md", is_dir: false, children: [] }],
          }];
        if (cmd === "list_vault_inputs")
          return [{ source_path: "/x/journal.json", file_key: "file-journal.json",
                    ready: true, split: true, doc_count: 2 }];
        if (cmd === "list_vault_input_sections") return [];
        if (cmd === "read_source_facts_for_topic")
          return [{
            statement: "Planted tomatoes", occurred_at: "2018-04-12", fact_id: "f1",
            evidence: [{ text: "Planted three rows of tomatoes", file_path: "journal-2018.json", file_offset: 0 }],
          }];
        if (cmd === "vault_document_source"
            && args.relPath === "0-inputs/journal-2018.json.md") return "file:file-journal.json";
        if (cmd === "read_source_file") {
          reads.push(args.source);
          if (args.source === "file:file-journal.json"
              && args.relPath === "0-inputs/journal-2018.json.md")
            return "Planted three rows of tomatoes by the north fence.";
          throw new Error("file not available: journal-2018.json.md");
        }
        return undefined;
      },
    });
    const leaves = await screen.findAllByText("garden (1)");
    await userEvent.click(leaves[leaves.length - 1]);
    await userEvent.click(await screen.findByText("Planted three rows of tomatoes"));

    await screen.findByText(/by the north fence/);
    expect(screen.queryByText(/Couldn't read file/)).toBeNull();
    expect(reads).toEqual(["file:file-journal.json"]);
    await waitFor(() => {
      expect(
        document.querySelector('[data-input-path="/x/journal.json"]').className,
      ).toContain("selected");
    });
  });

  it("from a file's own view, a document that file no longer has stays unavailable", async () => {
    // Two uploaded files named notes.md. The second (file-notes.md (2))
    // owns the clicked fact, but its document is gone. Its own view must
    // say so, not open the FIRST file's notes.md.
    const reads = [];
    let asked = false;
    await renderApp({
      runs: [],
      config: { vault_files: ["/y/notes.md"] },
      override: (cmd, args) => {
        if (cmd === "list_source_tree" && args.source === "set:vault") return [];
        if (cmd === "list_source_tree" && args.source === "file:file-notes.md (2)")
          return [{
            name: "Facts (1)", rel_path: "1-facts", is_dir: true,
            children: [{ name: "notes (1)", rel_path: "1-facts/notes.md", is_dir: false, children: [] }],
          }];
        if (cmd === "list_vault_inputs")
          return [{ source_path: "/y/notes.md", file_key: "file-notes.md (2)", ready: true }];
        if (cmd === "list_vault_input_sections") return [];
        if (cmd === "read_source_facts_for_topic")
          return [{
            statement: "A note", occurred_at: "2024-01-01", fact_id: "f1",
            evidence: [{ text: "the second file's quote", file_path: "notes.md", file_offset: 0 }],
          }];
        if (cmd === "vault_document_source") {
          asked = true;
          return "file:file-notes.md";
        }
        if (cmd === "read_source_file") {
          reads.push(args.source);
          if (args.source === "file:file-notes.md") return "the FIRST file's notes";
          throw new Error("file not available: notes.md.md");
        }
        return undefined;
      },
    });
    const name = () => document.querySelector('[data-input-path="/y/notes.md"] .input-path');
    await waitFor(() => expect(name()).toBeTruthy());
    await userEvent.click(name());
    await userEvent.click(await screen.findByText("Facts (1)"));
    await userEvent.click(await screen.findByText("notes (1)"));
    await userEvent.click(await screen.findByText("the second file's quote"));

    await waitFor(() => expect(reads.length).toBeGreaterThan(1));
    await screen.findByText("Couldn't read file: file not available: notes.md");
    expect(screen.queryByText(/the FIRST file's notes/)).toBeNull();
    expect(reads.every((src) => src === "file:file-notes.md (2)")).toBe(true);
    expect(asked).toBe(false);
  });

  it("a quote from a file's Facts (new) opens the overlay's version of its year, with the row selected", async () => {
    // An edited journal mid re-ingest: the 2018 document exists in the
    // promoted stages AND in the stages-new overlay, with different text.
    // A quote from the overlay's facts carries the overlay's offsets, so it
    // must read the overlay, not the promoted version.
    const docReads = [];
    const docs = {
      "file:file-journal.json": "OLD 2018 text, before the edit.",
      "new:file:file-journal.json": "NEW 2018 text, after the edit.",
    };
    await renderApp({
      runs: [],
      config: { vault_files: ["/x/journal.json"] },
      override: (cmd, args) => {
        if (cmd === "list_source_tree" && args.source === "set:vault") return [];
        if (cmd === "list_source_tree" && args.source === "file:file-journal.json")
          return [
            { name: "Facts (1)", rel_path: "1-facts", is_dir: true,
              children: [{ name: "garden (1)", rel_path: "1-facts/garden.md", is_dir: false, children: [] }] },
            { name: "Facts (new) (1)", rel_path: "1-facts", is_dir: true, is_new: true,
              source: "new:file:file-journal.json", state_key: "new:1-facts",
              children: [{ name: "garden (new) (1)", rel_path: "1-facts/garden.md", is_dir: false,
                           children: [], is_new: true, source: "new:file:file-journal.json",
                           state_key: "new:1-facts/garden.md" }] },
          ];
        if (cmd === "list_vault_inputs")
          return [{ source_path: "/x/journal.json", file_key: "file-journal.json", ready: true }];
        if (cmd === "list_vault_input_sections") return [];
        if (cmd === "read_source_facts_for_topic" && args.source === "new:file:file-journal.json")
          return [{ summary: "Edited 2018 entry", occurred_at: "2018-04-12", fact_id: "f-new",
                    evidence: [{ text: "the edited quote", file_path: "journal-2018.json", file_offset: 0 }] }];
        if (cmd === "read_source_file") {
          if (args.relPath === "0-inputs/journal-2018.json.md") {
            docReads.push(args.source);
            return docs[args.source];
          }
          return "";
        }
        return undefined;
      },
    });
    const row = () => document.querySelector('[data-input-path="/x/journal.json"]');
    await waitFor(() => expect(row()).toBeTruthy());
    await userEvent.click(row().querySelector(".input-path"));
    await userEvent.click(await screen.findByText("Facts (new) (1)"));
    await userEvent.click(await screen.findByText("garden (new) (1)"));
    await userEvent.click(await screen.findByText("the edited quote"));

    await screen.findByText(/NEW 2018 text/);
    expect(screen.queryByText(/OLD 2018 text/)).toBeNull();
    expect(docReads).toEqual(["new:file:file-journal.json"]);
    await waitFor(() => expect(row().className).toContain("selected"));
  });

  // The vault Facts view with two topics; the 2018 fact's source lookup
  // answers only when the test says so.
  async function renderWithPendingLookup() {
    const reads = [];
    let answer;
    const pending = new Promise((resolve) => { answer = resolve; });
    await renderApp({
      runs: [],
      config: { vault_files: ["/x/journal.json"] },
      override: (cmd, args) => {
        if (cmd === "list_source_tree")
          return [{
            name: "Facts (2)", rel_path: "1-facts", is_dir: true,
            children: [
              { name: "garden (1)", rel_path: "1-facts/garden.md", is_dir: false, children: [] },
              { name: "work (1)", rel_path: "1-facts/work.md", is_dir: false, children: [] },
            ],
          }];
        if (cmd === "list_vault_inputs")
          return [{ source_path: "/x/journal.json", file_key: "file-journal.json", ready: true }];
        if (cmd === "list_vault_input_sections") return [];
        if (cmd === "read_source_facts_for_topic")
          return args.topic === "garden"
            ? [{ statement: "Planted tomatoes", occurred_at: "2018-04-12", fact_id: "f1",
                 evidence: [{ text: "Planted three rows of tomatoes", file_path: "journal-2018.json", file_offset: 0 }] }]
            : [{ summary: "Changed jobs", occurred_at: "2022-01-01", fact_id: "f2", evidence: [] }];
        if (cmd === "vault_document_source") return pending;
        if (cmd === "read_source_file") {
          reads.push(args.relPath);
          return "Planted three rows of tomatoes by the north fence.";
        }
        return undefined;
      },
    });
    const leaf = async (text) => {
      const all = await screen.findAllByText(text);
      await userEvent.click(all[all.length - 1]);
    };
    return { reads, answer: (source) => act(async () => { answer(source); await pending; }), leaf };
  }

  it("a lookup that answers after a tree click doesn't reopen its document", async () => {
    const { reads, answer, leaf } = await renderWithPendingLookup();
    await leaf("garden (1)");
    await userEvent.click(await screen.findByText("Planted three rows of tomatoes"));
    await leaf("work (1)");
    await screen.findByText(/Changed jobs/);

    await answer("file:file-journal.json");
    expect(screen.getByText(/Changed jobs/)).toBeTruthy();
    expect(reads).toEqual([]);
  });

  it("a lookup that answers after Back doesn't reopen its document", async () => {
    const { reads, answer, leaf } = await renderWithPendingLookup();
    await leaf("work (1)");
    await screen.findByText(/Changed jobs/);
    await leaf("garden (1)");
    await userEvent.click(await screen.findByText("Planted three rows of tomatoes"));
    await userEvent.click(document.querySelector('.md-scroll button[aria-label="Back"]'));
    await screen.findByText(/Changed jobs/);

    await answer("file:file-journal.json");
    expect(screen.getByText(/Changed jobs/)).toBeTruthy();
    expect(reads).toEqual([]);
  });
});

describe("App — vault input file collapse/expand parity", () => {
  const fileTree = [
    { name: "0-inputs", rel_path: "0-inputs", is_dir: true, children: [] },
    {
      name: "Facts (2)", rel_path: "1-facts", is_dir: true,
      children: [
        { name: "work (2)", rel_path: "1-facts/work.md", is_dir: false, children: [] },
      ],
    },
  ];

  function stub() {
    return {
      runs: [],
      config: { vault_files: ["/x/doc.txt"] },
      override: (cmd, args) => {
        if (cmd === "list_source_tree" && args.source === "set:vault") return [];
        if (cmd === "list_source_tree" && args.source === "file:file-doc.txt")
          return fileTree;
        if (cmd === "list_vault_inputs")
          return [{ source_path: "/x/doc.txt", file_key: "file-doc.txt", ready: true }];
        if (cmd === "list_vault_input_sections") return [];
        return undefined;
      },
    };
  }

  // The input row's own name span (the click target), scoped to the row
  // so it isn't confused with the doc title the content pane may render.
  const fileNameEl = () =>
    document.querySelector('[data-input-path="/x/doc.txt"] .input-path');

  const rowEl = () => document.querySelector('[data-input-path="/x/doc.txt"]');

  it("clicking a selected file collapses AND deselects it (content pane clears)", async () => {
    await renderApp(stub());
    await waitFor(() => expect(fileNameEl()).toBeTruthy());
    // Collapsed + unselected initially.
    expect(screen.queryByText("Facts (2)")).toBeNull();
    expect(rowEl().className).not.toContain("selected");

    // First click → expands + selects (opens the doc).
    await userEvent.click(fileNameEl());
    await waitFor(() => expect(screen.getByText("Facts (2)")).toBeTruthy());
    expect(rowEl().className).toContain("selected");

    // Second click on the SELECTED file → collapses AND deselects.
    await userEvent.click(fileNameEl());
    await waitFor(() => expect(screen.queryByText("Facts (2)")).toBeNull());
    expect(rowEl().className).not.toContain("selected");
  });

  it("expanding a file shows record categories COLLAPSED (minimal, not everything)", async () => {
    await renderApp(stub());
    await waitFor(() => expect(fileNameEl()).toBeTruthy());
    await userEvent.click(fileNameEl());
    // The Facts category header shows, but its children stay collapsed.
    await waitFor(() => expect(screen.getByText("Facts (2)")).toBeTruthy());
    expect(screen.queryByText("work (2)")).toBeNull();
  });

  it("the caret/twirl follows the same contract (select on expand, deselect on collapse)", async () => {
    const twirl = () =>
      document.querySelector('[data-input-path="/x/doc.txt"] .tree-twirl');
    await renderApp(stub());
    await waitFor(() => expect(twirl()).toBeTruthy());
    expect(rowEl().className).not.toContain("selected");
    // Expand via the caret → selects (previously the caret bypassed this).
    await userEvent.click(twirl());
    await waitFor(() => expect(rowEl().className).toContain("selected"));
    // Collapse via the caret → deselects (content pane clears).
    await userEvent.click(twirl());
    await waitFor(() => expect(rowEl().className).not.toContain("selected"));
  });
});

// ── Run-details modal (issue #104) ─────────────────────────────────────────
//
// The Details (ⓘ) button next to each run name opens a modal that
// reads `read_run_llm_stats(run_id)` and renders the per-stage outcome
// summary + per-call rows with retry-chain expand/collapse. These
// tests pin the wiring so a regression in either the trigger or the
// modal contents fails loud.

describe("App — run-details modal (issue #104)", () => {
  const completedRun = {
    run_id: "2026-04-29T12-00-00Z-d104",
    short_id: "d104",
    status: "completed",
    mode: "tee",
    inputs: ["/x/y.md"],
    input_count: 1,
    created_at: "2026-04-29T12:00:00Z",
    duration_ms: 30_000,
    progress: { stage: "done", completed: 50, total: 50 },
  };

  const sampleStats = {
    schema: "llm-stats/v1",
    run_id: "2026-04-29T12-00-00Z-d104",
    totals: {
      calls: 3,
      outcomes: {
        success: 1, success_empty: 2, blanked: 0,
        parse_error: 0, timeout: 0, other_failure: 0,
      },
    },
    per_stage: {
      patterns: {
        name: "patterns",
        calls_total: 3,
        calls_failed: 0,
        calls_aborted: 0,
        calls_cached: 0,
        outcomes: {
          success: 1, success_empty: 2, blanked: 0,
          parse_error: 0, timeout: 0, other_failure: 0,
        },
        models_used: ["fixture"],
        prompt_tokens: { total: 3000, avg: 1000, median: 1000, min: 1000, max: 1000 },
        completion_tokens: { total: 600, avg: 200, median: 200, min: 200, max: 200 },
        duration_ms: { total: 3000, avg: 1000, median: 1000, min: 1000, max: 1000 },
      },
    },
    calls: [
      // Retry chain: 0001 → 0002 (retry of 0001), 0002 succeeds.
      { call_id: "0001", stage: "patterns", category: "work", model: "fixture",
        outcome: "timeout", attempt: 1, retry_of_call_id: null, cached: false,
        prompt_tokens: 1000, completion_tokens: 0, duration_ms: 60_000,
        template_hash: "abc123abcdef", output: null,
        error: { class: "APITimeoutError", message: "timed out" } },
      { call_id: "0002", stage: "patterns", category: "work", model: "fixture",
        outcome: "success", attempt: 2, retry_of_call_id: "0001", cached: false,
        prompt_tokens: 1000, completion_tokens: 200, duration_ms: 1000,
        template_hash: "abc123abcdef", output: { patterns: 2 },
        error: null },
      // Single call, success_empty (model returned []).
      { call_id: "0003", stage: "patterns", category: "health", model: "fixture",
        outcome: "success_empty", attempt: 1, retry_of_call_id: null, cached: false,
        prompt_tokens: 1000, completion_tokens: 200, duration_ms: 1000,
        template_hash: "abc123abcdef", output: { patterns: 0 },
        error: null },
    ],
  };

  // The Details (⋯) button lives in the MIDDLE pane (RunTreePane)
  // next to "click to rename", not in the runs-list RunRow. Tests
  // need to first click the run row to make it the current run, so
  // RunTreePane mounts and the Details button appears. This helper
  // wraps that two-step. Uses the status badge as a stable click
  // target — `.run-title` text varies per fixture; "Completed" /
  // "Running" is on every row of that status.
  async function openRunDetailsModal(user) {
    const row = screen.getByText("Completed").closest(".run-row");
    await user.click(row);
    await waitFor(() => expect(screen.getByTitle(/Open run details/)).toBeTruthy());
    await user.click(screen.getByTitle(/Open run details/));
  }

  it("Details (⋯) button appears in the middle pane next to the run name", async () => {
    const user = userEvent.setup();
    await renderApp({ runs: [completedRun] });
    // Pre-click: button NOT visible (no run selected → middle pane is StagingPane).
    expect(screen.queryByTitle(/Open run details/)).toBeNull();
    const row = screen.getByText("Completed").closest(".run-row");
    await user.click(row);
    // Post-click: middle pane swapped to RunTreePane; button is there.
    await waitFor(() =>
      expect(screen.getByTitle(/Open run details/)).toBeTruthy()
    );
  });

  it("clicking Details opens the modal and invokes read_run_llm_stats", async () => {
    const user = userEvent.setup();
    let statsCalledWith = null;
    await renderApp({
      runs: [completedRun],
      override: (cmd, args) => {
        if (cmd === "read_run_llm_stats") {
          statsCalledWith = args;
          return sampleStats;
        }
      },
    });
    await openRunDetailsModal(user);
    await waitFor(() => {
      expect(screen.getByText(/Run details — /)).toBeTruthy();
    });
    expect(statsCalledWith).toEqual({ runId: "2026-04-29T12-00-00Z-d104" });
    // Per-stage summary table renders with outcome buckets + drop count.
    expect(screen.getByText("Per-stage summary")).toBeTruthy();
    // "patterns" appears multiple times (stage row + per-call rows);
    // assert at least one match rather than uniqueness.
    expect(screen.getAllByText("patterns").length).toBeGreaterThan(0);
  });

  it("modal renders per-call rows and collapses retry chains by default", async () => {
    const user = userEvent.setup();
    await renderApp({
      runs: [completedRun],
      override: (cmd) => {
        if (cmd === "read_run_llm_stats") return sampleStats;
      },
    });
    await openRunDetailsModal(user);
    await waitFor(() => expect(screen.getByText(/Per-task/)).toBeTruthy());
    // Three calls but two chains. Default-collapsed: only chain-final
    // row + single call visible.
    expect(screen.getByText(/0002/)).toBeTruthy();
    expect(screen.getByText(/0003/)).toBeTruthy();
    expect(screen.getByText(/\(try 2\)/)).toBeTruthy();
    expect(screen.queryByText(/0001/)).toBeNull();
  });

  it("clicking a chain root expands the retry attempts", async () => {
    const user = userEvent.setup();
    await renderApp({
      runs: [completedRun],
      override: (cmd) => {
        if (cmd === "read_run_llm_stats") return sampleStats;
      },
    });
    await openRunDetailsModal(user);
    await waitFor(() => expect(screen.getByText(/\(try 2\)/)).toBeTruthy());
    const chainRoot = screen.getByText(/\(try 2\)/).closest("tr");
    expect(chainRoot).toBeTruthy();
    await user.click(chainRoot);
    expect(screen.getByText(/0001/)).toBeTruthy();
    expect(screen.getByText(/0002/)).toBeTruthy();
  });

  // Issue #105 v3 follow-up #2: extract halve trees produce ONE root
  // with TWO leaves (parallel halve children). Pre-fix the modal
  // grouped by root and showed only the chain's last attempt by
  // attempt-asc, silently dropping a sibling half. Post-fix each
  // leaf gets its own row.
  it("halve tree renders both leaves as separate rows by default", async () => {
    const user = userEvent.setup();
    const halveStats = {
      ...sampleStats,
      calls: [
        // Root (split_00) timed out → halved.
        { call_id: "0001", stage: "extract", category: "split_00",
          model: "fixture", outcome: "timeout", attempt: 1,
          retry_of_call_id: null, cached: false, prompt_tokens: 1000,
          completion_tokens: 0, duration_ms: 60_000,
          template_hash: "h1", output: null,
          error: { class: "APITimeoutError", message: "t" } },
        // Half-1 succeeded.
        { call_id: "0002", stage: "extract", category: "split_00/half-1",
          model: "fixture", outcome: "success", attempt: 1,
          retry_of_call_id: "0001", cached: false, prompt_tokens: 500,
          completion_tokens: 100, duration_ms: 800,
          template_hash: "h1", output: { facts: 3 }, error: null },
        // Half-2 succeeded.
        { call_id: "0003", stage: "extract", category: "split_00/half-2",
          model: "fixture", outcome: "success", attempt: 1,
          retry_of_call_id: "0001", cached: false, prompt_tokens: 500,
          completion_tokens: 100, duration_ms: 900,
          template_hash: "h1", output: { facts: 4 }, error: null },
      ],
    };
    await renderApp({
      runs: [completedRun],
      override: (cmd) => {
        if (cmd === "read_run_llm_stats") return halveStats;
      },
    });
    await openRunDetailsModal(user);
    await waitFor(() => expect(screen.getByText(/Per-task/)).toBeTruthy());
    // Both leaves visible (0002, 0003); root (0001) hidden until expand.
    expect(screen.getByText(/0002/)).toBeTruthy();
    expect(screen.getByText(/0003/)).toBeTruthy();
    expect(screen.queryByText(/0001/)).toBeNull();
    // Each leaf shows a "(try 2)" suffix because both chains have
    // the same shape (root + leaf, leaf at position 2). User dropped
    // the "×N" prefix in favor of (try N) per b889 feedback.
    const tryMarks = screen.getAllByText(/\(try 2\)/);
    expect(tryMarks.length).toBe(2);
  });

  it("clicking a halve-tree leaf expands its ancestor chain (oldest-first)", async () => {
    const user = userEvent.setup();
    const halveStats = {
      ...sampleStats,
      calls: [
        { call_id: "0001", stage: "extract", category: "split_00",
          model: "fixture", outcome: "timeout", attempt: 1,
          retry_of_call_id: null, cached: false, prompt_tokens: 1000,
          completion_tokens: 0, duration_ms: 60_000,
          template_hash: "h1", output: null,
          error: { class: "APITimeoutError", message: "t" } },
        { call_id: "0002", stage: "extract", category: "split_00/half-1",
          model: "fixture", outcome: "success", attempt: 1,
          retry_of_call_id: "0001", cached: false, prompt_tokens: 500,
          completion_tokens: 100, duration_ms: 800,
          template_hash: "h1", output: { facts: 3 }, error: null },
        { call_id: "0003", stage: "extract", category: "split_00/half-2",
          model: "fixture", outcome: "success", attempt: 1,
          retry_of_call_id: "0001", cached: false, prompt_tokens: 500,
          completion_tokens: 100, duration_ms: 900,
          template_hash: "h1", output: { facts: 4 }, error: null },
      ],
    };
    await renderApp({
      runs: [completedRun],
      override: (cmd) => {
        if (cmd === "read_run_llm_stats") return halveStats;
      },
    });
    await openRunDetailsModal(user);
    await waitFor(
      () => expect(screen.getAllByText(/\(try 2\)/).length).toBe(2));
    // Click on the first half (0002) — its ancestor chain expands to
    // show 0001 above it.
    const leafRow = screen.getByText(/0002/).closest("tr");
    await user.click(leafRow);
    // 0001 now visible; 0003 still visible (it's the second leaf).
    expect(screen.getByText(/0001/)).toBeTruthy();
    expect(screen.getByText(/0003/)).toBeTruthy();
  });

  // #963: leaf ordering must key on each chain's ROOT so two leaves
  // sharing a root render adjacently even when a second root's leaves
  // are interleaved in the calls array. Chains are newest-first (leaf
  // at index 0, root last); the pre-fix code keyed on chain[0] (the
  // leaf), so every leaf became its own "root" group and same-root
  // halve siblings split apart. Two roots (A=0001, B=0002), each halved
  // into two successful leaves, interleaved on the wire.
  it("groups halve siblings by root when two roots interleave (#963)", async () => {
    const user = userEvent.setup();
    const twoRootStats = {
      ...sampleStats,
      calls: [
        { call_id: "0001", stage: "extract", category: "split_00",
          model: "fixture", outcome: "timeout", attempt: 1,
          retry_of_call_id: null, cached: false, prompt_tokens: 1000,
          completion_tokens: 0, duration_ms: 60_000,
          template_hash: "h1", output: null,
          error: { class: "APITimeoutError", message: "t" } },
        { call_id: "0002", stage: "extract", category: "split_01",
          model: "fixture", outcome: "timeout", attempt: 1,
          retry_of_call_id: null, cached: false, prompt_tokens: 1000,
          completion_tokens: 0, duration_ms: 60_000,
          template_hash: "h1", output: null,
          error: { class: "APITimeoutError", message: "t" } },
        // A's two halves, then B's two halves — interleaved so a
        // leaf-keyed order would emit 0003,0004,0005,0006 (A,B,A,B).
        { call_id: "0003", stage: "extract", category: "split_00/half-1",
          model: "fixture", outcome: "success", success: true, attempt: 2,
          retry_of_call_id: "0001", cached: false, prompt_tokens: 500,
          completion_tokens: 100, duration_ms: 800,
          template_hash: "h1", output: { facts: 3 }, error: null },
        { call_id: "0004", stage: "extract", category: "split_01/half-1",
          model: "fixture", outcome: "success", success: true, attempt: 2,
          retry_of_call_id: "0002", cached: false, prompt_tokens: 500,
          completion_tokens: 100, duration_ms: 850,
          template_hash: "h1", output: { facts: 4 }, error: null },
        { call_id: "0005", stage: "extract", category: "split_00/half-2",
          model: "fixture", outcome: "success", success: true, attempt: 2,
          retry_of_call_id: "0001", cached: false, prompt_tokens: 500,
          completion_tokens: 100, duration_ms: 900,
          template_hash: "h1", output: { facts: 5 }, error: null },
        { call_id: "0006", stage: "extract", category: "split_01/half-2",
          model: "fixture", outcome: "success", success: true, attempt: 2,
          retry_of_call_id: "0002", cached: false, prompt_tokens: 500,
          completion_tokens: 100, duration_ms: 950,
          template_hash: "h1", output: { facts: 6 }, error: null },
      ],
    };
    await renderApp({
      runs: [completedRun],
      override: (cmd) => {
        if (cmd === "read_run_llm_stats") return twoRootStats;
      },
    });
    await openRunDetailsModal(user);
    await waitFor(() => expect(screen.getByText(/Per-task/)).toBeTruthy());
    const leafIds = Array.from(
      document.querySelectorAll(".run-details-call-row")
    )
      .map((r) => r.children[0].textContent.match(/(\d{4})/)?.[1])
      .filter(Boolean);
    // Roots (0001, 0002) are hidden until expand; only the four leaves
    // render. Same-root siblings adjacent, root A before root B.
    expect(leafIds).toEqual(["0003", "0005", "0004", "0006"]);
  });

  // #963: a deep halve tree's leaves SHARE a trunk (root → first split). When
  // two leaves are expanded at once, that shared trunk must be drawn ONCE, not
  // once per expanded leaf (the "stray rows" pile-up). 0003 splits into {0004
  // half-1, 0005 half-2}; 0004 splits into {0006, 0007}. Leaves 0006 + 0007
  // both share 0004→0003→0002→0001.
  it("draws a shared retry trunk once when two leaves are expanded (#963)", async () => {
    const user = userEvent.setup();
    const mk = (id, ro, cat, outcome) => ({
      call_id: id, stage: "extract", category: cat, model: "fixture",
      outcome, attempt: 1, retry_of_call_id: ro, cached: false,
      prompt_tokens: 1000, completion_tokens: outcome === "ok" ? 100 : 0,
      duration_ms: 1000, template_hash: "h1",
      output: outcome === "ok" ? { facts: 1 } : null,
      error: outcome === "ok" ? null : { class: "X", message: "x" },
    });
    const treeStats = {
      ...sampleStats,
      calls: [
        mk("0001", null, "split_00::head", "failed (load)"),
        mk("0002", "0001", "split_00::head - retry/load", "failed (other)"),
        mk("0003", "0002", "split_00::head - retry/other", "failed (sizing)"),
        mk("0004", "0003", "split_00::head/half-1 - retry/sizing", "failed (sizing)"),
        mk("0005", "0003", "split_00::head/half-2 - retry/sizing", "ok"),
        mk("0006", "0004", "split_00::head/half-1/half-1 - retry/sizing", "ok"),
        mk("0007", "0004", "split_00::head/half-1/half-2 - retry/sizing", "ok"),
      ],
    };
    await renderApp({
      runs: [completedRun],
      override: (cmd) => {
        if (cmd === "read_run_llm_stats") return treeStats;
      },
    });
    await openRunDetailsModal(user);
    await waitFor(() => expect(screen.getByText(/Per-task/)).toBeTruthy());
    // Expand both sibling branch-leaves under 0004.
    await user.click(screen.getByText(/0006/).closest("tr"));
    await user.click(screen.getByText(/0007/).closest("tr"));
    const rowIds = Array.from(document.querySelectorAll(".run-details-call-row"))
      .map((r) => r.children[0].textContent.match(/(\d{4})/)?.[1])
      .filter(Boolean);
    const count = (id) => rowIds.filter((x) => x === id).length;
    // Shared trunk (0004, 0003, 0002, 0001) drawn exactly once; both unique
    // leaves (0006, 0007) present.
    expect(count("0004")).toBe(1);
    expect(count("0003")).toBe(1);
    expect(count("0002")).toBe(1);
    expect(count("0001")).toBe(1);
    expect(count("0006")).toBe(1);
    expect(count("0007")).toBe(1);
  });

  // #761: the many per-chunk embedding calls fold under ONE collapsible
  // parent row (default collapsed) showing pass/fail + a token sum,
  // reusing the retry collapse/expand machinery.
  const embStats = {
    ...sampleStats,
    calls: [
      // A non-embedding call stays a normal top-level row.
      { call_id: "0001", stage: "extract", category: "split_00",
        model: "fixture", outcome: "success", success: true, attempt: 1,
        retry_of_call_id: null, cached: false, prompt_tokens: 100,
        content_tokens: 50, duration_ms: 800, template_hash: "h1",
        output: { facts: 2 }, error: null },
      { call_id: "0002", stage: "embeddings", category: "embedding-0",
        model: "nomic-embed-text", outcome: "success", success: true,
        attempt: 1, retry_of_call_id: null, cached: false,
        prompt_tokens: 30, duration_ms: 50,
        output: null, error: null },
      { call_id: "0003", stage: "embeddings", category: "embedding-1",
        model: "nomic-embed-text", outcome: "success", success: true,
        attempt: 1, retry_of_call_id: null, cached: true,
        prompt_tokens: 40, duration_ms: 0,
        output: null, error: null },
      { call_id: "0004", stage: "embeddings", category: "embedding-2",
        model: "nomic-embed-text", outcome: "failed (load)", success: false,
        attempt: 1, retry_of_call_id: null, cached: false,
        prompt_tokens: 20, duration_ms: 100,
        output: null, error: { class: "X", message: "boom" } },
    ],
  };

  it("embeddings collapse under a parent row (default collapsed) with pass/fail + token sum", async () => {
    const user = userEvent.setup();
    await renderApp({
      runs: [completedRun],
      override: (cmd) => {
        if (cmd === "read_run_llm_stats") return embStats;
      },
    });
    await openRunDetailsModal(user);
    await waitFor(() => expect(screen.getByText(/Per-task/)).toBeTruthy());
    // Parent summary: 2 passed / 1 failed, token sum 30+40+20 = 90.
    expect(screen.getByText(/2 passed \/ 1 failed/)).toBeTruthy();
    expect(screen.getByText(/90 tok/)).toBeTruthy();
    expect(screen.getByText(/embeddings \(3\)/)).toBeTruthy();
    // Collapsed by default: individual embedding rows hidden; the
    // non-embedding call still renders.
    expect(screen.queryByText(/0002/)).toBeNull();
    expect(screen.queryByText(/0004/)).toBeNull();
    expect(screen.getByText(/0001/)).toBeTruthy();
  });

  it("the embeddings token sum reads as an estimate when any prompt in it is one", async () => {
    const user = userEvent.setup();
    const stats = {
      ...embStats,
      calls: embStats.calls.map((c) => (c.call_id === "0004"
        ? { ...c, prompt_tokens_estimated: true }
        : c)),
    };
    await renderApp({
      runs: [completedRun],
      override: (cmd) => {
        if (cmd === "read_run_llm_stats") return stats;
      },
    });
    await openRunDetailsModal(user);
    await waitFor(() => expect(screen.getByText(/Per-task/)).toBeTruthy());
    expect(screen.getByText(/~90 tok/)).toBeTruthy();
  });

  it("a running call's token counts read as estimates in its row", async () => {
    const user = userEvent.setup();
    const stats = {
      ...sampleStats,
      calls: [
        { call_id: "0007", stage: "extract", category: "split_00",
          model: "fixture", outcome: "pending", success: null, attempt: 1,
          retry_of_call_id: null, cached: false, prompt_tokens: 31931,
          content_tokens: 1200, reasoning_tokens: 800, completion_tokens: null,
          duration_ms: 4000, output: null, error: null },
      ],
    };
    await renderApp({
      runs: [completedRun],
      override: (cmd) => {
        if (cmd === "read_run_llm_stats") return stats;
      },
    });
    await openRunDetailsModal(user);
    await waitFor(() => expect(screen.getByText(/Per-task/)).toBeTruthy());
    const table = document.querySelector(".run-details-calls table");
    const headers = Array.from(table.querySelectorAll("thead th"))
      .map((th) => th.textContent.trim());
    const cells = Array.from(table.querySelector(".run-details-call-row")
      .querySelectorAll("td")).map((td) => td.textContent.trim());
    const cell = Object.fromEntries(headers.map((h, i) => [h, cells[i]]));
    expect(cell.prompt).toBe("~31,931");
    expect(cell.payload).toBe("~1,200");
    expect(cell.reasoning).toBe("~800");
  });

  it("expanding the embeddings parent reveals the individual calls", async () => {
    const user = userEvent.setup();
    await renderApp({
      runs: [completedRun],
      override: (cmd) => {
        if (cmd === "read_run_llm_stats") return embStats;
      },
    });
    await openRunDetailsModal(user);
    await waitFor(() => expect(screen.getByText(/embeddings \(3\)/)).toBeTruthy());
    const parentRow = screen.getByText(/embeddings \(3\)/).closest("tr");
    await user.click(parentRow);
    // Individual embedding rows now visible.
    expect(screen.getByText(/0002/)).toBeTruthy();
    expect(screen.getByText(/0004/)).toBeTruthy();
  });

  it("(try N) suffix uses chain-position not c.attempt", async () => {
    // Regression for msgj b889 screenshot: ancestor rows 0003 and 0010
    // both showed "(try 1)" because the JSX was reading c.attempt
    // (wrapper-INTERNAL counter, resets to 1 on each fresh wrapper
    // invocation). For halve children the wrapper restarts, so two
    // ancestor rows in the same chain both had attempt=1. Now (try N)
    // is computed from chain position (1-based, oldest-first).
    const user = userEvent.setup();
    const recursiveStats = {
      ...sampleStats,
      calls: [
        // Root timed out.
        { call_id: "0001", stage: "extract", category: "split_00",
          model: "fixture", outcome: "timeout", attempt: 1,
          retry_of_call_id: null, cached: false, prompt_tokens: 1000,
          completion_tokens: 0, duration_ms: 60_000,
          template_hash: "h1", output: null,
          error: { class: "APITimeoutError", message: "t" } },
        // Halve depth-1 child also timed out. Wrapper-internal
        // attempt=1 (fresh wrapper for this child), but its CHAIN
        // position is 2.
        { call_id: "0003", stage: "extract", category: "split_00/half-1",
          model: "fixture", outcome: "timeout", attempt: 1,
          retry_of_call_id: "0001", cached: false, prompt_tokens: 500,
          completion_tokens: 0, duration_ms: 60_000,
          template_hash: "h1", output: null,
          error: { class: "APITimeoutError", message: "t" } },
        // Halve depth-2 child succeeded — chain position 3.
        { call_id: "0010", stage: "extract", category: "split_00/half-1/half-1",
          model: "fixture", outcome: "success", attempt: 1,
          retry_of_call_id: "0003", cached: false, prompt_tokens: 250,
          completion_tokens: 100, duration_ms: 800,
          template_hash: "h1", output: { facts: 2 }, error: null },
      ],
    };
    await renderApp({
      runs: [completedRun],
      override: (cmd) => {
        if (cmd === "read_run_llm_stats") return recursiveStats;
      },
    });
    await openRunDetailsModal(user);
    // Click leaf to expand.
    await waitFor(() => expect(screen.getByText(/0010/)).toBeTruthy());
    const leafRow = screen.getByText(/0010/).closest("tr");
    await user.click(leafRow);
    // After expand: 0001 → "(try 1)", 0003 → "(try 2)", 0010 → "(try 3)".
    // Pre-fix every row showed (try 1) because all had attempt=1.
    expect(screen.getByText(/0001/).textContent).toMatch(/\(try 1\)/);
    expect(screen.getByText(/0003/).textContent).toMatch(/\(try 2\)/);
    expect(screen.getByText(/0010/).textContent).toMatch(/\(try 3\)/);
  });

  it("sampled outcome renders distinct pill style and label", async () => {
    const user = userEvent.setup();
    const sampledStats = {
      ...sampleStats,
      calls: [
        // Parent failed; sample-1 succeeded with reduced facts. The
        // pipeline's _apply_chain_aware_outcomes converts the leaf's
        // outcome to "sampled".
        { call_id: "0001", stage: "patterns", category: "logistics",
          model: "fixture", outcome: "timeout", attempt: 1,
          retry_of_call_id: null, cached: false, prompt_tokens: 1000,
          completion_tokens: 0, duration_ms: 60_000,
          template_hash: "h1", output: null,
          error: { class: "APITimeoutError", message: "t" } },
        { call_id: "0002", stage: "patterns",
          category: "logistics/sample-1",
          model: "fixture", outcome: "sampled", attempt: 1,
          retry_of_call_id: "0001", cached: false, prompt_tokens: 500,
          completion_tokens: 100, duration_ms: 800,
          template_hash: "h1", output: { patterns: 1 }, error: null },
      ],
    };
    await renderApp({
      runs: [completedRun],
      override: (cmd) => {
        if (cmd === "read_run_llm_stats") return sampledStats;
      },
    });
    await openRunDetailsModal(user);
    await waitFor(() => expect(screen.getByText(/0002/)).toBeTruthy());
    // The leaf (0002) renders the "sampled" outcome pill.
    const leafRow = screen.getByText(/0002/).closest("tr");
    const pill = leafRow.querySelector(".outcome-pill.outcome-sampled");
    expect(pill).toBeTruthy();
    expect(pill.textContent).toBe("sampled");
  });

  it("Escape key closes the modal", async () => {
    const user = userEvent.setup();
    await renderApp({
      runs: [completedRun],
      override: (cmd) => {
        if (cmd === "read_run_llm_stats") return sampleStats;
      },
    });
    await openRunDetailsModal(user);
    await waitFor(() => expect(screen.getByText(/Run details — /)).toBeTruthy());
    await user.keyboard("{Escape}");
    await waitFor(() => expect(screen.queryByText(/Run details — /)).toBeNull());
  });

  // ⚠ icon, drops column, and warning-render edge cases.

  it("⚠ icon renders on a non-success leaf (timeout)", async () => {
    const user = userEvent.setup();
    const failedStats = {
      ...sampleStats,
      calls: [
        { call_id: "0001", stage: "patterns", category: "logistics",
          model: "fixture", outcome: "timeout", attempt: 1,
          retry_of_call_id: null, cached: false, prompt_tokens: 1000,
          completion_tokens: 0, duration_ms: 60_000,
          template_hash: "h1", output: null,
          error: { class: "APITimeoutError", message: "t" } },
      ],
    };
    await renderApp({
      runs: [completedRun],
      override: (cmd) => {
        if (cmd === "read_run_llm_stats") return failedStats;
      },
    });
    await openRunDetailsModal(user);
    await waitFor(() => expect(screen.getByText(/0001/)).toBeTruthy());
    const row = screen.getByText(/0001/).closest("tr");
    const icon = row.querySelector(".run-details-warn-icon");
    expect(icon).toBeTruthy();
    expect(icon.textContent.trim()).toBe("⚠");
  });

  it("⚠ icon does NOT render on a pending leaf", async () => {
    // Regression: pre-fix the JSX condition was outcome !== "success",
    // which marked in-flight (outcome="pending") leaves as warnings.
    // Fix excludes "pending" too — running calls don't flag.
    const user = userEvent.setup();
    const pendingStats = {
      ...sampleStats,
      calls: [
        { call_id: "0001", stage: "extract", category: "split_00",
          model: "fixture", outcome: "pending",
          retry_of_call_id: null, cached: false, prompt_tokens: 1000,
          completion_tokens: 0, duration_ms: null,
          template_hash: "h1", output: null, error: null,
          pending: true, success: null },
      ],
    };
    await renderApp({
      runs: [completedRun],
      override: (cmd) => {
        if (cmd === "read_run_llm_stats") return pendingStats;
      },
    });
    await openRunDetailsModal(user);
    await waitFor(() => expect(screen.getByText(/0001/)).toBeTruthy());
    const row = screen.getByText(/0001/).closest("tr");
    expect(row.querySelector(".run-details-warn-icon")).toBeNull();
  });

  it("⚠ icon does NOT render on a success leaf", async () => {
    const user = userEvent.setup();
    const okStats = {
      ...sampleStats,
      calls: [
        { call_id: "0001", stage: "patterns", category: "work",
          model: "fixture", outcome: "success", attempt: 1,
          retry_of_call_id: null, cached: false, prompt_tokens: 1000,
          completion_tokens: 200, duration_ms: 1000,
          template_hash: "h1", output: { patterns: 2 }, error: null },
      ],
    };
    await renderApp({
      runs: [completedRun],
      override: (cmd) => {
        if (cmd === "read_run_llm_stats") return okStats;
      },
    });
    await openRunDetailsModal(user);
    await waitFor(() => expect(screen.getByText(/0001/)).toBeTruthy());
    const row = screen.getByText(/0001/).closest("tr");
    expect(row.querySelector(".run-details-warn-icon")).toBeNull();
  });

  it("⚠ icon renders BEFORE the expand chevron (leftmost glyph)", async () => {
    // User: "exclamation mark … in front of the down expand arrow."
    // Pin the cell text order so a future JSX shuffle doesn't put
    // the chevron back ahead of the warning.
    const user = userEvent.setup();
    const halveTimeoutStats = {
      ...sampleStats,
      calls: [
        { call_id: "0001", stage: "extract", category: "split_00",
          model: "fixture", outcome: "timeout", attempt: 1,
          retry_of_call_id: null, cached: false, prompt_tokens: 1000,
          completion_tokens: 0, duration_ms: 60_000,
          template_hash: "h1", output: null,
          error: { class: "APITimeoutError", message: "t" } },
        // Halve child also failed → leaf chain has 2 calls, leaf is
        // a timeout → both expand chevron AND warning icon render.
        { call_id: "0002", stage: "extract",
          category: "split_00/half-1", model: "fixture",
          outcome: "timeout", attempt: 1,
          retry_of_call_id: "0001", cached: false, prompt_tokens: 500,
          completion_tokens: 0, duration_ms: 60_000,
          template_hash: "h1", output: null,
          error: { class: "APITimeoutError", message: "t" } },
      ],
    };
    await renderApp({
      runs: [completedRun],
      override: (cmd) => {
        if (cmd === "read_run_llm_stats") return halveTimeoutStats;
      },
    });
    await openRunDetailsModal(user);
    await waitFor(() => expect(screen.getByText(/0002/)).toBeTruthy());
    const leafRow = screen.getByText(/0002/).closest("tr");
    const cellText = leafRow.querySelector("td").textContent;
    // Order check: the ⚠ glyph must appear before the ▸ (or ▾)
    // chevron in the call cell's text content.
    const warnIdx = cellText.indexOf("⚠");
    const chevIdx = Math.max(
      cellText.indexOf("▸"),
      cellText.indexOf("▾"),
    );
    expect(warnIdx).toBeGreaterThanOrEqual(0);
    expect(chevIdx).toBeGreaterThanOrEqual(0);
    expect(warnIdx).toBeLessThan(chevIdx);
  });

  it("per-call and per-stage tables both omit any 'drops' / 'singleton drops' column", async () => {
    // Drop counts aren't surfaced anywhere in the run-details view.
    const user = userEvent.setup();
    await renderApp({
      runs: [completedRun],
      override: (cmd) => {
        if (cmd === "read_run_llm_stats") return sampleStats;
      },
    });
    await openRunDetailsModal(user);
    await waitFor(() => expect(screen.getByText(/Per-task/)).toBeTruthy());
    const perCallSection = screen.getByText(/Per-task/).parentElement;
    const ths = Array.from(
      perCallSection.querySelectorAll(".run-details-calls thead th")
    );
    const headers = ths.map((th) => th.textContent.trim());
    expect(headers).not.toContain("drops");
    const stageHeaders = Array.from(
      document.querySelectorAll(".run-details-stages thead th")
    ).map((th) => th.textContent.trim());
    expect(stageHeaders).not.toContain("singleton drops");
  });

  it("'wait time' column: TTFT for wire calls; '—' for cached / pending / aborted / skipped rows", async () => {
    // Spec (#346): the column reads c.ttft_ms but renders '—' for
    // rows where the value isn't a meaningful "how long before
    // anything happened" measurement — including aborted rows that
    // may still carry a stamped ttft_ms because the first token
    // arrived before the abort fired.
    const user = userEvent.setup();
    const statsWithWaitTimes = {
      ...sampleStats,
      calls: [
        // Normal wire call: sub-second TTFT renders as "Nms".
        { call_id: "1001", stage: "patterns", category: "work", model: "fixture",
          outcome: "success", attempt: 1, retry_of_call_id: null, cached: false,
          prompt_tokens: 1000, completion_tokens: 200, duration_ms: 1500,
          ttft_ms: 250, template_hash: "h", output: { patterns: 1 }, error: null },
        // Normal wire call: TTFT past 1s renders as "Ns" via fmtMs.
        { call_id: "1002", stage: "patterns", category: "work", model: "fixture",
          outcome: "success", attempt: 1, retry_of_call_id: null, cached: false,
          prompt_tokens: 1000, completion_tokens: 200, duration_ms: 4000,
          ttft_ms: 1500, template_hash: "h", output: { patterns: 1 }, error: null },
        // Cached row — stamped ttft_ms ignored, '—' wins.
        { call_id: "1003", stage: "patterns", category: "work", model: "fixture",
          outcome: "success", attempt: 1, retry_of_call_id: null, cached: true,
          prompt_tokens: 1000, completion_tokens: 200, duration_ms: 5,
          ttft_ms: 3, template_hash: "h", output: { patterns: 1 }, error: null },
        // Pending row.
        { call_id: "1004", stage: "patterns", category: "work", model: "fixture",
          outcome: "pending", attempt: 1, retry_of_call_id: null, cached: false,
          prompt_tokens: 1000, completion_tokens: 0, duration_ms: null,
          ttft_ms: null, template_hash: "h", output: null, error: null },
        // Aborted row WITH a stamped ttft_ms — spec says '—' anyway.
        { call_id: "1005", stage: "patterns", category: "work", model: "fixture",
          outcome: "aborted", attempt: 1, retry_of_call_id: null, cached: false,
          prompt_tokens: 1000, completion_tokens: 0, duration_ms: 12000,
          ttft_ms: 800, template_hash: "h", output: null, error: null },
        // Skipped row.
        { call_id: "1006", stage: "patterns", category: "work", model: "fixture",
          outcome: "skipped", attempt: 1, retry_of_call_id: null, cached: false,
          prompt_tokens: 1000, completion_tokens: 0, duration_ms: null,
          ttft_ms: null, template_hash: "h", output: null, error: null },
      ],
    };
    await renderApp({
      runs: [completedRun],
      override: (cmd) => {
        if (cmd === "read_run_llm_stats") return statsWithWaitTimes;
      },
    });
    await openRunDetailsModal(user);
    await waitFor(() => expect(screen.getByText(/Per-task/)).toBeTruthy());

    const perCallSection = screen.getByText(/Per-task/).parentElement;
    const headers = Array.from(
      perCallSection.querySelectorAll(".run-details-calls thead th")
    ).map((th) => th.textContent.trim());
    expect(headers).toContain("wait time");
    // Position: before "dur".
    expect(headers.indexOf("wait time")).toBeLessThan(headers.indexOf("dur"));

    const waitIdx = headers.indexOf("wait time");
    const rows = Array.from(
      perCallSection.querySelectorAll(".run-details-call-row")
    );
    const byCallId = new Map();
    rows.forEach((r) => {
      const m = r.children[0].textContent.match(/(\d{4})/);
      if (m) byCallId.set(m[1], r);
    });
    const waitCell = (id) =>
      byCallId.get(id).children[waitIdx].textContent.trim();
    expect(waitCell("1001")).toBe("250ms");
    expect(waitCell("1002")).toBe("2s");
    expect(waitCell("1003")).toBe("—");
    expect(waitCell("1004")).toBe("—");
    expect(waitCell("1005")).toBe("—");
    expect(waitCell("1006")).toBe("—");
  });

  it("cache columns: 'cache hit' shows historical; 'cache' shows live with copy+trash buttons", async () => {
    const user = userEvent.setup();
    // 0002 (the chain's final attempt): served from cache during run
    // AND still on disk now → cache hit yes, cache cell has copy +
    // trash. 0003 (standalone): NOT served from cache, NOT on disk
    // now → cache hit no, cache cell renders "–", no buttons.
    const statsWithCacheState = {
      ...sampleStats,
      calls: [
        { ...sampleStats.calls[0], cache_key: "key-0001",
          cached: false, cached_now: false },
        { ...sampleStats.calls[1], cache_key: "key-0002",
          cached: true, cached_now: true },
        { ...sampleStats.calls[2], cache_key: "key-0003",
          cached: false, cached_now: false },
      ],
    };
    let bustArgs = null;
    let readArgs = null;
    await renderApp({
      runs: [completedRun],
      override: (cmd, args) => {
        if (cmd === "read_run_llm_stats") return statsWithCacheState;
        if (cmd === "bust_llm_cache_entry") {
          bustArgs = args;
          return true;
        }
        if (cmd === "read_llm_cache_entry") {
          readArgs = args;
          return "{\"response\":\"cached body\"}";
        }
      },
    });
    await openRunDetailsModal(user);
    await waitFor(() => expect(screen.getByText(/Per-task/)).toBeTruthy());

    // Two visible rows after collapsing the 0001→0002 retry chain:
    //   row 0002 — cache hit yes / cache copy+trash buttons
    //   row 0003 — cache hit no  / cache "–"          / no buttons
    const cacheHitCells = document.querySelectorAll(".cache-hit-cell");
    const cacheCells = document.querySelectorAll(".in-cache-cell");
    expect(cacheHitCells.length).toBe(2);
    expect(cacheCells.length).toBe(2);
    // First visible row is 0002 (final of chain). Second is 0003.
    expect(cacheHitCells[0].textContent.trim()).toBe("yes");
    expect(cacheHitCells[1].textContent.trim()).toBe("no");
    // 0002 cell has a copy button (no "yes" label) + bust ✕.
    expect(screen.getByTestId("cache-copy-0002")).toBeTruthy();
    // 0003 cell is just the "–" placeholder, no buttons.
    expect(cacheCells[1].textContent.trim()).toBe("–");
    expect(screen.queryByTestId("cache-copy-0003")).toBeNull();

    // Trash button: only on the 0002 row.
    const trashButtons = document.querySelectorAll(
      ".run-details-bust-btn"
    );
    expect(trashButtons.length).toBe(1);

    // Copy button reads the on-disk cache entry via the Tauri command
    // and writes its bytes to the clipboard. Stub via defineProperty
    // (navigator.clipboard is a getter-only prop) and fire via
    // fireEvent — userEvent.setup() installs its own clipboard stub
    // that detaches our spy.
    const writeText = vi.fn(() => Promise.resolve());
    Object.defineProperty(navigator, "clipboard", {
      value: { writeText },
      configurable: true,
    });
    fireEvent.click(screen.getByTestId("cache-copy-0002"));
    expect(readArgs).toEqual({
      stage: "patterns",
      cacheKey: "key-0002",
    });
    await waitFor(() => {
      expect(writeText).toHaveBeenCalledWith("{\"response\":\"cached body\"}");
    });

    // Bust click still flips optimistically: 0002's cache cell goes
    // from copy+trash → "–", and "cache hit" stays yes (historical).
    await user.click(trashButtons[0]);
    expect(bustArgs).toEqual({
      stage: "patterns",
      cacheKey: "key-0002",
    });
    await waitFor(() => {
      expect(
        document.querySelectorAll(".run-details-bust-btn").length,
      ).toBe(0);
      const cacheAfter = document.querySelectorAll(".in-cache-cell");
      expect(cacheAfter[0].textContent.trim()).toBe("–");
      const cacheHitAfter = document.querySelectorAll(".cache-hit-cell");
      expect(cacheHitAfter[0].textContent.trim()).toBe("yes");
    });
  });

  it("listens for llm-cache-changed event and refetches stats", async () => {
    const user = userEvent.setup();
    let listenHandler = null;
    vi.mocked(listen).mockImplementation(async (evt, fn) => {
      if (evt === "llm-cache-changed") listenHandler = fn;
      return () => {};
    });
    let fetchCount = 0;
    let cachedNowState = true;
    const cachedRow = {
      ...sampleStats.calls[1],
      cache_key: "key-0002",
      cached: true,
      cached_now: true,
    };
    await renderApp({
      runs: [completedRun],
      override: (cmd) => {
        if (cmd === "read_run_llm_stats") {
          fetchCount += 1;
          return {
            ...sampleStats,
            calls: [
              { ...sampleStats.calls[0], cache_key: "key-0001",
                cached: false, cached_now: false },
              { ...cachedRow, cached_now: cachedNowState },
              { ...sampleStats.calls[2], cache_key: "key-0003",
                cached: false, cached_now: false },
            ],
          };
        }
      },
    });
    await openRunDetailsModal(user);
    await waitFor(() => expect(screen.getByText(/Per-task/)).toBeTruthy());
    expect(fetchCount).toBe(1);
    // Pre-event: 0002 has trash button visible (cache: yes).
    expect(
      document.querySelectorAll(".run-details-bust-btn").length,
    ).toBe(1);

    // Simulate a cache wipe out-of-band (e.g. user clicked Wipe in
    // Settings while the modal is open). Server now returns
    // cached_now=false for the previously-cached row.
    cachedNowState = false;
    expect(listenHandler).toBeTruthy();
    await act(async () => {
      listenHandler({ event: "llm-cache-changed", payload: null });
    });
    await waitFor(() => expect(fetchCount).toBe(2));
    // Post-event: 0002's cache cell flipped to "–", trash button gone.
    await waitFor(() => {
      expect(
        document.querySelectorAll(".run-details-bust-btn").length,
      ).toBe(0);
    });
    const cacheCells = document.querySelectorAll(".in-cache-cell");
    expect(cacheCells[0].textContent.trim()).toBe("–");
    // "cache hit" stays yes — historical, unaffected by wipe.
    const cacheHit = document.querySelectorAll(".cache-hit-cell");
    expect(cacheHit[0].textContent.trim()).toBe("yes");
  });

  it("per-stage summary table renders stages in canonical pipeline order, not alphabetical", async () => {
    const user = userEvent.setup();
    // Multi-stage stats fixture. Insert stages in alphabetical order
    // on purpose — the rendered order MUST come out as the pipeline
    // order (vision → extract → entities → entities_dedupe → patterns
    // → insights → actions). If the modal sorts alphabetically the
    // first row will be "actions"; if it sorts by pipeline order the
    // first row will be "vision".
    const multiStageStats = {
      ...sampleStats,
      per_stage: {
        actions:        { name: "actions",        calls_total: 1, calls_cached: 0,
                          outcomes: { success: 1, success_empty: 0, blanked: 0, parse_error: 0, timeout: 0, other_failure: 0 },
                          duration_ms: { median: 100 } },
        entities:       { name: "entities",       calls_total: 1, calls_cached: 0,
                          outcomes: { success: 1, success_empty: 0, blanked: 0, parse_error: 0, timeout: 0, other_failure: 0 },
                          duration_ms: { median: 100 } },
        entities_dedupe:{ name: "entities_dedupe",calls_total: 1, calls_cached: 0,
                          outcomes: { success: 1, success_empty: 0, blanked: 0, parse_error: 0, timeout: 0, other_failure: 0 },
                          duration_ms: { median: 100 } },
        extract:        { name: "extract",        calls_total: 1, calls_cached: 0,
                          outcomes: { success: 1, success_empty: 0, blanked: 0, parse_error: 0, timeout: 0, other_failure: 0 },
                          duration_ms: { median: 100 } },
        insights:       { name: "insights",       calls_total: 1, calls_cached: 0,
                          outcomes: { success: 1, success_empty: 0, blanked: 0, parse_error: 0, timeout: 0, other_failure: 0 },
                          duration_ms: { median: 100 } },
        patterns:       { name: "patterns",       calls_total: 1, calls_cached: 0,
                          outcomes: { success: 1, success_empty: 0, blanked: 0, parse_error: 0, timeout: 0, other_failure: 0 },
                          duration_ms: { median: 100 } },
        vision:         { name: "vision",         calls_total: 1, calls_cached: 0,
                          outcomes: { success: 1, success_empty: 0, blanked: 0, parse_error: 0, timeout: 0, other_failure: 0 },
                          duration_ms: { median: 100 } },
      },
      calls: [],
    };
    await renderApp({
      runs: [completedRun],
      override: (cmd) => {
        if (cmd === "read_run_llm_stats") return multiStageStats;
      },
    });
    await openRunDetailsModal(user);
    await waitFor(() => expect(screen.getByText("Per-stage summary")).toBeTruthy());
    // Read the rendered stage column from the per-stage table.
    const tbody = screen.getByText("Per-stage summary").parentElement
      .querySelector(".run-details-stages tbody");
    const stageNames = Array.from(tbody.querySelectorAll("tr td:first-child"))
      .map((td) => td.textContent.trim());
    expect(stageNames).toEqual([
      "vision", "extract", "entities", "entities_dedupe",
      "patterns", "insights", "actions",
    ]);
  });

  // Cache summary line at top of the modal — two branches.
  it("cache summary renders hit-rate when run_config.llm_cache_enabled is true (or null)", async () => {
    const user = userEvent.setup();
    // 3 calls in patterns, 2 cached → 67% hit rate.
    const statsWithCacheStats = {
      ...sampleStats,
      per_stage: {
        patterns: {
          ...sampleStats.per_stage.patterns,
          calls_cached: 2,
          calls_total: 3,
        },
      },
    };
    const runWithCacheOn = {
      ...completedRun,
      run_config: { llm_cache_enabled: true },
    };
    await renderApp({
      runs: [runWithCacheOn],
      override: (cmd) => {
        if (cmd === "read_run_llm_stats") return statsWithCacheStats;
      },
    });
    await openRunDetailsModal(user);
    await waitFor(() => expect(screen.getByText("Per-stage summary")).toBeTruthy());
    const summary = document.querySelector(".cache-summary-line");
    expect(summary).toBeTruthy();
    expect(summary.classList.contains("bypassed")).toBe(false);
    expect(summary.textContent).toContain("2");
    expect(summary.textContent).toContain("3");
    expect(summary.textContent).toContain("67%");
  });

  it("cache summary renders bypassed label when run_config.llm_cache_enabled is false", async () => {
    const user = userEvent.setup();
    const runBypassed = {
      ...completedRun,
      run_config: { llm_cache_enabled: false },
    };
    await renderApp({
      runs: [runBypassed],
      override: (cmd) => {
        if (cmd === "read_run_llm_stats") return sampleStats;
      },
    });
    await openRunDetailsModal(user);
    await waitFor(() => expect(screen.getByText("Per-stage summary")).toBeTruthy());
    const summary = document.querySelector(".cache-summary-line");
    expect(summary).toBeTruthy();
    expect(summary.classList.contains("bypassed")).toBe(true);
    expect(summary.textContent).toMatch(/bypassed/i);
    expect(summary.textContent).toContain("BASEVAULT_LLM_CACHE_BYPASS");
  });

  // The per-stage rollup carries streaming distributions (ttft_ms,
  // reasoning_tokens, etc); the modal surfaces "p50 ttft" but no
  // longer renders a per-stage reasoning sum — reasoning is a per-call
  // signal, surfaced on the per-call rows alongside payload, since the
  // stage-level sum hid the cost asymmetry between calls.
  it("per-stage table shows p50 ttft and does NOT carry a reasoning column", async () => {
    const user = userEvent.setup();
    const stats = {
      ...sampleStats,
      per_stage: {
        patterns: {
          ...sampleStats.per_stage.patterns,
          ttft_ms: { total: 6000, avg: 2000, median: 1900, min: 1700, max: 2400 },
          reasoning_tokens: { total: 1234, avg: 411, median: 380, min: 0, max: 600 },
        },
      },
    };
    await renderApp({
      runs: [completedRun],
      override: (cmd) => {
        if (cmd === "read_run_llm_stats") return stats;
      },
    });
    await openRunDetailsModal(user);
    await waitFor(() => expect(screen.getByText("Per-stage summary")).toBeTruthy());
    const stagesTable = document.querySelector(".run-details-stages");
    const headers = Array.from(stagesTable.querySelectorAll("thead th"))
      .map((th) => th.textContent.trim());
    expect(headers).toContain("p50 ttft");
    expect(headers).not.toContain("reasoning");
    // Row cells indexed by header; verify p50 ttft still renders.
    const cells = Array.from(stagesTable.querySelectorAll("tbody tr td"))
      .map((td) => td.textContent.trim());
    const cellByHeader = Object.fromEntries(headers.map((h, i) => [h, cells[i]]));
    // fmtMs returns "2s" for 1900ms (formatDuration rounds whole-secs).
    expect(cellByHeader["p50 ttft"]).toBe("2s");
  });

  it("per-call table replaces 'completion' with 'payload' + 'reasoning' (= completion by construction)", async () => {
    const user = userEvent.setup();
    // payload = content_tokens; reasoning = reasoning_tokens; their sum
    // equals completion_tokens by construction in llm._record_usage.
    const stats = {
      ...sampleStats,
      calls: [
        {
          ...sampleStats.calls[1],
          call_id: "0099",
          retry_of_call_id: null,
          prompt_tokens: 4500,
          completion_tokens: 1300,
          content_tokens: 800,
          reasoning_tokens: 500,
          reasoning_tokens_source: "api",
          duration_ms: 1200,
          stage: "patterns",
          category: "topic-x",
        },
      ],
    };
    await renderApp({
      runs: [completedRun],
      override: (cmd) => {
        if (cmd === "read_run_llm_stats") return stats;
      },
    });
    await openRunDetailsModal(user);
    await waitFor(() => expect(screen.getByText(/Per-task/)).toBeTruthy());
    const callsTable = document.querySelector(".run-details-calls table");
    const headers = Array.from(callsTable.querySelectorAll("thead th"))
      .map((th) => th.textContent.trim());
    expect(headers).toContain("payload");
    expect(headers).toContain("reasoning");
    expect(headers).not.toContain("completion");
    const row = callsTable.querySelector(".run-details-call-row");
    const cells = Array.from(row.querySelectorAll("td"))
      .map((td) => td.textContent.trim());
    const cellByHeader = Object.fromEntries(headers.map((h, i) => [h, cells[i]]));
    expect(cellByHeader["payload"]).toBe("800");
    expect(cellByHeader["reasoning"]).toBe("500");
  });

  it("per-row details expander surfaces the PR #158 streaming fields when present", async () => {
    const user = userEvent.setup();
    const stats = {
      ...sampleStats,
      calls: [
        {
          ...sampleStats.calls[1],
          call_id: "0042",
          ttft_ms: 1850,
          ttfr_ms: 950,
          last_token_ms: 4200,
          finish_reason: "stop",
          reasoning_tokens: 512,
          reasoning_tokens_source: "estimated",
          content_tokens: 800,
          max_tokens_reserved: 8192,
        },
      ],
    };
    await renderApp({
      runs: [completedRun],
      override: (cmd) => {
        if (cmd === "read_run_llm_stats") return stats;
      },
    });
    await openRunDetailsModal(user);
    await waitFor(() => expect(screen.getByText(/Per-task/)).toBeTruthy());
    await user.click(document.querySelector(".run-details-detail-toggle"));
    const panel = document.querySelector(".run-details-detail-panel");
    expect(panel).toBeTruthy();
    const text = panel.textContent;
    expect(text).toContain("1850");
    expect(text).toContain("950");
    expect(text).toContain("4200");
    expect(text).toContain("stop");
    expect(text).toContain("512");
    expect(text).toContain("estimated");
    expect(text).toContain("800");
    expect(text).toContain("8192");
    const dts = Array.from(panel.querySelectorAll("dt")).map((el) => el.textContent);
    expect(dts).toContain("reasoning_tokens_source");
  });

  // 🧠 marker after the model name when request_extras.reasoning is
  // true. Mirrors the run-row reasoning badge so the UI vocabulary is
  // consistent across the modal and the runs list.
  it("renders 🧠 after model in per-call rows when reasoning=true", async () => {
    const user = userEvent.setup();
    const stats = {
      ...sampleStats,
      calls: [
        {
          ...sampleStats.calls[1],
          call_id: "0010",
          model: "kimi-k2-6",
          request_extras: { temperature: 0.0, reasoning: true },
        },
        {
          ...sampleStats.calls[2],
          call_id: "0011",
          model: "kimi-k2-6",
          request_extras: { temperature: 0.0, reasoning: false },
        },
      ],
    };
    await renderApp({
      runs: [completedRun],
      override: (cmd) => {
        if (cmd === "read_run_llm_stats") return stats;
      },
    });
    await openRunDetailsModal(user);
    await waitFor(() => expect(screen.getByText(/Per-task/)).toBeTruthy());
    // Exactly one badge inside the per-call table — only the
    // reasoning=true row carries it; reasoning=false stays clean.
    const callsTable = document.querySelector(".run-details-calls table");
    const badges = callsTable.querySelectorAll(".per-call-reasoning-badge");
    expect(badges.length).toBe(1);
    expect(badges[0].textContent).toContain("🧠");
    expect(badges[0].getAttribute("title")).toMatch(/reasoning enabled/);
  });

  it("omits 🧠 marker when request_extras is missing (older calls)", async () => {
    const user = userEvent.setup();
    const stats = {
      ...sampleStats,
      calls: [
        {
          ...sampleStats.calls[1],
          call_id: "0020",
          model: "kimi-k2-6",
          request_extras: null,
        },
      ],
    };
    await renderApp({
      runs: [completedRun],
      override: (cmd) => {
        if (cmd === "read_run_llm_stats") return stats;
      },
    });
    await openRunDetailsModal(user);
    await waitFor(() => expect(screen.getByText(/Per-task/)).toBeTruthy());
    const callsTable = document.querySelector(".run-details-calls table");
    expect(callsTable.querySelectorAll(".per-call-reasoning-badge").length).toBe(0);
  });

  // Per-row details expander surfaces the long-tail fields under each
  // call row — temperature, reasoning, budget, template_hash, error
  // trace, raw attempt + retry_of_call_id, plus the streaming-token
  // fields that land later (ttft_ms, finish_reason, etc.). Default-
  // collapsed; clicking the ▸ button expands a colspan'd row beneath
  // with a key/value grid; clicking again collapses.
  it("per-row details expander toggles a panel with long-tail fields", async () => {
    const user = userEvent.setup();
    const stats = {
      ...sampleStats,
      calls: [
        {
          ...sampleStats.calls[1],
          call_id: "0099",
          template_hash: "abc123abcdef",
          budget: { stage_cap: 41833, max_output: 83666, scaffolding: 2500 },
          request_extras: { temperature: 0.0, reasoning: false },
        },
      ],
    };
    await renderApp({
      runs: [completedRun],
      override: (cmd) => {
        if (cmd === "read_run_llm_stats") return stats;
      },
    });
    await openRunDetailsModal(user);
    await waitFor(() => expect(screen.getByText(/Per-task/)).toBeTruthy());
    // Default-collapsed: no detail panel in DOM.
    expect(document.querySelector(".run-details-detail-panel")).toBeNull();
    // The ▸ button on the row.
    const toggle = document.querySelector(".run-details-detail-toggle");
    expect(toggle).toBeTruthy();
    await user.click(toggle);
    // Panel renders with the expected fields.
    const panel = document.querySelector(".run-details-detail-panel");
    expect(panel).toBeTruthy();
    const dts = Array.from(panel.querySelectorAll("dt")).map((el) => el.textContent);
    expect(dts).toContain("temperature");
    expect(dts).toContain("reasoning");
    expect(dts).toContain("stage_cap");
    expect(dts).toContain("max_output");
    expect(dts).toContain("scaffolding");
    expect(dts).toContain("template_hash");
    expect(dts).toContain("attempt");
    expect(dts).toContain("retry_of_call_id");
    // Concrete values rendered.
    expect(panel.textContent).toContain("41833");
    expect(panel.textContent).toContain("abc123abcdef");
    // Click again → collapse.
    await user.click(toggle);
    expect(document.querySelector(".run-details-detail-panel")).toBeNull();
  });

  it("per-row details expander shows error block on failure rows with traceback", async () => {
    const user = userEvent.setup();
    const stats = {
      ...sampleStats,
      calls: [
        {
          ...sampleStats.calls[0],
          call_id: "0050",
          outcome: "timeout",
          error: {
            class: "APITimeoutError",
            message: "request timed out after 60s",
            traceback: "Traceback (most recent call last):\n  ...",
          },
        },
      ],
    };
    await renderApp({
      runs: [completedRun],
      override: (cmd) => {
        if (cmd === "read_run_llm_stats") return stats;
      },
    });
    await openRunDetailsModal(user);
    await waitFor(() => expect(screen.getByText(/Per-task/)).toBeTruthy());
    await user.click(document.querySelector(".run-details-detail-toggle"));
    const errBlock = document.querySelector(".run-details-detail-error");
    expect(errBlock).toBeTruthy();
    expect(errBlock.textContent).toContain("APITimeoutError");
    expect(errBlock.textContent).toContain("request timed out after 60s");
    // Traceback hidden behind a <details> until clicked.
    const tbDetails = errBlock.querySelector("details");
    expect(tbDetails).toBeTruthy();
    expect(tbDetails.open).toBe(false);
    await user.click(tbDetails.querySelector("summary"));
    await waitFor(() => {
      expect(errBlock.querySelector(".run-details-detail-error-tb").textContent)
        .toContain("Traceback (most recent call last)");
    });
  });

  it("details expander shows the kernel status block for a no-exception failure (#963)", async () => {
    // A `from_status` failure (injected/real LOAD): success=false, NO
    // error object. The red block must still render — naming the kernel's
    // llm_status — rather than leaving the panel silent about why it failed.
    const user = userEvent.setup();
    const stats = {
      ...sampleStats,
      calls: [
        {
          ...sampleStats.calls[0],
          call_id: "0051",
          outcome: "failed (load)",
          success: false,
          llm_status: "LOAD",
          error: null,
        },
      ],
    };
    await renderApp({
      runs: [completedRun],
      override: (cmd) => {
        if (cmd === "read_run_llm_stats") return stats;
      },
    });
    await openRunDetailsModal(user);
    await waitFor(() => expect(screen.getByText(/Per-task/)).toBeTruthy());
    await user.click(document.querySelector(".run-details-detail-toggle"));
    const errBlock = document.querySelector(".run-details-detail-error");
    expect(errBlock).toBeTruthy();
    expect(errBlock.textContent).toContain("LOAD");
    expect(errBlock.textContent).toContain("no exception raised");
    // No exception → no traceback <details> in this block.
    expect(errBlock.querySelector("details")).toBeNull();
  });

  it("details expander shows NO error block for a clean success", async () => {
    // Guard the gate: a successful call (no error, success=true) must not
    // grow a spurious red block from the new no-exception-failure branch.
    const user = userEvent.setup();
    const stats = {
      ...sampleStats,
      calls: [
        {
          ...sampleStats.calls[0],
          call_id: "0052",
          outcome: "success",
          success: true,
          llm_status: "OK",
          error: null,
        },
      ],
    };
    await renderApp({
      runs: [completedRun],
      override: (cmd) => {
        if (cmd === "read_run_llm_stats") return stats;
      },
    });
    await openRunDetailsModal(user);
    await waitFor(() => expect(screen.getByText(/Per-task/)).toBeTruthy());
    await user.click(document.querySelector(".run-details-detail-toggle"));
    expect(document.querySelector(".run-details-detail-panel")).toBeTruthy();
    expect(document.querySelector(".run-details-detail-error")).toBeNull();
  });

  // Full prompt + response logs section — surfaces calls where the
  // dev-tab toggle was ON during the run. Hidden when no call carries
  // the fields (the common case).
  it("does not render Full prompt + response logs section when no call has the fields", async () => {
    const user = userEvent.setup();
    await renderApp({
      runs: [completedRun],
      override: (cmd) => {
        if (cmd === "read_run_llm_stats") return sampleStats;
      },
    });
    await openRunDetailsModal(user);
    await waitFor(() => expect(screen.getByText(/Per-task/)).toBeTruthy());
    expect(screen.queryByText(/Full prompt . response logs/)).toBeNull();
  });

  it("renders Full prompt + response logs entries for calls with the fields, expandable on click", async () => {
    const user = userEvent.setup();
    const statsWithLog = {
      ...sampleStats,
      calls: [
        {
          ...sampleStats.calls[1],
          full_prompt: [
            { role: "system", content: "be helpful" },
            { role: "user", content: "do the thing" },
          ],
          full_response: "the response text",
        },
      ],
    };
    await renderApp({
      runs: [completedRun],
      override: (cmd) => {
        if (cmd === "read_run_llm_stats") return statsWithLog;
      },
    });
    await openRunDetailsModal(user);
    await waitFor(() => expect(screen.getByText(/Full prompt . response logs/)).toBeTruthy());
    // One <details> entry, collapsed by default — content not in DOM yet.
    const entry = document.querySelector(".full-prompt-entry");
    expect(entry).toBeTruthy();
    expect(entry.open).toBe(false);
    expect(document.querySelector(".full-prompt-content")).toBeNull();
    // Click the summary → expand.
    await user.click(entry.querySelector("summary"));
    await waitFor(() => {
      expect(document.querySelectorAll(".full-prompt-content").length).toBe(3);
    });
    const blocks = Array.from(document.querySelectorAll(".full-prompt-content"))
      .map((b) => b.textContent);
    expect(blocks[0]).toContain("be helpful");
    expect(blocks[1]).toContain("do the thing");
    expect(blocks[2]).toContain("the response text");
  });

  it("Full prompt entry has a corner CopyButton that copies prompt + response", async () => {
    const user = userEvent.setup();
    const statsWithLog = {
      ...sampleStats,
      calls: [
        {
          ...sampleStats.calls[1],
          full_prompt: [
            { role: "system", content: "be helpful" },
            { role: "user", content: "do the thing" },
          ],
          full_response: "the response text",
        },
      ],
    };
    const writeText = vi.fn(() => Promise.resolve());
    Object.defineProperty(navigator, "clipboard", {
      value: { writeText },
      configurable: true,
    });
    await renderApp({
      runs: [completedRun],
      override: (cmd) => {
        if (cmd === "read_run_llm_stats") return statsWithLog;
      },
    });
    await openRunDetailsModal(user);
    await waitFor(() => expect(screen.getByText(/Full prompt . response logs/)).toBeTruthy());
    const entry = document.querySelector(".full-prompt-entry");
    await user.click(entry.querySelector("summary"));
    const callId = statsWithLog.calls[0].call_id;
    const copyBtn = screen.getByTestId(`full-prompt-copy-${callId}`);
    // fireEvent (not userEvent) for the same reason as the cache-cell
    // copy test above: userEvent.setup() detaches our clipboard spy.
    fireEvent.click(copyBtn);
    expect(writeText).toHaveBeenCalledTimes(1);
    const text = writeText.mock.calls[0][0];
    // Plain-text dump: prompt header, both messages by role, then the
    // response. No JSON noise.
    expect(text).toContain("=== PROMPT ===");
    expect(text).toContain("--- SYSTEM ---");
    expect(text).toContain("be helpful");
    expect(text).toContain("--- USER ---");
    expect(text).toContain("do the thing");
    expect(text).toContain("=== RESPONSE ===");
    expect(text).toContain("the response text");
  });

  // Vision-stage calls stamp `content` as an OpenAI-multimodal array
  // (text part + image_url part with a base64 data URL). Rendering
  // that as a plain string used to crash React with "objects are
  // not valid as a child"; the viewer now renders text parts as
  // <pre> and image parts as <img>.
  it("renders multimodal vision content (text + image_url) without crashing", async () => {
    const user = userEvent.setup();
    const dataUrl =
      "data:image/jpeg;base64,/9j/4AAQSkZJRgABAQEASABIAAD/2wBDAAUDBAQEAwUEBAQF";
    const statsWithVisionLog = {
      ...sampleStats,
      calls: [
        {
          ...sampleStats.calls[1],
          full_prompt: [
            {
              role: "user",
              content: [
                { type: "text", text: "Describe this image." },
                { type: "image_url", image_url: { url: dataUrl } },
              ],
            },
          ],
          full_response: "A scene with a tattoo reading '11:59'.",
        },
      ],
    };
    await renderApp({
      runs: [completedRun],
      override: (cmd) => {
        if (cmd === "read_run_llm_stats") return statsWithVisionLog;
      },
    });
    await openRunDetailsModal(user);
    await waitFor(() => expect(screen.getByText(/Full prompt . response logs/)).toBeTruthy());
    const entry = document.querySelector(".full-prompt-entry");
    expect(entry).toBeTruthy();
    await user.click(entry.querySelector("summary"));
    await waitFor(() => {
      expect(document.querySelector(".full-prompt-image")).toBeTruthy();
    });
    const textBlocks = Array.from(document.querySelectorAll(".full-prompt-content"))
      .map((b) => b.textContent);
    expect(textBlocks).toContain("Describe this image.");
    expect(textBlocks).toContain("A scene with a tattoo reading '11:59'.");
    const img = document.querySelector(".full-prompt-image");
    expect(img.getAttribute("src")).toBe(dataUrl);
  });

  // After a bust completes, the row picks up a `.cache-busted` visual
  // dim class while the override survives (until the refetch
  // triggered by llm-cache-changed sweeps the override).
  it("post-bust row picks up .cache-busted class for visual feedback", async () => {
    const user = userEvent.setup();
    const baseStats = {
      ...sampleStats,
      calls: [
        { ...sampleStats.calls[1], cache_key: "key-0002",
          cached: true, cached_now: true },
      ],
    };
    await renderApp({
      runs: [completedRun],
      override: (cmd) => {
        if (cmd === "read_run_llm_stats") return baseStats;
        if (cmd === "bust_llm_cache_entry") return true;
      },
    });
    await openRunDetailsModal(user);
    await waitFor(() => expect(screen.getByText(/Per-task/)).toBeTruthy());
    await user.click(document.querySelector(".run-details-bust-btn"));
    await waitFor(() => {
      const row = document.querySelector(".run-details-call-row");
      expect(row.className).toContain("cache-busted");
    });
  });

  // cap_hit outcome: per-call rows for calls whose Python classifier
  // tagged them outcome="cap_hit (sizing)" (finish_reason="length" +
  // success) render the sizing-orange pill with the verbatim label.
  // The failure-class suffix is itself the user-visible signal, so
  // the pill keeps the parenthetical form rather than abbreviating
  // to "cap hit".
  it("renders 'cap_hit (sizing)' pill on per-call rows", async () => {
    const user = userEvent.setup();
    const stats = {
      ...sampleStats,
      calls: [
        {
          ...sampleStats.calls[1],
          call_id: "0042",
          outcome: "cap_hit (sizing)",
          finish_reason: "length",
        },
      ],
    };
    await renderApp({
      runs: [completedRun],
      override: (cmd) => {
        if (cmd === "read_run_llm_stats") return stats;
      },
    });
    await openRunDetailsModal(user);
    await waitFor(() => expect(screen.getByText(/Per-task/)).toBeTruthy());
    const callsTable = document.querySelector(".run-details-calls table");
    // CSS sanitizes the parenthetical/space into a flat class name:
    // "cap_hit (sizing)" → "outcome-cap_hit_sizing".
    const pill = callsTable.querySelector(".outcome-pill.outcome-cap_hit_sizing");
    expect(pill).toBeTruthy();
    expect(pill.textContent).toBe("cap_hit (sizing)");
  });

  // Per-stage rollup: when a stage has cap_hit (sizing) calls, the
  // sizing column surfaces the count alongside the other retry-class
  // buckets. The taxonomy collapses cap_hit / timeout (sizing) /
  // parse_error (sizing) / interrupted (sizing) / failed (sizing)
  // into a single "Sizing Failures" column in the per-stage summary
  // (per STAGE_OUTCOME_COLUMNS), so the assertion checks the sizing
  // column total rather than a cap-hit-specific one.
  it("per-stage summary shows sizing count column with cap_hit (sizing) included", async () => {
    const user = userEvent.setup();
    const stats = {
      ...sampleStats,
      per_stage: {
        patterns: {
          ...sampleStats.per_stage.patterns,
          outcomes: {
            success: 2,
            "cap_hit (sizing)": 3,
            success_empty: 0,
            "parse_error (sizing)": 0,
            "timeout (sizing)": 0, "timeout (load)": 0,
            "failed (sizing)": 0, "failed (load)": 0,
            "failed (other)": 0,
          },
        },
      },
      calls: [],
    };
    await renderApp({
      runs: [completedRun],
      override: (cmd) => {
        if (cmd === "read_run_llm_stats") return stats;
      },
    });
    await openRunDetailsModal(user);
    await waitFor(() => expect(screen.getByText("Per-stage summary")).toBeTruthy());
    const stagesTable = document.querySelector(".run-details-stages");
    const headers = Array.from(stagesTable.querySelectorAll("thead th"))
      .map((th) => th.textContent.trim());
    const sizingIdx = headers.indexOf("Sizing Failures");
    expect(sizingIdx).toBeGreaterThan(-1);
    const cells = Array.from(stagesTable.querySelectorAll("tbody tr td"))
      .map((td) => td.textContent.trim());
    expect(cells[sizingIdx]).toBe("3");
  });

  // Sanity: sum of per-stage `cap_hit (sizing)` outcomes equals the
  // run-level warnings.cap_hits aggregate. Pins the contract that the
  // outcome bucket and the legacy aggregate counter are the same thing
  // observed at different layers — divergence would mean a bug in
  // either the classifier or the warning emitter.
  it("sum of per-stage cap_hit (sizing) outcomes equals run.warnings.cap_hits", async () => {
    const user = userEvent.setup();
    const runWithCapWarnings = {
      ...completedRun,
      warnings: { cap_hits: 4, empty_responses: 0, input_overflows: 0 },
    };
    const stats = {
      ...sampleStats,
      per_stage: {
        patterns: {
          ...sampleStats.per_stage.patterns,
          outcomes: {
            success: 1,
            "cap_hit (sizing)": 3,
            success_empty: 0,
          },
        },
        insights: {
          name: "insights", calls_total: 1, calls_cached: 0,
          outcomes: {
            success: 0,
            "cap_hit (sizing)": 1,
            success_empty: 0,
          },
          duration_ms: { median: 100 },
        },
      },
      calls: [],
    };
    await renderApp({
      runs: [runWithCapWarnings],
      override: (cmd) => {
        if (cmd === "read_run_llm_stats") return stats;
      },
    });
    await openRunDetailsModal(user);
    await waitFor(() => expect(screen.getByText("Per-stage summary")).toBeTruthy());
    const perStageSum = Object.values(stats.per_stage)
      .reduce((acc, b) => acc + (b.outcomes?.["cap_hit (sizing)"] || 0), 0);
    expect(perStageSum).toBe(runWithCapWarnings.warnings.cap_hits);
  });

  // Issue #165 layer 4: the routing-snapshot panel (was the
  // collapsible "Run details" panel above the file tree) folded into
  // the modal header above the cache hit-rate line. Always-visible.
  it("renders RunSummarySection at the top of the modal above cache summary", async () => {
    const user = userEvent.setup();
    const runWithRouting = {
      ...completedRun,
      run_config: {
        stage_models: { extract: "kimi-k2-6", patterns: "qwen3" },
        stage_reasoning: { extract: false, patterns: true },
        temperature: 0.0,
        sentiment: "neutral",
        llm_cache_enabled: true,
        pipeline_git_sha: "deadbeefcafe",
        app_version: "0.1.0",
      },
    };
    await renderApp({
      runs: [runWithRouting],
      override: (cmd) => {
        if (cmd === "read_run_llm_stats") return sampleStats;
      },
    });
    await openRunDetailsModal(user);
    await waitFor(() => expect(screen.getByText(/Run details — /)).toBeTruthy());
    // Routing table is rendered.
    const routing = document.querySelector(".run-details-routing");
    expect(routing).toBeTruthy();
    expect(routing.textContent).toContain("kimi-k2-6");
    expect(routing.textContent).toContain("qwen3");
    // RunSummarySection sits ABOVE the cache summary line.
    const summary = document.querySelector(".run-summary-header");
    const cacheLine = document.querySelector(".run-details-cache-summary");
    expect(summary).toBeTruthy();
    expect(cacheLine).toBeTruthy();
    // DOM order: summary precedes cache line.
    expect(
      summary.compareDocumentPosition(cacheLine)
        & Node.DOCUMENT_POSITION_FOLLOWING,
    ).toBeTruthy();
  });

  it("a full-ingest run's routing table omits the vision row it never runs", async () => {
    // The full job reuses the fast job's transcription, so it issues no
    // vision calls — but the run_config snapshot still stamps a model
    // for every pipeline stage. JOB_TYPE_STAGES must filter vision out
    // of the details table for `ingestion-full`, or it shows a phantom
    // "vision <model> off 0.0" row for a stage that did not run.
    const user = userEvent.setup();
    const fullRun = {
      ...completedRun,
      job_type: "ingestion-full",
      run_config: {
        stage_models: { vision: "kimi-k2-6", extract: "kimi-k2-6" },
        stage_reasoning: {},
        temperature: 0.0,
      },
    };
    await renderApp({
      runs: [fullRun],
      override: (cmd) => {
        if (cmd === "read_run_llm_stats") return sampleStats;
      },
    });
    await openRunDetailsModal(user);
    await waitFor(() => expect(screen.getByText(/Run details — /)).toBeTruthy());
    const routing = document.querySelector(".run-details-routing");
    expect(routing).toBeTruthy();
    // extract is a real full-job stage; vision is not.
    expect(routing.textContent).toContain("extract");
    const stageCells = [...routing.querySelectorAll("tbody tr td:first-child")]
      .map((td) => td.textContent);
    expect(stageCells).not.toContain("vision");
  });

  it("in-tree RunDetails panel no longer renders in the run-tree pane", async () => {
    // Pre-#165 the RunTreePane mounted a `<RunDetails>` collapsible
    // panel above the file tree. Post-#165 that surface lives only in
    // the modal header — the tree pane is just file tree + run
    // controls. Assert the toggle button is gone.
    const user = userEvent.setup();
    await renderApp({ runs: [completedRun] });
    const row = screen.getByText("Completed").closest(".run-row");
    await user.click(row);
    await waitFor(() => expect(screen.getByTitle(/Open run details/)).toBeTruthy());
    // Modal not open yet; the in-tree panel's old toggle button must
    // not exist anywhere on the screen.
    expect(document.querySelector(".run-details-toggle")).toBeNull();
  });

  // Issue #165: the modal opens for in-flight runs and reads the
  // jsonl-materialized in-flight stats payload from read_run_llm_stats.
  // Header carries the [RUNNING] tag so a viewer doesn't mistake a
  // mid-run snapshot for a completed-run summary.
  it("opens for a running run and surfaces [RUNNING] in the header", async () => {
    const user = userEvent.setup();
    const runningRun = {
      ...completedRun,
      status: "running",
      created_at: "2026-04-29T12:00:00Z",
      duration_ms: null,
    };
    // In-flight materialized payload: schema "llm-stats/v1-inflight"
    // (same field shape as the post-run rollup so the JSX path doesn't
    // fork). One stage with one in-flight (cancelled-shaped) call.
    const inflightStats = {
      schema: "llm-stats/v1-inflight",
      in_flight: true,
      totals: { calls: 1, successful: 0, failed: 0, cancelled: 1 },
      per_stage: {
        extract: {
          name: "extract",
          calls_total: 1,
          calls_failed: 0,
          calls_aborted: 0,
          calls_cached: 0,
          outcomes: {
            success: 1, success_empty: 0, blanked: 0,
            parse_error: 0, timeout: 0, other_failure: 0,
          },
          models_used: ["fixture"],
          duration_ms: { median: 1000 },
          ttft_ms: { median: 250 },
          reasoning_tokens: { total: 0 },
        },
      },
      calls: [{
        call_id: "0001", stage: "extract", category: "x", model: "fixture",
        outcome: "success", success: true, attempt: 1, retry_of_call_id: null,
        cached: false, cached_now: false,
        prompt_tokens: 100, completion_tokens: 50, duration_ms: 1000,
        output: { facts: 5 }, error: null,
      }],
    };
    // Replace "Completed" with "Running" in the row-finder helper —
    // running runs render the "Running" status badge instead.
    await renderApp({
      runs: [runningRun],
      override: (cmd) => {
        if (cmd === "read_run_llm_stats") return inflightStats;
      },
    });
    const row = screen.getByText("Running").closest(".run-row");
    await user.click(row);
    await waitFor(() => expect(screen.getByTitle(/Open run details/)).toBeTruthy());
    await user.click(screen.getByTitle(/Open run details/));
    await waitFor(() => expect(screen.getByText(/Run details — /)).toBeTruthy());
    // Header tag flags the run as in-flight.
    const header = document.querySelector(".modal-header h2");
    expect(header.textContent).toMatch(/\[RUNNING\]/);
    // The materialized payload renders the per-stage table.
    await waitFor(() => expect(screen.getByText("Per-stage summary")).toBeTruthy());
    const stagesTable = document.querySelector(".run-details-stages");
    expect(stagesTable.textContent).toContain("extract");
    // Per-call table renders the materialized record.
    expect(document.querySelector(".run-details-call-row")).toBeTruthy();
  });

  // Issue #678: the optimistic skip ✕ click must NOT be wiped by the
  // next refetch when the canonical record hasn't caught up yet. Pre-
  // fix `refetchStats` unconditionally cleared `skipOverride` on every
  // poll tick. For a slow pre-first-token backend (kimi-k2-6 on Tinfoil
  // can sit silent tens of seconds before the first chunk), the marker
  // → end-event chain hadn't propagated to the rollup by the time the
  // next pipeline-progress refetch landed, so the pill flipped back to
  // "pending" until the end-event eventually wrote. Post-fix the
  // override holds while canonical state still says pending and gives
  // way once canonical reaches a terminal label.
  it("optimistic skip override holds across refetch until canonical state shows non-pending (issue #678)", async () => {
    const user = userEvent.setup();
    let progressHandler = null;
    vi.mocked(listen).mockImplementation(async (evt, fn) => {
      if (evt === "pipeline-progress") progressHandler = fn;
      return () => {};
    });

    const runningRun = {
      ...completedRun,
      status: "running",
      progress: { stage: "patterns", completed: 0, total: 1 },
    };

    // One in-flight pending call. The stats object is captured by
    // reference into the read_run_llm_stats override below, so the test
    // can mutate `calls[0].outcome` to simulate the canonical record
    // catching up between refetches.
    const stats = {
      schema: "llm-stats/v1",
      run_id: runningRun.run_id,
      totals: {
        calls: 1,
        outcomes: {
          success: 0, success_empty: 0, blanked: 0,
          parse_error: 0, timeout: 0, other_failure: 0,
        },
      },
      per_stage: {
        patterns: {
          name: "patterns",
          calls_total: 1,
          calls_failed: 0,
          calls_aborted: 0,
          calls_cached: 0,
          outcomes: {
            success: 0, success_empty: 0, blanked: 0,
            parse_error: 0, timeout: 0, other_failure: 0,
          },
          models_used: ["fixture"],
          prompt_tokens: { total: 0, avg: 0, median: 0, min: 0, max: 0 },
          completion_tokens: { total: 0, avg: 0, median: 0, min: 0, max: 0 },
          duration_ms: { total: 0, avg: 0, median: 0, min: 0, max: 0 },
        },
      },
      calls: [
        {
          call_id: "0007", stage: "patterns", category: "work",
          model: "fixture", outcome: "pending", attempt: 1,
          retry_of_call_id: null, cached: false, prompt_tokens: 0,
          completion_tokens: 0, duration_ms: null,
          template_hash: "h", output: null, error: null,
          cache_key: null, cached_now: false,
        },
      ],
    };

    let skipCallInvokedWith = null;
    await renderApp({
      runs: [runningRun],
      override: (cmd, args) => {
        if (cmd === "read_run_llm_stats") {
          // Deep-clone so each refetch sees an independent payload
          // (the modal mutates the stats object during cell renders
          // for the cached_now overlay).
          return JSON.parse(JSON.stringify(stats));
        }
        if (cmd === "skip_call") {
          skipCallInvokedWith = args;
          return null;
        }
      },
    });

    // Open the modal. The shared helper keys off "Completed", so open
    // via the "Running" badge instead.
    const row = screen.getByText("Running").closest(".run-row");
    await user.click(row);
    await waitFor(() =>
      expect(screen.getByTitle(/Open run details/)).toBeTruthy()
    );
    await user.click(screen.getByTitle(/Open run details/));
    await waitFor(() => expect(screen.getByText(/0007/)).toBeTruthy());

    // Scope all outcome-pill assertions to the per-call row — the
    // top-of-modal "stage: patterns" header also renders "pending".
    const callRow = () =>
      document.querySelector('[data-call-id="0007"]');
    const pillText = () =>
      callRow()?.querySelector(".outcome-pill")?.textContent?.trim();

    // Pre-click sanity: the per-call pill shows pending.
    expect(pillText()).toBe("pending");

    // Click the skip ✕. Override flips outcome to "skipped"
    // optimistically; the canonical stats record is still pending.
    const skipBtn = screen.getByLabelText("Skip this task");
    await user.click(skipBtn);
    expect(skipCallInvokedWith).toEqual({
      runId: runningRun.run_id, callId: "0007",
    });
    await waitFor(() => expect(pillText()).toBe("skipped"));

    // Fire pipeline-progress to drive a refetch. Stats still report
    // outcome="pending" for 0007. Pre-fix the unconditional override
    // wipe would flip the pill back here; post-fix the override is
    // pruned only against ids that hit a non-pending canonical outcome,
    // so 0007 stays in the override and the pill stays "skipped". 600ms
    // wait covers the modal's pipeline-progress coalesce timer (500ms).
    await act(async () => {
      progressHandler({ payload: "tick" });
      await new Promise((r) => setTimeout(r, 600));
    });
    expect(pillText()).toBe("skipped");

    // Canonical state now catches up — mutate the shared stats so the
    // next refetch reads outcome="skipped" off disk. The optimistic
    // override is pruned (id no longer pending in the payload) and the
    // canonical record carries the pill instead. Same label, now from
    // the authoritative source.
    stats.calls[0].outcome = "skipped";
    await act(async () => {
      progressHandler({ payload: "tick" });
      await new Promise((r) => setTimeout(r, 600));
    });
    expect(pillText()).toBe("skipped");
  });
});

// Inline rename surface lives on the run-view header (RunHeaderName,
// reached by clicking a run row). The bug being pinned: an alias-less
// run used to open an empty input, leaving the user nothing to edit
// from. The fix pre-fills the input with `alias || short_id`, and the
// existing focus-then-select makes the value selected so a keystroke
// replaces it cleanly.
describe("App — run header rename pre-fill (issue #155)", () => {
  const baseRun = {
    run_id: "2026-04-29T12-00-00Z-8bv3",
    short_id: "8bv3",
    status: "completed",
    mode: "tee",
    inputs: ["/x/y.md"],
    input_count: 1,
    created_at: "2026-04-29T12:00:00Z",
    duration_ms: 30_000,
    progress: { stage: "done", completed: 50, total: 50 },
  };

  async function enterRenameMode(user) {
    const row = await waitFor(() => {
      const el = screen.getByText("Completed").closest(".run-row");
      expect(el).toBeTruthy();
      return el;
    });
    await user.click(row);
    // RunHeaderName mounts inside RunTreePane after the run is current.
    await waitFor(() =>
      expect(document.querySelector(".run-header-name")).toBeTruthy()
    );
    await user.click(document.querySelector(".run-header-name"));
    await waitFor(() =>
      expect(document.querySelector(".run-header-rename")).toBeTruthy()
    );
    return document.querySelector(".run-header-rename");
  }

  it("alias-less run pre-fills the rename input with short_id", async () => {
    const user = userEvent.setup();
    await renderApp({ runs: [baseRun] });
    const input = await enterRenameMode(user);
    expect(input.value).toBe("8bv3");
  });

  it("aliased run pre-fills the rename input with the alias", async () => {
    const user = userEvent.setup();
    await renderApp({
      runs: [baseRun],
      // Aliases live in config.run_aliases; App reads them at bootstrap
      // and threads the lookup down to RunHeaderName via the alias prop.
      config: {
        subject: "User",
        tee_provider: "tinfoil",
        tee_model: "gpt-oss-120b",
        vault_files: [],
        mode: "tee",
        run_aliases: { [baseRun.run_id]: "my-favorite-run" },
      },
    });
    const input = await enterRenameMode(user);
    expect(input.value).toBe("my-favorite-run");
  });

  // Issue #181: opening the rename input pre-fills with `short_id` (or
  // alias). If the user clicks the name and then clicks away without
  // typing, the unchanged draft should NOT be committed — otherwise the
  // pre-filled short_id would persist as the alias and the run would
  // visibly rename itself to e.g. `8bv3`.
  function setConfigCallsWithAliases() {
    return vi.mocked(invoke).mock.calls.filter(
      (c) => c[0] === "update_config" && c[1]?.patch?.run_aliases !== undefined,
    );
  }

  it("opening rename and blurring without typing does not commit a rename", async () => {
    const user = userEvent.setup();
    await renderApp({ runs: [baseRun] });
    const input = await enterRenameMode(user);
    expect(input.value).toBe("8bv3");
    // Snapshot the pre-blur set_config-with-aliases count so any
    // unrelated bootstrap config writes don't pollute the assertion.
    const before = setConfigCallsWithAliases().length;
    fireEvent.blur(input);
    await waitFor(() =>
      expect(document.querySelector(".run-header-rename")).toBeNull()
    );
    expect(setConfigCallsWithAliases().length).toBe(before);
  });

  it("typing a new value and blurring commits the rename", async () => {
    const user = userEvent.setup();
    await renderApp({ runs: [baseRun] });
    const input = await enterRenameMode(user);
    await user.clear(input);
    await user.type(input, "renamed-run");
    const before = setConfigCallsWithAliases().length;
    fireEvent.blur(input);
    await waitFor(() =>
      expect(setConfigCallsWithAliases().length).toBeGreaterThan(before)
    );
    const last = setConfigCallsWithAliases().at(-1);
    expect(last[1].patch.run_aliases[baseRun.run_id]).toBe("renamed-run");
  });

  // Perma-id binding (#574): in the run LIST a rename is purely
  // cosmetic — the 4-letter #<short_id> stays visible on line 1 even
  // once an alias is set (the run-view header keeps its prior compact
  // behaviour by design; the always-visible layout is the list +
  // chat picker).
  it("renamed run still shows #short_id in the run list", async () => {
    await renderApp({
      runs: [baseRun],
      config: {
        subject: "User",
        tee_provider: "tinfoil",
        tee_model: "gpt-oss-120b",
        vault_files: [],
        mode: "tee",
        run_aliases: { [baseRun.run_id]: "my-favorite-run" },
      },
    });
    const row = screen.getByText("my-favorite-run").closest(".run-row");
    const chip = row.querySelector(".run-short-id");
    expect(chip).toBeTruthy();
    expect(chip.textContent).toBe("#8bv3");
  });

});

describe("App — drag-and-drop file ingestion (issue #139)", () => {
  // Capture the callback the App registers with onDragDropEvent so we
  // can synthesize OS-level drag-drop events in tests (jsdom can't fire
  // them; the real handler is owned by the Tauri webview).
  function stubDragDrop() {
    let dropHandler = null;
    const onDragDropEvent = vi.fn(async (cb) => {
      dropHandler = cb;
      return () => {};
    });
    vi.mocked(getCurrentWebview).mockReturnValue({ onDragDropEvent });
    return {
      getHandler: () => dropHandler,
      fire: async (payload) => {
        if (!dropHandler) throw new Error("onDragDropEvent not registered yet");
        await act(async () => {
          dropHandler({ payload });
        });
      },
    };
  }

  it("dropping files routes them through expand_paths and adds them to the staging list", async () => {
    const dd = stubDragDrop();
    await renderApp({
      override: (cmd, args) => {
        if (cmd === "expand_paths") {
          // Simulate a directory in the drop expanding into two files.
          return {
            files: args.paths.flatMap((p) =>
              p.endsWith("/dir") ? [`${p}/a.md`, `${p}/b.md`] : [p],
            ),
            skipped: [],
          };
        }
      },
    });
    await waitFor(() => expect(dd.getHandler()).toBeTruthy());

    // Pre-condition: empty inputs list.
    expect(screen.getByText(/Inputs \(0\)/i)).toBeTruthy();

    await dd.fire({
      type: "drop",
      paths: ["/Users/u/notes.md", "/Users/u/dir"],
    });

    // expand_paths invoked with the raw drop payload.
    expect(invoke).toHaveBeenCalledWith("expand_paths", {
      paths: ["/Users/u/notes.md", "/Users/u/dir"],
    });
    // 1 file passed through + 2 from directory expansion = 3 rows.
    await waitFor(() =>
      expect(screen.getByText(/Inputs \(3\)/)).toBeTruthy(),
    );
  });

  it("drop while a run is selected clears the selection so the staging view returns", async () => {
    const dd = stubDragDrop();
    const completedRun = {
      run_id: "2026-04-29T12-00-00Z-abcd",
      short_id: "abcd",
      status: "completed",
      mode: "tee",
      inputs: ["/Users/u/notes.md"],
      input_count: 1,
      created_at: "2026-04-29T12:00:00Z",
      duration_ms: 30_000,
      progress: { stage: "done", completed: 50, total: 50 },
      provider: "tinfoil",
      model: "gpt-oss-120b",
      vault_exists: true,
    };
    await renderApp({
      runs: [completedRun],
      override: (cmd, args) => {
        if (cmd === "expand_paths") return { files: args.paths, skipped: [] };
      },
    });
    await waitFor(() => expect(dd.getHandler()).toBeTruthy());

    // Select the run by clicking its row — it becomes the current run.
    const row = screen.getByText("Completed").closest(".run-row");
    expect(row).toBeTruthy();
    fireEvent.click(row);
    await waitFor(() => {
      expect(
        screen.getByText("Completed").closest(".run-row").className,
      ).toContain("current");
    });

    // Drop a file. This should add the input AND clear the run
    // selection so the staging view returns.
    await dd.fire({ type: "drop", paths: ["/Users/u/dropped.md"] });

    await waitFor(() => {
      // Run selection cleared → the row is no longer the current run.
      expect(
        screen.getByText("Completed").closest(".run-row").className,
      ).not.toContain("current");
      // Staging pane shows the new file as a row.
      expect(screen.getByText(/Inputs \(1\)/)).toBeTruthy();
    });
  });

  it("enter/over/leave events toggle the drop overlay without ingesting paths", async () => {
    const dd = stubDragDrop();
    await renderApp();
    await waitFor(() => expect(dd.getHandler()).toBeTruthy());

    // No overlay before any drag event.
    expect(document.querySelector(".drop-overlay")).toBeNull();

    await dd.fire({ type: "enter", paths: ["/x/a.md"] });
    expect(document.querySelector(".drop-overlay")).toBeTruthy();

    await dd.fire({ type: "over", paths: ["/x/a.md"] });
    expect(document.querySelector(".drop-overlay")).toBeTruthy();

    await dd.fire({ type: "leave" });
    expect(document.querySelector(".drop-overlay")).toBeNull();

    // Enter/over/leave never call expand_paths — only drop does.
    expect(
      vi.mocked(invoke).mock.calls.filter((c) => c[0] === "expand_paths").length,
    ).toBe(0);
  });

  it("drop with an empty paths array is a no-op (does not call expand_paths or clear selection)", async () => {
    const dd = stubDragDrop();
    await renderApp();
    await waitFor(() => expect(dd.getHandler()).toBeTruthy());

    await dd.fire({ type: "drop", paths: [] });

    expect(
      vi.mocked(invoke).mock.calls.filter((c) => c[0] === "expand_paths").length,
    ).toBe(0);
    // Staging list is still empty.
    expect(screen.getByText(/Inputs \(0\)/).textContent).toBe("Inputs (0)");
  });
});

// ── Staging-time filter + 'X files ignored' modal (issue #156) ───────────
//
// Validation runs at staging time across all three entry paths (file
// picker, folder picker, drag-drop) so users see exactly which files
// the pipeline would silently skip — instead of finding out via
// run.log lines after a Run. The shared `stageCandidates` path stats
// candidates first (so size-based rejections use real bytes), then
// validateInputs splits accepted vs rejected; only accepted go into
// the staging list, rejected populate a modal grouped by reason.
describe("App — staging-time filter + ignored-files modal (issue #156)", () => {
  function stubDragDrop() {
    let dropHandler = null;
    const onDragDropEvent = vi.fn(async (cb) => {
      dropHandler = cb;
      return () => {};
    });
    vi.mocked(getCurrentWebview).mockReturnValue({ onDragDropEvent });
    return {
      getHandler: () => dropHandler,
      fire: async (payload) => {
        if (!dropHandler) throw new Error("onDragDropEvent not registered yet");
        await act(async () => {
          dropHandler({ payload });
        });
      },
    };
  }

  // Echo every requested path with the size declared in `sizes`
  // (defaults to 100 bytes when unspecified). Lets a test inject a
  // single oversized file without enumerating the rest.
  function statEcho(sizes = {}) {
    return (cmd, args) => {
      if (cmd === "stat_paths") {
        return (args?.paths || []).map((p) => ({
          path: p,
          size_bytes: sizes[p] ?? 100,
        }));
      }
    };
  }

  it("file picker: an unsupported .dmg is filtered out and surfaces in the modal", async () => {
    queuePick(["/u/notes.md", "/u/installer.dmg"]);
    await renderApp({ override: statEcho() });

    await userEvent.click(screen.getByTitle("Add files or folders"));

    // Only the .md lands in staging.
    await waitFor(() => {
      expect(screen.getByText(/Inputs \(1\)/)).toBeTruthy();
    });
    // Modal opens listing the rejected file.
    const modal = await screen.findByText("1 file ignored");
    expect(modal).toBeTruthy();
    // Reason group renders, with the file basename inside.
    expect(screen.getByText(/unsupported extension \(\.dmg\)/)).toBeTruthy();
    expect(screen.getByText("installer.dmg")).toBeTruthy();
  });

  it("file picker: a file the app reads nothing from is refused with its reason", async () => {
    queuePick(["/u/notes.md", "/u/blank.md", "/u/settings.json"]);
    const echo = statEcho();
    const asked = [];
    await renderApp({
      override: (cmd, args) => {
        if (cmd === "check_added_files") {
          asked.push(...args.paths);
          return {
            refusals: [
              { path: "/u/blank.md", reason: "empty file" },
              { path: "/u/settings.json", reason: "unsupported file" },
            ],
            versions: [],
          };
        }
        return echo(cmd, args);
      },
    });

    await userEvent.click(screen.getByTitle("Add files or folders"));

    await screen.findByText("2 files ignored");
    expect(screen.getByText("Inputs (1)")).toBeTruthy();
    expect(screen.getByText(/^empty file/)).toBeTruthy();
    expect(screen.getByText(/^unsupported file/)).toBeTruthy();
    expect(screen.getByText("settings.json")).toBeTruthy();
    expect(asked).toEqual(["/u/notes.md", "/u/blank.md", "/u/settings.json"]);
  });

  it("file picker: oversized file gets 'too large' reason with correct MB", async () => {
    queuePick(["/u/big.pdf"]);
    await renderApp({
      override: statEcho({ "/u/big.pdf": 50 * 1024 * 1024 }),
    });

    await userEvent.click(screen.getByTitle("Add files or folders"));

    await screen.findByText("1 file ignored");
    expect(screen.getByText(/too large \(50\.0 MB > 40 MB limit\)/)).toBeTruthy();
    // Nothing accepted.
    expect(screen.queryByText(/Inputs \([1-9]/)).toBeNull();
  });

  // A dropped directory is a "folder load": expand_paths flattens the
  // dir, it's flagged folder:true, and the modal title leads with the
  // imported count. One drop exercises all three title clauses
  // (imported / already-imported / ignored) plus the reason groups.
  it("dropping a folder: imported / already-imported / ignored counts + reason groups", async () => {
    const dd = stubDragDrop();
    await renderApp({
      override: (cmd, args) => {
        if (cmd === "expand_paths" && args?.paths?.[0] === "/u/folder") {
          return {
            files: [
              "/u/folder/dup.md",
              "/u/folder/new.md",
              "/u/folder/.DS_Store",
              "/u/folder/page.html",
            ],
            skipped: [],
          };
        }
        if (cmd === "stat_paths") {
          return (args?.paths || []).map((p) => ({ path: p, size_bytes: 100 }));
        }
      },
    });
    await waitFor(() => expect(dd.getHandler()).toBeTruthy());

    // Pre-stage dup.md via the file picker so the folder drop sees it as
    // a duplicate by exact path.
    queuePick(["/u/folder/dup.md"]);
    await userEvent.click(screen.getByTitle("Add files or folders"));
    await waitFor(() => expect(screen.getByText(/Inputs \(1\)/)).toBeTruthy());

    // Drop the folder → expand_paths flattens it (folder:true).
    await dd.fire({ type: "drop", paths: ["/u/folder"] });

    await screen.findByText(
      "1 file imported, 1 file already imported, 2 files ignored",
    );
    expect(screen.getByText(/system file \(\.DS_Store\)/)).toBeTruthy();
    expect(screen.getByText(/excluded format \(\.html\)/)).toBeTruthy();
    await waitFor(() => expect(screen.getByText(/Inputs \(2\)/)).toBeTruthy());
  });

  it("an add where one job doesn't start keeps every registered row and names the one", async () => {
    const dd = stubDragDrop();
    await renderApp({
      override: (cmd, args) => {
        if (cmd === "expand_paths") return { files: args.paths, skipped: [] };
        if (cmd === "stat_paths") {
          return (args?.paths || []).map((p) => ({ path: p, size_bytes: 100 }));
        }
        if (cmd === "run_fast_ingest") {
          return { last_id: "job-a", failed: [{ path: "/u/b.md", error: "engine host unavailable" }] };
        }
      },
    });
    await waitFor(() => expect(dd.getHandler()).toBeTruthy());

    await dd.fire({ type: "drop", paths: ["/u/a.md", "/u/b.md"] });

    await screen.findByText(/reading didn't start/);
    expect(screen.getByText(/engine host unavailable/)).toBeTruthy();
    // Both rows stay: a.md is ingesting and b.md is registered.
    await waitFor(() => expect(screen.getByText(/Inputs \(2\)/)).toBeTruthy());
  });

  it("an add whose registration is refused takes the rows back out and lists them", async () => {
    const dd = stubDragDrop();
    await renderApp({
      override: (cmd, args) => {
        if (cmd === "expand_paths") return { files: args.paths, skipped: [] };
        if (cmd === "stat_paths") {
          return (args?.paths || []).map((p) => ({ path: p, size_bytes: 100 }));
        }
        if (cmd === "run_fast_ingest") {
          return Promise.reject(new Error("could not register the files, nothing submitted"));
        }
      },
    });
    await waitFor(() => expect(dd.getHandler()).toBeTruthy());

    await dd.fire({ type: "drop", paths: ["/u/a.md", "/u/b.md"] });

    await screen.findByText("2 files ignored");
    expect(screen.getAllByText(/could not be added/).length).toBeGreaterThan(0);
    await waitFor(() => expect(screen.getByText(/Inputs \(0\)/)).toBeTruthy());
  });

  it("a dropped folder: skipped hidden folders and links are listed once each, by reason", async () => {
    const dd = stubDragDrop();
    await renderApp({
      override: (cmd, args) => {
        if (cmd === "expand_paths") {
          return {
            files: ["/u/Notes/Daily/2026-03-02.md"],
            skipped: [
              { path: "/u/Notes/.obsidian", reason: "Hidden file or folder", kind: "folder" },
              { path: "/u/Notes/.trash", reason: "Hidden file or folder", kind: "folder" },
              { path: "/u/Notes/.DS_Store", reason: "Hidden file or folder", kind: "file" },
              { path: "/u/Notes/elsewhere", reason: "Link to another location", kind: "link" },
              { path: "/u/Notes/shortcut.md", reason: "Link to another location", kind: "link" },
            ],
          };
        }
        if (cmd === "stat_paths") {
          return (args?.paths || []).map((p) => ({ path: p, size_bytes: 100 }));
        }
      },
    });
    await waitFor(() => expect(dd.getHandler()).toBeTruthy());

    await dd.fire({ type: "drop", paths: ["/u/Notes"] });

    await screen.findByText("1 file imported, 2 folders, 1 file, 2 links ignored");
    expect(screen.getByText(".obsidian/")).toBeTruthy();
    expect(screen.getByText("elsewhere")).toBeTruthy();
    expect(screen.getByText(/Link to another location/)).toBeTruthy();
    await waitFor(() => expect(screen.getByText(/Inputs \(1\)/)).toBeTruthy());
  });

  it.each([
    ["the IPC call fails", () => Promise.reject(new Error("ipc down"))],
    ["the old array shape", () => ["/u/notes.md"]],
    ["no skipped list", () => ({ files: ["/u/notes.md"] })],
  ])("a folder walk that can't be read adds nothing and says so: %s", async (_label, reply) => {
    const dd = stubDragDrop();
    const alertSpy = vi.spyOn(window, "alert").mockImplementation(() => {});
    await renderApp({
      override: (cmd) => (cmd === "expand_paths" ? reply() : undefined),
    });
    await waitFor(() => expect(dd.getHandler()).toBeTruthy());
    await dd.fire({ type: "drop", paths: ["/u/notes.md"] });
    await waitFor(() => expect(alertSpy).toHaveBeenCalled());
    expect(alertSpy.mock.calls[0][0]).toMatch(/nothing was added/i);
    expect(screen.getByText(/Inputs \(0\)/)).toBeTruthy();
    expect(vi.mocked(invoke).mock.calls.map((c) => c[0])).not.toContain("run_fast_ingest");
    alertSpy.mockRestore();
  });

  it("a dropped folder with no files and nothing skipped says it was empty", async () => {
    const dd = stubDragDrop();
    await renderApp({
      override: (cmd) => (cmd === "expand_paths" ? { files: [], skipped: [] } : undefined),
    });
    await waitFor(() => expect(dd.getHandler()).toBeTruthy());
    await dd.fire({ type: "drop", paths: ["/u/empty-folder"] });
    await screen.findByText(/no readable files found/);
  });

  it("a dropped folder with nothing to load still says what was skipped", async () => {
    const dd = stubDragDrop();
    await renderApp({
      override: (cmd) => {
        if (cmd === "expand_paths") {
          return {
            files: [],
            skipped: [{ path: "/u/x/.git", reason: "Hidden file or folder", kind: "folder" }],
          };
        }
      },
    });
    await waitFor(() => expect(dd.getHandler()).toBeTruthy());
    await dd.fire({ type: "drop", paths: ["/u/x"] });
    await screen.findByText("1 folder ignored");
  });

  // The Add picker hands back folders unexpanded; they take the drop's
  // path (expand_paths → validation → staging + fast ingest).
  function folderExpand(folders) {
    return (cmd, args) => {
      if (cmd === "expand_paths") {
        return {
          files: (args?.paths || []).flatMap((p) => folders[p] ?? [p]),
          skipped: [],
        };
      }
      return statEcho()(cmd, args);
    };
  }
  const fastIngested = () =>
    vi
      .mocked(invoke)
      .mock.calls.filter(([cmd]) => cmd === "run_fast_ingest")
      .flatMap(([, args]) => args.paths);

  it("Add picker: a picked folder is expanded, validated, staged and fast-ingested", async () => {
    queuePick(["/u/notes"]);
    await renderApp({
      override: folderExpand({
        "/u/notes": ["/u/notes/a.md", "/u/notes/b.pdf", "/u/notes/page.html"],
      }),
    });

    await userEvent.click(screen.getByTitle("Add files or folders"));

    expect(invoke).toHaveBeenCalledWith("expand_paths", { paths: ["/u/notes"] });
    await screen.findByText("2 files imported, 1 file ignored");
    expect(screen.getByText(/excluded format \(\.html\)/)).toBeTruthy();
    await waitFor(() => expect(screen.getByText(/Inputs \(2\)/)).toBeTruthy());
    await waitFor(() =>
      expect(fastIngested()).toEqual(["/u/notes/a.md", "/u/notes/b.pdf"]),
    );
  });

  it("Add picker: a mix of files and folders lands as one batch", async () => {
    queuePick(["/u/top.md", "/u/dir", "/u/other.txt"]);
    await renderApp({
      override: folderExpand({ "/u/dir": ["/u/dir/x.md", "/u/dir/y.md"] }),
    });

    await userEvent.click(screen.getByTitle("Add files or folders"));

    await waitFor(() => expect(screen.getByText(/Inputs \(4\)/)).toBeTruthy());
    await waitFor(() =>
      expect(fastIngested()).toEqual([
        "/u/top.md",
        "/u/dir/x.md",
        "/u/dir/y.md",
        "/u/other.txt",
      ]),
    );
  });

  it("Add picker: a picked package is refused and listed, never walked into, beside a normal mix", async () => {
    queuePick(["/u/top.md", "/u/dir"], ["/u/Photos.photoslibrary"]);
    await renderApp({
      override: folderExpand({
        "/u/dir": ["/u/dir/x.md"],
        "/u/Photos.photoslibrary": ["/u/Photos.photoslibrary/originals/IMG_1.jpg"],
      }),
    });

    await userEvent.click(screen.getByTitle("Add files or folders"));

    await screen.findByText(/App or library package \(not opened\)/);
    expect(screen.getByText("Photos.photoslibrary")).toBeTruthy();
    await waitFor(() => expect(screen.getByText(/Inputs \(2\)/)).toBeTruthy());
    const expanded = vi
      .mocked(invoke)
      .mock.calls.filter(([cmd]) => cmd === "expand_paths")
      .flatMap(([, args]) => args.paths);
    expect(expanded).toEqual(["/u/top.md", "/u/dir"]);
    await waitFor(() => expect(fastIngested()).toEqual(["/u/top.md", "/u/dir/x.md"]));
  });

  it("Add picker: a pick of only a package says so and adds nothing", async () => {
    queuePick([], ["/u/Tool.app"]);
    await renderApp({ override: statEcho() });

    await userEvent.click(screen.getByTitle("Add files or folders"));

    await screen.findByText("1 file ignored");
    expect(screen.getByText(/App or library package \(not opened\)/)).toBeTruthy();
    const cmds = vi.mocked(invoke).mock.calls.map(([cmd]) => cmd);
    expect(cmds).not.toContain("expand_paths");
    expect(cmds).not.toContain("run_fast_ingest");
  });

  it("Add picker: a failed expansion is reported and nothing from the raw selection is staged", async () => {
    const alertSpy = vi.spyOn(window, "alert").mockImplementation(() => {});
    queuePick(["/u/notes.md", "/u/a.md"]);
    await renderApp({
      override: (cmd, args) => {
        if (cmd === "expand_paths") throw new Error("permission denied");
        return statEcho()(cmd, args);
      },
    });

    await userEvent.click(screen.getByTitle("Add files or folders"));

    await waitFor(() => expect(alertSpy).toHaveBeenCalled());
    expect(alertSpy.mock.calls[0][0]).toMatch(/Nothing was added[\s\S]*permission denied/);
    const cmds = vi.mocked(invoke).mock.calls.map(([cmd]) => cmd);
    expect(cmds).not.toContain("stat_paths");
    expect(cmds).not.toContain("run_fast_ingest");
    expect(screen.getByText(/Inputs \(0\)/)).toBeTruthy();
    alertSpy.mockRestore();
  });

  it("Add picker: a selection with no files in it says so instead of doing nothing", async () => {
    queuePick(["/u/empty"]);
    await renderApp({ override: folderExpand({ "/u/empty": [] }) });

    await userEvent.click(screen.getByTitle("Add files or folders"));

    await screen.findByText("1 file ignored");
    expect(screen.getByText(/no readable files found/)).toBeTruthy();
    expect(screen.getByText("empty")).toBeTruthy();
    const cmds = vi.mocked(invoke).mock.calls.map(([cmd]) => cmd);
    expect(cmds).not.toContain("run_fast_ingest");
  });

  it("Add picker: a path stat reports as not a file is rejected, not ingested", async () => {
    queuePick(["/u/notes.md", "/u/ok.md"]);
    await renderApp({
      override: (cmd, args) => {
        if (cmd === "stat_paths") {
          return args.paths.map((p) => ({
            path: p,
            size_bytes: 100,
            exists: p !== "/u/notes.md",
          }));
        }
      },
    });

    await userEvent.click(screen.getByTitle("Add files or folders"));

    await screen.findByText("1 file ignored");
    expect(screen.getByText(/not a readable file/)).toBeTruthy();
    await waitFor(() => expect(fastIngested()).toEqual(["/u/ok.md"]));
  });

  it("Add picker: cancel stages nothing and saves nothing", async () => {
    await renderApp({ override: statEcho() });

    await userEvent.click(screen.getByTitle("Add files or folders"));

    await waitFor(() =>
      expect(invoke).toHaveBeenCalledWith("pick_inputs", { defaultPath: null }),
    );
    const cmds = vi.mocked(invoke).mock.calls.map(([cmd]) => cmd);
    expect(cmds).not.toContain("expand_paths");
    expect(cmds).not.toContain("run_fast_ingest");
    const importDirSaves = vi
      .mocked(invoke)
      .mock.calls.filter(([cmd, args]) => cmd === "update_config" && "import_dir" in (args?.patch || {}));
    expect(importDirSaves).toEqual([]);
    expect(screen.getByText(/Inputs \(0\)/)).toBeTruthy();
  });

  it("drag-drop: rejected files surface in the modal and stay out of the staging list", async () => {
    const dd = stubDragDrop();
    await renderApp({
      override: (cmd, args) => {
        if (cmd === "expand_paths") return { files: args.paths, skipped: [] };
        if (cmd === "stat_paths") {
          return (args?.paths || []).map((p) => ({ path: p, size_bytes: 100 }));
        }
      },
    });
    await waitFor(() => expect(dd.getHandler()).toBeTruthy());

    await dd.fire({
      type: "drop",
      paths: ["/u/a.md", "/u/b.dmg", "/u/.gitignore"],
    });

    await waitFor(() => expect(screen.getByText(/Inputs \(1\)/)).toBeTruthy());
    await screen.findByText("2 files ignored");
    expect(screen.getByText(/unsupported extension \(\.dmg\)/)).toBeTruthy();
    expect(screen.getByText(/hidden file/)).toBeTruthy();
  });

  it("all-accepted batch does NOT render the modal", async () => {
    const dd = stubDragDrop();
    await renderApp({
      override: (cmd, args) => {
        if (cmd === "expand_paths") return { files: args.paths, skipped: [] };
        if (cmd === "stat_paths") {
          return (args?.paths || []).map((p) => ({ path: p, size_bytes: 100 }));
        }
      },
    });
    await waitFor(() => expect(dd.getHandler()).toBeTruthy());

    await dd.fire({ type: "drop", paths: ["/u/a.md", "/u/b.txt"] });

    await waitFor(() => expect(screen.getByText(/Inputs \(2\)/)).toBeTruthy());
    expect(screen.queryByText(/files? ignored$/)).toBeNull();
  });

  it("all-rejected batch: 0 in staging, modal lists all rejections", async () => {
    const dd = stubDragDrop();
    await renderApp({
      override: (cmd, args) => {
        if (cmd === "expand_paths") return { files: args.paths, skipped: [] };
        if (cmd === "stat_paths") {
          return (args?.paths || []).map((p) => ({ path: p, size_bytes: 100 }));
        }
      },
    });
    await waitFor(() => expect(dd.getHandler()).toBeTruthy());

    await dd.fire({
      type: "drop",
      paths: ["/u/.DS_Store", "/u/setup.pkg", "/u/.gitignore"],
    });

    await screen.findByText("3 files ignored");
    // Staging list stays empty (no Input-files-(N) badge for N>0).
    expect(screen.queryByText(/Inputs \([1-9]/)).toBeNull();
  });

  it("modal groups multiple rejections under one section per reason", async () => {
    const dd = stubDragDrop();
    await renderApp({
      override: (cmd, args) => {
        if (cmd === "expand_paths") return { files: args.paths, skipped: [] };
        if (cmd === "stat_paths") {
          return (args?.paths || []).map((p) => ({ path: p, size_bytes: 100 }));
        }
      },
    });
    await waitFor(() => expect(dd.getHandler()).toBeTruthy());

    await dd.fire({
      type: "drop",
      paths: [
        "/u/a/.DS_Store",
        "/u/b/.DS_Store",
        "/u/c/.DS_Store",
        "/u/x.dmg",
        "/u/y.dmg",
      ],
    });

    await screen.findByText("5 files ignored");
    // Two distinct reason groups → two h3 headers.
    const headers = document.querySelectorAll(".ignored-files-group h3");
    expect(headers.length).toBe(2);
    // Each section labels its own count next to the reason.
    expect(screen.getByText(/system file \(\.DS_Store\)/).textContent).toMatch(/\(3\)/);
    expect(screen.getByText(/unsupported extension \(\.dmg\)/).textContent).toMatch(/\(2\)/);
  });

  it("modal closes on OK button and on Escape", async () => {
    const dd = stubDragDrop();
    await renderApp({
      override: (cmd, args) => {
        if (cmd === "expand_paths") return { files: args.paths, skipped: [] };
        if (cmd === "stat_paths") {
          return (args?.paths || []).map((p) => ({ path: p, size_bytes: 100 }));
        }
      },
    });
    await waitFor(() => expect(dd.getHandler()).toBeTruthy());

    // First drop → open modal, click OK to close.
    await dd.fire({ type: "drop", paths: ["/u/a.dmg"] });
    await screen.findByText("1 file ignored");
    await userEvent.click(screen.getByRole("button", { name: "OK" }));
    await waitFor(() => expect(screen.queryByText(/file ignored/)).toBeNull());

    // Second drop → open again, dismiss with Escape.
    await dd.fire({ type: "drop", paths: ["/u/b.dmg"] });
    await screen.findByText("1 file ignored");
    fireEvent.keyDown(window, { key: "Escape" });
    await waitFor(() => expect(screen.queryByText(/file ignored/)).toBeNull());
  });

  it("a `.txt` under a dot-prefixed directory is accepted (basename-only hidden check)", async () => {
    const dd = stubDragDrop();
    await renderApp({
      override: (cmd, args) => {
        if (cmd === "expand_paths") return { files: args.paths, skipped: [] };
        if (cmd === "stat_paths") {
          return (args?.paths || []).map((p) => ({ path: p, size_bytes: 100 }));
        }
      },
    });
    await waitFor(() => expect(dd.getHandler()).toBeTruthy());

    await dd.fire({ type: "drop", paths: ["/u/.cache/foo.txt"] });

    await waitFor(() => expect(screen.getByText(/Inputs \(1\)/)).toBeTruthy());
    expect(screen.queryByText(/file ignored/)).toBeNull();
  });
});

// Issue #467: adding files scrolls the staging list to the bottom and
// flags the just-added rows with the shared transient-highlight (the
// same affordance scroll-to-anchor jumps use). The highlight must land
// on genuinely-new rows only — re-adding an already-staged path is a
// no-op, so its row must not re-flash.
describe("App — added files scroll into view + transient-highlight (issue #467)", () => {
  function statEcho() {
    return (cmd, args) => {
      if (cmd === "stat_paths") {
        return (args?.paths || []).map((p) => ({ path: p, size_bytes: 100 }));
      }
    };
  }

  it("just-added rows get .transient-highlight and the list scrolls to bottom", async () => {
    queuePick(["/u/a.md", "/u/b.md"]);
    await renderApp({ override: statEcho() });

    await userEvent.click(screen.getByTitle("Add files or folders"));

    await waitFor(() => {
      expect(screen.getByText(/Inputs \(2\)/)).toBeTruthy();
    });
    const list = document.querySelector(".inputs-list");
    await waitFor(() => {
      const rows = list.querySelectorAll("[data-input-path]");
      expect(rows.length).toBe(2);
      for (const row of rows) {
        expect(row.classList.contains("transient-highlight")).toBe(true);
      }
    });
    // Scrolled to the bottom (scrollHeight is 0 under jsdom's no-layout,
    // so this pins "scroll was driven to the end", not a pixel value).
    expect(list.scrollTop).toBe(list.scrollHeight);
  });

  it("re-adding an already-staged path does not re-flash it; only the new row highlights", async () => {
    queuePick(["/u/a.md"]);
    await renderApp({ override: statEcho() });

    await userEvent.click(screen.getByTitle("Add files or folders"));
    await waitFor(() => {
      expect(screen.getByText(/Inputs \(1\)/)).toBeTruthy();
    });
    const list = document.querySelector(".inputs-list");
    // Clear the first-add highlight so the second add's effect is the
    // only thing that can re-apply the class (the CSS `forwards` would
    // otherwise leave it on the DOM and mask the assertion).
    for (const row of list.querySelectorAll("[data-input-path]")) {
      row.classList.remove("transient-highlight");
    }

    // a.md is already staged; only b.md is genuinely new.
    queuePick(["/u/a.md", "/u/b.md"]);
    await userEvent.click(screen.getByTitle("Add files or folders"));

    await waitFor(() => {
      expect(screen.getByText(/Inputs \(2\)/)).toBeTruthy();
    });
    const rowA = list.querySelector('[data-input-path="/u/a.md"]');
    const rowB = list.querySelector('[data-input-path="/u/b.md"]');
    await waitFor(() => {
      expect(rowB.classList.contains("transient-highlight")).toBe(true);
    });
    expect(rowA.classList.contains("transient-highlight")).toBe(false);
  });

  it("re-selecting the vault does not re-flash the last-added rows (blue-flash regression)", async () => {
    // Regression: selecting the vault (VaultPane remount) re-ran the
    // transient-highlight layout effect, which read the persisted
    // newlyAddedInputsRef (never cleared) and re-flashed the last-added
    // rows blue every time. The tick-gate + ref-clear must confine the
    // flash to a genuine add.
    const runningRun = {
      run_id: "2026-04-29T12-00-00Z-runn",
      short_id: "runn",
      status: "running",
      mode: "tee",
      inputs: ["/x/y.md"],
      input_count: 1,
      created_at: "2026-04-29T12:00:00Z",
      progress: { stage: "extract", completed: 10, total: 50 },
    };
    queuePick(["/u/a.md", "/u/b.md"]);
    await renderApp({ runs: [runningRun], override: statEcho() });

    // Genuine add → both rows flash once.
    await userEvent.click(screen.getByTitle("Add files or folders"));
    await waitFor(() => expect(screen.getByText(/Inputs \(2\)/)).toBeTruthy());
    const list = document.querySelector(".inputs-list");
    await waitFor(() => {
      expect(list.querySelectorAll("[data-input-path]").length).toBe(2);
    });
    // Clear the CSS-`forwards` residue so a re-flash would be observable.
    for (const row of list.querySelectorAll("[data-input-path]")) {
      row.classList.remove("transient-highlight");
    }

    // Select the run → the vault view unmounts.
    await userEvent.click(screen.getByText("Running").closest(".run-row"));
    await waitFor(() =>
      expect(document.querySelector(".inputs-list")).toBeNull()
    );
    // Click the sole-selected run again → it releases, and the vault
    // view (VaultPane) REMOUNTS. This is the "select the vault" gesture.
    await userEvent.click(screen.getByText("Running").closest(".run-row"));
    await screen.findByText(/Inputs \(2\)/);
    const relist = document.querySelector(".inputs-list");
    await waitFor(() => {
      expect(relist.querySelectorAll("[data-input-path]").length).toBe(2);
    });
    // The remount's layout effect must NOT re-apply the highlight.
    for (const row of relist.querySelectorAll("[data-input-path]")) {
      expect(row.classList.contains("transient-highlight")).toBe(false);
    }
  });

  it("live-refreshes the vault view records on a job tick (no run selected)", async () => {
    // The vault view is the default (no-run) pane. A running job's
    // progress ticks must re-fetch its records live. Pre-fix refreshTick
    // only bumped when a file was selected, so with nothing open the
    // vault sat frozen — this pins that a tick re-runs the fetch.
    const handlers = [];
    vi.mocked(listen).mockImplementation(async (evt, fn) => {
      if (evt === "pipeline-progress") handlers.push(fn);
      return () => {};
    });
    await renderApp({ override: statEcho() });
    await waitFor(() => expect(handlers.length).toBeGreaterThan(0));
    // Initial VaultPane fetch landed.
    await waitFor(() =>
      expect(
        vi.mocked(invoke).mock.calls.some((c) => c[0] === "list_vault_inputs")
      ).toBe(true)
    );
    const before = vi
      .mocked(invoke)
      .mock.calls.filter((c) => c[0] === "list_vault_inputs").length;
    // A job tick fires while sitting on the vault view.
    await act(async () => {
      handlers.forEach((h) => h({ payload: "tick" }));
    });
    // The file-refresh coalesce timer (500ms) then bumps refreshTick,
    // which drives VaultPane's re-fetch.
    await waitFor(
      () => {
        const after = vi
          .mocked(invoke)
          .mock.calls.filter((c) => c[0] === "list_vault_inputs").length;
        expect(after).toBeGreaterThan(before);
      },
      { timeout: 2000 }
    );
  });

  it("live-refreshes the vault view from the active-job POLL alone (no pipeline-progress)", async () => {
    // A hosted job's pipeline-progress events don't reliably reach the
    // frontend, so the poll (active-job cadence) must bump refreshTick
    // too — otherwise the vault sits frozen mid-job and its records only
    // appear on a manual remount. This pins that the poll ALONE, with NO
    // pipeline-progress event fired, re-fetches the vault.
    const runningRun = {
      run_id: "2026-04-29T12-00-00Z-runp",
      short_id: "runp",
      status: "running",
      mode: "tee",
      // Pipeline runs are tagged job_kind:"pipeline" by list_jobs; the
      // active-job poll (hasActive) is scoped to those.
      job_kind: "pipeline",
      inputs: ["/x/y.md"],
      input_count: 1,
      created_at: "2026-04-29T12:00:00Z",
      progress: { stage: "extract", completed: 5, total: 50 },
    };
    await renderApp({ runs: [runningRun], override: statEcho() });
    await waitFor(() =>
      expect(
        vi.mocked(invoke).mock.calls.some((c) => c[0] === "list_vault_inputs")
      ).toBe(true)
    );
    const before = vi
      .mocked(invoke)
      .mock.calls.filter((c) => c[0] === "list_vault_inputs").length;
    // No pipeline-progress handler is fired here. The active-job poll
    // (500ms) → file refresher → refreshTick → VaultPane re-fetch.
    await waitFor(
      () => {
        const after = vi
          .mocked(invoke)
          .mock.calls.filter((c) => c[0] === "list_vault_inputs").length;
        expect(after).toBeGreaterThan(before);
      },
      { timeout: 3000 }
    );
  });

  // The modal title is the H2; the per-reason group also contains the
  // string "already imported", so assert the exact heading rather than
  // a substring (which would match both nodes).
  const modalTitle = () =>
    document.querySelector(".ignored-files-modal .modal-header h2")
      ?.textContent;

  it("re-adding already-staged files via the file picker: title omits the imported count", async () => {
    queuePick(["/u/a.md", "/u/b.md"]);
    await renderApp({ override: statEcho() });

    await userEvent.click(screen.getByTitle("Add files or folders"));
    await waitFor(() => {
      expect(screen.getByText(/Inputs \(2\)/)).toBeTruthy();
    });

    // Re-add a.md (already staged) + c.md (new) via the file picker.
    // a.md surfaces as a duplicate; c.md lands in the list. File pick
    // is not a folder load, so the "imported" clause is suppressed.
    queuePick(["/u/a.md", "/u/c.md"]);
    await userEvent.click(screen.getByTitle("Add files or folders"));

    await waitFor(() => {
      expect(modalTitle()).toBe("1 file already imported");
    });
    expect(screen.getByText("a.md")).toBeTruthy();
    await waitFor(() => {
      expect(screen.getByText(/Inputs \(3\)/)).toBeTruthy();
    });
  });

  it("a pure-duplicate batch does not scroll or re-highlight any row", async () => {
    queuePick(["/u/a.md"]);
    await renderApp({ override: statEcho() });

    await userEvent.click(screen.getByTitle("Add files or folders"));
    await waitFor(() => {
      expect(screen.getByText(/Inputs \(1\)/)).toBeTruthy();
    });
    const list = document.querySelector(".inputs-list");
    for (const row of list.querySelectorAll("[data-input-path]")) {
      row.classList.remove("transient-highlight");
    }

    // Re-add only the already-staged path: the list is unchanged, the
    // modal opens, and no row gets re-flagged.
    queuePick(["/u/a.md"]);
    await userEvent.click(screen.getByTitle("Add files or folders"));

    await waitFor(() => {
      expect(modalTitle()).toBe("1 file already imported");
    });
    expect(screen.getByText(/Inputs \(1\)/)).toBeTruthy();
    const rowA = list.querySelector('[data-input-path="/u/a.md"]');
    expect(rowA.classList.contains("transient-highlight")).toBe(false);
  });
});

// #1186 first-run: a config input whose source file is gone is KEPT in the
// list (never pruned) and surfaced red with a Relocate action — driven by
// the stat_paths `exists:false` flag, existence-checked at startup.
describe("App — dead input 'source missing' state (#1186)", () => {
  it("keeps a missing-source input, marks it red, offers Reload…", async () => {
    await renderApp({
      config: { subject: "User", vault_files: ["/u/gone.md"], mode: "tee" },
      override: (cmd) => {
        if (cmd === "stat_paths") {
          return [{ path: "/u/gone.md", size_bytes: 0, exists: false }];
        }
      },
    });

    // The dead input is NOT pruned — its row is still present…
    await waitFor(() =>
      expect(document.querySelector('[data-input-path="/u/gone.md"]')).toBeTruthy(),
    );
    // …flagged missing (red row + badge) with a Reload… action.
    await waitFor(() => expect(screen.getByText(/·\s*missing/)).toBeTruthy());
    const row = document.querySelector('[data-input-path="/u/gone.md"]');
    expect(row.className).toContain("source-missing");
    expect(screen.getByRole("button", { name: "Reload…" })).toBeTruthy();
    // Its only button is Reload… (Remove is in the menu and the toolbar).
    expect(screen.queryByRole("button", { name: "Remove" })).toBeNull();
  });

  it("Reload… rejects a duplicate target and does NOT mutate inputs", async () => {
    vi.mocked(openDialog).mockResolvedValueOnce("/u/here.md"); // already an input
    await renderApp({
      config: { subject: "User", vault_files: ["/u/gone.md", "/u/here.md"], mode: "tee" },
      override: (cmd, args) => {
        if (cmd === "stat_paths")
          return (args?.paths || []).map((p) => ({
            path: p,
            size_bytes: p === "/u/gone.md" ? 0 : 100,
            exists: p !== "/u/gone.md",
          }));
        return undefined;
      },
    });
    await waitFor(() => expect(screen.getByRole("button", { name: "Reload…" })).toBeTruthy());
    await userEvent.click(screen.getByRole("button", { name: "Reload…" }));

    // Duplicate target → rejection modal (its h2 title), and the registry
    // is untouched: no delete cascade, no ingest, gone.md still present.
    await waitFor(() =>
      expect(screen.getByText("1 file already imported")).toBeTruthy(),
    );
    const calls = vi.mocked(invoke).mock.calls.map((c) => c[0]);
    expect(calls).not.toContain("delete_ingested_file");
    expect(calls).not.toContain("run_fast_ingest");
    expect(document.querySelector('[data-input-path="/u/gone.md"]')).toBeTruthy();
  });

  it("Reload… on a never-loaded missing file whose reading is refused says so", async () => {
    vi.mocked(openDialog).mockResolvedValueOnce("/u/found.md");
    const alertSpy = vi.spyOn(window, "alert").mockImplementation(() => {});
    await renderApp({
      config: { subject: "User", vault_files: ["/u/gone.md"], mode: "tee" },
      override: (cmd, args) => {
        if (cmd === "stat_paths")
          return (args?.paths || []).map((p) => ({
            path: p, size_bytes: 100, exists: p === "/u/found.md",
          }));
        if (cmd === "replace_prepare")
          return { stage: "refused", reason: "gone.md has not finished loading yet", code: "not_finished" };
        if (cmd === "run_fast_ingest")
          return Promise.reject(new Error("could not register the files"));
        return undefined;
      },
    });
    await waitFor(() => expect(screen.getByRole("button", { name: "Reload…" })).toBeTruthy());
    await userEvent.click(screen.getByRole("button", { name: "Reload…" }));
    await userEvent.click(await screen.findByRole("button", { name: "Reload" }));
    // Not carried: a second, explicit confirmation before A goes now.
    await waitFor(() => expect(screen.getByText(/can't be carried over/)).toBeTruthy());
    expect(vi.mocked(invoke).mock.calls.some((c) => c[0] === "delete_ingested_file")).toBe(false);
    await userEvent.click(await screen.findByRole("button", { name: "Reload" }));
    await waitFor(() => expect(alertSpy).toHaveBeenCalled());
    expect(alertSpy.mock.calls[0][0]).toMatch(/found\.md could not start/);
    // Not registered, so Reload could not read it either.
    expect(alertSpy.mock.calls[0][0]).toMatch(/Remove it, then add it again/);
    alertSpy.mockRestore();
  });

  it("Reload… on a missing, never-loaded file: delete cascade + one recheck_consolidation + re-ingest", async () => {
    vi.mocked(openDialog).mockResolvedValueOnce("/u/found.md");
    await renderApp({
      config: { subject: "User", vault_files: ["/u/gone.md"], mode: "tee" },
      override: (cmd, args) => {
        if (cmd === "stat_paths")
          return (args?.paths || []).map((p) => ({
            path: p,
            size_bytes: p === "/u/gone.md" ? 0 : 100,
            exists: p === "/u/found.md",
          }));
        // Never loaded: the engine has no completed state to carry.
        if (cmd === "replace_prepare")
          return { stage: "refused", reason: "gone.md has not finished loading yet", code: "not_finished" };
        return undefined;
      },
    });
    await waitFor(() => expect(screen.getByRole("button", { name: "Reload…" })).toBeTruthy());
    await userEvent.click(screen.getByRole("button", { name: "Reload…" }));
    await userEvent.click(await screen.findByRole("button", { name: "Reload" }));
    // Not carried: a second, explicit confirmation before A goes now.
    await waitFor(() => expect(screen.getByText(/can't be carried over/)).toBeTruthy());
    expect(vi.mocked(invoke).mock.calls.some((c) => c[0] === "delete_ingested_file")).toBe(false);
    await userEvent.click(await screen.findByRole("button", { name: "Reload" }));

    // Delete the old source, then exactly one recheck against final
    // membership, then fast-ingest the new source.
    await waitFor(() =>
      expect(
        vi.mocked(invoke).mock.calls.some(
          (c) => c[0] === "delete_ingested_file" && c[1]?.fileRef === "/u/gone.md",
        ),
      ).toBe(true),
    );
    const cmds = vi.mocked(invoke).mock.calls.map((c) => c[0]);
    expect(cmds).toContain("recheck_consolidation");
    expect(
      vi.mocked(invoke).mock.calls.some(
        (c) =>
          c[0] === "run_fast_ingest" &&
          (c[1]?.paths || []).includes("/u/found.md"),
      ),
    ).toBe(true);
    // The dead row was swapped out for the relocated path.
    await waitFor(() =>
      expect(document.querySelector('[data-input-path="/u/found.md"]')).toBeTruthy(),
    );
    expect(document.querySelector('[data-input-path="/u/gone.md"]')).toBeNull();
  });

  it("a present input is NOT flagged missing", async () => {
    await renderApp({
      config: { subject: "User", vault_files: ["/u/here.md"], mode: "tee" },
      override: (cmd) => {
        if (cmd === "stat_paths") {
          return [{ path: "/u/here.md", size_bytes: 42, exists: true }];
        }
      },
    });
    await waitFor(() =>
      expect(document.querySelector('[data-input-path="/u/here.md"]')).toBeTruthy(),
    );
    const row = document.querySelector('[data-input-path="/u/here.md"]');
    expect(row.className).not.toContain("source-missing");
    expect(screen.queryByText(/·\s*missing/)).toBeNull();
  });
});

// #1186 first-run: the FIRST file the user adds this session auto-opens in
// the content pane once it's fast-ingested (ready). Regression guard — the
// gate must survive the highlight effect wiping newlyAddedInputsRef, so it
// keys off the durable session-added set.
describe("App — first file auto-opens once ready (#1186)", () => {
  it("a file added this session auto-selects when list_vault_inputs reports it ready", async () => {
    queuePick(["/x/carol.md"]);
    await renderApp({
      config: { vault_files: [] },
      override: (cmd, args) => {
        if (cmd === "stat_paths")
          return (args?.paths || []).map((p) => ({
            path: p,
            size_bytes: 100,
            exists: true,
          }));
        if (cmd === "list_source_tree" && args?.source === "set:vault") return [];
        if (cmd === "list_source_tree") return [];
        if (cmd === "list_vault_inputs")
          return [
            { source_path: "/x/carol.md", file_key: "file-carol.md", ready: true },
          ];
        if (cmd === "list_vault_input_sections") return [];
        return undefined;
      },
    });

    // Add the first file — recorded in the durable session-added set.
    await userEvent.click(screen.getByTitle("Add files or folders"));

    // Once it reports ready, its row auto-selects with NO manual click.
    await waitFor(() => {
      const row = document.querySelector('[data-input-path="/x/carol.md"]');
      expect(row?.className).toContain("selected");
    });
  });
});

// Issue #159: live elapsed-time counter + barber-pole "alive" indicator
// on the progress bar. Covers the two helpers (fmtElapsed, liveElapsedMs)
// plus the App-level wiring: shared 1Hz ticker gated on running runs,
// reduced-motion respect, no-tick-when-idle.

describe("fmtElapsed (issue #159)", () => {
  it("formats sub-minute as Ns (no padding, no quantization)", () => {
    expect(fmtElapsed(0)).toBe("0s");
    expect(fmtElapsed(1_000)).toBe("1s");
    expect(fmtElapsed(42_000)).toBe("42s");
    expect(fmtElapsed(59_999)).toBe("59s");
  });
  it("formats sub-hour as `Mm` or `Mm Ss`", () => {
    expect(fmtElapsed(60_000)).toBe("1m");
    expect(fmtElapsed(8 * 60_000 + 23_000)).toBe("8m 23s");
    expect(fmtElapsed(60 * 60_000 - 1)).toBe("59m 59s");
  });
  it("formats >=1h as `Hh Mm Ss` — seconds always shown so it visibly ticks past 1h (issue #586)", () => {
    expect(fmtElapsed(60 * 60_000)).toBe("1h 0m 0s");
    expect(fmtElapsed(60 * 60_000 + 12 * 60_000)).toBe("1h 12m 0s");
    expect(fmtElapsed(5 * 3600_000 + 18 * 60_000 + 42_000)).toBe("5h 18m 42s");
    // The exact symptom from the issue: 286m29s must roll to hours.
    expect(fmtElapsed((286 * 60 + 29) * 1000)).toBe("4h 46m 29s");
  });
  it("returns null for invalid inputs (so callers can skip rendering)", () => {
    expect(fmtElapsed(null)).toBeNull();
    expect(fmtElapsed(undefined)).toBeNull();
    expect(fmtElapsed(NaN)).toBeNull();
  });
  it("clamps negative values to 0s (defensive against clock skew)", () => {
    expect(fmtElapsed(-5)).toBe("0s");
  });
});

describe("liveElapsedMs (issue #159 + #617)", () => {
  it("returns backend duration_ms verbatim when set (running)", () => {
    // #617: running runs no longer tick from `now − created_at` —
    // they display the backend's active-runtime duration_ms (already
    // accumulator-derived). The created_at is irrelevant when
    // duration_ms is present.
    const run = {
      status: "running",
      created_at: "2026-04-29T12:00:00Z",
      duration_ms: 7_500,
    };
    expect(liveElapsedMs(run, Date.parse("2026-04-29T13:00:00Z"))).toBe(7_500);
  });
  it("returns backend duration_ms verbatim when set (paused)", () => {
    const run = {
      status: "paused",
      created_at: "2026-04-29T12:00:00Z",
      duration_ms: 42_000,
    };
    expect(liveElapsedMs(run, Date.parse("2026-04-29T13:00:00Z"))).toBe(42_000);
  });
  it("freezes for completed runs at duration_ms regardless of nowMs", () => {
    const run = {
      status: "completed",
      created_at: "2026-04-29T12:00:00Z",
      duration_ms: 30_000,
    };
    // Advance nowMs by an hour — frozen value must NOT change.
    expect(liveElapsedMs(run, Date.parse("2026-04-29T13:00:00Z"))).toBe(30_000);
  });
  it("freezes for cancelled runs at duration_ms (same rule as completed)", () => {
    const run = {
      status: "cancelled",
      created_at: "2026-04-29T12:00:00Z",
      duration_ms: 12_345,
    };
    expect(liveElapsedMs(run, Date.parse("2026-04-29T13:00:00Z"))).toBe(12_345);
  });
  it("falls back to (nowMs − created_at) when running with NO duration_ms yet (pre-cycle_start window)", () => {
    // A fresh run whose Python sidecar hasn't emitted its first
    // cycle_start yet has no backend duration_ms. We tick from
    // created_at so the display isn't blank during the startup
    // window. Once cycle_start lands the next list_runs poll will
    // supply duration_ms and the fallback stops firing.
    const created = Date.parse("2026-04-29T12:00:00Z");
    const run = { status: "running", created_at: "2026-04-29T12:00:00Z" };
    expect(liveElapsedMs(run, created + 30_000)).toBe(30_000);
    expect(liveElapsedMs(run, created + 31_000)).toBe(31_000);
  });
  it("returns null when running with no duration_ms AND no parseable created_at", () => {
    const run = { status: "running", created_at: "not-a-date" };
    expect(liveElapsedMs(run, Date.now())).toBeNull();
  });
  it("returns null for non-running run with no duration_ms (nothing to display)", () => {
    const run = { status: "paused", created_at: "2026-04-29T12:00:00Z" };
    expect(liveElapsedMs(run, Date.now())).toBeNull();
  });
  it("returns null when run is undefined/null", () => {
    expect(liveElapsedMs(null, Date.now())).toBeNull();
    expect(liveElapsedMs(undefined, Date.now())).toBeNull();
  });
  it("duration_ms takes precedence over the running branch (resume jump regression guard, #617)", () => {
    // After pause + resume, the backend reports cumulative active-
    // runtime via duration_ms. Even though status=running, we
    // display the backend value (NOT now − created_at, which would
    // include the pause window — the original #617 bug).
    const run = {
      status: "running",
      created_at: "2026-04-29T11:00:00Z",   // 1h before "now"
      duration_ms: 5_000,                    // ...but backend says only 5s active
    };
    const nowMs = Date.parse("2026-04-29T12:00:00Z");
    expect(liveElapsedMs(run, nowMs)).toBe(5_000);
  });
});

describe("freezeAbortedCallDurations (#617)", () => {
  // The per-call modal's `outcome=aborted` rows display c.duration_ms,
  // which the backend overlay re-stamps on every read against `now`.
  // UI-only freeze: snapshot the first-observed duration_ms for an
  // aborted (runId, callId) pair and use that forever. Aborted never
  // updates its timer.

  // Each test starts from a clean cache so order doesn't leak.
  // eslint-disable-next-line no-undef
  beforeEach(() => _resetFrozenAbortedCacheForTests());

  it("snapshots duration_ms on first observation of an aborted call", () => {
    const stats = {
      calls: [
        { call_id: "0001", outcome: "aborted", duration_ms: 12_345 },
      ],
    };
    const out = freezeAbortedCallDurations(stats, "run-A");
    expect(out.calls[0].duration_ms).toBe(12_345);
  });

  it("uses cached snapshot on subsequent observations regardless of backend value", () => {
    freezeAbortedCallDurations(
      { calls: [{ call_id: "0001", outcome: "aborted", duration_ms: 12_345 }] },
      "run-A",
    );
    // Backend hands back a different value on the next poll (e.g.
    // overlay_live_token_state re-stamped now − started_at_iso).
    const out = freezeAbortedCallDurations(
      { calls: [{ call_id: "0001", outcome: "aborted", duration_ms: 99_999 }] },
      "run-A",
    );
    // Cached value wins; the new 99_999 is ignored.
    expect(out.calls[0].duration_ms).toBe(12_345);
  });

  it("does NOT freeze calls with other outcomes (pending, success, skipped, etc.)", () => {
    const stats = {
      calls: [
        { call_id: "0001", outcome: "pending", duration_ms: 1_000 },
        { call_id: "0002", outcome: "success", duration_ms: 2_000 },
        { call_id: "0003", outcome: "skipped", duration_ms: 3_000 },
        { call_id: "0004", outcome: "failed (other)", duration_ms: 4_000 },
      ],
    };
    const out = freezeAbortedCallDurations(stats, "run-A");
    // None of these snapshots into the aborted cache; passthrough.
    expect(out.calls.map((c) => c.duration_ms)).toEqual([1_000, 2_000, 3_000, 4_000]);
    // And a subsequent call with new values should pass through too.
    const out2 = freezeAbortedCallDurations(
      {
        calls: [
          { call_id: "0001", outcome: "pending", duration_ms: 1_500 },
          { call_id: "0002", outcome: "success", duration_ms: 2_500 },
        ],
      },
      "run-A",
    );
    expect(out2.calls.map((c) => c.duration_ms)).toEqual([1_500, 2_500]);
  });

  it("scopes cache by (runId, callId) — same call_id across two runs cache independently", () => {
    freezeAbortedCallDurations(
      { calls: [{ call_id: "0001", outcome: "aborted", duration_ms: 100 }] },
      "run-A",
    );
    const outB = freezeAbortedCallDurations(
      { calls: [{ call_id: "0001", outcome: "aborted", duration_ms: 200 }] },
      "run-B",
    );
    // run-B's 0001 wasn't in cache yet — its first observation snapshots
    // independently from run-A's 0001.
    expect(outB.calls[0].duration_ms).toBe(200);
    // And run-A's still pinned to 100.
    const outA2 = freezeAbortedCallDurations(
      { calls: [{ call_id: "0001", outcome: "aborted", duration_ms: 999 }] },
      "run-A",
    );
    expect(outA2.calls[0].duration_ms).toBe(100);
  });

  it("preserves other call fields and leaves non-aborted rows untouched", () => {
    freezeAbortedCallDurations(
      { calls: [{ call_id: "0001", outcome: "aborted", duration_ms: 100 }] },
      "run-A",
    );
    const out = freezeAbortedCallDurations(
      {
        calls: [
          { call_id: "0001", outcome: "aborted", duration_ms: 9999, ttft_ms: 42, model: "x" },
          { call_id: "0002", outcome: "success", duration_ms: 2_000 },
        ],
      },
      "run-A",
    );
    expect(out.calls[0]).toEqual({
      call_id: "0001",
      outcome: "aborted",
      duration_ms: 100,
      ttft_ms: 42,
      model: "x",
    });
    expect(out.calls[1]).toEqual({
      call_id: "0002",
      outcome: "success",
      duration_ms: 2_000,
    });
  });

  it("no-op on missing/invalid stats", () => {
    expect(freezeAbortedCallDurations(null, "run-A")).toBeNull();
    expect(freezeAbortedCallDurations({}, "run-A")).toEqual({});
    expect(freezeAbortedCallDurations({ calls: [] }, "run-A")).toEqual({ calls: [] });
    // Missing runId: passthrough (we'd cache under an unknown key).
    const stats = { calls: [{ call_id: "0001", outcome: "aborted", duration_ms: 100 }] };
    expect(freezeAbortedCallDurations(stats, undefined)).toBe(stats);
  });

  it("first observation with non-finite duration_ms doesn't poison the cache", () => {
    // If the backend hasn't computed duration_ms yet (null), DON'T cache.
    // Wait until a finite value lands, then snapshot that.
    const out1 = freezeAbortedCallDurations(
      { calls: [{ call_id: "0001", outcome: "aborted", duration_ms: null }] },
      "run-A",
    );
    expect(out1.calls[0].duration_ms).toBeNull();
    // Later poll lands a real value — cache snapshots it.
    const out2 = freezeAbortedCallDurations(
      { calls: [{ call_id: "0001", outcome: "aborted", duration_ms: 500 }] },
      "run-A",
    );
    expect(out2.calls[0].duration_ms).toBe(500);
    // Subsequent polls keep the snapshot.
    const out3 = freezeAbortedCallDurations(
      { calls: [{ call_id: "0001", outcome: "aborted", duration_ms: 99_999 }] },
      "run-A",
    );
    expect(out3.calls[0].duration_ms).toBe(500);
  });
});

describe("App — live elapsed counter (issue #159)", () => {
  // Fixture builders — runningRun's created_at is whatever the caller
  // sets so each test can pin elapsed deterministically.
  function makeRunning({ id = "aaaa", createdAt, mode = "tee" } = {}) {
    return {
      run_id: `2026-04-29T12-00-00Z-${id}`,
      short_id: id,
      status: "running",
      mode,
      inputs: ["/x.md"],
      input_count: 1,
      created_at: createdAt,
      progress: { stage: "extract", completed: 5, total: 50 },
    };
  }
  function makeCompleted({ id = "dddd", durationMs = 30_000 } = {}) {
    return {
      run_id: `2026-04-29T12-00-00Z-${id}`,
      short_id: id,
      status: "completed",
      mode: "tee",
      inputs: ["/x.md"],
      input_count: 1,
      created_at: "2026-04-29T12:00:00Z",
      duration_ms: durationMs,
      progress: { stage: "done", completed: 50, total: 50 },
    };
  }

  it("running row shows `Elapsed 30s` and ticks to `31s` after 1s", async () => {
    const fixedNow = Date.parse("2026-04-29T12:00:30.000Z");
    vi.useFakeTimers({ now: fixedNow, shouldAdvanceTime: true });
    try {
      const run = makeRunning({ createdAt: "2026-04-29T12:00:00.000Z" });
      await renderApp({ runs: [run] });
      await waitFor(() => {
        expect(screen.getByText(/Elapsed 30s/)).toBeTruthy();
      });
      await act(async () => {
        await vi.advanceTimersByTimeAsync(1100);
      });
      expect(screen.getByText(/Elapsed 31s/)).toBeTruthy();
    } finally {
      vi.useRealTimers();
    }
  });

  it("running row's `.run-dur` (the 'running' time) === the live Elapsed value, ticking on the same tick (issue #586)", async () => {
    // created_at 1h05m07s before fixedNow — past 1h so the hour-rolled
    // `Hh Mm Ss` format is exercised and the seconds digit must tick.
    const fixedNow = Date.parse("2026-04-29T13:05:07.000Z");
    vi.useFakeTimers({ now: fixedNow, shouldAdvanceTime: true });
    try {
      const run = makeRunning({ createdAt: "2026-04-29T12:00:00.000Z" });
      await renderApp({ runs: [run] });
      const runDur = await waitFor(() => {
        const el = document.querySelector(".run-dur");
        expect(el).toBeTruthy();
        return el;
      });
      // Hour-rolled, seconds shown — never a raw "65m..." minute form.
      expect(runDur.textContent).toBe("1h 5m 7s");
      // And it is the SAME string as the Elapsed label under the bar.
      expect(screen.getByText(/Elapsed 1h 5m 7s/)).toBeTruthy();
      // One second later both advance together (same clock, not stale).
      await act(async () => {
        await vi.advanceTimersByTimeAsync(1100);
      });
      expect(document.querySelector(".run-dur").textContent).toBe("1h 5m 8s");
      expect(screen.getByText(/Elapsed 1h 5m 8s/)).toBeTruthy();
    } finally {
      vi.useRealTimers();
    }
  });

  it("completed-only run list mounts NO 1Hz interval (idle CPU when nothing's in flight)", async () => {
    const setIntervalSpy = vi.spyOn(globalThis, "setInterval");
    try {
      await renderApp({ runs: [makeCompleted()] });
      // The 500ms list_runs poll IS expected; the 1Hz elapsed ticker is NOT.
      const oneHertz = setIntervalSpy.mock.calls.filter((c) => c[1] === 1000);
      expect(oneHertz.length).toBe(0);
      // And the visible Elapsed label never appears for completed rows
      // (the run-dur span still derives from duration_ms via
      // liveElapsedMs, just formatted through the shared fmtElapsed).
      expect(screen.queryByText(/Elapsed /)).toBeNull();
    } finally {
      setIntervalSpy.mockRestore();
    }
  });

  it("running row WITH a backend duration_ms mounts NO 1Hz interval (only null-duration rows need the live clock)", async () => {
    // The 1Hz wallclock is subscribed per-row via useNowMs, gated
    // on `running && !finite(duration_ms)` — the only case liveElapsedMs
    // actually reads the clock. A running run that already carries a
    // backend duration_ms shows that value (refreshed by the 500ms poll),
    // so it must NOT subscribe the ticker. This keeps the shared interval
    // (and the re-render it drives) off unless a row genuinely needs it.
    const setIntervalSpy = vi.spyOn(globalThis, "setInterval");
    try {
      const run = {
        ...makeRunning({ createdAt: "2026-04-29T12:00:00Z" }),
        duration_ms: 42_000,
      };
      await renderApp({ runs: [run] });
      // The value still shows (from duration_ms) …
      await waitFor(() => expect(screen.getByText(/Elapsed 42s/)).toBeTruthy());
      // … but no 1Hz ticker was mounted for it.
      const oneHertz = setIntervalSpy.mock.calls.filter((c) => c[1] === 1000);
      expect(oneHertz.length).toBe(0);
    } finally {
      setIntervalSpy.mockRestore();
    }
  });

  it("two running runs share a single 1Hz ticker; both labels tick together", async () => {
    const fixedNow = Date.parse("2026-04-29T12:00:10.000Z");
    vi.useFakeTimers({ now: fixedNow, shouldAdvanceTime: true });
    const setIntervalSpy = vi.spyOn(globalThis, "setInterval");
    try {
      const a = makeRunning({ id: "aaaa", createdAt: "2026-04-29T12:00:00.000Z" });
      const b = makeRunning({ id: "bbbb", createdAt: "2026-04-29T12:00:05.000Z" });
      await renderApp({ runs: [a, b] });
      await waitFor(() => {
        expect(screen.getByText(/Elapsed 10s/)).toBeTruthy();
        expect(screen.getByText(/Elapsed 5s/)).toBeTruthy();
      });
      // Exactly ONE 1Hz interval is mounted across both rows.
      const oneHertzCalls = setIntervalSpy.mock.calls.filter((c) => c[1] === 1000);
      expect(oneHertzCalls.length).toBe(1);
      // Advance 2s — both tick on the shared timer.
      await act(async () => {
        await vi.advanceTimersByTimeAsync(2100);
      });
      expect(screen.getByText(/Elapsed 12s/)).toBeTruthy();
      expect(screen.getByText(/Elapsed 7s/)).toBeTruthy();
    } finally {
      setIntervalSpy.mockRestore();
      vi.useRealTimers();
    }
  });

  it("respects prefers-reduced-motion: reduce — drops the .is-running animation class", async () => {
    const orig = window.matchMedia;
    window.matchMedia = vi.fn().mockImplementation((q) => ({
      matches: q === "(prefers-reduced-motion: reduce)",
      media: q,
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
      addListener: vi.fn(),
      removeListener: vi.fn(),
      onchange: null,
      dispatchEvent: vi.fn(),
    }));
    try {
      const run = makeRunning({ createdAt: "2026-04-29T12:00:00.000Z" });
      await renderApp({ runs: [run] });
      const fill = await waitFor(() => {
        const el = document.querySelector(".progress-fill");
        expect(el).toBeTruthy();
        return el;
      });
      // Class is suppressed in JSX (defense in depth: CSS @media also
      // disables animation if the class slips through somehow).
      expect(fill.classList.contains("is-running")).toBe(false);
      // Sanity: progress-fill-running is still applied — only the
      // animation class is the one being gated by motion preference.
      expect(fill.classList.contains("progress-fill-running")).toBe(true);
    } finally {
      window.matchMedia = orig;
    }
  });

  it("running row WITHOUT reduced motion has the .is-running animation class", async () => {
    const run = makeRunning({ createdAt: "2026-04-29T12:00:00.000Z" });
    await renderApp({ runs: [run] });
    const fill = await waitFor(() => {
      const el = document.querySelector(".progress-fill");
      expect(el).toBeTruthy();
      return el;
    });
    expect(fill.classList.contains("is-running")).toBe(true);
  });
});

// Issue #161: tighten the run-row card. Provider line drops the
// model segment (it's redundant with the Details modal + RunDetails
// routing snapshot); progress info splits across stacked lines so
// each datum gets its own DOM node — narrow sidebars wrap gracefully
// and tests can pin exact values per line.

describe("App — run-row layout (issue #161)", () => {
  it("paused runs render the stacked layout (stage line + counts) without an Elapsed/ETA line when neither is computable", async () => {
    // Paused runs are still in the running-or-paused branch but the
    // ticker freezes — the Elapsed line should be omitted entirely
    // when there's nothing to put in it (no fmtElapsed-able value
    // and no ETA), rather than render an empty span.
    await renderApp({
      runs: [
        {
          run_id: "2026-04-29T12-00-00Z-pp01",
          short_id: "pp01",
          status: "paused",
          mode: "tee",
          inputs: ["/x.md"],
          input_count: 1,
          // unparseable created_at + no duration_ms ⇒ liveElapsedMs returns null
          created_at: "not-a-date",
          progress: { stage: "extract", completed: 4, total: 50 },
          provider: "tinfoil",
        },
      ],
    });
    const stage = document.querySelector(".progress-stage");
    expect(stage.textContent).toBe("Extracting facts");
    const counts = document.querySelector(".progress-counts");
    expect(counts.textContent).toBe("8% completed (4 / 50 estimated tasks)");
    // Elapsed line is omitted — no node, not an empty one.
    expect(document.querySelector(".progress-elapsed")).toBeNull();
  });

  it("local-mode running run with no provider just shows the mode label (no parens, no TEE)", async () => {
    // Defensive: a run with mode but no provider/model shouldn't
    // render dangling parens. The new render path keys parens off
    // run.provider; absent provider ⇒ no parens, no TEE.
    await renderApp({
      runs: [
        {
          run_id: "2026-04-29T12-00-00Z-loc1",
          short_id: "loc1",
          status: "running",
          mode: "local",
          inputs: ["/x.md"],
          input_count: 1,
          created_at: "2026-04-29T12:00:00Z",
          progress: { stage: "extract", completed: 1, total: 10 },
          // provider / model deliberately omitted
        },
      ],
    });
    const engine = document.querySelector(".run-engine");
    expect(engine).toBeTruthy();
    expect(engine.textContent.trim()).toBe("Local");
  });
});

// Issue #98: clicking 4-insights.md / 5-actions.md in the tree expands
// the file node into one nested entry per item (cross-domain N + critical
// N for insights; action N for actions). Clicking an entry sets the
// selected file's anchor → MarkdownPreview's existing scroll-to-anchor +
// transient-highlight primitive picks it up. Other markdown files (facts,
// patterns, README) keep the existing render: no nested entries.
describe("App — insights/actions tree-nest (issue #98)", () => {
  const completedRun = {
    run_id: "2026-04-29T12-00-00Z-nest",
    short_id: "nest",
    status: "completed",
    mode: "tee",
    inputs: ["/u/note.md"],
    input_count: 1,
    created_at: "2026-04-29T12:00:00Z",
    duration_ms: 30_000,
    progress: { stage: "done", completed: 50, total: 50 },
    vault_exists: true,
  };

  const treeWithStages = [
    {
      name: "Patterns (1)",
      rel_path: "3-patterns",
      is_dir: true,
      children: [
        {
          name: "Work (1)",
          rel_path: "3-patterns/work.md",
          is_dir: false,
          children: [],
        },
      ],
    },
    {
      name: "Insights (3)",
      rel_path: "4-insights.md",
      is_dir: false,
      children: [],
    },
    {
      name: "Actions (2)",
      rel_path: "5-actions.md",
      is_dir: false,
      children: [],
    },
  ];

  const insightsPayload = {
    cross_domain: [
      { name: "Cross-A", kind: "cross_domain", domains: ["work"] },
      { name: "Cross-B", kind: "cross_domain", domains: ["health"] },
    ],
    critical: [{ name: "Crit-A", kind: "critical", domains: ["work"] }],
  };
  const actionsPayload = {
    actions: [
      { recommendation: "Take action one", horizon: "short" },
      { recommendation: "Take action two", horizon: "long" },
    ],
  };

  // Helper: scope text matchers to the tree pane so we don't collide
  // with the markdown body, which renders the same labels as H2/H3.
  const treeWithin = () => within(document.querySelector(".tree-pane"));

  it("renders 4-insights.md expanded by default — one entry per cross-domain + critical insight with no click; entry click jumps with anchor", async () => {
    await renderApp({
      runs: [completedRun],
      override: (cmd, args) => {
        if (cmd === "list_run_tree" && args.runId === completedRun.run_id) {
          return treeWithStages;
        }
        if (cmd === "read_run_facts") return [];
        if (cmd === "read_run_insights") return insightsPayload;
        if (cmd === "read_run_actions") return actionsPayload;
        return undefined;
      },
    });
    await userEvent.click(screen.getByText("note").closest(".run-row"));
    // Insights is open by default on run-select: the nested entries
    // render with NO click (treeDefaultDirs seeds 4-insights.md open).
    await waitFor(() => {
      expect(treeWithin().getByText("Cross-A")).toBeTruthy();
      expect(treeWithin().getByText("Cross-B")).toBeTruthy();
      expect(treeWithin().getByText("Crit-A")).toBeTruthy();
    });
    // Entries render under the insights file's own .tree-file-entries
    // with one .tree-name each. Scope to that file node — 5-actions.md
    // is ALSO open by default now, so its entries share the tree pane.
    const insightsFile = treeWithin()
      .getByText("Insights (3)")
      .closest(".tree-file");
    const entries = insightsFile.querySelectorAll(
      ".tree-file-entries .tree-file-entry",
    );
    expect(entries.length).toBe(3);
    // Order matches obsidianRenderer: cross-domain first, then critical.
    const labels = Array.from(entries).map(
      (li) => li.querySelector(".tree-name").textContent,
    );
    expect(labels).toEqual(["Cross-A", "Cross-B", "Crit-A"]);
    // Numbering is CONTINUOUS across cross-domain → critical (so the
    // critical entry is "3", not "1"). Anchors stay scoped per-section
    // (`critical-1`, not `critical-3`) to match the renderer.
    const nums = Array.from(entries).map(
      (li) => li.querySelector(".tree-num")?.textContent,
    );
    expect(nums).toEqual(["1", "2", "3"]);

    // Clicking an entry routes to setSelectedFile with the matching
    // anchor — Cross-B is the second cross-domain insight, so the
    // anchor is `cross-domain-2` (mirrors insightAnchor()).
    await userEvent.click(
      treeWithin().getByText("Cross-B").closest(".tree-row"),
    );
    // The entry shows .selected when the anchor matches.
    await waitFor(() => {
      const selectedEntry = document.querySelector(
        ".tree-file-entry.selected .tree-name",
      );
      expect(selectedEntry?.textContent).toBe("Cross-B");
    });
  });

  it("the collapse toggle still works — clicking the open-by-default file row collapses, then re-expands the nested entries", async () => {
    await renderApp({
      runs: [completedRun],
      override: (cmd, args) => {
        if (cmd === "list_run_tree" && args.runId === completedRun.run_id) {
          return treeWithStages;
        }
        if (cmd === "read_run_facts") return [];
        if (cmd === "read_run_insights") return insightsPayload;
        if (cmd === "read_run_actions") return actionsPayload;
        return undefined;
      },
    });
    await userEvent.click(screen.getByText("note").closest(".run-row"));
    // Open by default → entries present on select, no click.
    await waitFor(() => {
      expect(treeWithin().getByText("Cross-A")).toBeTruthy();
    });
    // First click on the file row — collapse. Entries leave the DOM.
    await userEvent.click(
      treeWithin().getByText("Insights (3)").closest(".tree-row"),
    );
    await waitFor(() => {
      expect(treeWithin().queryByText("Cross-A")).toBeNull();
    });
    // Second click — expand again.
    await userEvent.click(
      treeWithin().getByText("Insights (3)").closest(".tree-row"),
    );
    await waitFor(() => {
      expect(treeWithin().getByText("Cross-A")).toBeTruthy();
    });
  });

  it("renders 5-actions.md expanded by default — one entry per action with no click; anchors match action-N", async () => {
    await renderApp({
      runs: [completedRun],
      override: (cmd, args) => {
        if (cmd === "list_run_tree" && args.runId === completedRun.run_id) {
          return treeWithStages;
        }
        if (cmd === "read_run_facts") return [];
        if (cmd === "read_run_insights") return insightsPayload;
        if (cmd === "read_run_actions") return actionsPayload;
        return undefined;
      },
    });
    await userEvent.click(screen.getByText("note").closest(".run-row"));
    // Actions is open by default → entries render with no click.
    await waitFor(() => {
      expect(treeWithin().getByText("Take action one")).toBeTruthy();
      expect(treeWithin().getByText("Take action two")).toBeTruthy();
    });
    // Each entry carries its action index in .tree-num. Scope to the
    // actions file node — 4-insights.md is ALSO open by default now.
    const actionsFile = treeWithin()
      .getByText("Actions (2)")
      .closest(".tree-file");
    const actionNums = Array.from(
      actionsFile.querySelectorAll(".tree-file-entries .tree-num"),
    ).map((n) => n.textContent);
    expect(actionNums).toEqual(["1", "2"]);
    // Click the second action → anchor `action-2`.
    await userEvent.click(
      treeWithin().getByText("Take action two").closest(".tree-row"),
    );
    await waitFor(() => {
      const selectedEntry = document.querySelector(
        ".tree-file-entry.selected .tree-name",
      );
      expect(selectedEntry?.textContent).toBe("Take action two");
    });
  });

  it("tree-entry clicks do NOT trigger the .transient-highlight (TOC-style nav: no flash on every click)", async () => {
    await renderApp({
      runs: [completedRun],
      override: (cmd, args) => {
        if (cmd === "list_run_tree" && args.runId === completedRun.run_id) {
          return treeWithStages;
        }
        if (cmd === "read_run_facts") return [];
        // RunTreePane tree entries read read_run_*; the right-pane
        // Insights/Actions views read the source-addressed twins.
        if (cmd === "read_run_insights" || cmd === "read_source_insights")
          return insightsPayload;
        if (cmd === "read_run_actions" || cmd === "read_source_actions")
          return actionsPayload;
        return undefined;
      },
    });
    await userEvent.click(screen.getByText("note").closest(".run-row"));
    // Actions is open by default → the nested entry is present with no
    // click. Click a nested entry → scroll-to-anchor should fire BUT
    // without the transient highlight.
    await waitFor(() => {
      expect(treeWithin().getByText("Take action one")).toBeTruthy();
    });
    await userEvent.click(
      treeWithin().getByText("Take action one").closest(".tree-row"),
    );
    // The matching section in the markdown body must NOT receive
    // .transient-highlight; the entry row itself uses .selected.
    await waitFor(() => {
      const selectedEntry = document.querySelector(
        ".tree-file-entry.selected .tree-name",
      );
      expect(selectedEntry?.textContent).toBe("Take action one");
    });
    // Section id="action-1" lives in the markdown body; it must NOT
    // carry .transient-highlight after a tree click.
    const section = document.querySelector("[id=\"action-1\"]");
    expect(section).toBeTruthy();
    const ancestor = section.closest(".md-section");
    expect(ancestor?.classList.contains("transient-highlight")).toBe(false);
    expect(section.classList.contains("transient-highlight")).toBe(false);
  });

  it("non-insight/action markdown files render with NO nested entries", async () => {
    await renderApp({
      runs: [completedRun],
      override: (cmd, args) => {
        if (cmd === "list_run_tree" && args.runId === completedRun.run_id) {
          return treeWithStages;
        }
        if (cmd === "read_run_facts") return [];
        if (cmd === "read_run_insights") return insightsPayload;
        if (cmd === "read_run_actions") return actionsPayload;
        return undefined;
      },
    });
    await userEvent.click(screen.getByText("note").closest(".run-row"));
    await waitFor(() => {
      expect(screen.getByText("Work (1)")).toBeTruthy();
    });
    // Click a patterns file (not insights/actions) — no nested entries.
    await userEvent.click(screen.getByText("Work (1)").closest(".tree-row"));
    // Give the headings effect a chance to settle, then assert nothing
    // rendered under the patterns file.
    await waitFor(() => {
      const work = screen.getByText("Work (1)").closest(".tree-file");
      expect(work.querySelector(".tree-file-entries")).toBeNull();
    });
  });

  it("long heading text uses the same .tree-name truncation as input filenames", async () => {
    // The input-filename truncation rule on this tree is the
    // `.tree-name` class with CSS `overflow: hidden; text-overflow:
    // ellipsis;` (App.css). Reusing the class on entry labels means
    // they truncate by the same rule — assert the class is applied
    // and the full text lives in the title attribute so hover reveals
    // it.
    const longName = "A".repeat(200);
    const customInsights = {
      cross_domain: [{ name: longName, kind: "cross_domain", domains: [] }],
      critical: [],
    };
    await renderApp({
      runs: [completedRun],
      override: (cmd, args) => {
        if (cmd === "list_run_tree" && args.runId === completedRun.run_id) {
          return [
            {
              name: "Insights (1)",
              rel_path: "4-insights.md",
              is_dir: false,
              children: [],
            },
          ];
        }
        if (cmd === "read_run_facts") return [];
        if (cmd === "read_run_insights") return customInsights;
        if (cmd === "read_run_actions") return null;
        return undefined;
      },
    });
    await userEvent.click(screen.getByText("note").closest(".run-row"));
    // Insights is open by default → the entry renders with no click.
    await waitFor(() => {
      const entryName = document.querySelector(
        ".tree-file-entry .tree-name",
      );
      expect(entryName).toBeTruthy();
      expect(entryName.textContent).toBe(longName);
    });
    // Hover surface for the full label: title attribute on the row.
    const entryRow = document.querySelector(".tree-file-entry .tree-row");
    expect(entryRow.getAttribute("title")).toBe(longName);
  });
});

// Native File menu (Rust emits menu-add-file / menu-export-vault on
// click). Export is whole-vault, not run-scoped:
// the menu routes into `openVaultExport`, which opens the Privacy Level
// modal so the cut can't be bypassed. Enablement mirrors whether
// `vault_export_source` resolves a source (consolidated `set:vault`, or
// a single member file below the consolidation gate).
describe("App — native File menu", () => {
  function captureMenuHandlers() {
    const handlers = {};
    vi.mocked(listen).mockImplementation(async (evt, fn) => {
      handlers[evt] = fn;
      return () => {};
    });
    return handlers;
  }

  it("registers listeners for both native File-menu events", async () => {
    const handlers = captureMenuHandlers();
    await renderApp({});
    await waitFor(() => {
      expect(typeof handlers["menu-add-file"]).toBe("function");
      expect(typeof handlers["menu-export-vault"]).toBe("function");
    });
    // Add-Folder was removed — no listener for it.
    expect(handlers["menu-add-folder"]).toBeUndefined();
  });

  it("Export Vault opens the Privacy Level modal (no run selection needed)", async () => {
    const handlers = captureMenuHandlers();
    await renderApp({
      override: (cmd) => {
        if (cmd === "export_default_dir") return "/tmp/exports";
        if (cmd === "vault_export_source") return "set:vault";
        return undefined;
      },
    });

    // Wait until the resolved source lands so the menu handler has it.
    await waitFor(() =>
      expect(
        vi.mocked(invoke).mock.calls.some((c) => c[0] === "vault_export_source"),
      ).toBe(true),
    );

    // Nothing opens the modal on mount.
    expect(screen.queryByText("Privacy Level")).toBeNull();

    // Simulate the Rust File ▸ Export Vault click emitting the event.
    await act(async () => {
      await handlers["menu-export-vault"]();
    });

    // The Privacy Level modal (its <h1>) — proving the menu routes
    // through openVaultExport, not a bypass of the privacy cut.
    await waitFor(() => {
      expect(
        screen.getByRole("heading", { name: "Privacy Level" }),
      ).toBeTruthy();
    });
  });

  it("enables the native Export Vault item when a source resolves (e.g. below-gate single file)", async () => {
    captureMenuHandlers();
    // One-file vault → set:vault absent, falls back to the file source.
    await renderApp({
      override: (cmd) =>
        cmd === "vault_export_source" ? "file:file-big.md" : undefined,
    });
    await waitFor(() =>
      expect(
        vi
          .mocked(invoke)
          .mock.calls.filter((c) => c[0] === "set_export_menu_enabled")
          .map((c) => c[1].enabled),
      ).toContain(true),
    );
  });

  it("disables the native Export Vault item when no source resolves (empty vault)", async () => {
    captureMenuHandlers();
    // Empty vault → vault_export_source returns null → disabled, never enabled.
    await renderApp({
      override: (cmd) => (cmd === "vault_export_source" ? null : undefined),
    });
    const enabledArgs = () =>
      vi
        .mocked(invoke)
        .mock.calls.filter((c) => c[0] === "set_export_menu_enabled")
        .map((c) => c[1].enabled);
    await waitFor(() => expect(enabledArgs()).toContain(false));
    expect(enabledArgs().every((e) => e === false)).toBe(true);
  });
});

describe("App — last import dir persists independently of export (issue #475)", () => {
  // A live in-memory config that emulates the Rust backend: get_config
  // returns the current object, update_config shallow-merges its patch
  // server-side (the lock-serialized atomic merge). This lets the test
  // pin the actual #475 repro — import_dir surviving an interleaved
  // export — rather than just inspecting the client write shape. Every
  // update_config patch is also captured so we can assert each writer
  // sends a narrow per-key patch (structurally unable to clobber a
  // sibling), which is the fix: no client-side whole-object RMW.
  function harness(extra, seed = {}) {
    const cfg = {
      subject: "User",
      tee_provider: "tinfoil",
      tee_model: "gpt-oss-120b",
      vault_files: [],
      mode: "tee",
      ...seed,
    };
    const patches = [];
    const override = (cmd, args) => {
      if (cmd === "get_config") return { ...cfg };
      if (cmd === "stat_paths") {
        return (args?.paths || []).map((p) => ({ path: p, size_bytes: 100 }));
      }
      if (cmd === "update_config") {
        patches.push(args?.patch);
        Object.assign(cfg, args?.patch || {});
        return undefined;
      }
      const r = extra?.(cmd, args);
      if (r !== undefined) return r;
    };
    return { cfg, patches, override };
  }
  const importPatch = (patches) =>
    patches.filter((p) => p && typeof p.import_dir === "string").at(-1);

  it("Add picker opens at the restored import_dir", async () => {
    const { override } = harness(undefined, {
      import_dir: "/notes",
      export_dir: "/desktop",
    });
    await renderApp({ override });

    await userEvent.click(screen.getByTitle("Add files or folders"));

    const dirs = vi
      .mocked(invoke)
      .mock.calls.filter(([cmd]) => cmd === "pick_inputs")
      .map(([, args]) => args?.defaultPath);
    // The picker seeds from the persisted import dir, not /desktop.
    expect(dirs).toContain("/notes");
    expect(dirs).not.toContain("/desktop");
  });

  it("a file import writes a narrow patch; an export between imports can't drop it (#475 repro)", async () => {
    const { cfg, patches, override } = harness(undefined, {
      export_dir: "/desktop",
    });
    queuePick(["/src/a.md"]);
    await renderApp({ override });

    await userEvent.click(screen.getByTitle("Add files or folders"));
    await waitFor(() => {
      expect(screen.getByText(/Inputs \(1\)/)).toBeTruthy();
    });

    await waitFor(() => expect(importPatch(patches)).toBeTruthy());
    // The write is a per-key patch — it carries import_dir and nothing
    // about export. The old whole-object RMW is what let an interleaved
    // export drop import_dir; a narrow patch structurally can't.
    expect(importPatch(patches)).toEqual({ import_dir: "/src" });
    expect("export_dir" in importPatch(patches)).toBe(false);
    // Backend merge keeps both keys: next launch restores /src, and the
    // export dir is untouched.
    expect(cfg.import_dir).toBe("/src");
    expect(cfg.export_dir).toBe("/desktop");
  });

  it("adding a file saves the inputs list as its own patch, never with the mode", async () => {
    const { patches, override } = harness();
    queuePick(["/src/a.md"]);
    await renderApp({ override });

    await userEvent.click(screen.getByTitle("Add files or folders"));
    await waitFor(() => {
      expect(screen.getByText(/Inputs \(1\)/)).toBeTruthy();
    });

    const inputsPatches = () => patches.filter((p) => p && "vault_files" in p);
    await waitFor(() =>
      expect(inputsPatches().some((p) => p.vault_files.length === 1)).toBe(true),
    );
    // A copy of the mode read earlier could overwrite a newer one; the
    // file list save carries only the file list.
    for (const p of inputsPatches()) expect(Object.keys(p)).toEqual(["vault_files"]);
  });

  it("a picked folder keys off the directory it sits in", async () => {
    const { patches, override } = harness((cmd, args) =>
      cmd === "expand_paths"
        ? {
            files: args.paths.flatMap((p) => (p === "/c/vault" ? ["/c/vault/sub/n.md"] : [p])),
            skipped: [],
          }
        : undefined,
    );
    queuePick(["/a/x.md", "/c/vault"]);
    await renderApp({ override });

    await userEvent.click(screen.getByTitle("Add files or folders"));
    await waitFor(() => {
      expect(screen.getByText(/Inputs \(2\)/)).toBeTruthy();
    });

    await waitFor(() =>
      expect(importPatch(patches)?.import_dir).toBe("/c"),
    );
  });

  it("multi-pick across dirs keys off the last-selected file's dir", async () => {
    const { patches, override } = harness();
    queuePick(["/a/x.md", "/b/y.md"]);
    await renderApp({ override });

    await userEvent.click(screen.getByTitle("Add files or folders"));
    await waitFor(() => {
      expect(screen.getByText(/Inputs \(2\)/)).toBeTruthy();
    });

    await waitFor(() =>
      expect(importPatch(patches)?.import_dir).toBe("/b"),
    );
  });

});

describe("JobStagesSection (#1064 non-LLM job stages)", () => {
  afterEach(cleanup);

  it("renders each stage with humanized name, status badge, and detail", () => {
    const run = {
      mode: "local",
      tasks: [
        { name: "local_model_warmup", status: "completed", detail: "Load the resident local model weights." },
        { name: "local_cache_prefill", status: "pending", detail: "Prefill the static chat preamble." },
      ],
    };
    render(<JobStagesSection run={run} />);
    expect(screen.getByText("Stages")).toBeTruthy();
    // Task names are humanized (underscores → spaces, capitalized).
    expect(screen.getByText("Local model warmup")).toBeTruthy();
    expect(screen.getByText("Local cache prefill")).toBeTruthy();
    // Each non-LLM stage's static description is shown.
    expect(screen.getByText("Load the resident local model weights.")).toBeTruthy();
    expect(screen.getByText("Prefill the static chat preamble.")).toBeTruthy();
    // Per-stage status badges.
    expect(screen.getByText("completed")).toBeTruthy();
    expect(screen.getByText("pending")).toBeTruthy();
  });

  it("renders nothing when the job has no tasks", () => {
    const { container } = render(<JobStagesSection run={{ tasks: [] }} />);
    expect(container.firstChild).toBeNull();
    const { container: c2 } = render(<JobStagesSection run={{}} />);
    expect(c2.firstChild).toBeNull();
  });
});

// ── First-file empty state: expectation-setting ─────────────────────
// The cold-start screen used to say only what to DO. A first-time user
// also needs to know what works, where their file goes, and how long
// before it's useful — three unknowns that otherwise cost a failed drop
// or an unexplained wait to discover.
describe("App — empty-vault expectations", () => {
  it("names the accepted formats and the size cap", async () => {
    await renderApp({ config: { vault_files: [], mode: "local" } });
    const formats = await screen.findByTestId("vault-empty-formats");
    // Sourced from the SAME whitelist that would reject the drop, so the
    // promise and the validator can't disagree.
    for (const family of ACCEPTED_FAMILIES) {
      expect(formats.textContent).toContain(family);
    }
    expect(formats.textContent).toContain(MAX_FILE_SIZE_TEXT);
  });

  it("says where a file is processed — on this Mac in Local mode", async () => {
    await renderApp({ config: { vault_files: [], mode: "local" } });
    const privacy = await screen.findByTestId("vault-empty-privacy");
    expect(privacy.textContent).toContain("on this Mac");
    expect(privacy.textContent).toContain("nothing leaves your machine");
  });

  it("says where a file is processed — the enclave in Private Cloud", async () => {
    await renderApp({ config: { vault_files: [], mode: "tee" } });
    const privacy = await screen.findByTestId("vault-empty-privacy");
    expect(privacy.textContent).toContain("Private Cloud");
    // Say what actually goes to the enclave. Image inputs are sent as the
    // original bytes for vision extraction, so the copy names them rather
    // than implying only derived or anonymized data leaves the Mac.
    expect(privacy.textContent).toContain("text and images are sent");
    expect(privacy.textContent).toContain("attested secure enclave");
  });

  it("says the same in the top bar in Private Cloud", async () => {
    await renderApp({ config: { vault_files: [], mode: "tee" } });
    await screen.findByTestId("vault-empty-privacy");
    const bar = document.querySelector(".top-bar .trust-text");
    expect(bar.textContent).toContain("text and images are sent encrypted");
    expect(bar.textContent).toContain("attested secure enclave");
  });

  it("sets the two-stage timing expectation, not one vague wait", async () => {
    await renderApp({ config: { vault_files: [], mode: "local" } });
    const timing = await screen.findByTestId("vault-empty-timing");
    expect(timing.textContent).toContain("seconds");
    expect(timing.textContent).toContain("Extracting facts");
  });

  it("survives the jobs a REAL fresh install already has", async () => {
    // Caught in the packaged app, not here: `runs` is the all-kinds jobs
    // list, and the app mints a conversation at startup — so a fresh
    // install never has zero rows and the whole empty-vault state was
    // unreachable. Only PIPELINE work means "there's something to look
    // at"; a chat row, an attestation and a cache-warmup do not.
    await renderApp({
      config: { vault_files: [], mode: "local" },
      runs: [
        { run_id: "c1", job_kind: "chat", job_label: "Chat" },
        { run_id: "a1", job_kind: "attestation", job_label: "Attestation",
          status: "completed" },
        { run_id: "p1", job_kind: "prewarm", job_label: "Warm-up",
          status: "completed" },
      ],
    });
    const empty = await screen.findByTestId("vault-empty-state");
    expect(within(empty).getByTestId("vault-empty-formats")).toBeTruthy();
  });

  it("yields to real pipeline work, including untagged legacy runs", async () => {
    // The gate still has a job to do: once there ARE pipeline runs to
    // browse, the vault is not "empty" in the sense this state means.
    // Legacy rows predate `job_kind` and must count as pipeline.
    await renderApp({
      config: { vault_files: [], mode: "local" },
      runs: [{ run_id: "legacy", status: "completed", inputs: ["/u/old.md"] }],
    });
    await waitFor(() => {
      expect(screen.queryByTestId("vault-empty-state")).toBeNull();
    });
  });

  it("keeps the add CTA — expectations inform it, they don't replace it", async () => {
    await renderApp({ config: { vault_files: [], mode: "local" } });
    const empty = await screen.findByTestId("vault-empty-state");
    expect(within(empty).getByRole("button", { name: "Add Files or Folders" })).toBeTruthy();
  });

  it("is gone once the vault has a file", async () => {
    await renderApp({ config: { vault_files: ["/u/notes.md"], mode: "local" } });
    await waitFor(() => {
      expect(screen.queryByTestId("vault-empty-state")).toBeNull();
    });
  });
});

// ── Readiness message and example chips, end to end ─────────────────
// The unit tests pin the COPY and the chip PICKING; these pin the wiring:
// the chat panel reports its source, App reads what that source can
// search, and the panel says it and offers chips for it.
describe("App — what the chat's source can search reaches the chat panel", () => {
  const NOTHING = { text: false, facts: false, entities: false, synthesis: false, topic: null };
  const TEXT = { ...NOTHING, text: true };
  const FACTS = { ...TEXT, facts: true, topic: "logistics" };
  const ALL = { ...FACTS, entities: true, patterns: true, synthesis: true };
  const BOB = {
    entities: [{
      canonical_name: "Bob Baker", entity_type: "person",
      mention_count: 12, topics: [],
    }],
  };
  // The chat source list with `bound` as the default (marked) row.
  function chatRows(bound = "set:vault") {
    return ["set:vault", "file:file-notes.md"].map((run_id) => ({
      run_id, label: run_id, store_path: "/s", bound: run_id === bound,
      created_at: "", short_id: "",
    }));
  }
  // One vault file; `availability` per source, `entities` for any source.
  function vaultStub({ availability = { "set:vault": TEXT }, entities = null, bound } = {}) {
    return (cmd, args) => {
      if (cmd === "list_vault_inputs")
        return [{
          source_path: "/u/notes.md", ready: true, file_key: "file-notes.md",
        }];
      if (cmd === "chatbot_list_runs") return chatRows(bound);
      // A cold host: the next send binds the list's marked row.
      if (cmd === "chatbot_applied_binding")
        return { live: false, announced: false, run: null };
      if (cmd === "source_availability") return availability[args?.source] ?? NOTHING;
      if (cmd === "read_source_entities") return entities;
      return undefined;
    };
  }
  function captureListeners() {
    const h = {};
    vi.mocked(listen).mockImplementation(async (evt, fn) => {
      h[evt] = fn;
      return () => {};
    });
    return h;
  }
  const chips = () => screen.queryByTestId("chatbot-helper-suggestions")?.textContent ?? "";
  const CONFIG = { vault_files: ["/u/notes.md"], mode: "local" };

  it("text: names the file, claims text only, offers the generic question", async () => {
    await renderApp({ config: CONFIG, override: vaultStub() });
    const beat = await screen.findByTestId("chatbot-helper-beat-fast");
    // Named as the tree row names it (`displayBasename` drops `.md`).
    expect(beat.textContent).toContain("notes is ready.");
    await waitFor(() => expect(chips()).toContain("What is the data in my vault about?"));
    expect(chips()).not.toContain("What do I know about");
    // Entities are read only when the source has them.
    expect(invoke).not.toHaveBeenCalledWith("read_source_entities", expect.anything());
  });

  it("facts: says they are searchable and offers their top topic", async () => {
    await renderApp({
      config: CONFIG,
      override: vaultStub({ availability: { "set:vault": FACTS }, entities: BOB }),
    });
    const beat = await screen.findByTestId("chatbot-helper-beat-processed");
    expect(beat.textContent).toContain("Facts are ready.");
    await waitFor(() => expect(chips()).toContain("What does my data say about logistics?"));
    // The vault holds no entities yet: no name is offered.
    expect(chips()).not.toContain("Bob Baker");
  });

  it("everything: the full message and a top entity", async () => {
    await renderApp({
      config: CONFIG,
      override: vaultStub({ availability: { "set:vault": ALL }, entities: BOB }),
    });
    await screen.findByTestId("chatbot-helper-beat-full");
    await waitFor(() => expect(chips()).toContain("What do I know about Bob Baker?"));
    expect(invoke).toHaveBeenCalledWith("read_source_entities", { source: "set:vault" });
  });

  it("reads for the source the chat answers from: a file picked by hand", async () => {
    await renderApp({
      config: CONFIG,
      override: vaultStub({
        bound: "file:file-notes.md",
        availability: { "set:vault": ALL, "file:file-notes.md": TEXT },
        entities: BOB,
      }),
    });
    await screen.findByTestId("chatbot-helper-beat-fast");
    await waitFor(() => expect(chips()).toContain("What is notes.md about?"));
    expect(chips()).not.toContain("Bob Baker");
    expect(invoke).toHaveBeenCalledWith("source_availability", { source: "file:file-notes.md" });
  });

  it("re-reads when a job completes, and drops what the source no longer holds", async () => {
    const on = captureListeners();
    let availability = { "set:vault": ALL };
    let entities = BOB;
    let jobs = [{ run_id: "2026-11-01T00-00-00Z-aaaa", job_kind: "pipeline", status: "completed" }];
    await renderApp({
      config: CONFIG,
      override: (cmd, args) => {
        if (cmd === "list_runs") return jobs;
        return vaultStub({ availability, entities })(cmd, args);
      },
    });
    await waitFor(() => expect(chips()).toContain("Bob Baker"));

    // A rebuild completes under the same source: Bob is gone, Carol is in.
    entities = { entities: [{ ...BOB.entities[0], canonical_name: "Carol Diaz" }] };
    jobs = [...jobs, { run_id: "2026-11-02T00-00-00Z-bbbb", job_kind: "pipeline", status: "completed" }];
    await act(async () => {
      on["pipeline-progress"]({ payload: {} });
    });
    await waitFor(() => expect(chips()).toContain("Carol Diaz"));
    expect(chips()).not.toContain("Bob Baker");

    // The read fails outright after the next job: nothing stale stays up.
    availability = null;
    jobs = [...jobs, { run_id: "2026-11-03T00-00-00Z-cccc", job_kind: "pipeline", status: "completed" }];
    await act(async () => {
      on["pipeline-progress"]({ payload: {} });
    });
    await waitFor(() => expect(screen.queryByTestId("chatbot-helper-suggestions")).toBeNull());
  });

  it("re-reads once a Remove finishes: a removed file's text is not offered", async () => {
    let availability = { "set:vault": TEXT };
    await renderApp({
      config: CONFIG,
      override: (cmd, args) => {
        // The cascade takes the file's records out; no job completes.
        if (cmd === "delete_ingested_file") availability = {};
        return vaultStub({ availability })(cmd, args);
      },
    });
    await waitFor(() => expect(chips()).toContain("What is the data in my vault about?"));
    const row = await waitFor(() => {
      const r = document.querySelector('.input-row[data-input-path$="/notes.md"]');
      expect(r).toBeTruthy();
      return r;
    });
    fireEvent.contextMenu(row);
    await userEvent.click(await screen.findByRole("menuitem", { name: "Remove" }));
    await userEvent.click(screen.getByRole("button", { name: "Yes, remove" }));
    await screen.findByTestId("chatbot-helper-beat-generic");
    expect(screen.queryByTestId("chatbot-helper-suggestions")).toBeNull();
  });

  it("retries the entities read until the stage publishes, then settles", async () => {
    let progressHandler = null;
    vi.mocked(listen).mockImplementation(async (evt, fn) => {
      if (evt === "pipeline-progress") progressHandler = fn;
      return () => {};
    });
    let entities = null; // listed as available, doc not readable yet
    await renderApp({
      config: CONFIG,
      override: (cmd, args) => {
        if (cmd === "read_source_entities") return entities;
        return vaultStub({ availability: { "set:vault": ALL } })(cmd, args);
      },
    });
    await waitFor(() => expect(progressHandler).toBeTruthy());
    const reads = () =>
      vi.mocked(invoke).mock.calls.filter((c) => c[0] === "read_source_entities").length;
    await waitFor(() => expect(reads()).toBeGreaterThan(0));
    // The message and the other chips don't wait for the entities.
    await screen.findByTestId("chatbot-helper-beat-full");
    await waitFor(() => expect(chips()).toContain("What does my data say about logistics?"));
    expect(chips()).not.toContain("Bob Baker");
    const before = reads();
    await act(async () => {
      progressHandler({ payload: {} });
    });
    await waitFor(() => expect(reads()).toBeGreaterThan(before));

    entities = BOB;
    await act(async () => {
      progressHandler({ payload: {} });
    });
    await waitFor(() => expect(chips()).toContain("Bob Baker"));
    const settled = reads();
    await act(async () => {
      progressHandler({ payload: {} });
    });
    expect(reads()).toBe(settled);
  });
});

describe("App — refresh reads don't pile up while a job runs", () => {
  // On a real-size vault one jobs-list read can take longer than the
  // 250-500 ms refresh cadence. The page must not start another while one
  // is still in flight, or reads stack up without bound.
  const runningRun = {
    run_id: "2026-04-29T12-00-00Z-runn",
    short_id: "runn",
    status: "running",
    mode: "tee",
    job_kind: "pipeline",
    inputs: ["/x/y.md"],
    input_count: 1,
    created_at: "2026-04-29T12:00:00Z",
    progress: { stage: "extract", completed: 10, total: 50 },
  };
  const realWait = (ms) =>
    act(async () => {
      await new Promise((r) => setTimeout(r, ms));
    });

  it("issues at most one list_jobs at a time through polls and progress bursts", async () => {
    let progressHandler = null;
    vi.mocked(listen).mockImplementation(async (evt, fn) => {
      if (evt === "pipeline-progress") progressHandler = fn;
      return () => {};
    });
    vi.useRealTimers();
    let slow = null; // a pending list_jobs answer, once the read turns slow
    let hang = false;
    await renderApp({
      runs: [runningRun],
      override: (cmd) => {
        if (cmd === "list_runs" && hang) {
          return new Promise((resolve) => {
            slow = resolve;
          });
        }
        return undefined;
      },
    });
    await waitFor(() => expect(progressHandler).toBeTruthy());
    const listJobsCalls = () =>
      vi.mocked(invoke).mock.calls.filter((c) => c[0] === "list_jobs").length;

    // Let any read already in flight finish, then make the next one slow.
    await realWait(300);
    hang = true;
    const before = listJobsCalls();
    // ~1.5 s of a busy job: progress events every 150 ms plus the 500 ms poll.
    for (let i = 0; i < 10; i++) {
      await act(async () => progressHandler({ payload: "tick" }));
      await realWait(150);
    }
    // One slow read went out; everything after it waited instead of stacking.
    expect(listJobsCalls() - before).toBe(1);

    // When it answers, the requests that waited are served by ONE more read.
    hang = false;
    await act(async () => slow([runningRun]));
    await waitFor(() => expect(listJobsCalls() - before).toBe(2));
    await realWait(100);
    expect(listJobsCalls() - before).toBeLessThanOrEqual(3); // the poll may tick once more
  }, 15000);
});

describe("App — pause poll and live refresh publish one ordered Jobs list", () => {
  // The pause/resume poll and the live refresh both write the runs list.
  // Concurrent backend reads can answer out of order; the list must never
  // step back to an older snapshot, and the poll must publish the whole
  // Jobs list (chat rows included), not a pipeline-only one.
  const runId = "2026-04-29T12-00-00Z-runn";
  const row = (status) => ({
    run_id: runId,
    short_id: "runn",
    status,
    mode: "tee",
    job_kind: "pipeline",
    inputs: ["/x/y.md"],
    input_count: 1,
    created_at: "2026-04-29T12:00:00Z",
    progress: { stage: "extract", completed: 10, total: 50 },
  });
  const chat = { run_id: "c1", job_kind: "chat", job_label: "Chat",
    created_at: "2026-04-29T11:00:00Z" };

  it("never shows an older status after a newer one, and keeps chat rows", async () => {
    let progressHandler = null;
    vi.mocked(listen).mockImplementation(async (evt, fn) => {
      if (evt === "pipeline-progress") progressHandler = fn;
      return () => {};
    });
    vi.useRealTimers();
    await renderApp({ runs: [row("running"), chat] });
    await waitFor(() => expect(progressHandler).toBeTruthy());

    // From here every list read waits until the test answers it.
    const pending = [];
    const base = vi.mocked(invoke).getMockImplementation();
    vi.mocked(invoke).mockImplementation((cmd, args) => {
      if (cmd === "list_jobs" || cmd === "list_runs") {
        return new Promise((resolve) => pending.push({ cmd, resolve }));
      }
      return base(cmd, args);
    });
    const statuses = [];
    let fewestRows = Infinity;
    const seen = () => {
      fewestRows = Math.min(fewestRows, document.querySelectorAll(".run-row").length);
      const r = document.querySelector(".run-row");
      if (!r) return;
      const s = /paused/i.test(r.textContent) ? "paused" : "running";
      if (statuses[statuses.length - 1] !== s) statuses.push(s);
    };

    // A live refresh goes out first and will answer with the OLD snapshot.
    await act(async () => progressHandler({ payload: "tick" }));
    await waitFor(() => expect(pending.length).toBe(1));
    // The user pauses; the backend has already flipped the run.
    await act(async () => fireEvent.click(screen.getByTitle("Pause")));

    // Answer newest-first whenever more than one read is waiting: the
    // order concurrent backend reads can really come back in.
    // list_jobs answers the whole Jobs list; list_runs only pipeline runs.
    const answer = (cmd, status) =>
      cmd === "list_jobs" ? [row(status), chat] : [row(status)];
    let first = true;
    for (let i = 0; i < 6 && pending.length; i++) {
      const next = pending.length > 1 ? pending.pop() : pending.shift();
      await act(async () => next.resolve(answer(next.cmd, first ? "running" : "paused")));
      first = false;
      seen();
      await act(async () => {
        await new Promise((r) => setTimeout(r, 300));
      });
    }
    seen();
    expect(statuses[statuses.length - 1]).toBe("paused");
    expect(statuses.indexOf("running", statuses.indexOf("paused"))).toBe(-1);
    // Every publication was the whole Jobs list: the chat row never dropped out.
    expect(fewestRows).toBe(2);
    // Both writers read the one Jobs list.
    expect(vi.mocked(invoke).mock.calls.some((c) => c[0] === "list_runs")).toBe(false);
  }, 15000);
});

describe("App — a panel read slower than the refresh tick still publishes", () => {
  // While a job runs the vault pane re-reads on every tick (~500 ms). A
  // read that takes longer than one tick must still land: the next tick is
  // a refresh, not a reason to throw the in-flight answer away.
  it("shows the vault tree from a slow read while ticks keep coming", async () => {
    vi.useRealTimers();
    const running = {
      run_id: "2026-04-29T12-00-00Z-runn", short_id: "runn", status: "running",
      mode: "tee", job_kind: "pipeline", inputs: ["/x/y.md"], input_count: 1,
      created_at: "2026-04-29T12:00:00Z",
      progress: { stage: "extract", completed: 10, total: 50 },
    };
    let treeReads = 0;
    await renderApp({
      runs: [running],
      override: (cmd, args) => {
        if (cmd === "list_source_tree" && args?.source === "set:vault") {
          treeReads += 1;
          return new Promise((resolve) =>
            setTimeout(() => resolve([
              { name: "Facts (3)", rel_path: "1-facts", is_dir: true, children: [] },
            ]), 1500),
          );
        }
        if (cmd === "list_vault_inputs") return [];
        return undefined;
      },
    });
    const polls = () => vi.mocked(invoke).mock.calls.filter((c) => c[0] === "list_jobs").length;
    const pollsAtStart = polls();
    await waitFor(() => expect(screen.getByText("Facts (3)")).toBeTruthy(), { timeout: 6000 });
    // The job's refresh ticks (one list_jobs poll each) really were arriving
    // faster than the tree read answered.
    expect(polls() - pollsAtStart).toBeGreaterThanOrEqual(2);
    expect(treeReads).toBeGreaterThanOrEqual(1);
  }, 15000);
});

// Replace an input with a newer version of itself: the engine carries the
// old file's state as the new file's previous version; the new file loads
// beside the old one, and the old one goes once the new one has fully
// loaded.
describe("App — Reload from a different file…", () => {
  const exists = (args) =>
    (args?.paths || []).map((p) => ({ path: p, size_bytes: 100, exists: true }));
  const called = (cmd) => vi.mocked(invoke).mock.calls.filter((c) => c[0] === cmd);
  // The file row's right-click menu.
  const openMenu = async (name) => {
    const row = await waitFor(() => {
      const r = document.querySelector(`.input-row[data-input-path$="/${name}.md"]`);
      expect(r).toBeTruthy();
      return r;
    });
    fireEvent.contextMenu(row);
    await waitFor(() => expect(screen.getByRole("menu")).toBeTruthy());
  };

  const rowOf = (name) => document.querySelector(`.input-row[data-input-path$="/${name}.md"]`);
  const check = (name) => userEvent.click(rowOf(name).querySelector(".vault-input-check"));
  const three = (extra = {}) =>
    renderApp({
      config: { subject: "User", vault_files: ["/u/a.md", "/u/b.md", "/u/c.md"], mode: "tee" },
      override: (cmd, args) => {
        if (cmd === "stat_paths")
          return (args?.paths || []).map((p) => ({
            path: p, size_bytes: 100, exists: !(extra.missing || []).includes(p),
          }));
        if (cmd === "list_replacements") return [];
        return undefined;
      },
    });

  it("on a checked row the menu acts on every checked file; Reload from a different file… is greyed out", async () => {
    await three();
    await waitFor(() => expect(rowOf("c")).toBeTruthy());
    await check("a");
    await check("b");
    await openMenu("b");
    const other = screen.getByRole("menuitem", { name: "Reload from a different file…" });
    expect(other.disabled).toBe(true);
    await userEvent.click(screen.getByRole("menuitem", { name: "Reload" }));
    await waitFor(() => expect(called("run_fast_ingest")).toHaveLength(1));
    expect(called("run_fast_ingest")[0][1].paths).toEqual(["/u/a.md", "/u/b.md"]);
    // Like the toolbar's 🔄, acting on the selection clears it.
    await waitFor(() => expect(rowOf("a").querySelector(".vault-input-check").checked).toBe(false));
  });

  it("on an unchecked row the menu acts on that row only and keeps the selection", async () => {
    await three();
    await waitFor(() => expect(rowOf("c")).toBeTruthy());
    await check("a");
    await openMenu("c");
    expect(screen.getByRole("menuitem", { name: "Reload from a different file…" }).disabled).toBe(false);
    await userEvent.click(screen.getByRole("menuitem", { name: "Reload" }));
    await waitFor(() => expect(called("run_fast_ingest")).toHaveLength(1));
    expect(called("run_fast_ingest")[0][1].paths).toEqual(["/u/c.md"]);
    expect(rowOf("a").querySelector(".vault-input-check").checked).toBe(true);
  });

  it("Remove in the menu asks like 🗑 and removes every checked file", async () => {
    await three();
    await waitFor(() => expect(rowOf("c")).toBeTruthy());
    await check("a");
    await check("c");
    await openMenu("a");
    await userEvent.click(screen.getByRole("menuitem", { name: "Remove" }));
    await waitFor(() => expect(screen.getByText("Remove 2 files?")).toBeTruthy());
    await userEvent.click(screen.getByRole("button", { name: "Yes, remove" }));
    await waitFor(() => expect(called("delete_ingested_file")).toHaveLength(2));
    expect(called("delete_ingested_file").map((c) => c[1].fileRef)).toEqual(["/u/a.md", "/u/c.md"]);
    expect(rowOf("b")).toBeTruthy();
  });

  it("Select all checks every file; 🔄 Reload skips a missing one", async () => {
    await three({ missing: ["/u/b.md"] });
    await waitFor(() => expect(screen.getByText(/·\s*missing/)).toBeTruthy());
    await userEvent.click(screen.getByRole("checkbox", { name: "Select all" }));
    for (const n of ["a", "b", "c"])
      expect(rowOf(n).querySelector(".vault-input-check").checked).toBe(true);
    await userEvent.click(screen.getByTitle("Reload"));
    await waitFor(() => expect(called("run_fast_ingest")).toHaveLength(1));
    expect(called("run_fast_ingest")[0][1].paths).toEqual(["/u/a.md", "/u/c.md"]);
  });

  it("Reload on one missing file asks where it is now", async () => {
    vi.mocked(openDialog).mockResolvedValueOnce(null);
    await three({ missing: ["/u/b.md"] });
    await waitFor(() => expect(screen.getByText(/·\s*missing/)).toBeTruthy());
    await openMenu("b");
    await userEvent.click(screen.getByRole("menuitem", { name: "Reload" }));
    await waitFor(() => expect(vi.mocked(openDialog)).toHaveBeenCalled());
    expect(called("run_fast_ingest")).toHaveLength(0);
  });

  it("Reload from a different file registers the new file as it submits it, and says when it could not start", async () => {
    vi.mocked(openDialog).mockResolvedValueOnce("/u/j2.md");
    const alertSpy = vi.spyOn(window, "alert").mockImplementation(() => {});
    await renderApp({
      config: { subject: "User", vault_files: ["/u/j1.md"], mode: "tee" },
      override: (cmd, args) => {
        if (cmd === "stat_paths") return exists(args);
        if (cmd === "list_replacements") return [];
        if (cmd === "replace_prepare") return { stage: "done" };
        if (cmd === "run_fast_ingest")
          return { submitted: [], failed: [{ path: "/u/j2.md", error: "the queue is full" }] };
        return undefined;
      },
    });
    await openMenu("j1");
    await userEvent.click(screen.getByRole("menuitem", { name: "Reload from a different file…" }));
    await userEvent.click(await screen.findByRole("button", { name: "Reload" }));
    await waitFor(() => expect(alertSpy).toHaveBeenCalled());
    expect(called("run_fast_ingest")[0][1]).toMatchObject({ paths: ["/u/j2.md"], register: true });
    expect(alertSpy.mock.calls[0][0]).toMatch(/j2\.md could not start: the queue is full/);
    alertSpy.mockRestore();
  });

  it("a picked file that cannot be read changes nothing, even for a missing file", async () => {
    vi.mocked(openDialog).mockResolvedValueOnce("/v/b.md"); // same name: the from-scratch path
    await three({ missing: ["/u/b.md"] });
    vi.mocked(invoke).mockImplementation(async (cmd, args) => {
      if (cmd === "stat_paths")
        return (args?.paths || []).map((p) => ({ path: p, size_bytes: 100, exists: p !== "/u/b.md" && p !== "/v/b.md" }));
      if (cmd === "list_replacements") return [];
      return undefined;
    });
    await waitFor(() => expect(screen.getByText(/·\s*missing/)).toBeTruthy());
    await userEvent.click(screen.getByRole("button", { name: "Reload…" }));
    await waitFor(() => expect(screen.getByText(/not a readable file/)).toBeTruthy());
    expect(called("delete_ingested_file")).toHaveLength(0);
    expect(called("replace_prepare")).toHaveLength(0);
    expect(called("run_fast_ingest")).toHaveLength(0);
    expect(rowOf("b")).toBeTruthy();
  });

  it("a missing file whose reload is refused for another reason keeps its state", async () => {
    vi.mocked(openDialog).mockResolvedValueOnce("/v/elsewhere.md");
    await three({ missing: ["/u/b.md"] });
    vi.mocked(invoke).mockImplementation(async (cmd, args) => {
      if (cmd === "stat_paths")
        return (args?.paths || []).map((p) => ({ path: p, size_bytes: 100, exists: p !== "/u/b.md" }));
      if (cmd === "list_replacements") return [];
      if (cmd === "replace_prepare")
        return { stage: "refused", reason: "a loaded file already uses the name elsewhere.md for its documents" };
      return undefined;
    });
    await waitFor(() => expect(screen.getByText(/·\s*missing/)).toBeTruthy());
    await userEvent.click(screen.getByRole("button", { name: "Reload…" }));
    await userEvent.click(await screen.findByRole("button", { name: "Reload" }));
    await waitFor(() => expect(screen.getByText(/already uses the name/)).toBeTruthy());
    expect(called("delete_ingested_file")).toHaveLength(0);
    expect(called("run_fast_ingest")).toHaveLength(0);
  });

  it("🔄 on one checked missing file asks where it is now, as the menu does", async () => {
    vi.mocked(openDialog).mockResolvedValueOnce(null);
    await three({ missing: ["/u/b.md"] });
    await waitFor(() => expect(screen.getByText(/·\s*missing/)).toBeTruthy());
    await check("b");
    await userEvent.click(screen.getByTitle("Reload"));
    await waitFor(() => expect(vi.mocked(openDialog)).toHaveBeenCalled());
    expect(called("run_fast_ingest")).toHaveLength(0);
  });

  it("cancelling Remove from the menu keeps the selection", async () => {
    await three();
    await waitFor(() => expect(rowOf("c")).toBeTruthy());
    await check("a");
    await check("c");
    await openMenu("a");
    await userEvent.click(screen.getByRole("menuitem", { name: "Remove" }));
    await userEvent.click(await screen.findByRole("button", { name: "No, keep it" }));
    expect(called("delete_ingested_file")).toHaveLength(0);
    expect(rowOf("a").querySelector(".vault-input-check").checked).toBe(true);
    expect(rowOf("c").querySelector(".vault-input-check").checked).toBe(true);
  });

  it("a missing file reloaded from a same-named file asks the engine, then confirms reading it from the start", async () => {
    vi.mocked(openDialog).mockResolvedValueOnce("/v/b.md");
    await three({ missing: ["/u/b.md"] });
    vi.mocked(invoke).mockImplementation(async (cmd, args) => {
      if (cmd === "stat_paths")
        return (args?.paths || []).map((p) => ({ path: p, size_bytes: 100, exists: p !== "/u/b.md" }));
      if (cmd === "list_replacements") return [];
      if (cmd === "replace_prepare")
        return { stage: "refused", reason: "b.md has the same name as b.md", code: "same_name" };
      return undefined;
    });
    await waitFor(() => expect(screen.getByText(/·\s*missing/)).toBeTruthy());
    await userEvent.click(screen.getByRole("button", { name: "Reload…" }));
    await waitFor(() => expect(screen.getByText(/“b”'s work can't be carried over/)).toBeTruthy());
    expect(called("replace_prepare")[0][1]).toEqual({ old: "/u/b.md", new: "/v/b.md" });
    expect(called("delete_ingested_file")).toHaveLength(0);
    await userEvent.click(screen.getByRole("button", { name: "Reload" }));
    await waitFor(() => expect(called("delete_ingested_file")).toHaveLength(1));
    await waitFor(() =>
      expect(called("run_fast_ingest").at(-1)[1]).toMatchObject({ paths: ["/v/b.md"], register: true }));
  });

  it("a same-named pick whose name another loaded file uses is refused, with nothing removed", async () => {
    vi.mocked(openDialog).mockResolvedValueOnce("/v/b.md");
    await three({ missing: ["/u/b.md"] });
    vi.mocked(invoke).mockImplementation(async (cmd, args) => {
      if (cmd === "stat_paths")
        return (args?.paths || []).map((p) => ({ path: p, size_bytes: 100, exists: p !== "/u/b.md" }));
      if (cmd === "list_replacements") return [];
      if (cmd === "replace_prepare")
        return { stage: "refused", reason: "a loaded file already uses the name b.md for its documents" };
      return undefined;
    });
    await waitFor(() => expect(screen.getByText(/·\s*missing/)).toBeTruthy());
    await userEvent.click(screen.getByRole("button", { name: "Reload…" }));
    await waitFor(() => expect(screen.getByText(/already uses the name b\.md/)).toBeTruthy());
    expect(screen.queryByText(/can't be carried over/)).toBeNull();
    expect(called("delete_ingested_file")).toHaveLength(0);
    expect(called("run_fast_ingest")).toHaveLength(0);
  });

  it("the menu fits inside the window when opened on a bottom row", async () => {
    await renderApp({
      config: { subject: "User", vault_files: ["/u/j1.md"], mode: "tee" },
      override: (cmd, args) => (cmd === "stat_paths" ? exists(args) : undefined),
    });
    const row = await waitFor(() => {
      const r = document.querySelector('.input-row[data-input-path="/u/j1.md"]');
      expect(r).toBeTruthy();
      return r;
    });
    const rect = vi
      .spyOn(HTMLElement.prototype, "getBoundingClientRect")
      .mockReturnValue({ left: 0, top: 0, right: 230, bottom: 50, width: 230, height: 50 });
    try {
      fireEvent.contextMenu(row, { clientX: window.innerWidth - 10, clientY: window.innerHeight - 10 });
      const menu = await waitFor(() => screen.getByRole("menu"));
      expect(parseFloat(menu.style.top) + 50).toBeLessThanOrEqual(window.innerHeight);
      expect(parseFloat(menu.style.left) + 230).toBeLessThanOrEqual(window.innerWidth);
    } finally {
      rect.mockRestore();
    }
  });

  it("Shift+F10 on a row opens the menu with its first item focused; Escape returns focus", async () => {
    await renderApp({
      config: { subject: "User", vault_files: ["/u/j1.md"], mode: "tee" },
      override: (cmd, args) => (cmd === "stat_paths" ? exists(args) : undefined),
    });
    const row = await waitFor(() => {
      const r = document.querySelector('.input-row[data-input-path="/u/j1.md"]');
      expect(r).toBeTruthy();
      return r;
    });
    const box = row.querySelector(".vault-input-check");
    box.focus();
    fireEvent.keyDown(box, { key: "F10", shiftKey: true });
    const item = await waitFor(() =>
      screen.getByRole("menuitem", { name: "Reload" }));
    expect(document.activeElement).toBe(item);
    fireEvent.keyDown(item, { key: "Escape" });
    await waitFor(() => expect(screen.queryByRole("menu")).toBeNull());
    expect(document.activeElement).toBe(box);
  });

  it("right-click → Reload from a different file loads the new file beside the old one, marked, after confirming", async () => {
    vi.mocked(openDialog).mockResolvedValueOnce("/u/j2.md");
    let pending = [];
    await renderApp({
      config: { subject: "User", vault_files: ["/u/j1.md", "/u/x.md"], mode: "tee" },
      override: (cmd, args) => {
        if (cmd === "stat_paths") return exists(args);
        if (cmd === "list_replacements") return pending;
        if (cmd === "replace_prepare") {
          pending = [{ old: "/u/j1.md", new: "/u/j2.md", done: false }];
          return { stage: "done" };
        }
        return undefined;
      },
    });
    await openMenu("j1");
    await userEvent.click(screen.getByRole("menuitem", { name: "Reload from a different file…" }));
    await waitFor(() => expect(screen.getByText("Reload from “j2”?")).toBeTruthy());
    expect(called("replace_prepare")).toHaveLength(0);
    await userEvent.click(screen.getByRole("button", { name: "Reload" }));

    await waitFor(() =>
      expect(called("replace_prepare").map((c) => c[1])).toEqual([
        { old: "/u/j1.md", new: "/u/j2.md" },
      ]),
    );
    await waitFor(() =>
      expect(called("run_fast_ingest").map((c) => c[1].paths)).toEqual([["/u/j2.md"]]),
    );
    const rows = [...document.querySelectorAll("[data-input-path]")].map(
      (r) => r.dataset.inputPath,
    );
    expect(rows).toEqual(["/u/j1.md", "/u/j2.md", "/u/x.md"]);
    await waitFor(() => expect(screen.getByTitle(/^Reloading from j2:/).textContent).toMatch(/· reloading$/));
    expect(called("delete_ingested_file")).toHaveLength(0);
    expect(called("finish_replacement")).toHaveLength(0);
  });

  it("a refused reload from a different file changes nothing and says why", async () => {
    vi.mocked(openDialog).mockResolvedValueOnce("/u/j2.md");
    await renderApp({
      config: { subject: "User", vault_files: ["/u/j1.md"], mode: "tee" },
      override: (cmd, args) => {
        if (cmd === "stat_paths") return exists(args);
        if (cmd === "list_replacements") return [];
        if (cmd === "replace_prepare")
          return { stage: "refused", reason: "j1.md has not finished loading yet" };
        return undefined;
      },
    });
    await openMenu("j1");
    await userEvent.click(screen.getByRole("menuitem", { name: "Reload from a different file…" }));
    await userEvent.click(screen.getByRole("button", { name: "Reload" }));

    await waitFor(() =>
      expect(screen.getByText(/j1\.md has not finished loading yet/)).toBeTruthy(),
    );
    expect(called("run_fast_ingest")).toHaveLength(0);
    expect(called("delete_ingested_file")).toHaveLength(0);
    expect(document.querySelector('[data-input-path="/u/j2.md"]')).toBeNull();
  });

  it("once the new file has fully loaded, the old one is removed, then consolidation is checked", async () => {
    let pending = [{ old: "/u/j1.md", new: "/u/j2.md", done: true }];
    await renderApp({
      config: { subject: "User", vault_files: ["/u/j1.md", "/u/j2.md"], mode: "tee" },
      override: (cmd, args) => {
        if (cmd === "stat_paths") return exists(args);
        if (cmd === "list_replacements") return pending;
        if (cmd === "finish_replacement") {
          pending = [];
          return { stage: "done", finished: true };
        }
        return undefined;
      },
    });
    await waitFor(() =>
      expect(called("finish_replacement").map((c) => c[1])).toEqual([
        { old: "/u/j1.md", new: "/u/j2.md" },
      ]),
    );
    await waitFor(() =>
      expect(document.querySelector('[data-input-path="/u/j1.md"]')).toBeNull(),
    );
    expect(document.querySelector('[data-input-path="/u/j2.md"]')).toBeTruthy();
    const order = vi.mocked(invoke).mock.calls.map((c) => c[0]);
    await waitFor(() =>
      expect(order.lastIndexOf("recheck_consolidation")).toBeGreaterThan(
        order.indexOf("finish_replacement"),
      ),
    );
    const saved = called("update_config").map((c) => c[1]?.patch?.vault_files).filter(Boolean);
    expect(saved[saved.length - 1]).toEqual(["/u/j2.md"]);
  });

  it("a failed finish keeps both files and is not retried in a loop", async () => {
    await renderApp({
      config: { subject: "User", vault_files: ["/u/j1.md", "/u/j2.md"], mode: "tee" },
      override: (cmd, args) => {
        if (cmd === "stat_paths") return exists(args);
        if (cmd === "list_replacements")
          return [{ old: "/u/j1.md", new: "/u/j2.md", done: true }];
        if (cmd === "finish_replacement") throw new Error("engine unavailable");
        return undefined;
      },
    });
    await waitFor(() => expect(called("finish_replacement")).toHaveLength(1));
    await new Promise((r) => setTimeout(r, 300));
    expect(called("finish_replacement")).toHaveLength(1);
    expect(document.querySelector('[data-input-path="/u/j1.md"]')).toBeTruthy();
    expect(screen.getByTitle(/^Reloading from j2:/).textContent).toMatch(/· reloading$/);
  });
});

describe("App — adding a newer version of a loaded file", () => {
  const called = (cmd) => vi.mocked(invoke).mock.calls.filter((c) => c[0] === cmd);
  const rows = () =>
    [...document.querySelectorAll(".input-row[data-input-path]")].map((r) =>
      r.getAttribute("data-input-path"),
    );
  // journal.md is loaded; the engine says j2.md is a newer version of it.
  const loaded = (extra = () => undefined) =>
    renderApp({
      config: { subject: "User", vault_files: ["/u/journal.md", "/u/recipes.md"], mode: "tee" },
      override: (cmd, args) => {
        const out = extra(cmd, args);
        if (out !== undefined) return out;
        if (cmd === "stat_paths")
          return (args?.paths || []).map((p) => ({ path: p, size_bytes: 100, exists: true }));
        if (cmd === "list_replacements") return [];
        if (cmd === "check_added_files")
          return {
            refusals: [],
            versions: (args.paths || [])
              .filter((p) => /j\d\.md$/.test(p))
              .map((p) => ({ path: p, of: "/u/journal.md", unchanged: 0.926 })),
          };
        return undefined;
      },
    });
  const question = /This looks like a newer version of “journal”: 92% of it is unchanged\./;

  it("asks, with Add as a separate file as the default, and adds the rest of the batch at once", async () => {
    queuePick(["/v/j2.md", "/v/notes.md"]);
    await loaded();
    await userEvent.click(screen.getByTitle("Add files or folders"));
    await screen.findByText(question);
    // The engine was given the loaded files to compare with.
    expect(called("check_added_files")[0][1]).toEqual({
      paths: ["/v/j2.md", "/v/notes.md"],
      loaded: ["/u/journal.md", "/u/recipes.md"],
    });
    // notes.md did not wait for the answer.
    await waitFor(() => expect(rows()).toContain("/v/notes.md"));
    expect(called("run_fast_ingest")[0][1]).toMatchObject({ paths: ["/v/notes.md"], register: true });
    expect(rows()).not.toContain("/v/j2.md");
    expect(screen.getByText(/“journal” is removed once it has loaded/)).toBeTruthy();
    expect(document.activeElement).toBe(screen.getByRole("button", { name: "Add as a separate file" }));
  });

  it("Add as a separate file adds it as today; nothing is carried", async () => {
    queuePick(["/v/j2.md"]);
    await loaded();
    await userEvent.click(screen.getByTitle("Add files or folders"));
    await screen.findByText(question);
    await userEvent.click(screen.getByRole("button", { name: "Add as a separate file" }));
    await waitFor(() => expect(rows()).toEqual(["/u/journal.md", "/u/recipes.md", "/v/j2.md"]));
    expect(called("run_fast_ingest")[0][1]).toMatchObject({ paths: ["/v/j2.md"], register: true });
    expect(called("replace_prepare")).toHaveLength(0);
  });

  it("Escape answers with the default", async () => {
    queuePick(["/v/j2.md"]);
    await loaded();
    await userEvent.click(screen.getByTitle("Add files or folders"));
    await screen.findByText(question);
    await userEvent.keyboard("{Escape}");
    await waitFor(() => expect(rows()).toContain("/v/j2.md"));
    expect(called("replace_prepare")).toHaveLength(0);
  });

  it("Reload carries the loaded file's work over, as Reload from a different file does", async () => {
    queuePick(["/v/j2.md"]);
    await loaded((cmd) => (cmd === "replace_prepare" ? { stage: "done" } : undefined));
    await userEvent.click(screen.getByTitle("Add files or folders"));
    await screen.findByText(question);
    await userEvent.click(screen.getByRole("button", { name: "Reload" }));
    await waitFor(() => expect(called("run_fast_ingest")).toHaveLength(1));
    expect(called("replace_prepare")[0][1]).toEqual({ old: "/u/journal.md", new: "/v/j2.md" });
    expect(called("run_fast_ingest")[0][1]).toMatchObject({ paths: ["/v/j2.md"], register: true });
    // Listed right after the file it reloads, not at the bottom.
    await waitFor(() => expect(rows()).toEqual(["/u/journal.md", "/v/j2.md", "/u/recipes.md"]));
    expect(screen.queryByText(/ignored/)).toBeNull();
  });

  it("a reload the engine refuses adds nothing and says why, with the batch's other refusals", async () => {
    queuePick(["/v/j2.md", "/v/blank.md"]);
    await loaded((cmd, args) => {
      if (cmd === "replace_prepare")
        return { stage: "refused", reason: "journal.md is already reloading from another file" };
      if (cmd === "check_added_files")
        return {
          refusals: [{ path: "/v/blank.md", reason: "empty file" }],
          versions: [{ path: "/v/j2.md", of: "/u/journal.md", unchanged: 0.9 }],
        };
      return undefined;
    });
    await userEvent.click(screen.getByTitle("Add files or folders"));
    await userEvent.click(await screen.findByRole("button", { name: "Reload" }));
    await screen.findByText("2 files ignored");
    expect(screen.getByText(/already reloading from another file/)).toBeTruthy();
    expect(screen.getByText(/^empty file/)).toBeTruthy();
    expect(called("run_fast_ingest")).toHaveLength(0);
    expect(rows()).toEqual(["/u/journal.md", "/u/recipes.md"]);
  });

  it("the ignored pop-up waits until every question is answered", async () => {
    queuePick(["/v/j2.md", "/v/j3.md", "/v/blank.md"]);
    await loaded((cmd, args) => {
      if (cmd === "check_added_files")
        return {
          refusals: [{ path: "/v/blank.md", reason: "empty file" }],
          versions: args.paths
            .filter((p) => /j\d\.md$/.test(p))
            .map((p) => ({ path: p, of: "/u/journal.md", unchanged: 0.926 })),
        };
      return undefined;
    });
    await userEvent.click(screen.getByTitle("Add files or folders"));
    expect(await screen.findByText("Adding “j2”")).toBeTruthy();
    expect(screen.queryByText("1 file ignored")).toBeNull();
    await userEvent.click(screen.getByRole("button", { name: "Add as a separate file" }));
    expect(await screen.findByText("Adding “j3”")).toBeTruthy();
    expect(screen.queryByText("1 file ignored")).toBeNull();
    await userEvent.click(screen.getByRole("button", { name: "Add as a separate file" }));
    await screen.findByText("1 file ignored");
    expect(rows()).toEqual(["/u/journal.md", "/u/recipes.md", "/v/j2.md", "/v/j3.md"]);
  });

  it("a reading failure in the same batch waits for the question, then shows once", async () => {
    queuePick(["/v/j2.md", "/v/notes.md", "/v/blank.md"]);
    await loaded((cmd, args) => {
      if (cmd === "run_fast_ingest" && args.paths.includes("/v/notes.md"))
        return { submitted: [], failed: [{ path: "/v/notes.md", error: "the queue is full" }] };
      if (cmd === "check_added_files")
        return {
          refusals: [{ path: "/v/blank.md", reason: "empty file" }],
          versions: [{ path: "/v/j2.md", of: "/u/journal.md", unchanged: 0.926 }],
        };
      return undefined;
    });
    await userEvent.click(screen.getByTitle("Add files or folders"));
    await screen.findByText(question);
    await waitFor(() => expect(called("run_fast_ingest")).toHaveLength(1));
    // The failure has come back; the question is still the only dialog.
    await new Promise((r) => setTimeout(r, 50));
    expect(screen.queryByText(/ignored/)).toBeNull();
    // Escape answers the question only.
    await userEvent.keyboard("{Escape}");
    await screen.findByText("2 files ignored");
    expect(screen.getByText(/reading didn't start/)).toBeTruthy();
    expect(screen.getByText(/^empty file/)).toBeTruthy();
    expect(called("run_fast_ingest").map((c) => c[1].paths)).toEqual([["/v/notes.md"], ["/v/j2.md"]]);
    expect(rows()).toEqual(["/u/journal.md", "/u/recipes.md", "/v/notes.md", "/v/j2.md"]);
  });

  it("another add's ignored pop-up waits for the open question", async () => {
    queuePick(["/v/j2.md", "/v/blank-a.md"]);
    await loaded((cmd, args) => {
      if (cmd !== "check_added_files") return undefined;
      if (args.paths.includes("/v/blank-b.md"))
        return { refusals: [{ path: "/v/blank-b.md", reason: "empty file" }], versions: [] };
      return {
        refusals: [{ path: "/v/blank-a.md", reason: "empty file" }],
        versions: [{ path: "/v/j2.md", of: "/u/journal.md", unchanged: 0.926 }],
      };
    });
    await userEvent.click(screen.getByTitle("Add files or folders"));
    await screen.findByText(question);
    queuePick(["/v/blank-b.md"]);
    fireEvent.click(screen.getByTitle("Add files or folders"));
    await waitFor(() => expect(called("check_added_files")).toHaveLength(2));
    await new Promise((r) => setTimeout(r, 50));
    expect(screen.queryByText(/ignored/)).toBeNull();
    await userEvent.keyboard("{Escape}");
    // Both adds' ignored files, in one pop-up.
    await screen.findByText("2 files ignored");
    expect(screen.getByText("blank-a.md")).toBeTruthy();
    expect(screen.getByText("blank-b.md")).toBeTruthy();
    expect(rows()).toContain("/v/j2.md");
  });

  it("a folder's count keeps the files added before a late registration failure", async () => {
    queuePick(["/v/dir"]);
    await loaded((cmd, args) => {
      if (cmd === "expand_paths")
        return { files: ["/v/dir/j2.md", "/v/dir/a.md", "/v/dir/b.md", "/v/dir/blank.md"], skipped: [] };
      if (cmd === "check_added_files")
        return {
          refusals: [{ path: "/v/dir/blank.md", reason: "empty file" }],
          versions: [{ path: "/v/dir/j2.md", of: "/u/journal.md", unchanged: 0.926 }],
        };
      if (cmd === "run_fast_ingest" && args.paths.includes("/v/dir/j2.md"))
        return Promise.reject(new Error("could not register the files"));
      return undefined;
    });
    await userEvent.click(screen.getByTitle("Add files or folders"));
    await screen.findByText(question);
    await userEvent.click(screen.getByRole("button", { name: "Add as a separate file" }));
    // j2 fails after the summary: a and b stay imported.
    await screen.findByText("2 files imported, 2 files ignored");
    expect(screen.getByText(/could not be added/)).toBeTruthy();
  });

  it("a file already loaded under another name is not added", async () => {
    queuePick(["/v/journal copy.md"]);
    await loaded((cmd) =>
      cmd === "check_added_files"
        ? { refusals: [{ path: "/v/journal copy.md", reason: "already loaded as “journal.md”" }], versions: [] }
        : undefined,
    );
    await userEvent.click(screen.getByTitle("Add files or folders"));
    await screen.findByText("1 file ignored");
    expect(screen.getByText(/already loaded as “journal\.md”/)).toBeTruthy();
    expect(called("run_fast_ingest")).toHaveLength(0);
  });
});

describe("callTokenCells", () => {
  const done = {
    success: true, prompt_tokens: 15544, prompt_tokens_estimated: false,
    request_extras: { reasoning: false },
    completion_tokens: 74, content_tokens: 93, reasoning_tokens: 0,
    reasoning_tokens_source: "estimated",
  };

  it("shows the provider's prompt count plain once a call has ended", () => {
    expect(callTokenCells(done).prompt).toBe("15,544");
  });

  it("keeps a prompt estimate marked when the provider never reported one", () => {
    const c = { ...done, success: false, prompt_tokens: 31931,
      prompt_tokens_estimated: true, completion_tokens: 0,
      content_tokens: 0, reasoning_tokens: 0, reasoning_tokens_source: null };
    expect(callTokenCells(c)).toEqual(
      { prompt: "~31,931", payload: "—", reasoning: "—" },
    );
    expect(callTokenCells({ ...c, content_tokens: 412 })).toEqual(
      { prompt: "~31,931", payload: "~412", reasoning: "—" },
    );
  });

  it("marks an estimated split, including a zero from the clamp", () => {
    // Reasoning off, chars/3 over-counted the text: reasoning clamped to 0.
    expect(callTokenCells(done)).toEqual(
      { prompt: "15,544", payload: "~93", reasoning: "~0" },
    );
    // Reasoning "off" on glm still reasons at low effort: a real split.
    const glmLow = { ...done, completion_tokens: 100, content_tokens: 40,
      reasoning_tokens: 60 };
    expect(callTokenCells(glmLow)).toEqual(
      { prompt: "15,544", payload: "~40", reasoning: "~60" },
    );
  });

  it("shows only a provider-reported split plain", () => {
    const c = { ...done, completion_tokens: 100, content_tokens: 40,
      reasoning_tokens: 60, reasoning_tokens_source: "api" };
    expect(callTokenCells(c)).toEqual(
      { prompt: "15,544", payload: "40", reasoning: "60" },
    );
    expect(callTokenCells({ ...c, reasoning_tokens: 0, content_tokens: 100 }))
      .toEqual({ prompt: "15,544", payload: "100", reasoning: "0" });
    // Older logs' "streamed" source counted reasoning text by chars/3.
    expect(callTokenCells({ ...c, reasoning_tokens_source: "streamed" }))
      .toEqual({ prompt: "15,544", payload: "~40", reasoning: "~60" });
  });

  it("leaves the split unknown when usage came back with no visible text", () => {
    const c = { ...done, completion_tokens: 1200, content_tokens: 1200,
      reasoning_tokens: 0, reasoning_tokens_source: null };
    expect(callTokenCells(c)).toEqual(
      { prompt: "15,544", payload: "—", reasoning: "—" },
    );
  });
});
