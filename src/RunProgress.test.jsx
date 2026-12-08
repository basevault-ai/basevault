import { describe, it, expect, vi, afterEach } from "vitest";
import { render, cleanup } from "@testing-library/react";
import { act } from "react";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { RunProgress } from "./App.jsx";

// The time remaining counts down from the tick that carried it. The engine
// only re-estimates when a call completes, so between ticks the label used
// to stand still: a 3 s estimate read "<5s remaining" for the 22 minutes a
// runaway extract call took.

const TICK = "2026-12-03T01:10:50Z";
const TICK_MS = Date.parse(TICK);

function run({ eta, status = "running", at = TICK }) {
  return {
    run_id: "2026-12-03T01-06-26Z-x3w3",
    status,
    mode: "tee",
    created_at: "2026-12-03T01:06:26Z",
    duration_ms: 264000,
    progress: {
      stage: "extract",
      completed: 27,
      total: 29,
      eta_seconds: eta,
      bar_position_at: at,
    },
  };
}

function etaText() {
  return document.querySelector(".progress-elapsed").textContent;
}

async function renderAt(nowMs, props) {
  vi.useFakeTimers({ now: nowMs, shouldAdvanceTime: true });
  render(<RunProgress run={run(props)} reducedMotion />);
}

afterEach(() => {
  cleanup();
  vi.useRealTimers();
});

describe("RunProgress time remaining", () => {
  it("counts down from the tick's own time", async () => {
    await renderAt(TICK_MS + 300_000, { eta: 600 });
    expect(etaText()).toMatch(/\(~5m remaining\)$/);
  });

  it("says the estimate has run out instead of '<5s remaining' long after it", async () => {
    await renderAt(TICK_MS + 20_000, { eta: 3 });
    expect(etaText()).toMatch(/\(taking longer than estimated\)$/);
    expect(etaText()).not.toMatch(/remaining/);
  });

  it("a tick with nothing left to price reads as past the estimate at once", async () => {
    await renderAt(TICK_MS, { eta: 0 });
    expect(etaText()).toMatch(/\(taking longer than estimated\)$/);
  });

  it("turns over while on screen when no new tick arrives", async () => {
    await renderAt(TICK_MS + 2_000, { eta: 10 });
    expect(etaText()).toMatch(/\(~10s remaining\)$/);
    await act(async () => {
      await vi.advanceTimersByTimeAsync(9_000);
    });
    expect(etaText()).toMatch(/\(taking longer than estimated\)$/);
  });

  it("a paused run keeps the estimate it paused with", async () => {
    await renderAt(TICK_MS + 3_600_000, { eta: 600, status: "paused" });
    expect(etaText()).toMatch(/\(~10m remaining\)$/);
  });

  it("without a tick time the estimate shows as sent", async () => {
    await renderAt(TICK_MS + 300_000, { eta: 600, at: null });
    expect(etaText()).toMatch(/\(~10m remaining\)$/);
  });
});

// The basics a user checks by eye, on every tick of three recorded synthetic
// folder drops replayed through the engine's tracker with the plan each run
// registered (python/engine/tests/test_progress_basics.py makes and checks
// these ticks). Each run's ticks arrive in order on one row, as in the app.
const BASICS_DIR = join(
  __dirname, "..", "python", "engine", "tests", "fixtures", "progress_basics",
);
const BASICS_RUNS = ["small_file_full", "journal_full", "consolidation"];

function tickRun(name, t) {
  return {
    run_id: `2026-12-05T09-38-35Z-${name}`,
    status: t.status,
    mode: "tee",
    created_at: "2026-12-05T09:38:35Z",
    duration_ms: 1000,
    progress: {
      stage: t.stage,
      completed: t.completed,
      total: t.total,
      eta_seconds: t.eta_seconds,
      bar_position_at: TICK,
    },
  };
}

describe("RunProgress basics on recorded ticks", () => {
  it.each(BASICS_RUNS)("%s: the chip and label read each tick as it arrives", (name) => {
    const ticks = JSON.parse(readFileSync(join(BASICS_DIR, `${name}.ticks.json`), "utf8"));
    vi.useFakeTimers({ now: TICK_MS, shouldAdvanceTime: true });
    const { rerender } = render(<RunProgress run={tickRun(name, ticks[0])} reducedMotion />);
    for (const t of ticks) {
      rerender(<RunProgress run={tickRun(name, t)} reducedMotion />);
      const counts = document.querySelector(".progress-counts").textContent;
      const pct = Number(counts.match(/^(\d+)% completed/)[1]);
      const fill = document.querySelector(".progress-fill").style.width;
      const where = `${name} tick ${t.completed}/${t.total} (${t.status})`;
      if (t.status === "completed") {
        expect(pct, where).toBe(100);
      } else {
        // The percent is the count shown, and 100 only once done.
        expect(pct, where).toBe(Math.min(99, Math.round((t.completed / t.total) * 100)));
        expect(counts, where).toContain(`(${t.completed} / ${t.total} estimated tasks`);
        // A tick that has just arrived with calls left shows a time remaining,
        // never that it is past its estimate.
        expect(etaText(), where).toMatch(/ remaining\)$/);
        expect(etaText(), where).not.toMatch(/taking longer than estimated/);
      }
      expect(fill, where).toBe(`${pct}%`);
    }
  });
});
