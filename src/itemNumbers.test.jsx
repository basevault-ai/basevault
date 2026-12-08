// The page's numbering against the shared fixture the engine is held to
// (python/engine/tests/test_item_numbers.py reads the same files and
// expected.json). Facts are read the way the app's reader reads them
// (src-tauri run_read, pinned to the same rows by its own test): lines
// split on "\n", blank and unparsable lines skipped.
import { describe, it, expect } from "vitest";
import { readFileSync, readdirSync } from "node:fs";
import { join } from "node:path";
import { factDisplayOrder, insightNumber } from "./RunViews.jsx";

const FIXTURE = join(__dirname, "..", "python", "engine", "tests", "fixtures", "item_numbers");
const STAGES = join(FIXTURE, "stages");
const EXPECTED = JSON.parse(readFileSync(join(FIXTURE, "expected.json"), "utf8"));

function readFacts(path) {
  const out = [];
  for (const line of readFileSync(path, "utf8").split("\n")) {
    if (!line.trim()) continue;
    try {
      out.push(JSON.parse(line));
    } catch {
      // the app's reader skips it too
    }
  }
  return out;
}

function jsonFiles(dir, ext) {
  return readdirSync(dir).filter((f) => f.endsWith(ext)).sort();
}

// The numbers as the pages show them. A repeated id keeps the first
// row's number: the page scrolls to the first row carrying it.
function pageNumbers() {
  const out = new Map();
  const put = (kind, topic, item, n) => {
    const id = item && item.id;
    if (typeof id !== "string" || !id) return;
    const key = JSON.stringify([kind, topic, id]);
    if (!out.has(key)) out.set(key, n);
  };
  const factsDir = join(STAGES, "03-extraction", "facts");
  for (const f of jsonFiles(factsDir, ".jsonl")) {
    const facts = readFacts(join(factsDir, f));
    factDisplayOrder(facts).forEach((i, pos) => put("fact", f.replace(/\.jsonl$/, ""), facts[i], pos + 1));
  }
  const patsDir = join(STAGES, "05-patterns", "patterns");
  for (const f of jsonFiles(patsDir, ".json")) {
    const pats = JSON.parse(readFileSync(join(patsDir, f), "utf8"));
    pats.forEach((p, idx) => put("pattern", f.replace(/\.json$/, ""), p, idx + 1));
  }
  const ins = JSON.parse(readFileSync(join(STAGES, "06-insights", "phase_1_marker.json"), "utf8"));
  const cross = ins.cross_domain || [];
  cross.forEach((x, idx) => put("insight", "", x, insightNumber("cross_domain", idx, cross.length)));
  (ins.critical || []).forEach((x, idx) => put("insight", "", x, insightNumber("critical", idx, cross.length)));
  const acts = JSON.parse(readFileSync(join(STAGES, "07-actions", "phase_1_marker.json"), "utf8"));
  (acts.actions || []).forEach((a, idx) => put("action", "", a, idx + 1));
  return [...out].map(([k, n]) => [...JSON.parse(k), n]);
}

const byKey = (a, b) => JSON.stringify(a).localeCompare(JSON.stringify(b));

describe("item numbers: the page and the engine agree on the shared fixture", () => {
  it("reads the facts files into the rows the app's reader yields", () => {
    const factsDir = join(STAGES, "03-extraction", "facts");
    const rows = {};
    for (const f of jsonFiles(factsDir, ".jsonl")) {
      rows[f.replace(/\.jsonl$/, "")] = readFacts(join(factsDir, f)).map((r) => r.id ?? null);
    }
    expect(rows).toEqual(EXPECTED.fact_rows);
  });

  it("numbers every item as expected.json does", () => {
    expect(pageNumbers().sort(byKey)).toEqual([...EXPECTED.numbers].sort(byKey));
  });
});
