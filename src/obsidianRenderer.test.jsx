/**
 * Golden-equivalence parity tests for obsidianRenderer.js.
 *
 * The fixtures under `python/engine/tests/fixtures/obsidian_renderer/<size>/`
 * pin the byte-for-byte output of the legacy Python `vault_exporter.py`
 * exporter — they were generated once at the cutover with
 * `dump_obsidian_fixtures.py` running both the Python exporter and the
 * JS renderer side-by-side, then committed when parity held. The
 * exporter has since been deleted; these committed goldens are now the
 * canonical regression tier — any drift in `exportRun`'s output trips
 * a diff.
 *
 * Three sizes mirror the issue's acceptance criteria: small (single
 * fact, no insights/actions), medium (multi-topic + entities +
 * cross-domain insight), large (Pepys-style with hundreds of facts +
 * hallucinated/broken refs + escape characters).
 */
import { describe, test, expect } from "vitest";
import { existsSync, readFileSync, readdirSync } from "node:fs";
import { join, relative } from "node:path";

import { exportRun, renderVaultFiles } from "./obsidianRenderer.js";

const REPO_ROOT = join(__dirname, "..");
const FIXTURE_DIR = join(
  REPO_ROOT, "python", "engine", "tests", "fixtures", "obsidian_renderer",
);

const FIXTURES = ["small", "medium", "large"];

function walk(dir) {
  const out = [];
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const p = join(dir, entry.name);
    if (entry.isDirectory()) {
      out.push(...walk(p));
    } else if (entry.isFile()) {
      out.push(p);
    }
  }
  return out;
}

function loadFixtureInputs(fixtureName) {
  const root = join(FIXTURE_DIR, fixtureName, "inputs");
  const facts = JSON.parse(readFileSync(join(root, "facts.json"), "utf8"));
  const entities = JSON.parse(readFileSync(join(root, "entities.json"), "utf8"));
  const patterns = JSON.parse(readFileSync(join(root, "patterns.json"), "utf8"));
  const insights = JSON.parse(readFileSync(join(root, "insights.json"), "utf8"));
  const actions = JSON.parse(readFileSync(join(root, "actions.json"), "utf8"));
  const stats = JSON.parse(readFileSync(join(root, "stats.json"), "utf8"));

  // Preprocessed inputs: { fileId: text } where fileId has no .md suffix.
  const preDir = join(root, "preprocessed");
  const inputs = {};
  if (existsSync(preDir)) {
    for (const p of walk(preDir)) {
      const rel = relative(preDir, p);
      const fileId = rel.replace(/\.md$/, "");
      inputs[fileId] = readFileSync(p, "utf8");
    }
  }
  // Pin the renderer's prefixed-wikilink path against the
  // vault_exporter.py goldens: a non-empty runName prefixes every link
  // `<runName>/…`. The fixture's runName is fixed per size so the
  // goldens that bake it in stay reproducible.
  const runName = `2026-05-02T12-10-32Z-${fixtureName}`;
  return {
    factsByTopic: facts,
    entitiesPayload: entities,
    patternsByTopic: patterns,
    insightsPayload: insights,
    actionsList: actions.actions || [],
    stats,
    inputs,
    runName,
  };
}

function loadGolden(fixtureName) {
  const root = join(FIXTURE_DIR, fixtureName, "golden");
  const out = {};
  if (!existsSync(root)) return out;
  for (const p of walk(root)) {
    const rel = relative(root, p).replace(/\\/g, "/");
    out[rel] = readFileSync(p, "utf8");
  }
  return out;
}

function diffFiles(a, b) {
  if (a === b) return null;
  const aLines = a.split("\n");
  const bLines = b.split("\n");
  for (let i = 0; i < Math.max(aLines.length, bLines.length); i++) {
    if (aLines[i] !== bLines[i]) {
      return `line ${i + 1}\n  expected: ${JSON.stringify(bLines[i])}\n  got:      ${JSON.stringify(aLines[i])}`;
    }
  }
  return `length differs (got ${aLines.length}, expected ${bLines.length})`;
}

describe("obsidianRenderer.exportRun parity with vault_exporter.py goldens", () => {
  for (const fx of FIXTURES) {
    test(`fixture: ${fx}`, () => {
      const payload = loadFixtureInputs(fx);
      const got = exportRun(payload);
      const golden = loadGolden(fx);

      // Same set of file paths.
      const gotKeys = Object.keys(got).sort();
      const goldenKeys = Object.keys(golden).sort();
      expect(gotKeys, `[${fx}] file set differs`).toEqual(goldenKeys);

      // Each file byte-identical.
      const mismatches = [];
      for (const key of goldenKeys) {
        if (got[key] !== golden[key]) {
          mismatches.push(`${key}: ${diffFiles(got[key], golden[key])}`);
        }
      }
      expect(mismatches, `[${fx}] file content mismatches`).toEqual([]);
    });
  }
});

// The cut is a contiguous prefix of the slider; every reference into an
// excluded level must collapse to a provenance count, never a dangling
// wikilink. These pin that boundary behavior, not the renderer's
// internal shape.
describe("obsidianRenderer privacy cut", () => {
  const EXCLUDED_DIRS = {
    insights: ["3-patterns", "2-entities", "1-facts", "0-inputs"],
    patterns: ["2-entities", "1-facts", "0-inputs"],
    entities: ["1-facts", "0-inputs"],
    facts: ["0-inputs"],
    raw: [],
  };

  test("default render equals explicit privacyLevel raw", () => {
    const payload = loadFixtureInputs("medium");
    expect(exportRun({ ...payload, privacyLevel: "raw" })).toEqual(
      exportRun(payload),
    );
  });

  test("floor cut emits only Actions + Insights + index", () => {
    const payload = loadFixtureInputs("medium");
    const got = exportRun({ ...payload, privacyLevel: "insights" });
    expect(Object.keys(got).sort()).toEqual(
      ["4-insights.md", "5-actions.md", "index.md"],
    );
  });

  for (const [level, excludedDirs] of Object.entries(EXCLUDED_DIRS)) {
    test(`cut "${level}" leaves no wikilink into an excluded level`, () => {
      const payload = loadFixtureInputs("medium");
      const got = exportRun({ ...payload, privacyLevel: level });
      const prefix = `[[${payload.runName}/`;
      for (const [file, content] of Object.entries(got)) {
        for (const dir of excludedDirs) {
          expect(
            content.includes(`${prefix}${dir}`),
            `${file} links into excluded ${dir} at cut ${level}`,
          ).toBe(false);
        }
      }
    });
  }

  test("raw excluded scrubs verbatim evidence quotes from facts", () => {
    const payload = loadFixtureInputs("medium");
    // Sanity: with raw included the facts DO carry blockquoted excerpts.
    const full = exportRun({ ...payload, privacyLevel: "raw" });
    const factFilesFull = Object.entries(full).filter(([f]) => f.startsWith("1-facts/"));
    expect(factFilesFull.some(([, c]) => /\n\s*> /.test(c))).toBe(true);
    // At cut "facts" (raw below the cut) no fact file may ship a
    // verbatim quote — the Source block is a count instead.
    const got = exportRun({ ...payload, privacyLevel: "facts" });
    for (const [file, content] of Object.entries(got)) {
      if (!file.startsWith("1-facts/")) continue;
      expect(/\n\s*> /.test(content), `${file} still ships a quote`).toBe(false);
      expect(content).toMatch(/source excerpts? below the privacy cut \(not exported\)/);
    }
  });

  test("excluded provenance collapses to a count line", () => {
    const payload = loadFixtureInputs("medium");
    const got = exportRun({ ...payload, privacyLevel: "insights" });
    // Medium has a cross-domain insight sourced from patterns; with
    // patterns below the cut its provenance is a count, not a walk.
    expect(got["4-insights.md"]).toMatch(/below the privacy cut \(not exported\)/);
  });

  // Top-level file "bucket" of a manifest key: the dir for dir-scoped
  // pages (`1-facts/foo.md` → `1-facts`), the filename for root pages.
  const bucket = (k) => (k.includes("/") ? k.split("/")[0] : k);
  const buckets = (manifest) =>
    [...new Set(Object.keys(manifest).map(bucket))].sort();

  // The cut is a contiguous prefix: each level adds exactly its own
  // bucket on top of everything more-private. Pins both over-emit
  // (a level that shouldn't be there) and under-emit.
  const EXPECTED_BUCKETS = {
    insights: ["4-insights.md", "5-actions.md", "index.md"],
    patterns: ["3-patterns", "4-insights.md", "5-actions.md", "index.md"],
    entities: ["2-entities", "3-patterns", "4-insights.md", "5-actions.md", "index.md"],
    facts: ["1-facts", "2-entities", "3-patterns", "4-insights.md", "5-actions.md", "index.md"],
    raw: ["0-inputs", "1-facts", "2-entities", "3-patterns", "4-insights.md", "5-actions.md", "index.md"],
  };

  for (const [level, expected] of Object.entries(EXPECTED_BUCKETS)) {
    test(`cut "${level}" emits exactly the expected file set`, () => {
      const got = exportRun({ ...loadFixtureInputs("medium"), privacyLevel: level });
      expect(buckets(got)).toEqual([...expected].sort());
    });
  }

  test("file set grows monotonically as the cut loosens (contiguous prefix)", () => {
    const order = ["insights", "patterns", "entities", "facts", "raw"];
    const payload = loadFixtureInputs("medium");
    let prev = null;
    for (const level of order) {
      const cur = new Set(buckets(exportRun({ ...payload, privacyLevel: level })));
      if (prev) {
        for (const b of prev) {
          expect(cur.has(b), `cut "${level}" dropped bucket ${b}`).toBe(true);
        }
      }
      prev = cur;
    }
  });

  for (const level of ["insights", "patterns", "entities", "facts"]) {
    test(`cut "${level}" surfaces a boundary count somewhere; "raw" has none`, () => {
      const payload = loadFixtureInputs("medium");
      const re = /below the privacy cut \(not exported\)/;
      const cut = exportRun({ ...payload, privacyLevel: level });
      expect(Object.values(cut).some((c) => re.test(c)), `no count line at cut ${level}`).toBe(true);
      const full = exportRun({ ...payload, privacyLevel: "raw" });
      expect(Object.values(full).some((c) => re.test(c))).toBe(false);
    });
  }

  test("boundary count VALUE matches the source cardinality", () => {
    const payload = loadFixtureInputs("medium");
    // At cut "insights", a pattern-sourced insight reports exactly its
    // own source_patterns count — the value, not just the phrase.
    const groups = [
      ...(payload.insightsPayload?.cross_domain || []),
      ...(payload.insightsPayload?.critical || []),
    ];
    const ins = groups.find((g) => (g.source_patterns || []).length > 0);
    expect(ins, "fixture has no pattern-sourced insight").toBeTruthy();
    const got = exportRun({ ...payload, privacyLevel: "insights" });
    const n = ins.source_patterns.length;
    expect(got["4-insights.md"]).toContain(
      `${n} pattern${n === 1 ? "" : "s"} below the privacy cut (not exported)`,
    );
  });

  test('entity "Cited in facts" collapses to a count when facts are below the cut', () => {
    const payload = loadFixtureInputs("medium");
    const got = exportRun({ ...payload, privacyLevel: "entities" });
    const ents = Object.entries(got).filter(([f]) => f.startsWith("2-entities/"));
    expect(ents.length).toBeGreaterThan(0);
    const cited = ents.filter(([, c]) => c.includes("## Cited in facts"));
    expect(cited.length, "fixture has no entity citing facts").toBeGreaterThan(0);
    for (const [file, c] of cited) {
      expect(/\[\[.*1-facts/.test(c), `${file} still links into 1-facts`).toBe(false);
      expect(c).toMatch(/facts? below the privacy cut \(not exported\)/);
    }
  });
});

describe("exportRun: insight numbering + clickable action refs", () => {
  function _ins(name) {
    return { name, description: "d", mechanism: "m", implication: "i",
             domains: ["work"], proposed_actions: [], source_patterns: [] };
  }
  const payload = {
    factsByTopic: {}, entitiesPayload: { entities: [], relations: [] },
    patternsByTopic: {},
    insightsPayload: {
      cross_domain: [_ins("Alpha loop"), _ins("Beta loop")],
      critical: [_ins("Gamma risk")],
    },
    actionsList: [{
      recommendation: "Ship it", objective: "obj",
      why: "Insight [1] sets it up; insight [3] is the risk; arr[2] is noise.",
      immediate_action: "", habit: "", success_metric: "",
      horizon: "short", review_date: "2026-06-01", kind: "build",
      regret_reduction: 0.5, leverage: 0.5, consequence: 0.5,
      generativity: 0.5, decisiveness: 0.5, time_to_feedback: 0.5,
      constraint_fit: 0.5, confidence: 0.8,
      source_insights: [["cross_domain", 0, 0.9]],
    }],
    stats: {}, inputs: {}, runName: "2026-05-02T12-10-32Z-x",
  };

  test("insight headings are numbered continuously across scopes", () => {
    const out = exportRun(payload)["4-insights.md"];
    // cross-domain 1,2 then critical continues at 3 (not restarting at 1).
    expect(out).toContain("### [1] Alpha loop");
    expect(out).toContain("### [2] Beta loop");
    expect(out).toContain("### [3] Gamma risk");
    // Block-ref anchors stay per-scope as stable link targets.
    expect(out).toContain("^cross-domain-1");
    expect(out).toContain("^critical-1");
  });

  test("action-prose [N] refs become wikilinks to the insight", () => {
    const out = exportRun(payload)["5-actions.md"];
    // [1] → cross-domain-1; [3] → critical-1 (continuous index → per-scope
    // anchor). Display is the continuous number; `arr[2]` is left alone.
    expect(out).toMatch(/Insight \[\[[^\]]*4-insights#\^cross-domain-1\|1\]\]/);
    expect(out).toMatch(/insight \[\[[^\]]*4-insights#\^critical-1\|3\]\]/);
    expect(out).toContain("arr[2]");
  });
});

describe("renderVaultFiles — whole-vault snapshot assembly", () => {
  // A fact citing its input file (evidence offsets) so we can prove the
  // fact→input link resolves at the leaf-prefixed path.
  const factCitingInput = {
    type: "event", summary: "S", occurred_at_text: "2026", entities: [],
    evidence: [{ text: "t", file_path: "doc", file_offset: 3, file_length: 4 }],
    topics: ["work"], tags: [], confidence: 0.9,
  };
  // A mock `invoke` serving per-source read_source_* payloads.
  function mockInvoke(bySource) {
    return async (cmd, { source } = {}) => {
      const p = bySource[source] || {};
      switch (cmd) {
        case "read_source_facts_all": return p.facts || {};
        case "read_source_entities": return p.entities || null;
        case "read_source_patterns_all": return p.patterns || {};
        case "read_source_insights": return p.insights || null;
        case "read_source_actions": return p.actions || { actions: [] };
        case "read_source_preprocessed_inputs": return p.inputs || {};
        default: return undefined;
      }
    };
  }

  test("nests each per-file source under 0-inputs/<key>/ with resolving links", async () => {
    const invoke = mockInvoke({
      "set:vault": { facts: { work: [factCitingInput] }, inputs: { doc: "the text" } },
      "file:file-a.txt": { facts: { work: [factCitingInput] }, inputs: { doc: "the text" } },
    });
    const leaf = "2026-05-02T12-10-32Z-vault";
    const files = await renderVaultFiles({
      invoke, runName: leaf, source: "set:vault",
      perFileSources: [{ key: "file-a.txt" }],
    });
    const keys = Object.keys(files);
    // Consolidated at the leaf root.
    expect(keys).toContain("1-facts/work.md");
    expect(keys).toContain("0-inputs/doc.md");
    // Per-file breakdown nested under 0-inputs/<file-stripped key>/.
    expect(keys).toContain("0-inputs/a.txt/1-facts/work.md");
    expect(keys).toContain("0-inputs/a.txt/0-inputs/doc.md");
    // Consolidated fact→input link is leaf-prefixed and resolves to the
    // consolidated input doc.
    expect(files["1-facts/work.md"]).toContain(`[[${leaf}/0-inputs/doc`);
    // Per-file fact→input link is prefixed with the file's nested path.
    expect(files["0-inputs/a.txt/1-facts/work.md"])
      .toContain(`[[${leaf}/0-inputs/a.txt/0-inputs/doc`);
  });

  test("per-file dir is suffixed when it would collide with a raw markdown input", async () => {
    // A markdown input: consolidated emits the raw doc as a FILE at
    // `0-inputs/README.md`; the per-file subtree would be a DIR at the
    // same path. The dir must be suffixed so file and dir don't clash.
    const invoke = mockInvoke({
      "set:vault": { facts: { work: [factCitingInput] }, inputs: { README: "# readme" } },
      "file:file-README.md": { facts: { work: [factCitingInput] }, inputs: { README: "# readme" } },
    });
    const files = await renderVaultFiles({
      invoke, runName: "L-vault", source: "set:vault",
      perFileSources: [{ key: "file-README.md" }],
    });
    const keys = Object.keys(files);
    // Raw doc stays a file at 0-inputs/README.md.
    expect(keys).toContain("0-inputs/README.md");
    // Per-file subtree moved under the suffixed dir — no file/dir clash.
    expect(keys.some((k) => k.startsWith("0-inputs/README.md (records)/"))).toBe(true);
    expect(keys.some((k) => k.startsWith("0-inputs/README.md/"))).toBe(false);
  });

  test("two same-basename inputs get distinct subtrees (no manifest overwrite)", async () => {
    // Two vault files both named README.md from different folders — the
    // vault dedups them on disk as `file-README.md` / `file-README.md (2)`.
    // Their per-file subtrees must not collide (the second would overwrite
    // the first in the manifest if both keyed off the display basename).
    const a = { type: "note", summary: "A", occurred_at_text: "2026", entities: [],
      evidence: [], topics: ["work"], tags: [], confidence: 0.9 };
    const b = { ...a, summary: "B" };
    const invoke = mockInvoke({
      "set:vault": { facts: { work: [a, b] }, inputs: {} },
      "file:file-README.md": { facts: { work: [a] }, inputs: {} },
      "file:file-README.md (2)": { facts: { work: [b] }, inputs: {} },
    });
    const files = await renderVaultFiles({
      invoke, runName: "L-vault", source: "set:vault",
      perFileSources: [{ key: "file-README.md" }, { key: "file-README.md (2)" }],
    });
    // Distinct subtrees — one per member, neither clobbered.
    expect(files["0-inputs/README.md/1-facts/work.md"]).toContain("A");
    expect(files["0-inputs/README.md (2)/1-facts/work.md"]).toContain("B");
    expect(files["0-inputs/README.md/1-facts/work.md"])
      .not.toEqual(files["0-inputs/README.md (2)/1-facts/work.md"]);
  });

  test("no per-file sources (single-file vault) yields only the root tree", async () => {
    const invoke = mockInvoke({
      "file:file-a.txt": { facts: { work: [factCitingInput] }, inputs: { doc: "x" } },
    });
    const files = await renderVaultFiles({
      invoke, runName: "L-vault", source: "file:file-a.txt", perFileSources: [],
    });
    expect(Object.keys(files).some((k) => k.startsWith("0-inputs/a.txt/"))).toBe(false);
    expect(Object.keys(files)).toContain("1-facts/work.md");
  });
});
