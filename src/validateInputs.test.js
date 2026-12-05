import { describe, it, expect } from "vitest";
import {
  validateInputs, MAX_FILE_SIZE, MAX_FILE_SIZE_TEXT,
  SUPPORTED_EXTS, ACCEPTED_FAMILIES, familyOfExt,
} from "./validateInputs";

// validateInputs is the single helper called by all three input
// entry points (picker / folder / drop). The classifier order
// (system → size → excluded → unsupported → hidden) is the load-
// bearing invariant — these tests pin it.

describe("validateInputs — per-reason classification", () => {
  it("accepts whitelisted text/image/binary extensions", () => {
    const { accepted, rejected } = validateInputs([
      { path: "/u/notes.md", size: 100 },
      { path: "/u/photo.jpg", size: 100 },
      { path: "/u/scan.PDF", size: 100 }, // case-insensitive
      { path: "/u/data.json", size: 100 },
      { path: "/u/diary.markdown", size: 100 },
      { path: "/u/clip.zip", size: 100 },
    ]);
    expect(rejected).toEqual([]);
    expect(accepted).toHaveLength(6);
  });

  it("rejects unsupported extensions with the extension in the reason", () => {
    const { accepted, rejected } = validateInputs([
      { path: "/u/installer.dmg", size: 100 },
      { path: "/u/setup.pkg", size: 100 },
      { path: "/u/MyApp.app", size: 100 },
      { path: "/u/info.plist", size: 100 },
    ]);
    expect(accepted).toEqual([]);
    expect(rejected.map((r) => r.reason)).toEqual([
      "unsupported extension (.dmg)",
      "unsupported extension (.pkg)",
      "unsupported extension (.app)",
      "unsupported extension (.plist)",
    ]);
  });

  it("rejects files exceeding the 40 MB limit with size in the reason", () => {
    const big = MAX_FILE_SIZE + 1;
    const { accepted, rejected } = validateInputs([
      { path: "/u/huge.jpg", size: big },
      { path: "/u/giant.pdf", size: 90 * 1024 * 1024 },
    ]);
    expect(accepted).toEqual([]);
    expect(rejected[0].reason).toBe("too large (40.0 MB > 40 MB limit)");
    expect(rejected[1].reason).toBe("too large (90.0 MB > 40 MB limit)");
  });

  it("rejects exactly-named macOS system files regardless of extension", () => {
    const { accepted, rejected } = validateInputs([
      { path: "/u/.DS_Store", size: 100 },
      { path: "/u/sub/.DS_Store", size: 100 },
      { path: "/Volumes/X/.Spotlight-V100", size: 100 },
      { path: "/u/.Trashes", size: 100 },
      { path: "/u/.localized", size: 100 },
    ]);
    expect(accepted).toEqual([]);
    expect(rejected.map((r) => r.reason)).toEqual([
      "system file (.DS_Store)",
      "system file (.DS_Store)",
      "system file (.Spotlight-V100)",
      "system file (.Trashes)",
      "system file (.localized)",
    ]);
  });

  it("rejects HTML with a distinct 'excluded format' reason (not 'unsupported')", () => {
    const { rejected } = validateInputs([
      { path: "/u/page.html", size: 100 },
      { path: "/u/page.HTM", size: 100 },
    ]);
    expect(rejected.map((r) => r.reason)).toEqual([
      "excluded format (.html)",
      "excluded format (.htm)",
    ]);
  });

  it("rejects hidden files (basename starts with '.', extension not whitelisted)", () => {
    const { rejected } = validateInputs([
      { path: "/u/.gitignore", size: 100 },
      { path: "/u/.env", size: 100 },
    ]);
    expect(rejected.map((r) => r.reason)).toEqual([
      "hidden file",
      "hidden file",
    ]);
  });

  it("does NOT classify a whitelisted file as hidden just because a path segment starts with '.'", () => {
    // A `.txt` living under `/u/.cache/` is a valid input — only the
    // basename matters for the hidden-file check.
    const { accepted, rejected } = validateInputs([
      { path: "/u/.cache/foo.txt", size: 100 },
      { path: "/u/.config/notes.md", size: 100 },
    ]);
    expect(accepted).toEqual(["/u/.cache/foo.txt", "/u/.config/notes.md"]);
    expect(rejected).toEqual([]);
  });
});

describe("validateInputs — stat says not a file", () => {
  it("rejects a path stat found no regular file at, even with a whitelisted name", () => {
    const { accepted, rejected } = validateInputs([
      { path: "/u/notes.md", size: 0, exists: false },
      { path: "/u/a.md", size: 100, exists: true },
      { path: "/u/b.md", size: 100 },
    ]);
    expect(accepted).toEqual(["/u/a.md", "/u/b.md"]);
    expect(rejected).toEqual([{ path: "/u/notes.md", reason: "not a readable file" }]);
  });
});

describe("validateInputs — check ordering", () => {
  it("system file wins over the extension classifier", () => {
    // .DS_Store has no whitelisted extension, so without ordering it
    // would land as 'hidden file' or 'unsupported'. The system check
    // must run first.
    const { rejected } = validateInputs([
      { path: "/u/.DS_Store", size: 100 },
    ]);
    expect(rejected[0].reason).toBe("system file (.DS_Store)");
  });

  it("excluded format wins over generic 'unsupported' (.html → excluded)", () => {
    const { rejected } = validateInputs([
      { path: "/u/page.html", size: 100 },
    ]);
    expect(rejected[0].reason).toBe("excluded format (.html)");
  });
});

describe("validateInputs — batch shapes", () => {
  it("mixed batch: 3 valid + 2 rejected → accepted preserves order, rejected captures reasons", () => {
    const { accepted, rejected } = validateInputs([
      { path: "/u/a.md", size: 100 },
      { path: "/u/b.dmg", size: 100 },
      { path: "/u/c.jpg", size: 100 },
      { path: "/u/.DS_Store", size: 100 },
      { path: "/u/d.txt", size: 100 },
    ]);
    expect(accepted).toEqual(["/u/a.md", "/u/c.jpg", "/u/d.txt"]);
    expect(rejected).toEqual([
      { path: "/u/b.dmg", reason: "unsupported extension (.dmg)" },
      { path: "/u/.DS_Store", reason: "system file (.DS_Store)" },
    ]);
  });

  it("all-rejected batch", () => {
    const { accepted, rejected } = validateInputs([
      { path: "/u/.DS_Store", size: 100 },
      { path: "/u/setup.pkg", size: 100 },
    ]);
    expect(accepted).toEqual([]);
    expect(rejected).toHaveLength(2);
  });

  it("all-accepted batch", () => {
    const { accepted, rejected } = validateInputs([
      { path: "/u/a.md", size: 100 },
      { path: "/u/b.txt", size: 100 },
    ]);
    expect(rejected).toEqual([]);
    expect(accepted).toHaveLength(2);
  });

  it("empty input", () => {
    expect(validateInputs([])).toEqual({ accepted: [], rejected: [] });
    expect(validateInputs(null)).toEqual({ accepted: [], rejected: [] });
    expect(validateInputs(undefined)).toEqual({ accepted: [], rejected: [] });
  });

  it("missing size skips the size check (still classifies on extension/system rules)", () => {
    const { accepted, rejected } = validateInputs([
      { path: "/u/a.md" }, // size undefined
      { path: "/u/.DS_Store" },
      { path: "/u/b.dmg" },
    ]);
    expect(accepted).toEqual(["/u/a.md"]);
    expect(rejected.map((r) => r.reason)).toEqual([
      "system file (.DS_Store)",
      "unsupported extension (.dmg)",
    ]);
  });
});

// The empty state tells a cold-start user which formats work.
// That copy is only trustworthy while it tracks the whitelist that would
// actually accept or reject the drop — these pin the lockstep.
describe("accepted-format vocabulary (empty-state copy)", () => {
  it("every supported extension is covered by a displayed family", () => {
    const uncovered = [...SUPPORTED_EXTS].filter((ext) => !familyOfExt(ext));
    expect(uncovered).toEqual([]);
  });

  it("every displayed family is one a real extension maps to", () => {
    // Guards the other direction: a family listed in the copy that no
    // extension produces would promise a format that gets rejected.
    const real = new Set([...SUPPORTED_EXTS].map(familyOfExt));
    const phantom = ACCEPTED_FAMILIES.filter((f) => !real.has(f));
    expect(phantom).toEqual([]);
  });

  it("lists every family exactly once", () => {
    expect(new Set(ACCEPTED_FAMILIES).size).toBe(ACCEPTED_FAMILIES.length);
    const real = new Set([...SUPPORTED_EXTS].map(familyOfExt));
    expect(new Set(ACCEPTED_FAMILIES)).toEqual(real);
  });

  it("the size text is derived from the cap, not written twice", () => {
    expect(MAX_FILE_SIZE_TEXT).toBe(
      `${Math.round(MAX_FILE_SIZE / 1024 / 1024)} MB`,
    );
    // The rejection reason quotes the same derived text.
    const { rejected } = validateInputs([
      { path: "/u/huge.pdf", size: MAX_FILE_SIZE + 1 },
    ]);
    expect(rejected[0].reason).toContain(`> ${MAX_FILE_SIZE_TEXT} limit`);
  });
});
