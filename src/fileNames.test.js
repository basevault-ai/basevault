import { describe, it, expect } from "vitest";
import { displayFileId, setVaultInputs } from "./fileNames";

describe("displayFileId", () => {
  setVaultInputs([
    { name: "notes.md", file_key: "file-notes.md" },
    { name: "notes.md", file_key: "file-notes (2).md" },
    { name: "ledger.md", file_key: "file-ledger.md (2)" }, // older form
    { name: "journal.json", file_key: "file-journal (2).json" },
    { name: "box.zip", file_key: "file-box (3).zip" },
    { name: "notes (2).md", file_key: "file-notes (2) (2).md" },
    { name: "notes (2)-draft.md", file_key: "file-notes (2)-draft.md" },
  ]);

  it("shows a second same-name file's keys with the file's own name", () => {
    expect(displayFileId("notes (2).md")).toBe("notes.md");
    expect(displayFileId("notes (2).md@40")).toBe("notes.md@40");
    expect(displayFileId("journal (2)-2024.json")).toBe("journal-2024.json");
    expect(displayFileId("box (3).zip::in/a.txt")).toBe("box.zip::in/a.txt");
    expect(displayFileId("ledger.md (2)@0")).toBe("ledger.md@0");
    expect(displayFileId("notes (2) (2).md")).toBe("notes (2).md");
  });

  it("leaves every other file's names alone", () => {
    expect(displayFileId("notes (2)-draft.md@0")).toBe("notes (2)-draft.md@0");
    // Only JSON (Day One) files split by year.
    expect(displayFileId("notes (2)-2024.md@0")).toBe("notes (2)-2024.md@0");
    expect(displayFileId("notes (2)-undated.md")).toBe("notes (2)-undated.md");
    expect(displayFileId("notes.md")).toBe("notes.md");
    expect(displayFileId("work:2")).toBe("work:2");
  });
});
