import { describe, expect, it, vi } from "vitest";
import { invoke } from "@tauri-apps/api/core";

describe("askConfirm", () => {
  it("is the dialog plugin's confirm, carrying the asking control's id", async () => {
    // The test setup mocks this module for component tests; this is the real one.
    const { askConfirm } = await vi.importActual("./confirmDialog");
    vi.mocked(invoke).mockResolvedValueOnce(true);
    await expect(
      askConfirm("Remove ALL data?", { title: "Remove all data?", kind: "warning", origin: "remove-all-data" }),
    ).resolves.toBe(true);
    expect(invoke).toHaveBeenLastCalledWith("plugin:dialog|confirm", {
      message: "Remove ALL data?",
      title: "Remove all data?",
      kind: "warning",
      origin: "remove-all-data",
    });
  });
});
