import { describe, it, expect } from "vitest";
import { renderHook } from "@testing-library/react";
import { useLiveResult } from "./useLiveResult";

describe("useLiveResult", () => {
  it("a refresh of the same identity keeps the earlier read live", () => {
    const { result, rerender } = renderHook(({ id }) => useLiveResult(id), {
      initialProps: { id: "set:vault" },
    });
    const live = result.current();
    rerender({ id: "set:vault" }); // a tick: same source
    expect(live()).toBe(true);
  });

  it("a changed identity drops the earlier read", () => {
    const { result, rerender } = renderHook(({ id }) => useLiveResult(id), {
      initialProps: { id: "run-a" },
    });
    const live = result.current();
    rerender({ id: "run-b" });
    expect(live()).toBe(false);
    expect(result.current()()).toBe(true); // a read issued for run-b is live
  });

  it("unmount drops the read", () => {
    const { result, unmount } = renderHook(() => useLiveResult("x"));
    const live = result.current();
    unmount();
    expect(live()).toBe(false);
  });
});
