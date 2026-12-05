import { describe, it, expect } from "vitest";
import { singleFlight, readsInFlight } from "./singleFlight";

function deferred() {
  let resolve, reject;
  const promise = new Promise((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

describe("singleFlight", () => {
  it("keeps one read in flight per key; requests during it share ONE trailing read", async () => {
    const reads = [];
    const run = () => {
      const d = deferred();
      reads.push(d);
      return d.promise;
    };
    const first = singleFlight("k", run);
    const second = singleFlight("k", run);
    const third = singleFlight("k", run);
    expect(reads).toHaveLength(1); // nothing new issued while one is in flight
    reads[0].resolve("old");
    expect(await first).toBe("old");
    await Promise.resolve();
    expect(reads).toHaveLength(2); // the one trailing read, issued after the first settled
    reads[1].resolve("new");
    // Both waiters get the read that started after their own request.
    expect(await second).toBe("new");
    expect(await third).toBe("new");
    expect(readsInFlight()).toBe(0);
  });

  it("issues the first read synchronously, like a direct invoke", () => {
    let called = false;
    singleFlight("sync", () => {
      called = true;
      return Promise.resolve(1);
    });
    expect(called).toBe(true);
  });

  it("does not serialize different keys", () => {
    const issued = [];
    singleFlight("a", () => (issued.push("a"), new Promise(() => {})));
    singleFlight("b", () => (issued.push("b"), new Promise(() => {})));
    expect(issued).toEqual(["a", "b"]);
  });

  it("passes a failure to its caller and still runs the trailing read", async () => {
    const reads = [];
    const run = () => {
      const d = deferred();
      reads.push(d);
      return d.promise;
    };
    const first = singleFlight("f", run);
    const second = singleFlight("f", run);
    reads[0].reject(new Error("boom"));
    await expect(first).rejects.toThrow("boom");
    await Promise.resolve();
    reads[1].resolve("ok");
    expect(await second).toBe("ok");
  });
});
