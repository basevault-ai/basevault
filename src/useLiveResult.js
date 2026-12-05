import { useCallback, useEffect, useRef } from "react";

// Periodic refresh is not invalidation.
//
// Panels re-read their data on every refresh tick (every 250-500 ms while a
// job runs). If each tick also discarded the previous tick's in-flight
// read, a read that takes longer than one tick would never publish: every
// result would land after the next tick had already dropped it. Reads are
// single-flight per key, so for a given key an answer never lands after a
// newer one; a tick needs no cancel of its own.
//
// What must still drop a result is the panel moving on: unmount, or a
// change of `identity` (the source, run, topic or record the read was for).
// `useLiveResult(identity)` returns `issue()`; call it when sending a read
// and apply the answer only while the returned check is still true.
export function useLiveResult(identity) {
  const state = useRef({ identity, gen: 0, mounted: true });
  if (state.current.identity !== identity) {
    state.current = { identity, gen: state.current.gen + 1, mounted: state.current.mounted };
  }
  useEffect(() => {
    // Set on every mount: StrictMode mounts, unmounts and mounts again.
    state.current.mounted = true;
    return () => {
      state.current.mounted = false;
    };
  }, []);
  return useCallback(() => {
    const gen = state.current.gen;
    return () => state.current.mounted && state.current.gen === gen;
  }, []);
}
