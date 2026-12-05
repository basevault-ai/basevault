import { invoke } from "@tauri-apps/api/core";

// Single-flight reads.
//
// While a job runs the page re-issues its backend reads every 250-500 ms
// (a poll plus every pipeline-progress event). The reads run off the main
// thread, and on a real-size vault one of them can take longer than that
// interval, so issuing each request as it comes would stack reads up
// without bound and saturate the backend's worker pool and CPU.
//
// Per key (the command plus its arguments) at most one read is in flight
// and at most one waits behind it. Every request that arrives while one is
// in flight joins the waiting slot and receives the result of the read
// that starts after the in-flight one settles. That read was issued after
// the request, so no caller is handed a snapshot older than its own
// request, and responses for one key resolve in issue order, never an
// older one after a newer one.

const flights = new Map(); // key -> { waiting: null | { run, promise, resolve, reject } }

function start(key, flight, run) {
  // Issue the read synchronously, as a direct invoke would.
  let p;
  try {
    p = Promise.resolve(run());
  } catch (e) {
    p = Promise.reject(e);
  }
  const settle = () => {
    const next = flight.waiting;
    if (!next) {
      flights.delete(key);
      return;
    }
    flight.waiting = null;
    start(key, flight, next.run).then(next.resolve, next.reject);
  };
  p.then(settle, settle);
  return p;
}

export function singleFlight(key, run) {
  const flight = flights.get(key);
  if (!flight) {
    const fresh = { waiting: null };
    flights.set(key, fresh);
    return start(key, fresh, run);
  }
  if (!flight.waiting) {
    let resolve, reject;
    const promise = new Promise((res, rej) => {
      resolve = res;
      reject = rej;
    });
    flight.waiting = { run, promise, resolve, reject };
  } else {
    flight.waiting.run = run;
  }
  return flight.waiting.promise;
}

// `invoke` for a read-only command, single-flight per (command, args).
export function invokeRead(cmd, args) {
  const key = args === undefined ? cmd : `${cmd} ${JSON.stringify(args)}`;
  return singleFlight(key, () => (args === undefined ? invoke(cmd) : invoke(cmd, args)));
}

// Reads currently in flight (for tests and the dev trace).
export function readsInFlight() {
  return flights.size;
}

export function _resetSingleFlightForTests() {
  flights.clear();
}
