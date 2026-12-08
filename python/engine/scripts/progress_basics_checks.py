"""The progress basics a user checks by eye, as checks over one job's ticks.

Shared by the replay tests (engine/tests/test_progress_basics.py) and the
nightly progress_basics UI scenario, so each basic is defined once. A tick
is a dict with `completed`, `total`, `eta_seconds` and `status`
("running" until the job's final tick, then "completed"); a replayed tick
also carries `one_call_seconds`. Each check returns None when the basic
holds, else the first tick that breaks it, described.
"""
from __future__ import annotations

from datetime import datetime


def iso_seconds(ts: str) -> float:
    return datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp()


def live_ticks(events: list[dict]) -> list[dict]:
    """A finished job's `progress_tick` events from its llm-calls.jsonl as
    ticks: every tick before the job's final one is running; the final one,
    written as the job settles before its `cycle_end`, is completed."""
    ticks = [{"ts": e["ts"], "completed": e.get("completed") or 0,
              "total": e["total"], "eta_seconds": e["eta_seconds"], "status": "running"}
             for e in events
             if e.get("event") == "progress_tick" and e.get("total") is not None
             and e.get("eta_seconds") is not None]
    if ticks and any(e.get("event") == "cycle_end" for e in events):
        ticks[-1]["status"] = "completed"
    return ticks


def _running(ticks: list[dict]) -> list[dict]:
    return [t for t in ticks if t["status"] == "running"]


def _say(t: dict) -> str:
    return (f"at {t.get('ts', t.get('after_calls'))}: {t['completed']} of {t['total']} done, "
            f"{t['eta_seconds']:.1f} s left")


def done_stays_below_total_until_the_end(ticks: list[dict]) -> str | None:
    """Basic 2, and through it 1 and 5: the percent shown is done / total,
    capped at 99 while running, so it reads 100 only when the job is done."""
    for t in _running(ticks):
        if t["completed"] >= t["total"]:
            return f"done reached the total while running, {_say(t)}"
    if not ticks or ticks[-1]["status"] != "completed":
        return "the job never reached its final tick"
    if ticks[-1]["completed"] != ticks[-1]["total"]:
        return f"the final tick is not done = total, {_say(ticks[-1])}"
    return None


def at_least_one_call_left_while_running(ticks: list[dict]) -> str | None:
    """Basic 3: while a call is left, the time remaining is at least one
    call's price. Needs `one_call_seconds`, which only a replay carries."""
    for t in _running(ticks):
        if t["one_call_seconds"] is None or t["eta_seconds"] < t["one_call_seconds"] - 1e-6:
            return f"below one call ({t['one_call_seconds']} s), {_say(t)}"
    return None


def never_zero_while_running(ticks: list[dict]) -> str | None:
    """Basic 4: a fresh tick never prices zero while work remains, so
    "taking longer" appears only once the shown estimate has run out."""
    for t in _running(ticks):
        if t["eta_seconds"] <= 0:
            return f"a running tick reads zero, {_say(t)}"
    return None


def busy_seconds(events: list[dict]) -> float:
    """The time the job's own calls were in flight (overlaps counted once):
    each call from its start to its end event."""
    starts, spans = {}, []
    for e in events:
        if e.get("event") == "begin":
            starts[e["call_id"]] = iso_seconds(e.get("started_at_iso") or e["ts"])
        elif e.get("event") == "end" and e.get("call_id") in starts and e.get("duration_ms") is not None:
            s = starts.pop(e["call_id"])
            spans.append((s, s + float(e["duration_ms"]) / 1000.0))
    busy, end = 0.0, float("-inf")
    for s, e in sorted(spans):
        if e > end:
            busy += e - max(s, end)
            end = e
    return busy


def first_visible(ticks: list[dict]) -> dict | None:
    """The first running tick that stays on screen at least a second, or
    None. A proxy over the log's timestamps, not a measurement of the page
    painting it: a preflight tick replaced within the same second is taken
    as never shown, and the final settle tick is never an estimate."""
    for t, nxt in zip(ticks, ticks[1:]):
        if t["status"] == "running" and iso_seconds(nxt["ts"]) - iso_seconds(t["ts"]) >= 1.0:
            return t
    return None


def timing(events: list[dict], ticks: list[dict]) -> dict:
    """What the two timing checks compare: the first visible estimate
    (`shown`), the job's own call time (`busy`) and its actual time from
    that tick to the final one (`actual`). Raises ValueError naming what
    the log lacks, so a progress or call-logging regression fails those
    checks instead of skipping them."""
    first = first_visible(ticks)
    if first is None:
        raise ValueError("no running tick stayed on screen a second")
    if first["eta_seconds"] <= 0:
        raise ValueError(f"the first visible tick has no estimate, {_say(first)}")
    if ticks[-1]["status"] != "completed":
        raise ValueError("the job never reached its final tick")
    busy = busy_seconds(events)
    if busy <= 0:
        raise ValueError("the job's log has no timed calls (a begin with its end)")
    return {"shown": first["eta_seconds"], "busy": busy,
            "actual": iso_seconds(ticks[-1]["ts"]) - iso_seconds(first["ts"])}
