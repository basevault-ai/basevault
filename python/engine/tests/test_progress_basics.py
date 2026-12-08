"""The basics a user checks by eye, on every tick of a recorded run.

Each fixture is a synthetic folder drop's call log, replayed through a
fresh tracker (no history, as in a fresh home). The tracker follows the
stage plan production registered for that run (`<name>.plan.json`):
register, start, finish, the embeddings batch count and the final
settle, at the call they happened after. Each plan was checked once,
when the fixture was made, against the run's own `progress_tick`
events (`replay_progress --plans ... --compare`): the replayed total
matched the recorded one at every call boundary.

The replayed ticks are also committed (`<name>.ticks.json`) for the
app's own check in `src/RunProgress.test.jsx`.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from engine.scripts import progress_basics_checks as basics
from engine.scripts.replay_progress import replay_ticks

FIXTURES = Path(__file__).parent / "fixtures" / "progress_basics"
RUNS = ("small_file_full", "journal_full", "consolidation")


def _events(name: str) -> list[dict]:
    text = (FIXTURES / f"{name}.llm-calls.jsonl").read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def _ticks(name: str) -> list[dict]:
    plan = json.loads((FIXTURES / f"{name}.plan.json").read_text())
    return replay_ticks(_events(name), plan)


@pytest.mark.parametrize("name", RUNS)
def test_done_stays_below_total_while_running_and_meets_it_at_the_end(name):
    assert basics.done_stays_below_total_until_the_end(_ticks(name)) is None


@pytest.mark.parametrize("name", RUNS)
def test_time_remaining_is_at_least_one_call_while_a_call_is_left(name):
    """Every running tick, between stages too: there the next stage's
    one call is the least that is left."""
    assert basics.at_least_one_call_left_while_running(_ticks(name)) is None


@pytest.mark.parametrize("name", RUNS)
def test_a_running_job_never_reads_zero_seconds(name):
    assert basics.never_zero_while_running(_ticks(name)) is None


@pytest.mark.parametrize("name", RUNS)
def test_the_first_estimate_is_at_least_half_the_jobs_own_call_time(name):
    """Not too optimistic: once the plan has landed, the estimate covers
    at least half the time the job's own calls kept it busy (overlapping
    calls counted once). Waiting behind other jobs is outside the
    estimate, so it is not counted here."""
    ticks = _ticks(name)
    first = [t for t in ticks if t["after_calls"] == 0][-1]
    assert first["eta_seconds"] >= 0.5 * basics.busy_seconds(_events(name))


@pytest.mark.parametrize("name", RUNS)
def test_the_apps_ticks_are_this_replay(name):
    """Keeps the app check's input current; it does not pin numbers."""
    committed = json.loads((FIXTURES / f"{name}.ticks.json").read_text())
    assert committed == _ticks(name), (
        f"{name}.ticks.json is stale; regenerate it from python/ with: "
        f"python -m engine.scripts.replay_progress "
        f"engine/tests/fixtures/progress_basics/{name}.llm-calls.jsonl "
        f"--plans engine/tests/fixtures/progress_basics/{name}.plan.json "
        f"> engine/tests/fixtures/progress_basics/{name}.ticks.json")



def _tick(ts, done, total, eta):
    return {"event": "progress_tick", "ts": f"2026-01-01T00:00:{ts:02d}Z",
            "completed": done, "total": total, "eta_seconds": eta}


_END = {"event": "cycle_end", "ts": "2026-01-01T00:00:59Z"}


def test_a_live_log_runs_until_its_final_tick():
    ticks = basics.live_ticks([_tick(0, None, 4, 30.0), _tick(5, 2, 4, 9.0),
                               _tick(9, 4, 4, 0.0), _END])
    assert [t["status"] for t in ticks] == ["running", "running", "completed"]
    assert ticks[0]["completed"] == 0
    assert basics.done_stays_below_total_until_the_end(ticks) is None
    assert basics.never_zero_while_running(ticks) is None


def test_each_live_basic_names_the_tick_that_breaks_it():
    full_early = basics.live_ticks([_tick(0, 0, 3, 20.0), _tick(4, 3, 3, 4.0),
                                    _tick(9, 3, 3, 0.0), _END])
    assert "00:00:04" in basics.done_stays_below_total_until_the_end(full_early)
    zero = basics.live_ticks([_tick(0, 0, 3, 20.0), _tick(4, 2, 3, 0.0),
                              _tick(9, 3, 3, 0.0), _END])
    assert "00:00:04" in basics.never_zero_while_running(zero)
    unfinished = basics.live_ticks([_tick(0, 0, 3, 20.0), _tick(4, 2, 3, 5.0)])
    assert basics.done_stays_below_total_until_the_end(unfinished) == (
        "the job never reached its final tick")


def test_the_first_visible_tick_skips_one_replaced_in_the_same_second():
    ticks = basics.live_ticks([_tick(0, None, 3, 40.0), _tick(0, 0, 9, 90.0),
                               _tick(6, 1, 9, 80.0), _END])
    assert basics.first_visible(ticks)["eta_seconds"] == 90.0


def test_busy_time_counts_overlapping_calls_once():
    def call(cid, start, ms):
        return [{"event": "begin", "call_id": cid, "ts": f"2026-01-01T00:00:{start:02d}Z"},
                {"event": "end", "call_id": cid, "duration_ms": ms}]
    events = call("a", 0, 10_000) + call("b", 5, 10_000) + call("c", 30, 2_000)
    assert basics.busy_seconds(events) == 17.0
