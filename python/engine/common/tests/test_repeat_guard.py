"""Repeat guard: stops a streamed list answer once it starts repeating.

Synthetic copies of the loop shapes seen in real extract answers (one item
repeated; a short cycle; a long cycle of distinct items; one quote restated),
plus genuine-output controls. The real answers live in the local data dir
and are replayed when present.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from engine.common.repeat_guard import MAX_THIRD_APPEARANCES, RepeatGuard, stop_status
from kernel.abstractions import LlmCall
from kernel.enums import LlmStatus

_LOOP_FIXTURES = Path(__file__).resolve().parents[4] / "data" / "eval" / "loops"

_TOPICS = ["boiler", "lease", "kiln", "van", "violin", "gutter", "thesis",
           "passport", "fridge", "bike", "deposit", "claim", "lens", "shed",
           "laptop", "toast", "visa", "piano", "garden", "roof", "grant",
           "tax", "camera", "ferry", "loom", "atlas"]


def _item(summary: str, quote: str, occurred_at: str | None = None) -> dict:
    return {"type": "fact", "summary": summary, "occurred_at": occurred_at,
            "evidence": [{"text": quote, "source_ref": "d"}],
            "entities": [{"name": "Ana", "entity_type": "person", "role": "subject"}],
            "topics": ["work"], "affect": [], "confidence": 0.9}


def _answer(items: list[dict]) -> str:
    return json.dumps({"split_summaries": [{"id": "d", "summary": "a week of errands"}],
                       "items": items}, indent=2)


def _genuine(n: int) -> list[dict]:
    return [_item(f"Called {_TOPICS[i % 26]} contact number {i} about the "
                  f"{_TOPICS[(i * 7) % 26]} quote of {100 + i} pounds",
                  f"line {i}: called about the {_TOPICS[i % 26]}")
            for i in range(n)]


class _CM:
    def __init__(self):
        self.skipped: list[str] = []

    def skip_call(self, cid):
        self.skipped.append(cid)


def _call(cid="c1"):
    return LlmCall(cid, [], 1000, "", SimpleNamespace(id="d", content="x"), None)


def _stream(text: str, chunk: int = 37, call=None, cm=None) -> RepeatGuard:
    cm = cm or _CM()
    call = call or _call()
    guard = RepeatGuard(call, SimpleNamespace(cancellation_manager=cm))
    for i in range(0, len(text), chunk):
        guard(text[i:i + chunk])
        if guard.tripped:
            break
    assert cm.skipped == ([call.id] if guard.tripped else [])
    return guard


def test_identical_item_repeated():
    # 13 genuine facts, then one fact emitted over and over.
    items = _genuine(13) + [_item("The author's sister has a baby.",
                                  "line 4: called about the van")] * 200
    guard = _stream(_answer(items))
    assert guard.tripped
    assert guard.items_seen <= 13 + 20


def test_short_cycle():
    cycle = _genuine(4)
    guard = _stream(_answer(_genuine(30) + cycle * 50))
    assert guard.tripped
    assert guard.items_seen <= 30 + 20


@pytest.mark.parametrize("period", [6, 9, 20, 45])
def test_long_cycle_trips_after_its_third_round_begins(period):
    # With 6 or more distinct items per round, no 20-item window has ≤4
    # distinct summaries or 15 near-duplicates; only the whole-answer count
    # catches the cycle.
    start = 40
    items = _genuine(start + period)
    answer = items + items[start:] * 60
    guard = _stream(_answer(answer))
    assert guard.tripped
    assert guard.items_seen == start + 2 * period + MAX_THIRD_APPEARANCES


def test_block_repeated_once_then_finished_does_not_trip():
    # Genuine answers sometimes restate a long run of their own items once
    # and then stop; each item then appears twice, never three times.
    items = _genuine(120)
    guard = _stream(_answer(items + items[30:]))
    assert not guard.tripped and guard.items_seen == 210


def _dated_batch(dates: list[str]) -> list[dict]:
    # A batch of daily entries: one recurring fact in the same words each
    # day (the batch prompt asks for one per date), plus five facts of the day.
    items = []
    for d, date in enumerate(dates):
        items.append(_item("The author called the supplier about the order.",
                           "Called the supplier about the order.", date))
        items += [_item(f"On day {d} the author fixed the {_TOPICS[(d * 5 + k) % 26]} "
                        f"for {10 * d + k} pounds", f"day {d} line {k}", date)
                  for k in range(5)]
    return items


def test_same_fact_on_many_dates_does_not_trip():
    dates = [f"2024-03-{day:02d}" for day in range(1, 31)]
    guard = _stream(_answer(_dated_batch(dates)))
    assert not guard.tripped and guard.items_seen == 180


def test_same_fact_on_the_same_date_still_counts():
    items = _genuine(30)
    looped = [_item("The author called the supplier about the order.",
                    "Called the supplier about the order.", "2024-03-01"),
              *items[:5]]
    guard = _stream(_answer(items + looped * 20))
    assert guard.tripped


def test_third_appearances_below_the_threshold_do_not_trip():
    # A few items cited three times across a long answer.
    items = _genuine(200)
    few = items[:MAX_THIRD_APPEARANCES - 1]
    answer = items[:60] + few + items[60:130] + few + items[130:]
    guard = _stream(_answer(answer))
    assert not guard.tripped
    assert _stream(_answer(answer + [items[MAX_THIRD_APPEARANCES - 1]] * 2)).tripped


def test_whole_answer_count_restarts_with_each_attempt():
    items = _genuine(60)
    few = items[:MAX_THIRD_APPEARANCES - 1]
    answer = _answer(items + few + few)       # one short of tripping
    cm = _CM()
    guard = RepeatGuard(_call("first"), SimpleNamespace(cancellation_manager=cm))
    guard(answer)
    assert not guard.tripped
    guard.begin_attempt(_call("retry"), SimpleNamespace(cancellation_manager=cm))
    guard(answer)
    assert not guard.tripped and cm.skipped == []


def test_one_quote_restated_in_new_words():
    quote = "line 9: called about the passport"
    restated = [_item(f"Passport detail {i}: the {_TOPICS[i % 26]} angle", quote)
                for i in range(40)]
    guard = _stream(_answer(_genuine(20) + restated))
    assert guard.tripped


def test_paraphrase_loop():
    base = "the author spent the whole evening fixing the old garden shed roof"
    para = [_item(f"{base} {w}", f"line {i}: shed") for i, w in
            enumerate(["again", "today", "slowly", "alone", "carefully"] * 10)]
    guard = _stream(_answer(_genuine(20) + para))
    assert guard.tripped


def test_genuine_answer_never_trips():
    guard = _stream(_answer(_genuine(400)))
    assert not guard.tripped
    # Split summaries are not items.
    assert guard.items_seen == 400


def test_distinct_non_latin_summaries_never_trip():
    items = [_item(f"東京の{n}番目の会議で{k}について話した", f"第{n}行")
             for n, k in enumerate(["予算", "旅行", "家族", "仕事", "健康", "引越し",
                                    "車", "学校", "友人", "料理", "音楽", "庭",
                                    "銀行", "病院", "結婚", "誕生日", "映画", "本",
                                    "猫", "雨", "海", "山"])]
    guard = _stream(_answer(items))
    assert not guard.tripped and guard.items_seen == 22


def test_repeated_non_latin_summary_trips():
    loop = [_item("夫は東京で働いている", "第1行")] * 60
    assert _stream(_answer(_genuine(10) + loop)).tripped


def test_word_summary_as_a_value_does_not_stall_detection():
    loop = [_item("Same fact.", "summary")] * 60
    guard = _stream(_answer(_genuine(5) + loop), chunk=40)
    assert guard.tripped and guard.items_seen <= 5 + 20


def test_escaped_unicode_summaries_compare_as_text():
    distinct = json.dumps({"items": [_item(f"会議{n}: {k}", f"第{n}行") for n, k in
                                     enumerate("予算 旅行 家族 仕事 健康 車 学校 友人 料理 音楽 "
                                               "庭 銀行 病院 結婚 映画 本 猫 雨 海 山 川 空".split())]},
                          ensure_ascii=True)
    assert "\\u" in distinct
    assert not _stream(distinct).tripped
    looping = json.dumps({"items": [_item("夫は東京で働いている", "第1行")] * 60},
                         ensure_ascii=True)
    assert _stream(looping).tripped


def test_verdict_rows_are_not_items():
    verdicts = [{"fact_id": f"f{i}", "verdict": "partially_valid",
                 "summary": "Corrected wording."} for i in range(60)]
    answer = json.dumps({"split_summaries": [], "items": _genuine(10),
                         "verdicts": verdicts}, indent=2)
    assert not _stream(answer).tripped


def test_word_verdicts_as_a_value_does_not_end_the_item_list():
    loop = [_item("Same fact.", "verdicts")] * 60
    guard = _stream(_answer(_genuine(5) + loop), chunk=40)
    assert guard.tripped and guard.items_seen <= 5 + 20


def test_fenced_bare_array_is_read_as_items():
    loop = json.dumps(_genuine(5) + [_item("Same fact.", "line 1")] * 60)
    guard = _stream("```json\n" + loop + "\n```")
    assert guard.tripped and guard.items_seen <= 5 + 20


def test_one_char_chunks_split_every_token():
    loop = _answer(_genuine(5) + [_item("Same \"quoted\" fact.", "line 1")] * 60)
    guard = _stream(loop, chunk=1)
    assert guard.tripped and guard.items_seen <= 5 + 20


def test_unfinished_summary_header_stays_bounded():
    def run(n):
        guard = RepeatGuard(_call(), SimpleNamespace(cancellation_manager=_CM()))
        guard('{"items": [{"summary": ')
        t0 = time.perf_counter()
        for _ in range(n):
            guard(" " * 60)
        return time.perf_counter() - t0, guard
    (small, _), (large, guard) = run(2_000), run(8_000)
    assert large < small * 8                  # linear, not quadratic
    assert guard._capture is None and not guard.tripped   # nothing buffered


def test_long_stream_without_items_scans_linearly():
    def seconds(n):
        guard = RepeatGuard(_call(), SimpleNamespace(cancellation_manager=_CM()))
        t0 = time.perf_counter()
        for _ in range(n):
            guard("lorem ipsum dolor sit amet, " * 2)
        return time.perf_counter() - t0
    small, large = seconds(5_000), seconds(20_000)
    assert large < small * 8   # quadratic scanning would be ~16x


def test_each_attempt_starts_fresh_and_stops_itself():
    cm = _CM()
    first, retry = _call("first"), _call("retry")
    guard = RepeatGuard(first, SimpleNamespace(cancellation_manager=cm))
    guard("{ half an answer from an attempt that failed on load")
    guard.begin_attempt(retry, SimpleNamespace(cancellation_manager=cm))
    loop = _answer(_genuine(5) + [_item("Same fact.", "line 1")] * 100)
    for i in range(0, len(loop), 40):
        guard(loop[i:i + 40])
        if guard.tripped:
            break
    assert guard.tripped and cm.skipped == ["retry"]
    # Only the retry's stream was counted and scanned.
    assert guard.chars_seen < len(loop) and guard.items_seen <= 5 + 20


def test_guard_stop_is_reported_as_a_cap_hit_not_a_user_skip():
    call = _call()
    assert stop_status(call) is None                       # no guard
    guard = _stream(_answer(_genuine(5) + [_item("Same fact.", "line 1")] * 100),
                    call=call)
    call.stream_handler = guard
    assert guard.tripped and stop_status(call) == LlmStatus.CAP_HIT


def test_forwards_every_chunk_and_keeps_full_text():
    text = _answer(_genuine(30))
    seen: list[str] = []
    guard = RepeatGuard(_call(), None)
    guard.downstream = seen.append
    for i in range(0, len(text), 11):
        guard(text[i:i + 11])
    assert "".join(seen) == text and guard.chars_seen == len(text)


@pytest.mark.skipif(not _LOOP_FIXTURES.is_dir(), reason="local data dir absent")
@pytest.mark.parametrize("name", sorted(p.stem for p in _LOOP_FIXTURES.glob("*.json"))
                         if _LOOP_FIXTURES.is_dir() else [])
def test_real_loop_answers_trip_early(name):
    rec = json.loads((_LOOP_FIXTURES / f"{name}.json").read_text())
    guard = _stream(rec["response"], chunk=40)
    assert guard.tripped
    assert guard.chars_seen < len(rec["response"]) / 2
