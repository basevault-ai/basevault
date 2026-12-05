"""The per-call vault-publish seam in the pipeline driver.

The incremental vault mirror was STAGE-grained (``_stage_publish_hooks``
on ``on_stage_done``): a stage where only some calls resolve published
nothing until the whole stage closed, so a successful extraction call's
facts sat in the run dir invisible to the vault. ``_split_publish_hook``
rides the finer ``on_split_complete`` channel so every resolved call
mirrors the moment its facts land — that is what these tests pin.
"""
from __future__ import annotations

import threading

from engine.jobs.pipeline_job_driver import _split_publish_hook


def test_publishes_after_every_call():
    calls = []
    inner = _split_publish_hook(
        lambda doc, items, summaries=None: calls.append(("persist", doc)),
        lambda: calls.append(("publish", None)),
    )
    inner("docA", [1, 2], {})
    inner("docB", [3], {})
    # Each call: persist THEN publish — one publish per resolved call, not
    # batched at stage end.
    assert calls == [
        ("persist", "docA"), ("publish", None),
        ("persist", "docB"), ("publish", None),
    ]


def test_persist_runs_before_publish():
    # The vault must never mirror a call whose facts aren't on disk yet.
    order = []
    inner = _split_publish_hook(
        lambda *a, **k: order.append("persist"),
        lambda: order.append("publish"),
    )
    inner("doc", [], {})
    assert order == ["persist", "publish"]


def test_forwards_exact_args():
    seen = {}
    inner = _split_publish_hook(
        lambda doc, items, summaries=None: seen.update(
            doc=doc, items=items, summaries=summaries),
        lambda: None,
    )
    inner("d", ["it"], {"s": 1})
    assert seen == {"doc": "d", "items": ["it"], "summaries": {"s": 1}}


def test_publish_failure_is_swallowed_and_persist_still_ran():
    # Best-effort mirror: a publish error must not orphan the run (the
    # split callback is a fire-and-forget Future done-callback upstream).
    ran = []

    def _boom():
        raise RuntimeError("vault write failed")

    inner = _split_publish_hook(lambda *a, **k: ran.append(True), _boom)
    inner("doc", [], {})          # must not raise
    assert ran == [True]


def test_concurrent_calls_serialize_publishes():
    # on_split_complete fires from Future done-callbacks on executor
    # threads, so N calls hit the wrapped hook concurrently. Every publish
    # must run (none dropped) and none may overlap (they race on the shared
    # vault dir) — the earlier live run lost a publish to exactly this race.
    overlaps = []
    inside = [0]
    lock = threading.Lock()
    done = [0]

    def _publish():
        with lock:
            inside[0] += 1
            if inside[0] > 1:
                overlaps.append(True)
        done[0] += 1               # not thread-safe on purpose: the hook's
        with lock:                  # own serialization must protect it
            inside[0] -= 1

    inner = _split_publish_hook(lambda *a, **k: None, _publish)
    threads = [threading.Thread(target=inner, args=("d", [], {}))
               for _ in range(16)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert done[0] == 16           # every call published — none dropped
    assert overlaps == []          # never two publishes at once
