"""runner.run() reentrancy (#1043): two runs on two threads in ONE process.

The in-process job host (engine/job_host.py) executes every app job as a
thread inside the sidecar process, so `runner.run()` must be fully
reentrant: each invocation carries its state on a `RunState` (+ its
paired `llm_log.LlmLogState`, which rides the run's telemetry hooks to
the shared kernel scheduler threads). Pre-#1043 both modules held
run-scoped MODULE GLOBALS that concurrent runs stomped — the second run
redirected the first run's log writer, jsonl stream, progress tracker
and stat-record registry.

This test drives two full pipeline runs SIMULTANEOUSLY on a scripted
kernel provider (mirroring test_runner.py's setup: tmp
`BASEVAULT_JOBS_ROOT` pointed at tmp, tiny inputs,
an extension test mode) and asserts:

  - distinct run dirs, both reaching the terminal DONE banner;
  - each run.log contains only its own run's lines (the other run's
    name never appears);
  - each llm-calls.jsonl is its own: exactly one cycle_start carrying
    its OWN run_id, no cycle_error, and internally consistent
    begin/end pairing (unique call ids per file).
"""
from __future__ import annotations

import json
import threading

import pytest


def _redirect_roots(monkeypatch, tmp_path):
    """Point the jobs root and runner's _VAULT_ROOT at tmp and clear any
    pre-existing run env vars so each test gets a fresh run. Mirrors
    engine/tests/test_runner.py."""
    from engine import runner
    monkeypatch.setenv("BASEVAULT_JOBS_ROOT", str(tmp_path / "jobs"))
    monkeypatch.setattr(runner, "_VAULT_ROOT", tmp_path / "vault")
    for k in (
        "BASEVAULT_SESSION", "BASEVAULT_EVAL_ID",
        "BASEVAULT_RUN_NAME", "BASEVAULT_AGENT", "BASEVAULT_SWEEP_ID",
    ):
        monkeypatch.delenv(k, raising=False)


def _make_scripted_provider():
    """Scripted kernel provider covering every LLM phase — the same
    shape test_runner.py's content e2e uses, so both concurrent runs
    walk every stage segment with real kernel dispatch."""
    from kernel.abstractions import InferenceProvider, LlmResponse
    from kernel.enums import PhaseName

    envelope = json.dumps({
        "split_summaries": [{"id": "d", "summary": "gist"}],
        "items": [{
            "type": "fact",
            "summary": "Alice signed the Acme contract",
            "evidence": [{"text": "Alice signed the Acme contract.",
                          "source_ref": "fixture"}],
            "entities": [{"name": "Acme", "entity_type": "org",
                          "role": "employer"}],
            "topics": ["work"],
            "affect": [],
            "confidence": 0.9,
        }],
    })

    class _Scripted(InferenceProvider):
        def name(self):
            return "scripted-reentrancy"

        def run(self, call, execution_env) -> LlmResponse:
            phase = execution_env.phase.name()
            if phase == PhaseName.EMBEDDINGS:
                n = len(call.batch_texts) if getattr(call, "batch_texts", None) else 1
                return LlmResponse(None, [[1.0, 0.0, 0.0]] * n, None, 0, 0, 0, 0, 0.0, 0.0)
            if phase == PhaseName.EXTRACTION_LLM:
                return LlmResponse(None, envelope, None, 0, 0, 0, 0, 0.0, 0.0)
            if phase == PhaseName.ENTITY_SUMMARIZE:
                return LlmResponse(None, '{"entities": []}', None, 0, 0, 0, 0, 0.0, 0.0)
            if phase == PhaseName.ENTITY_DEDUPE:
                return LlmResponse(None, '{"merges": []}', None, 0, 0, 0, 0, 0.0, 0.0)
            if phase == PhaseName.INSIGHTS:
                return LlmResponse(None, '{"cross_domain": [], "critical": []}',
                                   None, 0, 0, 0, 0, 0.0, 0.0)
            if phase == PhaseName.ACTIONS:
                return LlmResponse(None, '{"actions": []}', None, 0, 0, 0, 0, 0.0, 0.0)
            return LlmResponse(None, "[]", None, 0, 0, 0, 0, 0.0, 0.0)

        def attestations(self, models):
            return []

        def inject_errors(self, phase, errors):
            pass

    return _Scripted()


def _events(jsonl_path):
    return [
        json.loads(line)
        for line in jsonl_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


@pytest.mark.timeout(120)
def test_two_concurrent_runs_are_isolated(tmp_path, monkeypatch):
    from engine import runner
    from engine.models import (
        _EXTENSION_MODE_SPECS,
        PipelineModelSpec,
        register_mode_spec,
    )

    label = "test-reentrancy-1043"
    register_mode_spec(label, PipelineModelSpec(
        _make_scripted_provider(), "scripted/reentrancy", 131_000,
        max_parallelism=2,
    ))
    _redirect_roots(monkeypatch, tmp_path)
    monkeypatch.setenv("BASEVAULT_AGENT", "experiment")

    names = ("2026-01-01T00-00-00Z-reea", "2026-01-01T00-00-00Z-reeb")
    fixtures = {}
    for name in names:
        f = tmp_path / f"journal-{name[-4:]}.txt"
        f.write_text("Alice signed the Acme contract. " * 30,
                     encoding="utf-8")
        fixtures[name] = f

    barrier = threading.Barrier(2, timeout=30)
    errors: dict[str, BaseException] = {}

    def _one(name: str) -> None:
        try:
            barrier.wait()  # both runs enter run() together
            runner.run(
                [str(fixtures[name])], label, subject="Alice",
                run_name=name,
            )
        except BaseException as e:  # noqa: BLE001 — surfaced below
            errors[name] = e

    threads = [
        threading.Thread(target=_one, args=(n,), name=f"run-{n[-4:]}")
        for n in names
    ]
    try:
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=90)
        assert not any(t.is_alive() for t in threads), (
            "a concurrent run() never returned (deadlock / cross-run "
            "interference)"
        )
        assert not errors, f"concurrent run(s) raised: {errors}"

        runs_root = tmp_path / "jobs" / "full-pipeline"
        run_dirs = {p.name: p for p in runs_root.iterdir() if p.is_dir()}
        assert set(run_dirs) == set(names), (
            f"expected exactly the two named run dirs, got {sorted(run_dirs)}"
        )

        for name in names:
            other = names[1] if name == names[0] else names[0]
            rd = run_dirs[name]

            # Terminal state: the DONE banner lands only when the run
            # walked every segment and marked itself completed.
            run_log = (rd / "run.log").read_text(encoding="utf-8")
            assert f"Run:     {name}" in run_log
            assert "── DONE:" in run_log, f"{name} never reached DONE"
            # Only its own run's lines: the sibling's name must never
            # leak into this run's log (pre-#1043 the second run's
            # module-global log writer captured the first run's lines).
            assert other not in run_log, (
                f"{name}'s run.log contains lines from {other}"
            )

            # Its own llm-calls.jsonl: exactly one cycle_start carrying
            # this run's id, no cycle_error, and coherent begin/end
            # pairing with per-file-unique call ids (a shared stat
            # registry would interleave the two runs' events).
            events = _events(rd / "llm-calls.jsonl")
            starts = [e for e in events if e.get("event") == "cycle_start"]
            assert len(starts) == 1, f"{name}: {len(starts)} cycle_start"
            assert starts[0]["run_id"] == name
            assert not any(e.get("event") == "cycle_error" for e in events)
            begin_ids = [e["call_id"] for e in events
                         if e.get("event") == "begin"]
            assert begin_ids, f"{name}: no LLM calls recorded"
            assert len(begin_ids) == len(set(begin_ids)), (
                f"{name}: duplicate call ids — cross-run registry stomp"
            )
            end_ids = {e["call_id"] for e in events
                       if e.get("event") == "end"}
            assert end_ids <= set(begin_ids), (
                f"{name}: end events for calls this run never began"
            )
            # Both runs produced their own stage artifacts.
            assert (rd / "stages" / "03-extraction"
                    / "phase_1_marker.json").exists()
    finally:
        for t in threads:
            t.join(timeout=5)
        _EXTENSION_MODE_SPECS.pop(label, None)
