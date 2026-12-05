"""A stage's carried output is reused only under the model that produced it.

Covers the routing the env records per cycle, the record written at
publish, the extraction carry (prior state per source) and the synthesis
carry (prior state dirs per stage), including vault dirs from before the
record existed."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from engine import produced_by as PB

DEFAULT = {"extract": "deepseek-v4-1-flash", "entities": "deepseek-v4-1-flash",
           "entities_dedupe": "gemma4-31b", "patterns": "glm-5-3",
           "insights": "glm-5-3", "actions": "glm-5-3"}


@pytest.fixture()
def roots(tmp_path, monkeypatch):
    monkeypatch.setenv("BASEVAULT_VAULT_DIR", str(tmp_path / "vault"))
    monkeypatch.setenv("BASEVAULT_JOBS_ROOT", str(tmp_path / "jobs"))
    monkeypatch.setenv("BASEVAULT_JOBS_MANIFEST", str(tmp_path / "jobs.json"))
    return tmp_path


def _routing(reasoning: dict | None = None, **models) -> dict:
    return {stage: [{"model": model,
                     "reasoning": bool((reasoning or {}).get(stage))}]
            for stage, model in {**DEFAULT, **models}.items()}


def _kind_dir(root: Path, name: str) -> Path:
    """A run's job type folder; these tests name each run after its kind."""
    kind = ("consolidation" if name.startswith("consol")
            else "ingestion-fast" if name.startswith("fast")
            else "ingestion-full")
    return root / "jobs" / kind / name


def _run(root: Path, name: str, reasoning: dict | None = None, **models) -> Path:
    """A run dir whose env registered stages to ``models`` (one cycle)."""
    run = _kind_dir(root, name)
    run.mkdir(parents=True, exist_ok=True)
    PB.record_cycle(run, _routing(reasoning, **models))
    return run


def _old_run(root: Path, name: str, **models) -> Path:
    """A run from before the record: only its start-of-run config snapshot."""
    run = _kind_dir(root, name)
    run.mkdir(parents=True)
    (run / "config.json").write_text(json.dumps({"run_config": {
        "stage_models": {**DEFAULT, **models}, "stage_reasoning": {},
    }}), encoding="utf-8")
    return run


def _file_with_facts(src: str) -> Path:
    """A source's canonical vault dir with one clean document and its facts,
    as a completed full ingestion leaves it (no record written)."""
    from engine.vault import file_state_dir
    d = file_state_dir(src)
    docs = d / "stages" / "00-ingestion" / "documents"
    docs.mkdir(parents=True)
    (docs / "notes.md").write_text("body\n", encoding="utf-8")
    facts = d / "stages" / "03-extraction" / "facts"
    facts.mkdir(parents=True)
    (facts / "work.jsonl").write_text('{"id": "f1"}\n', encoding="utf-8")
    return d


def _stamp(d: Path, run: Path) -> None:
    PB.stamp(d / "stages", PB.run_producers(run))


# ── the record ───────────────────────────────────────────────────────────────


LOCAL_OLLAMA = {"mode": "local", "local_backend": "ollama",
                "local_model": "qwen3.5:9b",
                "stage_models": {"extract": {"model": "gemma4-31b",
                                             "reasoning": True}}}


@pytest.mark.parametrize("mode_name, cfg", [("TEE", None),
                                            ("LOCAL", LOCAL_OLLAMA)])
def test_env_records_the_routing_it_registers(tmp_path, monkeypatch,
                                               mode_name, cfg):
    """What the record says is what the env executes, phase by phase,
    including Local, where the model and reasoning resolve differently from
    the configured cloud rows."""
    import engine.models as M
    from engine.env import build_env
    from engine.models import Mode, _stage_key_for_phase

    if cfg is not None:
        monkeypatch.setattr(M, "_read_config", lambda: cfg)
    env = build_env(getattr(Mode, mode_name), caching=False, run_dir=tmp_path)
    current = PB.run_routing(tmp_path)
    registered = {_stage_key_for_phase(pn): {"model": spec.model(),
                                              "reasoning": thinking}
                  for pn, (spec, _fb, thinking) in env._execution_specs.items()
                  if _stage_key_for_phase(pn) in current}
    assert set(PB.SYNTHESIS_ORDER) | {"extract"} <= set(current)
    assert registered == current
    assert PB.run_producers(tmp_path) == current


def test_resume_under_other_settings_marks_the_moved_stages_mixed(roots):
    """A resumed cycle that runs extraction on another model leaves output
    from two models: the record says mixed, and nothing matches it."""
    from engine.incremental import prior_state_for_sources
    run = _run(roots, "job-1")
    PB.record_cycle(run, _routing(extract="gemma4-31b"))  # the resume cycle
    produced = PB.run_producers(run)
    assert produced["extract"] == PB.MIXED
    assert produced["patterns"] == {"model": "glm-5-3", "reasoning": False}
    assert PB.run_routing(run)["extract"]["model"] == "gemma4-31b"

    d = _file_with_facts("/in/notes.md")
    _stamp(d, run)
    for model in ("deepseek-v4-1-flash", "gemma4-31b"):
        later = _run(roots, f"refresh-{model}", extract=model)
        assert prior_state_for_sources(["/in/notes.md"],
                                       run_dir=later)["facts_dirs"] == []


def test_first_resume_after_upgrade_never_certifies_old_checkpoints(roots):
    """A run paused before the record existed resumes with completed
    extraction from an unknown model and no producers.json: whatever this
    cycle runs, the published facts are mixed and no refresh carries them."""
    from engine.env import build_env
    from engine.incremental import prior_state_for_sources
    from engine.models import Mode
    from engine.vault import publish_file_state

    run = _kind_dir(roots, "paused-before-upgrade")
    facts = run / "stages" / "03-extraction" / "facts"
    facts.mkdir(parents=True)
    (facts / "work.jsonl").write_text(
        '{"id": "f1", "evidence": [{"file_path": "notes.md"}]}\n')
    build_env(Mode.TEE, caching=False, run_dir=run, resumed=True)
    assert PB.run_producers(run)["extract"] == PB.MIXED

    d = publish_file_state("/in/notes.md", run, {"notes.md"},
                           single_file_job=True)
    docs = d / "stages" / "00-ingestion" / "documents"
    docs.mkdir(parents=True)
    (docs / "notes.md").write_text("body\n")
    current = PB.run_routing(run)["extract"]["model"]
    for model in (current, "gemma4-31b"):
        later = _run(roots, f"refresh-{model}", extract=model)
        assert prior_state_for_sources(["/in/notes.md"],
                                       run_dir=later)["facts_dirs"] == []


def test_publish_records_each_stage_producer(roots):
    from engine.vault import publish_set_state
    run = _run(roots, "job-1", reasoning={"patterns": True})
    for stage in ("00-ingestion", "03-extraction", "04-entities", "05-patterns"):
        (run / "stages" / stage).mkdir(parents=True)
        (run / "stages" / stage / "x.json").write_text("{}", encoding="utf-8")
    d = publish_set_state("vault", run)

    def rec(stage):
        return json.loads((d / "stages" / stage / PB.RECORD).read_text())

    # A set's extraction is a copy of its members' facts: no producer.
    assert not (d / "stages" / "03-extraction" / PB.RECORD).exists()
    assert rec("04-entities") == {
        "entities": {"model": "deepseek-v4-1-flash", "reasoning": False},
        "entities_dedupe": {"model": "gemma4-31b", "reasoning": False}}
    assert rec("05-patterns") == {"patterns": {"model": "glm-5-3",
                                               "reasoning": True}}
    assert not (d / "stages" / "00-ingestion" / PB.RECORD).exists()


def test_file_publish_records_the_extractor(roots):
    from engine.vault import publish_file_state
    run = _run(roots, "job-1", extract="gemma4-31b")
    facts = run / "stages" / "03-extraction" / "facts"
    facts.mkdir(parents=True)
    (facts / "work.jsonl").write_text(
        '{"id": "f1", "evidence": [{"file_path": "notes.md"}]}\n')
    d = publish_file_state("/in/notes.md", run, {"notes.md"},
                           single_file_job=True)
    assert json.loads((d / "stages" / "03-extraction" / PB.RECORD)
                      .read_text()) == {
        "extract": {"model": "gemma4-31b", "reasoning": False}}


def test_publish_without_a_run_record_writes_none(roots):
    from engine.vault import publish_set_state
    run = roots / "adhoc"
    (run / "stages" / "05-patterns").mkdir(parents=True)
    (run / "stages" / "05-patterns" / "x.json").write_text("{}")
    d = publish_set_state("vault", run)
    assert not (d / "stages" / "05-patterns" / PB.RECORD).exists()


# ── extraction carry ─────────────────────────────────────────────────────────


def test_extract_model_change_drops_the_prior(roots):
    from engine.incremental import prior_state_for_sources
    d = _file_with_facts("/in/notes.md")
    _stamp(d, _run(roots, "job-1"))

    same = prior_state_for_sources(["/in/notes.md"],
                                   run_dir=_run(roots, "job-2"))
    assert same["facts_dirs"] and same["doc_sha"]

    switched = prior_state_for_sources(
        ["/in/notes.md"], run_dir=_run(roots, "job-3", extract="gemma4-31b"))
    assert switched["facts_dirs"] == [] and switched["doc_sha"] == {}

    reasoning_on = prior_state_for_sources(
        ["/in/notes.md"],
        run_dir=_run(roots, "job-4", reasoning={"extract": True}))
    assert reasoning_on["facts_dirs"] == []


def test_synthesis_model_change_keeps_the_extraction_prior(roots):
    from engine.incremental import prior_state_for_sources
    d = _file_with_facts("/in/notes.md")
    _stamp(d, _run(roots, "job-1"))
    prior = prior_state_for_sources(
        ["/in/notes.md"], run_dir=_run(roots, "job-2", patterns="gemma4-31b"))
    assert prior["facts_dirs"]


def test_old_vault_dir_uses_the_producing_jobs_snapshot(roots):
    """No record: the newest completed full ingestion of the file says which
    model produced it. A fast job (no facts) never counts."""
    from engine import job_ledger
    from engine.incremental import prior_state_for_sources
    _file_with_facts("/in/notes.md")
    _old_run(roots, "full-1")                       # deepseek
    _old_run(roots, "fast-2", extract="gemma4-31b")  # later fast job, other model
    for job, kind in (("full-1", "ingestion-full"), ("fast-2", "ingestion-fast")):
        job_ledger.record_job_start(job, kind, ["/in/notes.md"])
        job_ledger.record_job_finish(job)

    kept = prior_state_for_sources(["/in/notes.md"],
                                   run_dir=_run(roots, "now-1"))
    assert kept["facts_dirs"]
    dropped = prior_state_for_sources(
        ["/in/notes.md"], run_dir=_run(roots, "now-2", extract="gemma4-31b"))
    assert dropped["facts_dirs"] == []


def test_unknown_producer_carries(roots):
    """No record and no job snapshot (or no current snapshot): carry, so an
    upgrade alone never re-extracts anything."""
    from engine.incremental import prior_state_for_sources
    _file_with_facts("/in/notes.md")
    run = _run(roots, "now", extract="gemma4-31b")
    assert prior_state_for_sources(["/in/notes.md"], run_dir=run)["facts_dirs"]
    assert prior_state_for_sources(["/in/notes.md"])["facts_dirs"]


# ── synthesis carry ──────────────────────────────────────────────────────────


def _set_dir(roots: Path, producer_run: Path) -> Path:
    d = roots / "vault" / "set-vault"
    for stage in ("04-entities", "05-patterns", "06-insights", "07-actions"):
        (d / "stages" / stage).mkdir(parents=True)
    _stamp(d, producer_run)
    return d


def test_changed_stage_and_later_stages_start_fresh(roots):
    from engine.synthesis_delta import prior_dirs_from_data
    d = _set_dir(roots, _run(roots, "consol-1"))
    data = {"prior_state_dirs": [d],
            "run_dir": _run(roots, "consol-2", patterns="gemma4-31b")}
    assert prior_dirs_from_data(data, "entities") == [d]
    assert prior_dirs_from_data(data, "entities_dedupe") == [d]
    assert prior_dirs_from_data(data, "patterns") == []
    assert prior_dirs_from_data(data, "insights") == []
    assert prior_dirs_from_data(data, "actions") == []
    assert prior_dirs_from_data(data) == [d]  # no stage → unfiltered


def test_old_set_dir_uses_the_last_consolidation_snapshot(roots):
    from engine import job_ledger
    from engine.synthesis_delta import prior_dirs_from_data
    d = roots / "vault" / "set-vault"
    (d / "stages" / "06-insights").mkdir(parents=True)
    _old_run(roots, "consol-1")
    job_ledger.record_job_start("consol-1", "consolidation", [], set_id="vault")
    job_ledger.record_job_finish("consol-1")
    same = {"prior_state_dirs": [d], "run_dir": _run(roots, "consol-2")}
    assert prior_dirs_from_data(same, "insights") == [d]
    other = {"prior_state_dirs": [d],
             "run_dir": _run(roots, "consol-3", insights="gemma4-31b")}
    assert prior_dirs_from_data(other, "insights") == []


def test_patterns_phase_resynthesizes_after_a_patterns_model_change(roots):
    """End to end through the phase: unchanged facts carry a topic's prior
    patterns under the same model, and re-synthesize under a new one."""
    from kernel.abstractions import PhaseResult

    from engine.models import Mode
    from engine.phases.patterns import PatternsPhase
    from engine.schema import EvidenceSpan, ExtractedItem

    d = _set_dir(roots, _run(roots, "consol-1"))
    pdir = d / "stages" / "05-patterns" / "patterns"
    pdir.mkdir()
    (pdir / "work.json").write_text(
        json.dumps([{"name": "Work P", "description": "prior work"}]),
        encoding="utf-8")
    fact = ExtractedItem(item_type="fact", summary="s",
                         evidence=[EvidenceSpan(text="q", source_ref="")])
    fact.lineage = "same"

    def pending(run):
        ph = PatternsPhase.__new__(PatternsPhase)
        ph.init_from_memory(PhaseResult(
            {"mode": Mode.TEE, "facts_by_topic": {"work": [fact]},
             "prior_state_dirs": [d], "run_dir": run}))
        return "work" in ph._pending

    assert not pending(_run(roots, "consol-2"))
    assert pending(_run(roots, "consol-3", patterns="gemma4-31b"))
