"""End-to-end pipeline test with mocked LLM calls.

Patches complete() in every stage module with canned JSON responses, then runs
runner.run() and asserts the expected intermediate + vault artifacts appear.
No real LLM, no real data — fast enough for the default `pytest` run, so this
is a unit test, not an integration test.
"""
import json


from .conftest import _wrap


# ── Canned LLM responses keyed by prompt content ──────────────────────────────

def _fake_complete(messages, **kwargs):
    body = messages[-1]["content"]

    # Content extractor — must produce a verbatim quote present in the doc.
    if "DOCUMENT [" in body:
        return _wrap(json.dumps([{
            "type": "fact",
            "summary": "Alice signed a contract",
            "evidence": [{
                "text": "Alice signed the contract.",
                "source_ref": "fixture",
            }],
            "occurred_at": "2026-04-15",
            "occurred_at_text": None,
            "entities": [{"name": "Alice", "entity_type": "person",
                          "role": "subject"}],
            "topics": ["work"],
            "tags": [],
            "confidence": 0.9,
        }]), **kwargs)

    # Entities stage — single-call per run. Matches on the task prompt.
    if "Subject to resolve:" in body and "INPUT GROUPS" in body:
        return _wrap(json.dumps({
            "subject_group_id": "g1",
            "entities": [{
                "group_id": "g1",
                "canonical_name": "Alice",
                "role": "subject",
                "description": "Author of the corpus.",
            }],
            "merges": [],
            "relations": [],
        }), **kwargs)

    # Patterns / insights / actions — not enough input to trigger any.
    # Default empty returns keep the e2e test fast and deterministic.
    if body.strip().startswith("Today"):
        # Actions prompt
        return _wrap(json.dumps({"actions": []}), **kwargs)
    if "cross_domain" in body and "critical" in body:
        # Insights prompt
        return _wrap(json.dumps({"cross_domain": [], "critical": []}), **kwargs)
    # Patterns prompt
    return _wrap("[]", **kwargs)


# ── Test ──────────────────────────────────────────────────────────────────────

def _redirect_roots(monkeypatch, tmp_path):
    """Point the jobs root and runner's _VAULT_ROOT at tmp and clear any
    pre-existing run env vars so each test gets a fresh run."""
    from engine import runner
    monkeypatch.setenv("BASEVAULT_JOBS_ROOT", str(tmp_path / "jobs"))
    monkeypatch.setattr(runner, "_VAULT_ROOT", tmp_path / "vault")
    for k in (
        "BASEVAULT_SESSION", "BASEVAULT_EVAL_ID",
        "BASEVAULT_RUN_NAME", "BASEVAULT_AGENT", "BASEVAULT_SWEEP_ID",
    ):
        monkeypatch.delenv(k, raising=False)




def test_pipeline_handles_empty_input(tmp_path, monkeypatch):
    """An input that yields no docs (e.g., empty file) should error cleanly."""
    fixture = tmp_path / "empty.txt"
    fixture.write_text("", encoding="utf-8")

    _redirect_roots(monkeypatch, tmp_path)
    monkeypatch.setenv("BASEVAULT_RUN_NAME", "empty-local")
    monkeypatch.setenv("BASEVAULT_AGENT", "experiment")

    # Empty fixture still produces a Document with empty content; ingest will
    # return one doc, split_documents drops empty, leaving zero parents.
    # The pipeline shouldn't crash even when there's nothing to extract.
    from engine import runner
    runner.run([str(fixture)], "local", subject="Alice")




def test_budget_header_survives_str_extension_mode(tmp_path, monkeypatch):
    """Regression for #961: the Budget-header log block raw-accessed
    `mode.value` / `_spec.provider.value`, which AttributeErrors when an
    extension mode (the eval tree's str-keyed "test" path) passes `mode`
    as a bare `str` and pins a str-tagged provider. The Mode-enum modes
    (local/tee) never hit this; the str-mode path died at the header.

    Drives run() with a minimal str-keyed extension mode + non-production
    provider — the shape testing/eval/_eval_specs registers for its
    non-attested cloud backend, reproduced inline so the lock doesn't
    depend on the eval tree. An empty fixture yields zero parents (no LLM
    stage calls, nothing dispatched), but the run still walks the full
    preflight + Budget-header block where the bug lived. Pre-fix:
    AttributeError; post-fix: clean."""
    from engine.ollama_provider import OllamaProvider
    from engine.models import (
        _EXTENSION_MODE_SPECS,
        PipelineModelSpec,
        register_mode_spec,
    )

    label = "test-ext-961"
    register_mode_spec(label, PipelineModelSpec(
        OllamaProvider(), "ext/fake-model", 8_000, max_parallelism=1,
    ))
    try:
        _redirect_roots(monkeypatch, tmp_path)
        monkeypatch.setenv("BASEVAULT_RUN_NAME", "str-mode-961")
        monkeypatch.setenv("BASEVAULT_AGENT", "experiment")

        fixture = tmp_path / "empty.txt"
        fixture.write_text("", encoding="utf-8")

        from engine import runner
        runner.run([str(fixture)], label, subject="Alice")
    finally:
        _EXTENSION_MODE_SPECS.pop(label, None)




def _fake_complete_fanout(messages, **kwargs):
    """Variant emitting ONE fact filed under two categories (a fan-out)
    that mentions Alice — the cross-category duplicate case."""
    body = messages[-1]["content"]
    if "DOCUMENT [" in body:
        return _wrap(json.dumps([{
            "type": "emotion",
            "summary": "Alice felt repulsion at the paintings",
            "evidence": [{
                "text": "Alice signed the contract.",
                "source_ref": "fixture",
            }],
            "occurred_at": "2026-04-15",
            "occurred_at_text": None,
            "entities": [{"name": "Alice", "entity_type": "person",
                          "role": "subject"}],
            "topics": ["travel", "spirituality"],
            "tags": [],
            "confidence": 0.9,
        }]), **kwargs)
    if "Subject to resolve:" in body and "INPUT GROUPS" in body:
        return _wrap(json.dumps({
            "subject_group_id": "g1",
            "entities": [{
                "group_id": "g1",
                "canonical_name": "Alice",
                "role": "subject",
                "description": "Author of the corpus.",
            }],
            "merges": [],
            "relations": [],
        }), **kwargs)
    if body.strip().startswith("Today"):
        return _wrap(json.dumps({"actions": []}), **kwargs)
    if "cross_domain" in body and "critical" in body:
        return _wrap(json.dumps({"cross_domain": [], "critical": []}), **kwargs)
    return _wrap("[]", **kwargs)






# ── entities per-entity files: Phase 1 / Phase 2 / Phase 3 timing ────────────

def _two_entity_fake_complete(messages, **kwargs):
    """Variant of `_fake_complete` that emits two entities (Alice + Bob)
    with a relation_candidate, plus an LLM annotation for each. Used by
    the per-entity-file timing tests below to exercise both per-group
    Phase 1 writes (with candidate_relations) and Phase 2 enrichment
    (description + finalized relations)."""
    body = messages[-1]["content"]
    if "DOCUMENT [" in body:
        return _wrap(json.dumps([{
            "type": "fact",
            "summary": "Alice met Bob at the cafe",
            "evidence": [{
                "text": "Alice met Bob at the cafe.",
                "source_ref": "fixture",
            }],
            "occurred_at": "2026-04-15",
            "occurred_at_text": None,
            "entities": [
                {"name": "Alice", "entity_type": "person", "role": "subject"},
                {"name": "Bob", "entity_type": "person", "role": "object"},
            ],
            "topics": ["work"],
            "tags": [],
            "confidence": 0.9,
            "relation_candidate": {
                "from": "Alice", "to": "Bob",
                "verb": "met", "confidence": 0.9,
            },
        }]), **kwargs)
    # Per-entity batch prompt — fires once per batch, returns LLM
    # annotations for each group in the batch.
    if "Subject (CLI hint" in body and "ENTITIES IN THIS BATCH" in body:
        return _wrap(json.dumps({
            "entities": [
                {
                    "group_id": "g1",
                    "canonical_name": "Alice",
                    "role": "subject",
                    "description": "Author of the corpus.",
                    "is_subject_likelihood": 0.95,
                    "relations": [
                        {"to_id": "g2", "verb": "met", "confidence": 0.9},
                    ],
                },
                {
                    "group_id": "g2",
                    "canonical_name": "Bob",
                    "role": "friend",
                    "description": "Friend of the subject.",
                    "is_subject_likelihood": 0.05,
                    "relations": [],
                },
            ],
        }), **kwargs)
    # Dedupe prompt — be conservative, no merges.
    if "canonical entity rows" in body and "Find pairs" in body:
        return _wrap(json.dumps({"merges": []}), **kwargs)
    if body.strip().startswith("Today"):
        return _wrap(json.dumps({"actions": []}), **kwargs)
    if "cross_domain" in body and "critical" in body:
        return _wrap(json.dumps({"cross_domain": [], "critical": []}), **kwargs)
    return _wrap("[]", **kwargs)










# ── Content e2e: the full seam path (regression: #1029 missing returns) ──────

def test_pipeline_content_reaches_done_through_all_segments(tmp_path, monkeypatch):
    """Drive runner.run() with CONTENT (not an empty fixture) through every
    stage segment on a scripted kernel provider, and assert the run reaches
    the terminal marker with real stage artifacts on disk.

    Locks the seam contract the empty-input tests can't: each
    run_*_stage/segment function must RETURN its stage output — a segment
    that falls off its end hands None to the next stage and a live run
    dies mid-pipeline while the empty-input paths stay green (exactly how
    the missing-return bug shipped)."""
    import json as _json
    from kernel.abstractions import InferenceProvider, LlmResponse
    from kernel.enums import PhaseName
    from engine.models import (
        _EXTENSION_MODE_SPECS,
        PipelineModelSpec,
        register_mode_spec,
    )

    envelope = _json.dumps({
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
            return "scripted-e2e"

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

    label = "test-e2e-content"
    register_mode_spec(label, PipelineModelSpec(
        _Scripted(), "scripted/e2e", 131_000, max_parallelism=2,
    ))
    try:
        _redirect_roots(monkeypatch, tmp_path)
        monkeypatch.setenv("BASEVAULT_RUN_NAME", "content-e2e")
        monkeypatch.setenv("BASEVAULT_AGENT", "experiment")

        fixture = tmp_path / "journal.txt"
        fixture.write_text(
            "Alice signed the Acme contract. " * 30, encoding="utf-8")

        from engine import runner
        runner.run([str(fixture)], label, subject="Alice")

        run_dirs = list((tmp_path / "jobs" / "full-pipeline").iterdir())
        assert len(run_dirs) == 1
        rd = run_dirs[0]
        # Terminal record: cycle_end is emitted at interpreter exit
        # (atexit) so it can't be asserted in-process; the reliable
        # in-process signals are (a) NO cycle_error event and (b) the
        # run.log DONE banner the terminal path writes.
        events = [
            _json.loads(line).get("event")
            for line in (rd / "llm-calls.jsonl").read_text(
                encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert "cycle_error" not in events, events[-5:]
        assert "── DONE:" in (rd / "run.log").read_text(encoding="utf-8")
        # Every segment left its stage artifact.
        assert (rd / "stages" / "03-extraction" / "phase_1_marker.json").exists()
        assert (rd / "stages" / "03-extraction" / "facts" / "work.jsonl").exists()
        assert (rd / "stages" / "04-entities" / "phase_1_marker.json").exists()
        assert (rd / "stages" / "05-patterns" / "phase_1_marker.json").exists()
        assert (rd / "stages" / "06-insights" / "phase_1_marker.json").exists()
        assert (rd / "stages" / "07-actions" / "phase_1_marker.json").exists()
        assert (rd / "stages" / "08-embeddings" / "phase_1_marker.json").exists()
        assert (rd / "stages" / "08-embeddings" / "vectors.db").exists()
    finally:
        _EXTENSION_MODE_SPECS.pop(label, None)


def test_extract_empty_aborts_remaining_phases(tmp_path, monkeypatch):
    """The extract-empty early terminal, end-to-end through the one
    Job.run: when the splitter yields no documents, the splitter
    boundary hook aborts the job's remaining phases via the kernel
    cancellation manager and the root closes out completed-empty —
    the done-line with zero counts, run marked completed, NO downstream
    stage artifacts, no cycle_error. This is the load-bearing terminal
    the dissolution rides on the pre-existing aborted() guard."""
    import json as _json
    from kernel.abstractions import InferenceProvider, LlmResponse
    from engine.models import (
        _EXTENSION_MODE_SPECS,
        PipelineModelSpec,
        register_mode_spec,
    )

    class _NeverCalled(InferenceProvider):
        def name(self):
            return "scripted-empty"

        def run(self, call, execution_env) -> LlmResponse:
            raise AssertionError(
                "no LLM call may fire after the extract-empty abort"
            )

        def attestations(self, models):
            return []

        def inject_errors(self, phase, errors):
            pass

    label = "test-extract-empty"
    register_mode_spec(label, PipelineModelSpec(
        _NeverCalled(), "scripted/empty", 131_000, max_parallelism=2,
    ))
    try:
        _redirect_roots(monkeypatch, tmp_path)
        monkeypatch.setenv("BASEVAULT_RUN_NAME", "extract-empty-e2e")
        monkeypatch.setenv("BASEVAULT_AGENT", "experiment")
        # Deterministic trigger: the splitter yields nothing (the
        # abort path under test starts at its boundary hook).
        import engine.phases.ingestion_splitter as _splitter_phase
        monkeypatch.setattr(
            _splitter_phase, "split_documents", lambda *a, **k: [])

        fixture = tmp_path / "journal.txt"
        fixture.write_text("Some content that splits to nothing.",
                           encoding="utf-8")

        import io
        from contextlib import redirect_stdout
        from engine import runner
        buf = io.StringIO()
        with redirect_stdout(buf):
            runner.run([str(fixture)], label, subject="Alice")

        # The completed-empty done-line printed with zero counts.
        done_lines = [
            _json.loads(line) for line in buf.getvalue().splitlines()
            if line.strip().startswith("{") and '"stage": "done"' in line
        ]
        assert done_lines and done_lines[-1]["facts"] == 0, buf.getvalue()[-500:]

        run_dirs = list((tmp_path / "jobs" / "full-pipeline").iterdir())
        assert len(run_dirs) == 1
        rd = run_dirs[0]
        # No downstream stage artifacts — the phases after the splitter
        # were aborted, not run.
        assert not (rd / "stages" / "04-entities" / "phase_3_marker.json").exists()
        assert not (rd / "stages" / "08-embeddings" / "vectors.db").exists()
        events = [
            _json.loads(line).get("event")
            for line in (rd / "llm-calls.jsonl").read_text(
                encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert "cycle_error" not in events, events[-5:]
    finally:
        _EXTENSION_MODE_SPECS.pop(label, None)
