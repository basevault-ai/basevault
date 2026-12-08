"""Stage 2 Time Propagation: gate, parser, batching, filter, wiring."""
import json

import pytest

from kernel.enums import PhaseName

from engine.incremental import coarser_equal, merge_date
from engine.phases.timeprop import (
    _batch_prompt,
    _begins_new_file,
    _inner_file_starts,
    _mark_file_boundaries,
    _parse,
    iso_gate,
)
from engine.schema import Document, SourceType


def _doc(i, content="x"):
    return Document(id=f"f::split_{i:02d}", source_path="f", file_id="f",
                    source_type=SourceType.MD_FILE, content=content)


def _concat(files):
    """Build a concatenated-zip Document body + ``inner_boundaries`` exactly
    as ``_parse_zip`` does: per inner file a ``----- rel -----\\n`` header, the
    text, then a ``\\n\\n`` separator; ``start`` is the inner TEXT offset."""
    parts, bounds, off = [], [], 0
    for rel, text in files:
        header = f"----- {rel} -----\n"
        parts.append(header)
        off += len(header)
        bounds.append({"path": rel, "start": off, "len": len(text),
                       "source_type": "txt", "date": ""})
        parts.append(text)
        off += len(text)
        parts.append("\n\n")
        off += 2
    return "".join(parts), bounds


def _zip_split(sid, content, origin_char, bounds):
    """A concatenated-zip split with inner-file starts stamped exactly as the
    ingestion/splitter stage does (``_stamp_inner_file_starts``) — timeprop
    reads this recorded field, never the raw content."""
    from engine.incremental import inner_file_starts
    starts = inner_file_starts(content, origin_char, bounds)
    md = {"inner_boundaries": bounds}
    if starts:
        md["inner_file_starts"] = starts
    return Document(id=sid, source_path="z", file_id="z",
                    source_type=SourceType.TXT, content=content,
                    origin_char=origin_char, metadata=md)


def test_iso_gate_grammar():
    assert iso_gate("1660") == "1660"
    assert iso_gate("1660-08") == "1660-08"
    assert iso_gate("1660-08-18") == "1660-08-18"
    # non-conforming forms are dropped, never interpreted
    assert iso_gate("1659-1660") == ""
    assert iso_gate("1660-8") == ""
    assert iso_gate("JANUARY 1660") == ""
    assert iso_gate("") == ""
    assert iso_gate(None) == ""


def test_parse_requires_markers_object():
    ok = _parse(json.dumps({"markers": [{"id": 0, "date_tokens": "1660"}],
                            "carry_out": "1660"}))
    assert ok and ok["carry_out"] == "1660"
    assert _parse("prose, not json") is None
    assert _parse(json.dumps({"nope": 1})) is None


def test_batch_prompt_markers_and_context():
    p = _batch_prompt([_doc(0, "aaa"), _doc(1, "bbb")], 5, "1660-08")
    assert "CONTEXT: 1660-08" in p
    assert "<BASEVAULT SPLIT 5>\naaa" in p
    assert "<BASEVAULT SPLIT 6>\nbbb" in p
    assert "markers 5..6" in p
    assert "CONTEXT: (empty)" in _batch_prompt([_doc(0)], 0, "")


def test_batch_prompt_prior_dates_block_maps_marker_to_date():
    # docs 0 and 1 map to marker ids start+0, start+1; prior keyed by split id.
    prior = {"f::split_00": {"date": "1919-04"},
             "f::split_02": {"date": "1921"}}    # note: for the 2nd doc below
    docs = [_doc(0, "aaa"), _doc(2, "ccc")]      # ids f::split_00, f::split_02
    p = _batch_prompt(docs, 5, "", prior_dates=prior)
    # PRIOR DATES table uses the SAME marker labels as the markers, so the
    # id↔date mapping cannot drift: marker 5 → split_00's date, 6 → split_02's.
    assert "PRIOR DATES" in p
    assert "SPLIT 5 -> 1919-04" in p
    assert "SPLIT 6 -> 1921" in p
    # The document body is inside the shared PAYLOAD fence, prior block before it.
    assert "BEGIN PAYLOAD" in p and "END PAYLOAD" in p
    assert p.index("PRIOR DATES") < p.index("BEGIN PAYLOAD")
    # No prior dates → no block.
    assert "PRIOR DATES" not in _batch_prompt([_doc(0)], 0, "")


def test_prior_timeprop_dates_reads_canonical_marker(tmp_path, monkeypatch):
    import engine.vault as _vault
    from engine.phases.timeprop import prior_timeprop_dates

    fdir = tmp_path / "file-f"
    m = fdir / "stages" / "02-timeprop" / "phase_1_marker.json"
    m.parent.mkdir(parents=True)
    m.write_text(json.dumps({"splits": [
        {"split_id": "f::split_00", "date": "1919-04", "evidence": "e0"},
        {"split_id": "f::split_01", "date": "", "evidence": ""},
    ]}), encoding="utf-8")
    monkeypatch.setattr(_vault, "file_state_dir",
                        lambda src, create=False: fdir)

    out = prior_timeprop_dates(["f"])
    assert out["f::split_00"] == {"date": "1919-04", "evidence": "e0"}
    assert out["f::split_01"] == {"date": "", "evidence": ""}
    # No canonical dir → empty, never a crash.
    monkeypatch.setattr(_vault, "file_state_dir",
                        lambda src, create=False: None)
    assert prior_timeprop_dates(["f"]) == {}


def test_significance_filter_ratchet_and_propagation():
    assert coarser_equal("1660-08", "1660-08-18")
    assert not coarser_equal("1660-08", "1660-09")
    # precision gain: store richer, never propagate
    assert merge_date("1660-08", "1660-08-18") == ("1660-08-18", False)
    # precision loss: ratchet up only, never propagate
    assert merge_date("1660-08-18", "1660-08") == ("1660-08-18", False)
    # coarser-precision difference: meaningful, propagate
    assert merge_date("1660-08", "1660-09") == ("1660-09", True)
    assert merge_date("1660", "1661") == ("1661", True)
    # evidence gone: meaningful, propagate
    assert merge_date("1660-08", "") == ("", True)
    # both empty: nothing to do
    assert merge_date("", "") == ("", False)


def test_timeprop_wired_between_splitter_and_extraction():
    from engine.jobs.pipeline_job import PipelineJob
    order = [n for n, _ in PipelineJob.__dict__["phase_specs"](
        object.__new__(PipelineJob))]
    i_split = order.index(PhaseName.INGESTION_SPLITTER)
    i_tp = order.index(PhaseName.TIMEPROP)
    i_ex = order.index(PhaseName.EXTRACTION_LLM)
    assert i_split < i_tp < i_ex


def test_fast_job_runs_splitter():
    from engine.jobs.ingestion_fast_job import FastIngestJob
    job = FastIngestJob(docs=[_doc(0)], model_id="m", prior_vectors={})
    names = [n for n, _ in job.phase_specs()]
    assert PhaseName.INGESTION_SPLITTER in names
    assert names.index(PhaseName.INGESTION_SPLITTER) < names.index(
        PhaseName.EMBEDDINGS)


def test_full_pipeline_loads_splits_from_fast_marker(tmp_path):
    """Spec § Full Ingestion dataflow: fast mints splits; full loads
    them from the persisted Stage-0 marker instead of re-splitting."""
    import json



    parent = _doc(0, content="A" * 100 + "B" * 60)
    parent = type(parent)(**{**parent.__dict__, "id": "f",
                             "file_id": "f"})
    m = tmp_path / "stages" / "00-ingestion"
    m.mkdir(parents=True)
    (m / "phase_3_marker.json").write_text(json.dumps({"splits": [
        {"id": "f::split_00", "origin_char": 0, "content_len": 100,
         "date": "2026-01", "combined_count": None},
        {"id": "f::split_01", "origin_char": 100, "content_len": 60,
         "date": "", "combined_count": None},
    ]}))
    from engine.phases.ingestion_splitter import load_splits_from_marker

    state = {"all_docs": [parent], "budget_tokens": 8000,
             "run_dir": str(tmp_path)}
    docs = load_splits_from_marker(state)
    assert [d.id for d in docs] == ["f::split_00", "f::split_01"]
    assert docs[0].content == "A" * 100
    assert docs[1].content == "B" * 60
    assert docs[0].metadata["stage0_date"] == "2026-01"
    # packed splits or missing marker → deterministic fallback
    state["run_dir"] = str(tmp_path / "nope")
    assert load_splits_from_marker(state) is None


def test_extraction_injects_timeprop_date():
    from engine.phases.extraction_llm import inject_date_context
    assert inject_date_context("PROMPT", "") == "PROMPT"
    out = inject_date_context("PROMPT", "1660-08")
    assert out.startswith("Date: 1660-08")
    assert out.endswith("PROMPT")


_ONE_FACT = json.dumps({"items": [{
    "type": "fact", "summary": "Alice had lunch",
    "evidence": [{"text": "Lunch with Alice.", "source_ref": "d"}],
    "topics": ["relationships"], "affect": [], "confidence": 0.9}]})


def _extract_prompts(docs, timeprop):
    """The user prompt of every extraction call the real phase sends for
    ``docs`` with the timeprop marker ``timeprop``."""
    from engine.jobs.pipeline_job import PipelineJob
    from engine.models import Mode, PipelineModelSpec
    from kernel.abstractions import InferenceProvider, LlmResponse
    from kernel.enums import PhaseName
    from kernel.execution_env import ExecutionEnv

    sent = []

    class _Provider(InferenceProvider):
        def name(self):
            return "Tinfoil TEE"

        def run(self, call, execution_env):
            sent.append(call.messages[-1]["content"])
            return LlmResponse(None, _ONE_FACT, None, 10, 20, 0, 0, 0.01, 0.1)

        def inject_errors(self, phase, errors):
            pass

        def attestations(self, models):
            return []

    spec = PipelineModelSpec(_Provider(), "m", 128_000, max_parallelism=1,
                             output_window=131_072)
    env = ExecutionEnv()
    env.register_spec(PhaseName.EXTRACTION_LLM, spec, spec, thinking=False)
    job = PipelineJob({"docs": docs, "mode": Mode.TEE, "timeprop": timeprop},
                      only=(PhaseName.EXTRACTION_LLM,))
    job.run(job.initial_input(), env)
    return sent


def test_undated_split_takes_timeprop_date_as_document_date():
    """A split from a file with no date of its own gets timeprop's date as
    its document date, with no separate `Date:` line: the model ignores that
    line while the prompt says `Document date: unknown`, which left a split's
    facts before its first dated heading undated."""
    doc = _doc(0, content="Went climbing with Carol; forearms gave out.")
    [prompt] = _extract_prompts([doc], {doc.id: {"date": "1903-05-14"}})
    assert "Document date: 1903-05-14\n" in prompt
    assert "Document date: unknown" not in prompt
    assert not prompt.startswith("Date:")


@pytest.mark.parametrize("coarse", ["1903", "1903-05"])
def test_undated_split_with_coarse_timeprop_date_keeps_the_date_line(coarse):
    """A month or a year as the document date makes the model invent a day,
    so a coarse date stays on the `Date:` line, as before."""
    from engine.phases.extraction import _build_prompt

    doc = _doc(0, content="Lunch with Alice.")
    [prompt] = _extract_prompts([doc], {doc.id: {"date": coarse}})
    assert prompt == f"Date: {coarse}\n\n" + _build_prompt(doc)


def test_dated_split_keeps_its_own_date_and_the_date_line():
    from dataclasses import replace

    doc = replace(_doc(0, content="Lunch with Alice."), date="2026-03-05")
    [prompt] = _extract_prompts([doc], {doc.id: {"date": "2026-03"}})
    assert prompt.startswith("Date: 2026-03\n\n")
    assert "Document date: 2026-03-05\n" in prompt


def test_split_without_timeprop_date_prompt_unchanged():
    from engine.phases.extraction import _build_prompt

    doc = _doc(0, content="Lunch with Alice.")
    [prompt] = _extract_prompts([doc], {doc.id: {"date": ""}})
    assert prompt == _build_prompt(doc)
    assert "Document date: unknown\n" in prompt


def test_halve_children_keep_the_date_line():
    """A half of a retried split may start after the date moved on, so the
    split-start date stays a hint there, never its document date."""
    from unittest.mock import patch

    from engine.phases.extraction_llm import ExtractionPhase

    parent_doc = _doc(0, content="para one.\n\npara two.\n\n" * 40)
    ph = ExtractionPhase.__new__(ExtractionPhase)
    ph._state = {"timeprop": {parent_doc.id: {"date": "2026-05-02"}}}

    class _Call:
        context = parent_doc
        max_tokens = 100

    made = []
    with patch.object(ExtractionPhase, "new_call",
                      side_effect=lambda self_msgs, *a, **k: made.append(
                          self_msgs) or object()):
        ph.halve_llm_call(_Call())
    assert len(made) == 2
    for msgs in made:
        user = [m for m in msgs if m["role"] == "user"][0]
        assert user["content"].startswith("Date: 2026-05-02\n\n")
        assert "Document date: unknown\n" in user["content"]


def test_batch_of_entries_keeps_the_date_line():
    """A batch of independent entries is one split; its start date is not
    the date of the other entries."""
    from engine.phases.extraction import _build_prompt
    from engine.phases.splitter import _make_batch_document

    batch = _make_batch_document(
        [_doc(0, content="Lunch with Alice."), _doc(1, content="Ran 5k.")], 0)
    assert batch.metadata["combined_entries"] and not batch.date
    [prompt] = _extract_prompts([batch], {batch.id: {"date": "2026-03-02"}})
    assert prompt == "Date: 2026-03-02\n\n" + _build_prompt(batch)


@pytest.mark.parametrize("starts", [[40], [0, 40]],
                         ids=["file-mid-split", "file-at-start-and-mid-split"])
def test_split_with_inner_file_boundary_keeps_the_date_line(starts):
    """The split-start date does not govern text past an independent-entry
    or bundled-file boundary, so it is not made the whole split's date."""
    from dataclasses import replace

    from engine.phases.extraction import _build_prompt

    doc = replace(_doc(0, content="Lunch with Alice. " * 5),
                  metadata={"inner_file_starts": starts})
    [prompt] = _extract_prompts([doc], {doc.id: {"date": "2026-03-02"}})
    assert prompt == "Date: 2026-03-02\n\n" + _build_prompt(doc)


def test_split_opening_a_bundled_file_takes_the_date():
    from dataclasses import replace

    doc = replace(_doc(0, content="Lunch with Alice."),
                  metadata={"inner_file_starts": [0]})
    [prompt] = _extract_prompts([doc], {doc.id: {"date": "2026-03-02"}})
    assert "Document date: 2026-03-02\n" in prompt


def test_impossible_calendar_day_keeps_the_date_line():
    from engine.phases.extraction import _build_prompt

    doc = _doc(0, content="Lunch with Alice.")
    [prompt] = _extract_prompts([doc], {doc.id: {"date": "2026-02-30"}})
    assert prompt == "Date: 2026-02-30\n\n" + _build_prompt(doc)


class _FakeFuture:
    def __init__(self, payload):
        self._payload = payload

    def result(self):
        class R:
            pass
        r = R()
        r.payload = self._payload
        return [r]


class _ScriptedEnv:
    """Returns scripted payloads in order; records each call's user
    prompt so tests can assert carry seeding."""

    def __init__(self, payloads):
        self.payloads = list(payloads)
        self.prompts = []

    def run(self, call):
        self.prompts.append(call.messages[-1]["content"])
        return _FakeFuture(self.payloads.pop(0))


def _mk_phase(docs):
    from unittest.mock import patch

    from engine.phases.timeprop import TimePropPhase

    ph = TimePropPhase.__new__(TimePropPhase)
    ph._state = {"docs": docs}
    ph._docs = docs
    ph.call_count = 0
    patch_cat = patch("engine.phases.timeprop.set_call_category",
                      lambda *a, **k: None)
    patch_fire = patch("engine.phases.timeprop.fire_stage_done",
                       lambda *a, **k: None)

    def _new_call(messages, max_tokens, prev, context=None):
        class C:
            pass
        c = C()
        c.messages = messages
        c.max_tokens = max_tokens
        c.context = context
        return c
    ph.new_call = _new_call
    return ph, patch_cat, patch_fire


def test_timeprop_bisection_is_sequential_and_chains_carry():
    import json

    docs = [_doc(i, content=f"body {i}") for i in range(4)]
    good_left = json.dumps({"markers": [
        {"id": 0, "evidence": "[1660-01-05]", "date_tokens": "1660-01-05"},
        {"id": 1, "evidence": "", "date_tokens": "1660-02"},
    ], "carry_out": "1660-02"})
    good_right = json.dumps({"markers": [
        {"id": 2, "evidence": "", "date_tokens": ""},
        {"id": 3, "evidence": "[1660-05-01]", "date_tokens": "1660-05-01"},
    ], "carry_out": "1660-05"})
    env = _ScriptedEnv(["NOT JSON AT ALL", good_left, good_right])
    ph, p1, p2 = _mk_phase(docs)
    with p1, p2:
        rows, carry = ph._run_batch(env, docs, 0, "")
    # right half's prompt was seeded with the LEFT half's carry-out —
    # the reviewer-blocked ordering guarantee.
    assert "CONTEXT: 1660-02" in env.prompts[2]
    assert carry == "1660-05"
    assert sorted(rows) == [0, 1, 2, 3]


def test_timeprop_carry_is_marker_ordered_not_completion_ordered():
    import json

    docs = [_doc(i, content=f"body {i}") for i in range(3)]
    # markers listed OUT OF ORDER and no carry_out: the batch carry must
    # come from the highest dated marker id (2), not list position.
    resp = json.dumps({"markers": [
        {"id": 2, "evidence": "", "date_tokens": "1661-03"},
        {"id": 0, "evidence": "", "date_tokens": "1660-01"},
        {"id": 1, "evidence": "", "date_tokens": ""},
    ], "carry_out": ""})
    env = _ScriptedEnv([resp])
    ph, p1, p2 = _mk_phase(docs)
    with p1, p2:
        rows, carry = ph._run_batch(env, docs, 0, "1659")
    assert carry == "1661-03"


def test_timeprop_failed_leaf_passes_carry_through():
    docs = [_doc(0, content="x")]
    env = _ScriptedEnv(["garbage"])
    ph, p1, p2 = _mk_phase(docs)
    with p1, p2:
        rows, carry = ph._run_batch(env, docs, 0, "1660-08")
    assert rows == {} and carry == "1660-08"


def test_run_main_records_before_after_status(monkeypatch):
    """The timeprop marker records each split's dirtiness before → after:
    a CLEAN split that gets a new date flips to dirty; a dirty split stays
    dirty; a clean split with no date change stays clean."""
    import engine.vault as _vault
    monkeypatch.setattr(_vault, "file_state_dir",
                        lambda src, create=False: None)   # no prior dates
    docs = [_doc(0, "aaa"), _doc(1, "bbb"), _doc(2, "ccc")]
    resp = json.dumps({"markers": [
        {"id": 0, "evidence": "", "date_tokens": "2022-01"},  # clean+new → dirty
        {"id": 1, "evidence": "", "date_tokens": "2022-02"},  # dirty → dirty
        {"id": 2, "evidence": "", "date_tokens": ""},         # clean+none → clean
    ], "carry_out": ""})
    ph, p1, p2 = _mk_phase(docs)
    ph._state["splits_diff"] = {"f::split_00": "clean",
                                "f::split_01": "dirty",
                                "f::split_02": "clean"}
    ph._state["run_dir"] = None
    with p1, p2:
        out = ph.run_main(_ScriptedEnv([resp])).data["timeprop"]
    assert out["f::split_00"]["status_before"] == "clean"
    assert out["f::split_00"]["status_after"] == "dirty"    # new date on clean
    assert out["f::split_01"]["status_after"] == "dirty"    # dirty stays dirty
    assert out["f::split_02"]["status_after"] == "clean"    # unchanged clean


def test_timeprop_batches_cap_on_tokens_and_count(monkeypatch):
    import json


    # 3 fat splits (~simulated 20k tokens each via patched counter) must
    # NOT share one batch under the 40k cap; 5 thin ones may.
    monkeypatch.setattr("engine.tokens.count_tokens",
                        lambda s: 20_000 if "FAT" in s else 100)
    docs = [_doc(i, content="FAT " + "x" * 10) for i in range(3)]
    good = lambda ids: json.dumps({"markers": [
        {"id": i, "evidence": "", "date_tokens": ""} for i in ids],
        "carry_out": ""})
    env = _ScriptedEnv([good([0, 1]), good([2])])
    ph, p1, p2 = _mk_phase(docs)
    ph._state["run_dir"] = None
    with p1, p2:
        ph.run_main(env)
    assert len(env.prompts) == 2
    assert "<BASEVAULT SPLIT 2>" in env.prompts[1]


def test_splitter_emits_chunk_metadata():
    from engine.incremental import chunks_for_split

    sp = _doc(0, content="Alpha beta gamma. " * 50)
    rows = chunks_for_split(sp)
    assert rows and all(len(r["sha"]) == 64 and r["length"] > 0
                        for r in rows)


# ── Zip inner-file boundary reset ────────────────────────────────────────────

def test_inner_file_starts_and_marking():
    content, bounds = _concat([("a.txt", "AAA"), ("b.txt", "BBB")])
    block1 = bounds[0]["start"] + bounds[0]["len"] + 2
    d = _zip_split("z", content, 0, bounds)
    assert _inner_file_starts(d) == [0, block1]     # ints, file A leads
    marked = _mark_file_boundaries(d)
    assert marked.startswith("<BASEVAULT FILE>\n----- a.txt -----")
    assert "<BASEVAULT FILE>\n----- b.txt -----" in marked
    assert "'a.txt'" not in marked                  # no filename in the marker
    assert _begins_new_file(d)
    # A plain (non-zip) split has no recorded starts → wholly untouched.
    plain = _doc(0, "hello")
    assert _inner_file_starts(plain) == []
    assert _mark_file_boundaries(plain) == "hello"
    assert not _begins_new_file(plain)


def test_inner_file_starts_relative_to_split_origin():
    # File B, cut into its own split: its boundary lands at rel 0, file A's
    # (now in a prior split) is clipped out.
    content, bounds = _concat([("a.txt", "AAA"), ("b.txt", "BBB")])
    block1 = bounds[0]["start"] + bounds[0]["len"] + 2
    b_split = _zip_split("z::split_01", content[block1:].rstrip(), block1, bounds)
    assert _inner_file_starts(b_split) == [0]
    assert _begins_new_file(b_split)
    marked = _mark_file_boundaries(b_split)
    assert marked.startswith("<BASEVAULT FILE>\n----- b.txt -----")


def test_batch_prompt_injects_file_marker():
    content, bounds = _concat([("a.txt", "AAA"), ("b.txt", "BBB")])
    p = _batch_prompt([_zip_split("z", content, 0, bounds)], 0, "")
    assert "<BASEVAULT SPLIT 0>" in p
    assert p.count("<BASEVAULT FILE>") == 2          # one per bundled file


def test_timeprop_does_not_bleed_date_across_inner_file():
    content, bounds = _concat([("a.txt", "AAA"), ("b.txt", "BBB")])
    block1 = bounds[0]["start"] + bounds[0]["len"] + 2
    doc_a = _zip_split("z::split_00", content[:block1].rstrip(), 0, bounds)
    doc_b = _zip_split("z::split_01", content[block1:].rstrip(), block1, bounds)
    # File A dated 2020; file B states no date and no explicit carry_out.
    resp = json.dumps({"markers": [
        {"id": 0, "evidence": "[2020]", "date_tokens": "2020"},
        {"id": 1, "evidence": "", "date_tokens": ""},
    ], "carry_out": ""})
    env = _ScriptedEnv([resp])
    ph, p1, p2 = _mk_phase([doc_a, doc_b])
    with p1, p2:
        rows, carry = ph._run_batch(env, [doc_a, doc_b], 0, "")
    # 2020 must not ride past the b.txt boundary — the code fallback ignores
    # markers before the last inner-file start, and a boundary batch with no
    # post-boundary date carries nothing.
    assert carry == ""
    assert env.prompts[0].count("<BASEVAULT FILE>") == 2


def test_timeprop_no_fallback_leak_across_midsplit_boundary():
    """Two inner files packed into ONE split (A dated, B undated): even if the
    model dates the straddling split as A and omits carry_out, the code
    fallback must NOT reuse A's date as the batch carry — B's <BASEVAULT FILE>
    reset mid-split means the last inner file established no carry."""
    content, bounds = _concat([("a.txt", "AAA"), ("b.txt", "BBB")])
    one = _zip_split("z::split_00", content.rstrip(), 0, bounds)   # A+B together
    assert len(_inner_file_starts(one)) == 2 and max(_inner_file_starts(one)) > 0
    resp = json.dumps({"markers": [
        {"id": 0, "evidence": "[2020]", "date_tokens": "2020"}],
        "carry_out": ""})
    env = _ScriptedEnv([resp])
    ph, p1, p2 = _mk_phase([one])
    with p1, p2:
        rows, carry = ph._run_batch(env, [one], 0, "")
    assert carry == ""            # A's 2020 does not ride past the mid-split B


def test_timeprop_carry_in_resets_when_split_opens_new_file():
    content, bounds = _concat([("a.txt", "AAA"), ("b.txt", "BBB")])
    block1 = bounds[0]["start"] + bounds[0]["len"] + 2
    doc_b = _zip_split("z::split_01", content[block1:].rstrip(), block1, bounds)
    resp = json.dumps({"markers": [
        {"id": 0, "evidence": "", "date_tokens": ""}], "carry_out": ""})
    env = _ScriptedEnv([resp])
    ph, p1, p2 = _mk_phase([doc_b])
    with p1, p2:
        ph._run_batch(env, [doc_b], 0, "2020")     # incoming carry from file A
    # The split opens file B → CONTEXT is reset, not seeded with A's 2020.
    assert "CONTEXT: (empty)" in env.prompts[0]


def test_run_main_breaks_batch_at_inner_file_start(monkeypatch):
    import engine.vault as _vault
    monkeypatch.setattr(_vault, "file_state_dir",
                        lambda src, create=False: None)
    content, bounds = _concat([("a.txt", "AAA"), ("b.txt", "BBB")])
    block1 = bounds[0]["start"] + bounds[0]["len"] + 2
    doc_a = _zip_split("z::split_00", content[:block1].rstrip(), 0, bounds)
    doc_b = _zip_split("z::split_01", content[block1:].rstrip(), block1, bounds)
    r0 = json.dumps({"markers": [
        {"id": 0, "evidence": "[2020]", "date_tokens": "2020"}],
        "carry_out": "2020"})
    r1 = json.dumps({"markers": [
        {"id": 1, "evidence": "", "date_tokens": ""}], "carry_out": ""})
    env = _ScriptedEnv([r0, r1])
    ph, p1, p2 = _mk_phase([doc_a, doc_b])
    ph._state["run_dir"] = None
    with p1, p2:
        out = ph.run_main(env).data["timeprop"]
    # Two tiny files that would otherwise share a batch are split at the
    # inner-file boundary, and A's date does not leak onto B.
    assert len(env.prompts) == 2
    assert out["z::split_00"]["date"] == "2020"
    assert out["z::split_01"]["date"] == ""


def test_zip_concat_to_timeprop_end_to_end(tmp_path):
    """Real chain: a zip of two inner files → _parse_zip concat (one Document
    with inner_boundaries) → splitter stamps inner_file_starts → timeprop's
    prompt gets one <BASEVAULT FILE> reset per inner file."""
    import zipfile

    from engine.phases.ingestion import _parse_zip
    from engine.phases.ingestion_splitter import _stamp_inner_file_starts
    from engine.phases.splitter import split_documents

    z = tmp_path / "logs.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("2020-01-01.txt", "Woke up early. A great first day.")
        zf.writestr("2021-06-15.txt", "Moved to a new city today.")

    docs = _parse_zip(z, "logs.zip")
    assert len(docs) == 1                       # one Document keyed on the zip
    parent = docs[0]
    assert parent.metadata["inner_count"] == 2

    splits = split_documents([parent])          # small zip → one split
    _stamp_inner_file_starts(splits, [parent])
    assert splits[0].metadata["inner_file_starts"]      # recorded, not parsed

    prompt = _batch_prompt(splits, 0, "")
    assert prompt.count("<BASEVAULT FILE>") == 2
    assert "'2020-01-01.txt'" not in prompt     # filename not in the marker


def test_inner_file_starts_marker_persist_and_rehydrate(tmp_path):
    """The Stage-0 ingestion marker records which inner file starts where per
    split, and load rehydrates it — so timeprop's reset survives the fast→full
    handoff even when the split is reconstructed from disk."""
    import json

    from engine.phases.ingestion_splitter import (
        load_splits_from_marker,
        split_marker_rows,
    )

    content, bounds = _concat([("a.txt", "AAA"), ("b.txt", "BBB")])
    block1 = bounds[0]["start"] + bounds[0]["len"] + 2
    parent = _zip_split("z", content, 0, bounds)   # stamped like ingestion
    parent = type(parent)(**{**parent.__dict__, "id": "z", "file_id": "z"})

    rows = split_marker_rows([parent])
    assert rows[0]["inner_file_starts"] == [0, block1]

    m = tmp_path / "stages" / "00-ingestion"
    m.mkdir(parents=True)
    (m / "phase_3_marker.json").write_text(json.dumps({"splits": rows}))
    state = {"all_docs": [parent], "run_dir": str(tmp_path)}
    loaded = load_splits_from_marker(state)
    assert loaded is not None
    assert loaded[0].metadata["inner_file_starts"] == [0, block1]


def test_stamp_inner_file_starts_recovers_via_parent():
    """The ingestion stamp pass records starts even for a split that dropped
    inner_boundaries (carried / re-split dirty region) by looking the parent
    up by file_id — so incremental zip reuse keeps resetting."""
    from engine.phases.ingestion_splitter import _stamp_inner_file_starts

    content, bounds = _concat([("a.txt", "AAA"), ("b.txt", "BBB")])
    block1 = bounds[0]["start"] + bounds[0]["len"] + 2
    parent = Document(id="z", source_path="z", file_id="z",
                      source_type=SourceType.TXT, content=content,
                      origin_char=0, metadata={"inner_boundaries": bounds})
    carried = Document(id="z::split_01", source_path="z", file_id="z",
                       source_type=SourceType.TXT,
                       content=content[block1:].rstrip(), origin_char=block1,
                       metadata={"split_of": "z"})     # no inner_boundaries
    _stamp_inner_file_starts([carried], [parent])
    assert carried.metadata["inner_file_starts"] == [0]


def test_timeprop_reads_persisted_inner_file_starts_without_boundaries():
    """A split reconstructed from the marker carries ``inner_file_starts`` but
    need not carry ``inner_boundaries``; the reset must fire off the recorded
    field alone."""
    d = Document(id="z::split_01", source_path="z", file_id="z",
                 source_type=SourceType.TXT, content="----- b.txt -----\nBBB",
                 origin_char=999,
                 metadata={"inner_file_starts": [0]})
    assert _inner_file_starts(d) == [0]
    assert _begins_new_file(d)
    assert _mark_file_boundaries(d).startswith("<BASEVAULT FILE>\n")


def test_full_driver_seeds_fast_marker(tmp_path, monkeypatch):
    import json

    import engine.jobs.ingestion_full_job_driver as drv

    fdir = tmp_path / "vault" / "file-x"
    stage = fdir / "stages-new" / "00-ingestion"
    stage.mkdir(parents=True)
    (stage / "phase_1_marker.json").write_text("{}")
    (stage / "phase_3_marker.json").write_text(json.dumps({
        "splits": [{"id": "x::split_00", "origin_char": 0,
                    "content_len": 5, "clean": False}],
        "report": [{"id": "x"}],
        "chunks": {"x::split_00": []},
    }))
    import engine.vault as _vault
    monkeypatch.setattr(_vault, "file_state_dir",
                        lambda src, create=True: fdir)
    run_dir = tmp_path / "run"
    drv._seed_fast_stage0_marker(["/in/x.md"], run_dir)
    out = json.loads((run_dir / "stages" / "00-ingestion"
                      / "phase_3_marker.json").read_text())
    assert out["splits"][0]["id"] == "x::split_00"
    assert "chunks" in out


def test_timeprop_batches_pack_by_count_tokens_and_skip_empty(monkeypatch):
    """The packing run_main sends, and the progress plan counts: a batch
    ends at 5 splits or 40,000 tokens; a split with no text is skipped."""
    from engine.phases.timeprop import timeprop_batches

    monkeypatch.setattr("engine.tokens.count_tokens",
                        lambda s: 20_000 if "FAT" in s else 100)
    thin = [_doc(i) for i in range(12)]
    assert [len(b) for b in timeprop_batches(thin)] == [5, 5, 2]
    fat = [_doc(i, content="FAT") for i in range(3)]
    assert [len(b) for b in timeprop_batches(fat)] == [2, 1]
    assert timeprop_batches([_doc(0, content=""), _doc(1)]) == [[_doc(1)]]


def test_the_plan_counts_timeprop_calls_from_the_splits(monkeypatch):
    """After splitting, timeprop's planned calls are its packed batches:
    12 thin splits are 3 calls, not the default 1."""
    from types import SimpleNamespace

    from engine.models import Mode
    from engine.phases.extraction import _estimate_per_stage

    monkeypatch.setattr("engine.tokens.count_tokens", lambda s: 100)
    monkeypatch.setattr("engine.phases.extraction._topics_for_run",
                        lambda: ["work"])
    per_stage = _estimate_per_stage(
        SimpleNamespace(mode=Mode.TEE), [_doc(i) for i in range(12)])
    assert per_stage["timeprop"] == 3
