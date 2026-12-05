"""Replace a loaded file A with a newer version of itself, B: A's state is
carried into B's vault dir as B's previous version (re-keyed by
structure), A stays loaded until B's full job completes, then A is
removed through the delete cascade."""
from __future__ import annotations

import json
import os
import random
import shutil
from pathlib import Path

import pytest

from engine import replace, vault


@pytest.fixture(autouse=True)
def _stores(tmp_path, monkeypatch):
    monkeypatch.setenv("BASEVAULT_APP_CONFIG", str(tmp_path / "config.json"))
    monkeypatch.setenv("BASEVAULT_JOBS_MANIFEST", str(tmp_path / "jobs.json"))
    monkeypatch.setenv("BASEVAULT_VAULT_DIR", str(tmp_path / "vault"))
    monkeypatch.setenv("BASEVAULT_JOBS_ROOT", str(tmp_path / "jobs"))


# ── synthetic journals ─────────────────────────────────────────────────────

_WORDS = ("river garden kiln letter bicycle cello market harbor lentil "
          "allotment canal radio lamp workshop studio grant tide fig").split()


def _entry(rng: random.Random, day: int) -> str:
    paras = [" ".join(rng.choice(_WORDS) for _ in range(60)) + "."
             for _ in range(3)]
    return f"## 2026-03-{day:02d}\n\n" + "\n\n".join(paras) + "\n"


def _snapshots():
    """A, and B = A with one edited entry plus new entries at the end."""
    rng = random.Random(1)
    entries = [_entry(rng, d) for d in range(1, 29)]
    a = "# Journal\n\n" + "\n".join(entries[:22])
    b_entries = list(entries[:22])
    b_entries[10] = b_entries[10] + "\nLater that day the clinic called.\n"
    b = "# Journal\n\n" + "\n".join(b_entries + entries[22:])
    return a, b


def _canonical(src: str, text: str) -> Path:
    """A completed vault dir shaped like the fast + full jobs publish it."""
    fid = Path(src).name
    d = vault.file_state_dir(src)
    st = d / "stages"
    (st / "00-ingestion" / "documents").mkdir(parents=True)
    (st / "00-ingestion" / "documents" / f"{fid}.md").write_text(text)
    half = len(text) // 2
    splits = [
        {"id": f"{fid}::split_00", "split_of": fid, "origin_char": 0,
         "content_len": half, "source_path": src},
        {"id": f"{fid}::split_01", "split_of": fid, "origin_char": half,
         "content_len": len(text) - half, "source_path": src},
    ]
    (st / "00-ingestion" / "phase_1_marker.json").write_text(json.dumps({
        "documents": [{"id": fid, "file_id": fid, "source_path": src,
                       "title": Path(src).stem, "content_len": len(text)}]}))
    (st / "00-ingestion" / "phase_3_marker.json").write_text(json.dumps({
        "splits": splits, "report": [{"id": fid}],
        "chunks": {s["id"]: [{"split_id": s["id"], "char_offset": 0,
                              "length": 9, "sha": "x"}] for s in splits}}))
    (st / "02-timeprop").mkdir()
    (st / "02-timeprop" / "phase_1_marker.json").write_text(json.dumps({
        "splits": [{"split_id": s["id"]} for s in splits]}))
    _facts(st, fid, text, "fact-1")
    (st / "03-extraction" / "phase_1_marker.json").write_text(json.dumps({
        "calls": [{"source_file": fid, "split_id": f"{fid}::split_00",
                   "split_summaries": [{"id": f"{fid}::split_00"}]}]}))
    (st / "04-entities" / "entities").mkdir(parents=True)
    (st / "04-entities" / "entities" / "x.jsonl").write_text(
        '{"canonical_id": "x", "evidence_fact_refs": [["other", 0]]}\n')
    return d


def _facts(stages: Path, fid: str, text: str, fact_id: str) -> None:
    (stages / "03-extraction" / "facts").mkdir(parents=True, exist_ok=True)
    fact = {"id": fact_id, "summary": f"The author named the file {fid}.",
            "evidence": [{"text": text[20:60], "ref": f"{fid}::split_00",
                          "file_path": fid, "file_offset": 20,
                          "file_length": 40}]}
    (stages / "03-extraction" / "facts" / "other.jsonl").write_text(
        json.dumps(fact) + "\n")


def _config(inputs, sets) -> None:
    vault._config_path().write_text(json.dumps(
        {"vault_files": list(inputs), "sets": sets}))


def _cfg() -> dict:
    return json.loads(vault._config_path().read_text())


def _pair(tmp_path, a_text="x" * 3000, b_text="y" * 3000,
          names=("a.md", "b.md")):
    old, new = (str(tmp_path / n) for n in names)
    Path(old).write_text(a_text)
    Path(new).write_text(b_text)
    _canonical(old, a_text)
    _config([old], {"vault": [old], "golden": [old]})
    return old, new


def _owns(src: str, fids) -> None:
    """Published state recording the document keys ``src`` owns."""
    m = vault.file_state_dir(src) / "stages" / "00-ingestion" / "phase_1_marker.json"
    m.parent.mkdir(parents=True, exist_ok=True)
    m.write_text(json.dumps({"documents": [
        {"id": f, "file_id": f, "source_path": src} for f in fids]}))


def _tree(d: Path) -> dict:
    return {str(p.relative_to(d)): p.read_bytes()
            for p in sorted(d.rglob("*")) if p.is_file()}


def _load(new: str) -> None:
    """What the page does after prepare: B joins the inputs; its own fast
    ingest puts it in the default set."""
    cfg = _cfg()
    cfg["vault_files"].append(new)
    vault._config_path().write_text(json.dumps(cfg))
    vault.auto_assign_on_ingest([new])


# ── the carried prior ──────────────────────────────────────────────────────

def test_prepare_rekeys_by_structure_and_keeps_content_byte_identical(tmp_path):
    # The file's own text mentions its name: re-keying must not touch it.
    text = ("# journal-1.md\n\nSee journal-1.md::split_00 and journal-1.md@4 "
            "— my notes. " * 40)
    old, new = _pair(tmp_path, text, text + "\nmore\n",
                     ("journal-1.md", "journal-2.md"))
    a_dir = vault.file_state_dir(old, create=False)
    a_before = _tree(a_dir)

    out = replace.prepare(old, new)

    assert out == {"stage": "done", "old": old, "new": new, "carried": 1}
    assert _tree(a_dir) == a_before                  # A is untouched
    b = vault.file_state_dir(new, create=False)
    assert not (b / "stages").exists()               # nothing of B's own
    st = b / vault.PRIOR / "stages"
    assert (st / "00-ingestion/documents/journal-2.md.md").read_bytes() == \
        a_before["stages/00-ingestion/documents/journal-1.md.md"]
    assert (st / "04-entities/entities/x.jsonl").read_bytes() == \
        a_before["stages/04-entities/entities/x.jsonl"]
    docs = json.loads((st / "00-ingestion/phase_1_marker.json").read_text())
    assert docs["documents"] == [{
        "id": "journal-2.md", "file_id": "journal-2.md", "source_path": new,
        "title": "journal-2", "content_len": len(text)}]
    m3 = json.loads((st / "00-ingestion/phase_3_marker.json").read_text())
    assert [s["id"] for s in m3["splits"]] == [
        "journal-2.md::split_00", "journal-2.md::split_01"]
    assert {s["split_of"] for s in m3["splits"]} == {"journal-2.md"}
    assert {s["source_path"] for s in m3["splits"]} == {new}
    assert sorted(m3["chunks"]) == ["journal-2.md::split_00",
                                    "journal-2.md::split_01"]
    fact = json.loads((st / "03-extraction/facts/other.jsonl").read_text())
    assert fact["id"] == "fact-1"
    assert fact["summary"] == "The author named the file journal-1.md."
    assert fact["evidence"][0]["text"] == text[20:60]
    assert fact["evidence"][0]["file_path"] == "journal-2.md"
    assert fact["evidence"][0]["ref"] == "journal-2.md::split_00"
    calls = json.loads((st / "03-extraction/phase_1_marker.json").read_text())
    assert calls["calls"][0]["source_file"] == "journal-2.md"
    tp = json.loads((st / "02-timeprop/phase_1_marker.json").read_text())
    assert [s["split_id"] for s in tp["splits"]] == [
        "journal-2.md::split_00", "journal-2.md::split_01"]
    assert replace.pending() == [{"old": old, "new": new, "done": False}]


def test_prepare_never_touches_the_source_files_or_the_config(tmp_path):
    old, new = _pair(tmp_path, "old text " * 300, "new text")
    before = _cfg()
    replace.prepare(old, new)
    assert Path(old).read_text() == "old text " * 300
    assert Path(new).read_text() == "new text"
    assert _cfg() == before


@pytest.mark.parametrize("case", ["a_not_loaded", "b_loaded", "a_unfinished",
                                  "a_already_replaced", "b_unreadable",
                                  "same_name", "name_taken",
                                  "unfinished_and_name_taken",
                                  "same_name_and_name_taken",
                                  "year_key_of_another_file",
                                  "year_key_of_the_old_file",
                                  "years_of_b_on_another_file"])
@pytest.mark.parametrize("json_ext", ["json", "JSON"])
def test_prepare_refuses_before_writing_anything(tmp_path, case, json_ext):
    (tmp_path / "other").mkdir()
    j = json_ext
    names = {"same_name": ("a.md", "other/a.md"),
             "same_name_and_name_taken": ("a.md", "other/a.md"),
             "year_key_of_another_file": (f"a.{j}", f"journal-2025.{j}"),
             "year_key_of_the_old_file": (f"journal.{j}", f"journal-2025.{j}"),
             "years_of_b_on_another_file": (f"a.{j}", f"journal.{j}"),
             }.get(case, ("a.md", "b.md"))
    old, new = _pair(tmp_path, names=names)
    third = str(tmp_path / "c.md")
    Path(third).write_text("z" * 3000)
    if case == "a_not_loaded":
        _config([new], {"vault": [new]})
    elif case == "b_loaded":
        _config([old, new], {"vault": [old, new]})
    elif case == "a_unfinished":
        (vault.file_state_dir(old, create=False) / "stages").rename(
            vault.file_state_dir(old, create=False) / "stages-new")
    elif case == "a_already_replaced":
        replace.prepare(old, third)
    elif case == "b_unreadable":
        os.unlink(new)
    elif case == "year_key_of_another_file":
        # A loaded Day One export whose 2025 entries already own B's name.
        diary = str(tmp_path / "other" / f"journal.{j}")
        Path(diary).write_text("{}")
        _owns(diary, [f"journal.{j}", f"journal-2025.{j}"])
        _config([old, diary], {"vault": [old, diary], "golden": [diary]})
    elif case == "year_key_of_the_old_file":
        # A itself owns B's name as a year key; finishing would delete it.
        _owns(old, [f"journal.{j}", f"journal-2025.{j}"])
    elif case == "years_of_b_on_another_file":
        # B's 2025 entries would be keyed like this loaded file.
        same = str(tmp_path / "other" / f"journal-2025.{j}")
        Path(same).write_text("{}")
        _config([old, same], {"vault": [old, same]})
    elif case == "unfinished_and_name_taken":
        # A never finished, so the page would load B from scratch in its
        # place: B's own name must still be free.
        (vault.file_state_dir(old, create=False) / "stages").rename(
            vault.file_state_dir(old, create=False) / "stages-new")
        same = str(tmp_path / "other" / "b.md")
        Path(same).write_text("w" * 3000)
        _load(same)
        _config([old, same], {"vault": [old, same]})
    elif case == "same_name_and_name_taken":
        # B is named like A, and like an unrelated loaded file too.
        (tmp_path / "x").mkdir()
        same = str(tmp_path / "x" / "a.md")
        Path(same).write_text("w" * 3000)
        _load(same)
        _config([old, same], {"vault": [old, same]})
    elif case == "name_taken":
        # An unrelated loaded file with B's name: they would share keys.
        same = str(tmp_path / "other" / "b.md")
        Path(same).write_text("w" * 3000)
        _config([old, same], {"vault": [old, same], "golden": [same]})
    before = _tree(tmp_path / "vault")
    with pytest.raises(replace.Refused) as refused:
        replace.prepare(old, new)
    # The page loads B from scratch in A's place on these codes alone; any
    # other refusal, a name collision above all, carries none.
    assert refused.value.code == {"a_unfinished": "not_finished",
                                  "same_name": "same_name"}.get(case)
    assert _tree(tmp_path / "vault") == before


def test_names_that_only_look_alike_are_accepted(tmp_path):
    """Snapshot numbering and dated markdown names are not Day One years."""
    (tmp_path / "x").mkdir()
    old, new = _pair(tmp_path, names=("notes-2025.md", "notes.md"))
    other = str(tmp_path / "x" / "journal-1.md")
    Path(other).write_text("v")
    cfg = _cfg()
    cfg["vault_files"].append(other)
    vault._config_path().write_text(json.dumps(cfg))
    assert replace.prepare(old, new)["stage"] == "done"


def test_a_leftover_state_of_the_unloaded_successor_is_replaced(tmp_path):
    old, new = _pair(tmp_path)
    left = vault.file_state_dir(new)
    (left / "stages-new").mkdir()
    (left / "stages-new" / "stale").write_text("from an earlier attempt")
    replace.prepare(old, new)
    b = vault.file_state_dir(new, create=False)
    assert not (b / "stages-new").exists()
    assert (b / vault.PRIOR / "stages").is_dir()


def test_rekeyed_prior_engages_the_delta_lane(tmp_path):
    """B's own text diffs against the carried prior as an EDIT of the same
    document (DIRTY, splits carried), not as a new file."""
    from engine.incremental import (DIRTY, classify_prior_splits,
                                    diff_documents, prior_state_for_sources)
    from engine.schema import Document, SourceType
    a, b = _snapshots()
    old, new = _pair(tmp_path, a, b, ("j1.md", "j2.md"))
    replace.prepare(old, new)

    prior = prior_state_for_sources([new])
    doc = Document(id="j2.md", source_path=new, source_type=SourceType.MD_FILE,
                   content=b, title="j2", date="", file_id="j2.md")
    assert diff_documents([doc], prior["doc_sha"]) == {"j2.md": DIRTY}
    carried, _ = classify_prior_splits(prior["splits"]["j2.md"], a, b)
    # The edited entry lies in A's first half; the second half carries.
    assert [c["id"] for c in carried] == ["j2.md::split_01"]


def test_successor_file_ids_cover_archive_and_per_year_keys():
    from engine.phases.ingestion import _split_dayone_file_id
    year = _split_dayone_file_id("diary.json", "2025")
    out = replace.successor_file_ids(
        ["diary.json", "diary.json::photos/a.txt", year, "unrelated.md"],
        "diary.json", "diary-v2.json")
    assert out == {
        "diary.json": "diary-v2.json",
        "diary.json::photos/a.txt": "diary-v2.json::photos/a.txt",
        year: _split_dayone_file_id("diary-v2.json", "2025"),
    }


def test_the_successors_fast_job_diffs_against_the_carried_state(tmp_path):
    """B newly joins the vault set, yet its fast job still carries: its
    prior is A's state. A plain new file does not."""
    from engine.jobs.ingestion_fast_job_driver import carry_sources
    old, new = _pair(tmp_path)
    plain = str(tmp_path / "c.md")
    Path(plain).write_text("z")
    replace.prepare(old, new)
    vault.file_state_dir(plain)
    assert carry_sources([new, plain, old], {new, plain}) == [new, old]


def test_the_carried_state_is_never_read_as_the_successors_own(tmp_path):
    """Only the previous-version readers see the prior. A B whose own fast
    job published nothing has no documents for its full job, so it can
    never complete from A's state; once B's fast job publishes, the full
    job reads B's own text."""
    from engine.jobs.ingestion_full_job_driver import (
        _fast_documents_for_source, _published_fast_stage)
    a, b = _snapshots()
    old, new = _pair(tmp_path, a, b, ("j1.md", "j2.md"))
    replace.prepare(old, new)
    b_dir = vault.file_state_dir(new, create=False)

    assert vault.prior_state_dir(new) == b_dir / vault.PRIOR
    assert _published_fast_stage(b_dir) is None
    assert _fast_documents_for_source(new) == []

    own = b_dir / "stages-new" / "00-ingestion"
    (own / "documents").mkdir(parents=True)
    (own / "documents" / "j2.md.md").write_text(b)
    (own / "phase_1_marker.json").write_text(json.dumps({"documents": [
        {"id": "j2.md", "file_id": "j2.md", "source_path": new}]}))
    docs = _fast_documents_for_source(new)
    assert [(d.file_id, d.content) for d in docs] == [("j2.md", b)]
    assert vault.prior_state_dir(new) == b_dir / vault.PRIOR


def test_the_successors_full_completion_retires_the_prior(tmp_path):
    old, new = _pair(tmp_path)
    replace.prepare(old, new)
    run = tmp_path / "run"
    (run / "stages" / "00-ingestion" / "documents").mkdir(parents=True)
    (run / "stages" / "00-ingestion" / "documents" / "b.md.md").write_text("y")
    vault.publish_file_state(new, run, {"b.md"}, single_file_job=True,
                             final=True)
    b_dir = vault.file_state_dir(new, create=False)
    assert not (b_dir / vault.PRIOR).exists()
    assert vault.prior_state_dir(new) == b_dir
    assert replace.pending() == [{"old": old, "new": new, "done": True}]


# ── a consistent copy ──────────────────────────────────────────────────────

def test_a_publish_landing_mid_copy_is_never_carried(tmp_path, monkeypatch):
    """A late publish of A swaps its stage dirs one at a time. A copy it
    lands in (old splits, new facts) is discarded and taken again."""
    old, new = _pair(tmp_path)
    st = vault.file_state_dir(old, create=False) / "stages"
    real, calls = replace._rekey_tree, []

    def copy_then_publish(src, dst, r):
        real(src, dst, r)
        calls.append(1)
        if len(calls) == 1:          # A's next version lands its facts
            nxt = st.parent / ".next"
            _facts(nxt, "a.md", "x" * 3000, "fact-2")
            os.replace(st / "03-extraction", st.parent / ".gone")
            os.replace(nxt / "03-extraction", st / "03-extraction")

    monkeypatch.setattr(replace, "_rekey_tree", copy_then_publish)
    replace.prepare(old, new)
    assert len(calls) == 2
    facts = (vault.file_state_dir(new, create=False) / vault.PRIOR /
             "stages/03-extraction/facts/other.jsonl").read_text()
    assert json.loads(facts)["id"] == "fact-2"


def test_a_file_that_keeps_publishing_is_refused_cleanly(tmp_path, monkeypatch):
    old, new = _pair(tmp_path)
    st = vault.file_state_dir(old, create=False) / "stages"
    real = replace._rekey_tree

    def always_torn(src, dst, r):
        real(src, dst, r)
        nxt = st.parent / ".next"
        shutil.copytree(st / "02-timeprop", nxt)
        shutil.rmtree(st / "02-timeprop")
        os.replace(nxt, st / "02-timeprop")

    monkeypatch.setattr(replace, "_rekey_tree", always_torn)
    with pytest.raises(replace.Refused, match="still loading"):
        replace.prepare(old, new)
    assert vault.file_state_dir(new, create=False) is None
    assert not list((tmp_path / "vault").glob(".replace-*"))


# ── finishing ──────────────────────────────────────────────────────────────

def _done(new: str) -> None:
    (vault.file_state_dir(new, create=False) / "stages").mkdir()


def test_finish_gives_b_the_memberships_then_deletes_a(tmp_path):
    old, new = _pair(tmp_path)
    replace.prepare(old, new)
    _load(new)
    _done(new)

    out = replace.finish(old, new)

    assert out["finished"] is True
    assert _cfg()["sets"] == {"vault": [new], "golden": [new]}
    assert vault.file_state_dir(old, create=False) is None
    assert vault.file_state_dir(new, create=False) is not None
    assert replace.pending() == []
    assert Path(old).exists()                        # never the source file


def test_finish_waits_for_the_successors_full_job(tmp_path):
    old, new = _pair(tmp_path)
    replace.prepare(old, new)
    _load(new)
    before = (_cfg(), _tree(tmp_path / "vault"))
    with pytest.raises(replace.Refused):
        replace.finish(old, new)
    assert (_cfg(), _tree(tmp_path / "vault")) == before


def test_removing_either_file_ends_the_replacement(tmp_path):
    from engine.jobs.ingestion_fast_job_driver import delete_file
    old, new = _pair(tmp_path)
    replace.prepare(old, new)
    _load(new)
    delete_file(old)                                 # the user removed A
    assert replace.pending() == []
    assert replace.finish(old, new) == {"stage": "done", "finished": False}

    other = str(tmp_path / "c.md")
    Path(other).write_text("z")
    _canonical(other, "z" * 3000)
    _config([other], {"vault": [other]})
    replace.prepare(other, new)
    delete_file(new)                                 # the user removed B
    assert replace.pending() == []
    assert vault.file_state_dir(other, create=False) is not None


def test_a_set_holding_both_versions_waits_to_consolidate(tmp_path):
    from engine.jobs.consolidation_job_driver import should_consolidate
    old, new = _pair(tmp_path)
    replace.prepare(old, new)
    _load(new)
    # No set store yet: the startup rebuild would consolidate now.
    assert should_consolidate("vault") is False
    assert replace.consolidation_held([old, new]) is True
    assert replace.consolidation_held([new]) is False
    _done(new)
    replace.finish(old, new)
    assert should_consolidate("vault") is True


def test_a_consolidation_started_directly_waits_too(tmp_path, monkeypatch):
    """Resume or an explicit dispatch skips the trigger: the run itself
    refuses a set holding both versions, before reading any facts."""
    from types import SimpleNamespace
    from engine.jobs import consolidation_job_driver as C
    old, new = _pair(tmp_path)
    replace.prepare(old, new)
    _load(new)
    read = []
    monkeypatch.setattr(C, "merged_facts_for_set",
                        lambda *a, **k: read.append(1))
    seam = SimpleNamespace(mode=None, run_dir=tmp_path / "run",
                           log_write=lambda *a: None, env=None, extras={})
    with pytest.raises(ValueError, match="waits until a file reloading"):
        C.run_consolidation_segment("vault", "S", "neutral", seam=seam)
    assert read == []
