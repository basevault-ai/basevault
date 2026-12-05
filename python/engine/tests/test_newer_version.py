"""Is a file being added a newer version of a loaded one? Content decides,
never the name: the share of the loaded file's published text found
unchanged, in order, in the added file. Calibrated here on synthetic
families of every text format the app reads."""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import pytest

from engine import add_check, replace, vault
from engine.phases.ingestion import EMPTY, ingest, preprocess


@pytest.fixture(autouse=True)
def _stores(tmp_path, monkeypatch):
    monkeypatch.setenv("BASEVAULT_APP_CONFIG", str(tmp_path / "config.json"))
    monkeypatch.setenv("BASEVAULT_JOBS_MANIFEST", str(tmp_path / "jobs.json"))
    monkeypatch.setenv("BASEVAULT_VAULT_DIR", str(tmp_path / "vault"))
    monkeypatch.setenv("BASEVAULT_LOGS_ROOT", str(tmp_path / "logs"))
    monkeypatch.setenv("BASEVAULT_JOBS_ROOT", str(tmp_path / "jobs"))


# ── synthetic files ────────────────────────────────────────────────────────

_WORDS = ("river garden kiln letter bicycle cello market harbor lentil "
          "allotment canal radio lamp workshop studio grant tide fig quiet "
          "bread rain ferry piano orchard notebook lantern").split()


def _body(rng: random.Random, words: int) -> str:
    return " ".join(rng.choice(_WORDS) for _ in range(words)) + "."


def _entries(seed: int, n: int, words=(120, 260)) -> list[tuple[str, str]]:
    """(date, text) pairs; ``seed`` picks the content, so two seeds give
    two unrelated journals."""
    rng = random.Random(seed)
    return [(f"2026-{1 + d // 28:02d}-{1 + d % 28:02d}",
             _body(rng, rng.randint(*words))) for d in range(n)]


def _edited(entries, every: int, seed: int = 7):
    """One small edit in one entry of every ``every``."""
    rng = random.Random(seed)
    out = list(entries)
    for i in rng.sample(range(len(out)), len(out) // every if every else 0):
        date, text = out[i]
        out[i] = (date, text.replace(" ", " and then ", 1))
    return out


def _render(kind: str, entries) -> str:
    if kind == ".md":
        return "# Journal\n\n" + "".join(f"## {d}\n\n{t}\n\n" for d, t in entries)
    if kind == ".txt":
        return "".join(f"{d}\n{t}\n\n" for d, t in entries)
    if kind == ".json":   # Day One export
        return json.dumps({"entries": [
            {"uuid": hashlib.sha1((d + t).encode()).hexdigest()[:32],
             "creationDate": f"{d}T08:00:00Z", "text": t}
            for d, t in entries]}, indent=1)
    if kind == ".jsonl":  # a typed-prompt history
        return "".join(json.dumps({"display": t, "project": "/p",
                                   "sessionId": "s1",
                                   "timestamp": 1767225600000 + i * 3600000})
                       + "\n" for i, (_, t) in enumerate(entries))
    raise ValueError(kind)


def _loaded(tmp_path: Path, name: str, text: str) -> str:
    """A loaded file with completed state, published as the fast job does
    (the same parse and per-document snapshot)."""
    src = str(tmp_path / "loaded" / name)
    Path(src).parent.mkdir(parents=True, exist_ok=True)
    Path(src).write_text(text)
    st = vault.file_state_dir(src) / "stages" / "00-ingestion"
    preprocess(ingest(src), st)
    return src


def _added(tmp_path: Path, name: str, text: str) -> str:
    p = tmp_path / "added" / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    return str(p)


# ── calibration ────────────────────────────────────────────────────────────
# (name, loaded entries, added entries, asked?). An added file is a newer
# version only when it keeps most of the loaded one AND moves forward.

def _family(n: int):
    a = _entries(1, n)
    new = _entries(2, n // 4 or 1)
    return [
        ("successor: entries added", a, a + new, True),
        ("successor: added, 1 in 10 edited", a, _edited(a, 10) + new, True),
        ("successor: added, 1 in 5 edited", a, _edited(a, 5) + new, True),
        ("successor: added at the top", a, new + a, True),
        # One entry of many deleted; in a 6-entry file that is a sixth of
        # it, which is not a newer version.
        ("successor: 1 deleted, entries added", a, a[:3] + a[4:] + new,
         n >= 20),
        ("edits only, nothing added", a, _edited(a, 5), True),
        # Only a deletion: passed over (_adds_nothing), a missed question.
        ("one entry deleted, nothing added", a, a[: n // 2] + a[n // 2 + 1:],
         False),
        ("every entry edited", a, _edited(a, 1) + new, False),
        ("older snapshot added after newer", a + new, a, False),
        ("cut-off export (one entry short)", a, a[:-1], False),
        ("cut-off export (oldest entry missing)", a, a[1:], False),
        ("three separate entries deleted, nothing added", a,
         [e for i, e in enumerate(a) if i not in (n // 4, n // 2, 3 * n // 4)],
         False),
        ("cut-off export (60%)", a, a[: n * 6 // 10], False),
        ("cut-off export (90%)", a, a[: n * 9 // 10], False),
        ("next period, not cumulative", a, _entries(3, n), False),
        ("shares a long template", _entries(4, 4) + _entries(5, n),
         _entries(4, 4) + _entries(6, n), False),
        ("unrelated", a, _entries(8, n + n // 4), False),
    ]


_SIZES = {".md": (6, 40, 600), ".txt": (40,), ".json": (40,), ".jsonl": (40,)}


def _calibration_cases():
    for kind, sizes in _SIZES.items():
        for n in sizes:
            for name, a, b, asked in _family(n):
                yield f"{kind} {n} entries: {name}", kind, a, b, asked


def _score(tmp_path, kind, a, b):
    old = _loaded(tmp_path, f"journal{kind}", _render(kind, a))
    new = _added(tmp_path, f"journal-new{kind}", _render(kind, b))
    a_txt = replace.incoming_text(old)
    b_txt = replace.incoming_text(new)
    return (replace._unchanged(a_txt, b_txt) / len(a_txt),
            replace._unchanged(b_txt, a_txt) / len(b_txt),
            replace.newer_versions([new], [old]).get(new))


@pytest.mark.parametrize(
    "label,kind,a,b,asked", list(_calibration_cases()),
    ids=[c[0] for c in _calibration_cases()])
def test_calibration(tmp_path, label, kind, a, b, asked):
    a_in_b, b_in_a, verdict = _score(tmp_path, kind, a, b)
    got = bool(verdict and "of" in verdict)
    assert got is asked, (label, round(a_in_b, 3), round(b_in_a, 3))
    if asked:
        # Clear of the threshold, so a small change in the files or the
        # windows doesn't flip the outcome.
        assert a_in_b >= replace.MIN_UNCHANGED + 0.03, (label, a_in_b)
        assert verdict["unchanged"] == pytest.approx(a_in_b)


def calibration_table(tmp_path: Path) -> str:
    """The scores behind MIN_UNCHANGED, as a markdown table (for the PR):
    ``python -c "from engine.tests.test_newer_version import *; ..."``."""
    rows = ["| case | A in B | B in A | asked |", "|---|---|---|---|"]
    for i, (label, kind, a, b, _) in enumerate(_calibration_cases()):
        d = tmp_path / str(i)
        d.mkdir()
        a_in_b, b_in_a, v = _score(d, kind, a, b)
        rows.append(f"| {label} | {a_in_b:.2f} | {b_in_a:.2f} | "
                    f"{'yes' if v and 'of' in v else 'no'} |")
    return "\n".join(rows)


# ── what is asked, and about which file ────────────────────────────────────

def _journal(seed=1, n=40, extra=10):
    a = _entries(seed, n)
    return a, a + _entries(seed + 100, extra)


def test_a_newer_version_names_the_loaded_file_and_its_unchanged_share(tmp_path):
    a, b = _journal()
    old = _loaded(tmp_path, "journal.md", _render(".md", a))
    new = _added(tmp_path, "journal-2.md", _render(".md", b))
    v = replace.newer_versions([new], [old])[new]
    assert v["of"] == old and v["unchanged"] == pytest.approx(1.0, abs=0.001)


def test_the_file_name_does_not_decide(tmp_path):
    a, b = _journal()
    old = _loaded(tmp_path, "journal-2026.md", _render(".md", a))
    other = _added(tmp_path, "journal-2027.md", _render(".md", _entries(9, 50)))
    renamed = _added(tmp_path, "notes from the ferry.md", _render(".md", b))
    assert replace.newer_versions([other], [old]) == {}
    assert replace.newer_versions([renamed], [old])[renamed]["of"] == old


def test_several_qualify_names_the_one_with_most_unchanged(tmp_path):
    """An older and a newer snapshot are both loaded: the newest added
    file holds all of each, and the newer one has more text unchanged."""
    a = _entries(1, 30)
    mid = a + _entries(2, 10)
    newest = mid + _entries(3, 10)
    old1 = _loaded(tmp_path, "j-1.md", _render(".md", a))
    old2 = _loaded(tmp_path, "j-2.md", _render(".md", mid))
    new = _added(tmp_path, "j-3.md", _render(".md", newest))
    assert replace.newer_versions([new], [old1, old2])[new]["of"] == old2
    assert replace.newer_versions([new], [old2, old1])[new]["of"] == old2


def test_two_added_files_naming_one_loaded_file_get_no_question(tmp_path):
    a, b = _journal()
    old = _loaded(tmp_path, "j-1.md", _render(".md", a))
    b2 = _added(tmp_path, "j-2.md", _render(".md", b))
    b3 = _added(tmp_path, "j-3.md", _render(".md", b + _entries(5, 5)))
    assert replace.newer_versions([b2, b3], [old]) == {}
    # Each alone is asked about.
    assert replace.newer_versions([b3], [old])[b3]["of"] == old


def test_identical_text_is_already_loaded(tmp_path):
    a, _ = _journal()
    old = _loaded(tmp_path, "journal.md", _render(".md", a))
    copy = _added(tmp_path, "journal copy.md", _render(".md", a))
    assert replace.newer_versions([copy], [old]) == {copy: {"same": old}}


def test_a_long_journal_one_entry_short_is_not_newer(tmp_path):
    """B found whole in A adds nothing, however close it is: offering it
    would drop A's newest entry from the vault."""
    a = _entries(1, 100)
    old = _loaded(tmp_path, "journal.md", _render(".md", a))
    for i, b in enumerate((a[:-1], a[1:])):
        new = _added(tmp_path, f"journal-{i}.md", _render(".md", b))
        assert replace.newer_versions([new], [old]) == {}


def test_entries_removed_anywhere_are_not_newer(tmp_path):
    """Removing entries adds nothing, however many places they come from."""
    a = _entries(1, 600)
    old = _loaded(tmp_path, "journal.md", _render(".md", a))
    b = [e for i, e in enumerate(a) if i not in (100, 300, 500)]
    new = _added(tmp_path, "journal-2.md", _render(".md", b))
    assert replace.newer_versions([new], [old]) == {}
    # The same file with one entry in 50 also edited is newer.
    new = _added(tmp_path, "journal-3.md", _render(".md", _edited(b, 50)))
    assert replace.newer_versions([new], [old])[new]["of"] == old


def test_a_cut_mid_line_is_still_only_a_cut():
    whole = "## 1\nfirst line here\n\n## 2\nsecond line here\n"
    assert replace._adds_nothing(whole, "line here\n\n## 2\nsecond li")
    assert not replace._adds_nothing(whole, "## 1\nfirst line here\n## 3\n")


def test_a_one_line_text_cut_at_both_ends_is_not_newer(tmp_path):
    words = " ".join(f"word{i}" for i in range(8000))
    old = _loaded(tmp_path, "export.txt", words + "\n")
    for i, cut in enumerate((words[40:], words[:-40], words[40:-40])):
        new = _added(tmp_path, f"export-{i}.txt", cut + "\n")
        assert replace.newer_versions([new], [old]) == {}
    assert not replace._adds_nothing(words, words[40:-40] + " more")


def test_a_blocked_best_match_does_not_hide_an_eligible_one(tmp_path):
    a = _entries(1, 30)
    mid = a + _entries(2, 10)
    old1 = _loaded(tmp_path, "j-1.md", _render(".md", a))
    old2 = _loaded(tmp_path, "j-2.md", _render(".md", mid))
    new = _added(tmp_path, "j-3.md", _render(".md", mid + _entries(3, 10)))
    # j-2 has the most unchanged text, but is already reloading elsewhere.
    d = vault.file_state_dir(str(tmp_path / "elsewhere.md"))
    (d / replace.MARKER).write_text(json.dumps({"old": old2}))
    assert replace.newer_versions([new], [old1, old2])[new]["of"] == old1


def test_a_name_the_batch_itself_takes_is_not_offered(tmp_path):
    """Another file in the same drop, with the newer version's name, is
    added at once; the Reload would then be refused."""
    a, b = _journal()
    old = _loaded(tmp_path, "journal.md", _render(".md", a))
    new = _added(tmp_path, "journal-2.md", _render(".md", b))
    other = tmp_path / "elsewhere" / "journal-2.md"
    other.parent.mkdir()
    other.write_text(_render(".md", _entries(9, 20)))
    assert replace.newer_versions([new, str(other)], [old]) == {}
    assert replace.newer_versions([new], [old])[new]["of"] == old


def test_a_short_note_again_is_already_loaded_and_a_different_one_is_not(tmp_path):
    old = _loaded(tmp_path, "note.md", "Planted the beans.\n")
    again = _added(tmp_path, "note copy.md", "Planted the beans.\n")
    other = _added(tmp_path, "note 2.md", "Planted the peas.\n")
    assert replace.newer_versions([again, other], [old]) == {again: {"same": old}}


def test_another_kind_is_not_compared(tmp_path):
    a, b = _journal()
    old = _loaded(tmp_path, "journal.md", _render(".md", a))
    as_txt = _added(tmp_path, "journal-2.txt", _render(".md", b))
    assert replace.newer_versions([as_txt], [old]) == {}


def test_a_file_still_loading_is_not_compared(tmp_path):
    a, b = _journal()
    src = str(tmp_path / "journal.md")
    Path(src).write_text(_render(".md", a))
    preprocess(ingest(src), vault.file_state_dir(src) / "stages-new" / "00-ingestion")
    new = _added(tmp_path, "journal-2.md", _render(".md", b))
    assert replace.newer_versions([new], [src]) == {}


def test_a_reload_that_would_be_refused_is_not_offered(tmp_path):
    a, b = _journal()
    old = _loaded(tmp_path, "journal.md", _render(".md", a))
    # Same name as A, in another folder: keys come from the name.
    same = _added(tmp_path, "journal.md", _render(".md", b))
    assert replace.newer_versions([same], [old]) == {}
    # A is already reloading from another file.
    other = _added(tmp_path, "journal-2.md", _render(".md", b))
    d = vault.file_state_dir(str(tmp_path / "elsewhere.md"))
    (d / replace.MARKER).write_text(json.dumps({"old": old}))
    assert replace.newer_versions([other], [old]) == {}


def test_short_lines_still_compare(tmp_path):
    """A file whose lines are all too short to screen on is compared in
    full rather than skipped."""
    rng = random.Random(3)
    a = [(f"2026-01-{i % 28 + 1:02d}", _body(rng, 2)) for i in range(600)]
    b = a + [(f"2026-02-{i % 28 + 1:02d}", _body(rng, 2)) for i in range(60)]
    old = _loaded(tmp_path, "log.txt", _render(".txt", a))
    new = _added(tmp_path, "log-2.txt", _render(".txt", b))
    assert replace._sampled_keys(
        replace._published_docs(vault.file_state_dir(old, create=False)),
        len(_render(".txt", a))) == set()
    assert replace.newer_versions([new], [old])[new]["of"] == old


def test_binary_and_image_files_are_not_compared(tmp_path):
    a, _ = _journal()
    old = _loaded(tmp_path, "journal.md", _render(".md", a))
    img = _added(tmp_path, "photo.png", "not really a png")
    assert replace.incoming_text(img) == ""
    assert replace.newer_versions([img], [old]) == {}


# ── the add check: one engine start, one answer ────────────────────────────

def test_the_add_check_answers_refusals_and_versions_together(tmp_path):
    a, b = _journal()
    old = _loaded(tmp_path, "journal.md", _render(".md", a))
    new = _added(tmp_path, "journal-2.md", _render(".md", b))
    copy = _added(tmp_path, "journal copy.md", _render(".md", a))
    empty = _added(tmp_path, "blank.md", "")
    other = _added(tmp_path, "recipes.md", _render(".md", _entries(9, 20)))
    out = add_check.run([new, copy, empty, other], [old])
    assert out["refusals"] == [
        {"path": empty, "reason": EMPTY},
        {"path": copy, "reason": "already loaded as “journal.md”"},
    ]
    assert [(v["path"], v["of"]) for v in out["versions"]] == [(new, old)]
    assert out["versions"][0]["unchanged"] == pytest.approx(1.0, abs=0.001)


def test_a_failed_comparison_keeps_the_refusals(tmp_path, monkeypatch):
    empty = _added(tmp_path, "blank.md", "")
    note = _added(tmp_path, "note.md", "Planted the beans.")

    def boom(*_a, **_k):
        raise RuntimeError("disk gone")
    monkeypatch.setattr(replace, "newer_versions", boom)
    out = add_check.run([empty, note], [str(tmp_path / "loaded.md")])
    assert out == {"refusals": [{"path": empty, "reason": EMPTY}],
                   "versions": []}
