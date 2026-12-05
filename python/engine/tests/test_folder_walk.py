"""The folder-walk rule shared by the CLI load and directory ingest
(the app's drop applies the same rule in Rust)."""
from __future__ import annotations

import os

from engine.folder_walk import HIDDEN, LINK, UNREADABLE, walk_folder


def _touch(p):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("x", encoding="utf-8")


def _rel(paths, root):
    return [str(p.relative_to(root)) for p in paths]


def test_hidden_entries_below_the_root_are_skipped_whole(tmp_path):
    root = tmp_path / "notes"
    _touch(root / "a.md")
    _touch(root / "sub" / "b.txt")
    _touch(root / ".git" / "config")
    _touch(root / "sub" / ".cache" / "c.md")
    files, skipped = walk_folder(root)
    assert _rel(files, root) == ["a.md", "sub/b.txt"]
    assert [(str(p.relative_to(root)), r) for p, r in skipped] == [
        (".git", HIDDEN), ("sub/.cache", HIDDEN)]


def test_folder_under_a_hidden_directory_still_loads(tmp_path):
    root = tmp_path / ".hidden-home" / "Vault"
    _touch(root / "note.md")
    files, _ = walk_folder(root)
    assert _rel(files, root) == ["note.md"]


def test_links_are_never_followed(tmp_path):
    outside = tmp_path / "outside"
    _touch(outside / "secret.md")
    root = tmp_path / "notes"
    _touch(root / "a.md")
    os.symlink(outside, root / "out-dir")
    os.symlink(outside / "secret.md", root / "out-file.md")
    os.symlink(root, root / "loop")
    files, skipped = walk_folder(root)
    assert _rel(files, root) == ["a.md"]
    assert [(p.name, r) for p, r in skipped] == [
        ("loop", LINK), ("out-dir", LINK), ("out-file.md", LINK)]


def test_a_loaded_link_is_followed_as_chosen(tmp_path):
    real = tmp_path / "real"
    _touch(real / "a.md")
    link = tmp_path / "chosen"
    os.symlink(real, link)
    files, _ = walk_folder(link)
    assert _rel(files, link) == ["a.md"]


def test_an_unreadable_folder_is_reported(tmp_path):
    root = tmp_path / "notes"
    _touch(root / "a.md")
    _touch(root / "locked" / "b.md")
    locked = root / "locked"
    locked.chmod(0o000)
    try:
        files, skipped = walk_folder(root)
        none, whole = walk_folder(locked)
    finally:
        locked.chmod(0o755)
    assert _rel(files, root) == ["a.md"]
    assert skipped == [(locked, UNREADABLE)]
    assert none == [] and whole == [(locked, UNREADABLE)]


def test_an_entry_whose_metadata_cannot_be_read_is_reported(tmp_path, monkeypatch):
    # Listing works, but one child's own stat fails: it is a row, not
    # silently missing beside its readable sibling.
    from pathlib import Path

    root = tmp_path / "notes"
    _touch(root / "a.md")
    _touch(root / "b.md")
    real = Path.lstat

    def lstat(self):
        if self.name == "b.md":
            raise PermissionError("denied")
        return real(self)

    monkeypatch.setattr(Path, "lstat", lstat)
    files, skipped = walk_folder(root)
    assert _rel(files, root) == ["a.md"]
    assert skipped == [(root / "b.md", UNREADABLE)]


def test_directory_ingest_warns_when_it_read_only_part(tmp_path, capsys):
    from engine.phases.ingestion import ingest

    root = tmp_path / "notes"
    (root).mkdir()
    (root / "a.md").write_text("alpha text", encoding="utf-8")
    locked = root / "locked"
    locked.mkdir()
    (locked / "b.md").write_text("beta", encoding="utf-8")
    locked.chmod(0o000)
    try:
        docs = ingest(root)
    finally:
        locked.chmod(0o755)
    assert len(docs) == 1
    out = capsys.readouterr()
    assert "read only in part" in out.out + out.err
    assert "locked" in out.out + out.err
