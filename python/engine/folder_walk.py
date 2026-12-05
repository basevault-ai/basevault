"""Walking a loaded folder: which files under it are inputs.

Only entries BELOW the loaded folder are checked, so a folder that itself
lives under a hidden directory, or is itself a link, still loads.

* An entry whose name starts with ``.`` (a tool's config, a trash, a
  repository) is skipped; a hidden folder is skipped whole.
* A link (file or folder) is never followed: it is skipped wherever it
  points, so a link out of the folder or a link loop adds nothing.
* A folder that cannot be read is listed as such, so a partial walk never
  passes for a complete one.

The app's folder drop applies the same rule (``src-tauri/src/inputs.rs``).
"""
from __future__ import annotations

import stat
from pathlib import Path

HIDDEN = "Hidden file or folder"
LINK = "Link to another location"
UNREADABLE = "Could not be read"


def walk_folder(root: Path) -> tuple[list[Path], list[tuple[Path, str]]]:
    """Files to load under ``root`` in sorted order, and what was skipped
    with its reason (a skipped folder is one entry)."""
    files: list[Path] = []
    skipped: list[tuple[Path, str]] = []

    def _walk(d: Path) -> None:
        try:
            entries = sorted(d.iterdir())
        except OSError:
            skipped.append((d, UNREADABLE))
            return
        for p in entries:
            if p.name.startswith("."):
                skipped.append((p, HIDDEN))
                continue
            # One non-following stat per entry: a failure is reported (the
            # Path predicates would quietly answer False).
            try:
                mode = p.lstat().st_mode
            except OSError:
                skipped.append((p, UNREADABLE))
                continue
            if stat.S_ISLNK(mode):
                skipped.append((p, LINK))
            elif stat.S_ISDIR(mode):
                _walk(p)
            elif stat.S_ISREG(mode):
                files.append(p)

    _walk(root)
    return files, skipped
