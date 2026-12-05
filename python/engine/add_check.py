"""The check the app runs on files being added, in one engine start.

In, on stdin: ``{"paths": [...], "loaded": [...]}``, the files being added
and the files already loaded. Out: ``{"refusals": [{"path", "reason"}],
"versions": [{"path", "of", "unchanged"}]}``:

- a refusal is a file not to add: one that holds nothing this app reads
  (``engine.phases.ingestion.refusal``), or one whose text is a loaded
  file's again ("already loaded as …");
- a version is a file that looks like a newer version of the loaded file
  ``of``, with the share of that file unchanged in it
  (``engine.replace.newer_versions``); the app asks whether to reload
  from it.

Reads only the files and the loaded files' published text; calls no model.
"""
from __future__ import annotations

import contextlib
import json
import sys
from pathlib import Path


def run(paths: list[str], loaded: list[str]) -> dict:
    from engine.phases.ingestion import refusal
    from engine.replace import newer_versions
    refusals, kept = [], []
    for p in paths:
        reason = refusal(Path(p))
        if reason:
            refusals.append({"path": p, "reason": reason})
        else:
            kept.append(p)
    versions = []
    try:
        found = newer_versions(kept, loaded) if kept and loaded else {}
    except Exception as e:  # the comparison is a courtesy: never block adding
        print(f"add_check: comparison failed: {e!r}", file=sys.stderr)
        found = {}
    for p, v in found.items():
        if "same" in v:
            refusals.append({"path": p, "reason":
                             f"already loaded as “{Path(v['same']).name}”"})
        else:
            versions.append({"path": p, "of": v["of"],
                             "unchanged": v["unchanged"]})
    return {"refusals": refusals, "versions": versions}


def main() -> None:
    req = json.load(sys.stdin)
    # Parsing logs to stdout; the answer must be the only line there.
    with contextlib.redirect_stdout(sys.stderr):
        out = run(req.get("paths") or [], req.get("loaded") or [])
    print(json.dumps(out))


if __name__ == "__main__":
    main()
