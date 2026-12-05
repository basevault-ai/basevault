#!/usr/bin/env python3
"""Scenario: Settings → Reset to defaults, answered from a step.

Seeds an EMPTY isolated folder (`--home`, required) with a synthetic config
whose extract and entities rows are off their ship default, then launches
twice: once declining the "Reset models to defaults?" confirmation (the rows
must stay as seeded) and once accepting it (both rows must change). No native
panel opens either time.

WRITES TO THE FIXTURE ONLY (declared: settings): the accept run saves the
reset stage models to the fixture's config.json.

    FIX="$(mktemp -d)" && scripts/harness_scenarios/reset_models_dialog.py --home "$FIX"
"""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

from common import Harness, HarnessError, parser, run

RESET = '[data-testid="reset-models-to-defaults"]'
# deepseek with reasoning ON is a valid row (the model has a reasoning
# toggle) that no shipped default uses, so any reset moves it.
SEEDED = {"model": "deepseek-v4-1-flash", "reasoning": True}
ROWS = ("extract", "entities")
# What the button resets to: the frontend's own defaults, read from source so
# the check follows a default change instead of pinning today's values.
DEFAULTS_SRC = Path(__file__).resolve().parents[2] / "src" / "teeProviders.js"


def ship_defaults() -> dict:
    src = DEFAULTS_SRC.read_text()
    body = src[src.index("export function defaultStageModels()"):]
    body = body[:body.index("\n}")]
    found = {}
    for row in ROWS:
        m = re.search(rf'^\s*{row}:\s*\{{\s*model:\s*"([^"]+)",\s*reasoning:\s*(true|false)', body, re.M)
        if not m:
            raise HarnessError(f"can't read the {row} default from {DEFAULTS_SRC}")
        found[row] = {"model": m.group(1), "reasoning": m.group(2) == "true"}
    if SEEDED in found.values():
        raise HarnessError(f"the seed {SEEDED} is a ship default, so a reset couldn't be seen: {found}")
    return found


def config(home: Path) -> dict:
    return json.loads((home / ".basevault" / "config.json").read_text())


def seed(home: Path) -> None:
    store = home / ".basevault"
    store.mkdir(mode=0o700)
    (store / "config.json").write_text(json.dumps({
        "subject": "Tester", "mode": "tee", "tee_provider": "tinfoil", "tee_model": "gpt-oss-120b",
        "stage_models": {row: dict(SEEDED) for row in ROWS},
    }, indent=1))


def open_model_settings(h: Harness) -> None:
    h.click(text="Settings")
    h.click(text="Private Cloud", nth=1)  # nth 0 is the top mode toggle
    h.wait(text="Model selection")


def rows(home: Path) -> dict:
    sm = config(home).get("stage_models") or {}
    return {row: sm.get(row) for row in ROWS}


def settled_stage_models(h: Harness, home: Path, quiet_s: float = 2.0) -> dict:
    """The saved stage models once Settings' auto-save has gone quiet (it
    fills in rows the seed left out shortly after Settings opens)."""
    seen = {"value": None, "since": 0.0}

    def check():
        try:
            cur = config(home).get("stage_models")
        except ValueError:  # caught mid-write
            return None
        if cur != seen["value"]:
            seen.update(value=cur, since=time.time())
            return None
        return cur if time.time() - seen["since"] >= quiet_s else None
    return h.wait_for(check, "the saved stage models to settle", 30)


def open_seeded(h: Harness, home: Path) -> dict:
    """Settings open on the model rows, with the seeded rows saved as seeded."""
    open_model_settings(h)
    before = settled_stage_models(h, home)
    if {row: before.get(row) for row in ROWS} != {row: SEEDED for row in ROWS}:
        raise HarnessError(f"the seeded rows didn't load as seeded: {before}")
    return before


def decline(home: Path):
    def scenario(h: Harness, a) -> None:
        before = open_seeded(h, home)
        h.dialog(False, expect="Reset models to defaults?")
        h.click(RESET)
        after = settled_stage_models(h, home)
        if after != before:
            raise HarnessError(f"declined, yet the stage models changed: {before} -> {after}")
        print(f"declined: stage models unchanged, {rows(home)}")
    return scenario


def accept(home: Path):
    def scenario(h: Harness, a) -> None:
        want = ship_defaults()
        open_seeded(h, home)
        h.dialog(True, expect="Reset models to defaults?")
        h.click(RESET)
        h.wait_for(lambda: rows(home) == want, f"the stage models to be saved as the ship defaults {want}", 15)
        print(f"accepted: rows reset to the ship defaults {rows(home)}")
    return scenario


def main() -> int:
    ap = parser(__doc__)
    ap.add_argument("--answer", choices=("both", "decline", "accept"), default="both")
    a = ap.parse_args()
    if not a.home:
        print("NOT RUN: give --home an empty folder; this scenario resets the stage models of the folder it "
              "runs on and never runs against the real one", file=sys.stderr)
        return 2
    if a.keep and a.answer == "both":
        print("NOT RUN: --keep leaves the app running, so the second run couldn't start; "
              "pass --answer decline or --answer accept with it", file=sys.stderr)
        return 2
    home = Path(a.home)
    if any(home.iterdir()):
        print(f"NOT RUN: --home {home} is not empty; give a fresh folder (mktemp -d)", file=sys.stderr)
        return 2
    seed(home)
    runs = {"decline": decline, "accept": accept}
    for answer in (("decline", "accept") if a.answer == "both" else (a.answer,)):
        print(f"== {answer}")
        rc = run(runs[answer](home), allow={"settings"}, doc=__doc__, a=a)
        if rc:
            return rc
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
